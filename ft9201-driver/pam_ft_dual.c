#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <security/pam_appl.h>
#include <security/pam_modules.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <systemd/sd-bus.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#define FP_BUS_NAME "net.reactivated.Fprint"
#define FP_MGR_PATH "/net/reactivated/Fprint/Manager"
#define FP_MGR_IFACE "net.reactivated.Fprint.Manager"
#define FP_DEV_IFACE "net.reactivated.Fprint.Device"
#define MAX_PWD_LEN 511
#define MAX_FP_TRIES 3

typedef struct {
    int matched;
    int retry_needed;
    int fp_failed;
    int verifying_done;
} fp_verify_state;

static void write_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, buf + off, len - off);
        if (w < 0) {
            if (errno == EINTR)
                continue;
            break;
        }
        off += (size_t)w;
    }
}

static int on_verify_status(sd_bus_message *m, void *userdata, sd_bus_error *ret_err) {
    (void)ret_err;
    fp_verify_state *st = userdata;
    const char *status = NULL;
    int done = 0;

    if (sd_bus_message_read(m, "sb", &status, &done) < 0 || !status)
        return 0;

    if (done)
        st->verifying_done = 1;

    if (strcmp(status, "verify-match") == 0) {
        st->matched = 1;
    } else if (strcmp(status, "verify-disconnected") == 0 ||
               strcmp(status, "verify-unknown-error") == 0) {
        if (done)
            st->fp_failed = 1;
    } else if (done) {
        st->retry_needed = 1;
    }
    return 0;
}

static int fp_call_str(sd_bus *bus, const char *path, const char *method, const char *arg) {
    sd_bus_error err = SD_BUS_ERROR_NULL;
    sd_bus_message *reply = NULL;
    int r;

    if (arg) {
        r = sd_bus_call_method(bus, FP_BUS_NAME, path, FP_DEV_IFACE,
                               method, &err, &reply, "s", arg);
    } else {
        r = sd_bus_call_method(bus, FP_BUS_NAME, path, FP_DEV_IFACE,
                               method, &err, &reply, "");
    }
    sd_bus_error_free(&err);
    sd_bus_message_unref(reply);
    return r;
}

static int fp_get_default_device(sd_bus *bus, char **out_path) {
    sd_bus_error err = SD_BUS_ERROR_NULL;
    sd_bus_message *reply = NULL;
    const char *path = NULL;
    int r;

    *out_path = NULL;
    r = sd_bus_call_method(bus, FP_BUS_NAME, FP_MGR_PATH, FP_MGR_IFACE,
                           "GetDefaultDevice", &err, &reply, "");
    if (r < 0)
        goto out;
    r = sd_bus_message_read(reply, "o", &path);
    if (r >= 0 && path && path[0] != '\0')
        *out_path = strdup(path);
    else
        r = -ENODEV;
out:
    sd_bus_error_free(&err);
    sd_bus_message_unref(reply);
    return (*out_path != NULL) ? 0 : (r < 0 ? r : -ENODEV);
}

static int fp_has_enrolled_prints(sd_bus *bus, const char *dev_path, const char *user) {
    sd_bus_error err = SD_BUS_ERROR_NULL;
    sd_bus_message *reply = NULL;
    const char *finger = NULL;
    int count = 0;
    int r;

    r = sd_bus_call_method(bus, FP_BUS_NAME, dev_path, FP_DEV_IFACE,
                           "ListEnrolledFingers", &err, &reply, "s", user);
    if (r < 0)
        goto out;
    r = sd_bus_message_enter_container(reply, 'a', "s");
    if (r < 0)
        goto out;
    while ((r = sd_bus_message_read(reply, "s", &finger)) > 0)
        count++;
    sd_bus_message_exit_container(reply);
out:
    sd_bus_error_free(&err);
    sd_bus_message_unref(reply);
    return count > 0;
}

static int compute_poll_timeout_ms(sd_bus *bus) {
    uint64_t usec = UINT64_MAX;
    if (sd_bus_get_timeout(bus, &usec) < 0 || usec == UINT64_MAX)
        return -1;
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) < 0)
        return 100;
    uint64_t now = (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000L);
    if (usec <= now)
        return 0;
    uint64_t diff_ms = (usec - now + 999ULL) / 1000ULL;
    return (diff_ms > 5000ULL) ? 5000 : (int)diff_ms;
}

PAM_EXTERN int pam_sm_authenticate(pam_handle_t *pamh, int flags, int argc, const char **argv) {
    (void)flags;
    (void)argc;
    (void)argv;

    const char *user = NULL;
    const char *service = NULL;
    const void *existing_tok = NULL;

    if (pam_get_user(pamh, &user, NULL) != PAM_SUCCESS || !user || !user[0])
        return PAM_IGNORE;

    if (pam_get_item(pamh, PAM_AUTHTOK, &existing_tok) == PAM_SUCCESS && existing_tok != NULL)
        return PAM_IGNORE;

    /* Preserve piped/non-interactive behavior (e.g. sudo -S, polkit, lockscreen helper). */
    if (!isatty(STDIN_FILENO))
        return PAM_IGNORE;

    int tty_fd = open("/dev/tty", O_RDWR | O_NOCTTY);
    if (tty_fd < 0)
        return PAM_IGNORE;

    struct termios old_tio;
    if (tcgetattr(tty_fd, &old_tio) < 0) {
        close(tty_fd);
        return PAM_IGNORE;
    }

    sd_bus *bus = NULL;
    char *dev_path = NULL;
    sd_bus_slot *slot = NULL;
    int claimed = 0;
    int verifying = 0;
    int rc = PAM_IGNORE;

    if (sd_bus_open_system(&bus) < 0)
        goto cleanup_tty;

    if (fp_get_default_device(bus, &dev_path) < 0)
        goto cleanup_bus;

    if (!fp_has_enrolled_prints(bus, dev_path, user))
        goto cleanup_bus;

    if (fp_call_str(bus, dev_path, "Claim", user) < 0)
        goto cleanup_bus;
    claimed = 1;

    fp_verify_state st = {0, 0, 0, 0};
    if (sd_bus_match_signal(bus, &slot, FP_BUS_NAME, dev_path,
                            FP_DEV_IFACE, "VerifyStatus",
                            on_verify_status, &st) < 0)
        goto cleanup_bus;

    if (fp_call_str(bus, dev_path, "VerifyStart", "any") < 0)
        goto cleanup_bus;
    verifying = 1;

    if (pam_get_item(pamh, PAM_SERVICE, (const void **)&service) != PAM_SUCCESS || !service)
        service = "pam";

    struct termios raw_tio = old_tio;
    raw_tio.c_lflag &= (tcflag_t)~(ICANON | ECHO | ECHOE | ECHOK | ECHONL);
    raw_tio.c_cc[VMIN] = 1;
    raw_tio.c_cc[VTIME] = 0;
    if (tcsetattr(tty_fd, TCSAFLUSH, &raw_tio) < 0)
        goto cleanup_bus;

    char prompt[256];
    int plen = snprintf(prompt, sizeof(prompt),
                        "[%s] пароль для %s (или приложите палец): ",
                        service, user);
    if (plen > 0)
        write_all(tty_fd, prompt, (size_t)plen > sizeof(prompt) ? sizeof(prompt) : (size_t)plen);

    char pwd[MAX_PWD_LEN + 1];
    size_t pwd_len = 0;
    int fp_active = 1;
    int fp_tries = 0;
    int have_pwd = 0;
    int aborted = 0;

    explicit_bzero(pwd, sizeof(pwd));

    for (;;) {
        if (fp_active) {
            int pr;
            while ((pr = sd_bus_process(bus, NULL)) > 0) {
                if (st.matched)
                    break;
            }
            if (pr < 0) {
                fp_active = 0;
                verifying = 0;
            }
            if (st.verifying_done) {
                verifying = 0;
                st.verifying_done = 0;
            }
            if (st.matched) {
                write_all(tty_fd, "\n", 1);
                rc = PAM_SUCCESS;
                break;
            }
            if (st.fp_failed) {
                verifying = 0;
                fp_active = 0;
            } else if (st.retry_needed) {
                st.retry_needed = 0;
                verifying = 0;
                fp_tries++;
                if (fp_tries < MAX_FP_TRIES &&
                    fp_call_str(bus, dev_path, "VerifyStart", "any") >= 0) {
                    verifying = 1;
                } else {
                    fp_active = 0;
                }
            }
        }

        struct pollfd pfd[2];
        nfds_t nfds = 1;
        pfd[0].fd = tty_fd;
        pfd[0].events = POLLIN;
        pfd[0].revents = 0;

        int timeout_ms = -1;
        if (fp_active) {
            int bus_fd = sd_bus_get_fd(bus);
            int bus_ev = sd_bus_get_events(bus);
            if (bus_fd >= 0 && bus_ev >= 0) {
                pfd[1].fd = bus_fd;
                pfd[1].events = (short)bus_ev;
                pfd[1].revents = 0;
                nfds = 2;
                timeout_ms = compute_poll_timeout_ms(bus);
            } else {
                fp_active = 0;
            }
        }

        int pr = poll(pfd, nfds, timeout_ms);
        if (pr < 0) {
            if (errno == EINTR) {
                aborted = 1;
                break;
            }
            aborted = 1;
            break;
        }

        if (pfd[0].revents & (POLLERR | POLLHUP | POLLNVAL)) {
            aborted = 1;
            break;
        }

        if (pfd[0].revents & POLLIN) {
            char buf[64];
            ssize_t n = read(tty_fd, buf, sizeof(buf));
            if (n <= 0) {
                if (n < 0 && errno == EINTR) {
                    aborted = 1;
                    break;
                }
                if (n == 0) {
                    aborted = 1;
                    break;
                }
            } else {
                for (ssize_t i = 0; i < n; i++) {
                    unsigned char c = (unsigned char)buf[i];
                    if (c == '\r' || c == '\n') {
                        if (pwd_len > 0 || !fp_active) {
                            have_pwd = 1;
                            break;
                        }
                    } else if (c == 0x03) { /* Ctrl+C fallback if ISIG off */
                        aborted = 1;
                        break;
                    } else if (c == 0x04) { /* Ctrl+D */
                        aborted = 1;
                        break;
                    } else if (c == 0x7f || c == 0x08) { /* Backspace */
                        if (pwd_len > 0)
                            pwd[--pwd_len] = '\0';
                    } else if (c == 0x15) { /* Ctrl+U */
                        explicit_bzero(pwd, sizeof(pwd));
                        pwd_len = 0;
                    } else if (c >= 0x20 && c != 0x7f) {
                        if (pwd_len < MAX_PWD_LEN) {
                            pwd[pwd_len++] = (char)c;
                            pwd[pwd_len] = '\0';
                        }
                    }
                }
                if (have_pwd || aborted) {
                    write_all(tty_fd, "\n", 1);
                    break;
                }
            }
        }
    }

    tcsetattr(tty_fd, TCSAFLUSH, &old_tio);

    if (aborted) {
        rc = PAM_AUTH_ERR;
    } else if (have_pwd) {
        if (pam_set_item(pamh, PAM_AUTHTOK, pwd) == PAM_SUCCESS)
            rc = PAM_IGNORE;
        else
            rc = PAM_AUTH_ERR;
    }

    explicit_bzero(pwd, sizeof(pwd));

cleanup_bus:
    if (verifying && dev_path)
        fp_call_str(bus, dev_path, "VerifyStop", NULL);
    if (claimed && dev_path)
        fp_call_str(bus, dev_path, "Release", NULL);
    sd_bus_slot_unref(slot);
    free(dev_path);
    sd_bus_unref(bus);

cleanup_tty:
    close(tty_fd);
    return rc;
}

PAM_EXTERN int pam_sm_setcred(pam_handle_t *pamh, int flags, int argc, const char **argv) {
    (void)pamh;
    (void)flags;
    (void)argc;
    (void)argv;
    return PAM_SUCCESS;
}
