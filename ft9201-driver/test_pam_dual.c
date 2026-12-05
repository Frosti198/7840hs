#define _GNU_SOURCE
#include <assert.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pty.h>
#include <security/pam_appl.h>
#include <security/pam_modules.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <systemd/sd-bus.h>
#include <termios.h>
#include <unistd.h>

/* Minimal mock pam_handle_t resolved by pam_ft_dual.so loaded via dlopen(RTLD_GLOBAL). */
struct pam_handle {
    const char *user;
    const char *service;
    char *authtok;
};

int pam_get_user(pam_handle_t *pamh, const char **user, const char *prompt) {
    (void)prompt;
    *user = pamh->user;
    return PAM_SUCCESS;
}

int pam_get_item(const pam_handle_t *pamh, int item_type, const void **item) {
    if (item_type == PAM_AUTHTOK) {
        *item = pamh->authtok;
        return PAM_SUCCESS;
    }
    if (item_type == PAM_SERVICE) {
        *item = pamh->service;
        return PAM_SUCCESS;
    }
    *item = NULL;
    return PAM_BAD_ITEM;
}

int pam_set_item(pam_handle_t *pamh, int item_type, const void *item) {
    if (item_type == PAM_AUTHTOK) {
        free(pamh->authtok);
        pamh->authtok = item ? strdup((const char *)item) : NULL;
        return PAM_SUCCESS;
    }
    return PAM_BAD_ITEM;
}

/* Mock fprintd state & vtables */
typedef struct {
    int claims;
    int verify_starts;
    int verify_stops;
    int releases;
    int active;
} mock_fprint_t;

static int m_get_default_dev(sd_bus_message *m, void *ud, sd_bus_error *err) {
    (void)ud;
    (void)err;
    return sd_bus_reply_method_return(m, "o", "/net/reactivated/Fprint/Device/0");
}

static int m_list_enrolled(sd_bus_message *m, void *ud, sd_bus_error *err) {
    (void)ud;
    (void)err;
    const char *user = NULL;
    if (sd_bus_message_read(m, "s", &user) < 0)
        return -EINVAL;
    return sd_bus_reply_method_return(m, "as", 1, "right-index-finger");
}

static int m_claim(sd_bus_message *m, void *ud, sd_bus_error *err) {
    (void)err;
    mock_fprint_t *fp = ud;
    fp->claims++;
    return sd_bus_reply_method_return(m, "");
}

static int m_verify_start(sd_bus_message *m, void *ud, sd_bus_error *err) {
    (void)err;
    mock_fprint_t *fp = ud;
    fp->verify_starts++;
    fp->active = 1;
    return sd_bus_reply_method_return(m, "");
}

static int m_verify_stop(sd_bus_message *m, void *ud, sd_bus_error *err) {
    (void)err;
    mock_fprint_t *fp = ud;
    fp->verify_stops++;
    fp->active = 0;
    return sd_bus_reply_method_return(m, "");
}

static int m_release(sd_bus_message *m, void *ud, sd_bus_error *err) {
    (void)err;
    mock_fprint_t *fp = ud;
    fp->releases++;
    fp->active = 0;
    return sd_bus_reply_method_return(m, "");
}

static const sd_bus_vtable mgr_vtable[] = {
    SD_BUS_VTABLE_START(0),
    SD_BUS_METHOD("GetDefaultDevice", "", "o", m_get_default_dev, SD_BUS_VTABLE_UNPRIVILEGED),
    SD_BUS_VTABLE_END
};

static const sd_bus_vtable dev_vtable[] = {
    SD_BUS_VTABLE_START(0),
    SD_BUS_METHOD("ListEnrolledFingers", "s", "as", m_list_enrolled, SD_BUS_VTABLE_UNPRIVILEGED),
    SD_BUS_METHOD("Claim", "s", "", m_claim, SD_BUS_VTABLE_UNPRIVILEGED),
    SD_BUS_METHOD("VerifyStart", "s", "", m_verify_start, SD_BUS_VTABLE_UNPRIVILEGED),
    SD_BUS_METHOD("VerifyStop", "", "", m_verify_stop, SD_BUS_VTABLE_UNPRIVILEGED),
    SD_BUS_METHOD("Release", "", "", m_release, SD_BUS_VTABLE_UNPRIVILEGED),
    SD_BUS_SIGNAL("VerifyStatus", "sb", 0),
    SD_BUS_VTABLE_END
};

static pid_t start_private_dbus(char *addr_buf, size_t addr_sz, char *sock_path, size_t sock_sz) {
    snprintf(sock_path, sock_sz, "/tmp/ft_dual_bus_%d.sock", (int)getpid());
    unlink(sock_path);
    snprintf(addr_buf, addr_sz, "unix:path=%s", sock_path);

    int pipefd[2];
    assert(pipe(pipefd) == 0);

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        close(pipefd[1]);
        execlp("dbus-daemon", "dbus-daemon", "--session",
               "--address", addr_buf, "--nofork", "--print-address", NULL);
        _exit(127);
    }
    close(pipefd[1]);
    char tmp[256];
    ssize_t n = read(pipefd[0], tmp, sizeof(tmp) - 1);
    assert(n > 0);
    close(pipefd[0]);
    return pid;
}

typedef int (*pam_auth_fn)(pam_handle_t *, int, int, const char **);

static void run_pty_case(pam_auth_fn auth_fn,
                         const char *bus_addr,
                         int scenario, /* 1=pwd, 2=retry+match, 3=ctrl-d */
                         int *out_rc,
                         char *out_tok,
                         size_t out_tok_sz,
                         int *out_echo_restored,
                         mock_fprint_t *out_fp) {
    int master_fd = -1, slave_fd = -1;
    assert(openpty(&master_fd, &slave_fd, NULL, NULL, NULL) == 0);

    struct termios tio;
    assert(tcgetattr(slave_fd, &tio) == 0);
    tio.c_lflag |= ECHO | ICANON;
    assert(tcsetattr(slave_fd, TCSANOW, &tio) == 0);

    sd_bus *srv = NULL;
    assert(setenv("DBUS_SYSTEM_BUS_ADDRESS", bus_addr, 1) == 0);
    assert(sd_bus_open_system(&srv) >= 0);
    mock_fprint_t fp = {0};
    assert(sd_bus_add_object_vtable(srv, NULL, "/net/reactivated/Fprint/Manager",
                                    "net.reactivated.Fprint.Manager", mgr_vtable, &fp) >= 0);
    assert(sd_bus_add_object_vtable(srv, NULL, "/net/reactivated/Fprint/Device/0",
                                    "net.reactivated.Fprint.Device", dev_vtable, &fp) >= 0);
    assert(sd_bus_request_name(srv, "net.reactivated.Fprint", 0) >= 0);

    int res_pipe[2];
    assert(pipe(res_pipe) == 0);

    pid_t child = fork();
    assert(child >= 0);
    if (child == 0) {
        close(master_fd);
        close(res_pipe[0]);
        sd_bus_unref(srv);
        assert(setsid() >= 0);
        assert(ioctl(slave_fd, TIOCSCTTY, 0) == 0);
        dup2(slave_fd, STDIN_FILENO);
        dup2(slave_fd, STDOUT_FILENO);
        dup2(slave_fd, STDERR_FILENO);
        if (slave_fd > 2)
            close(slave_fd);

        struct pam_handle pamh = { .user = "erolox", .service = "sudo", .authtok = NULL };
        int rc = auth_fn(&pamh, 0, 0, NULL);

        struct termios after;
        int echo_ok = 0;
        if (tcgetattr(STDIN_FILENO, &after) == 0)
            echo_ok = ((after.c_lflag & ECHO) != 0);

        char payload[600];
        snprintf(payload, sizeof(payload), "%d|%d|%s", rc, echo_ok,
                 pamh.authtok ? pamh.authtok : "");
        ssize_t unused = write(res_pipe[1], payload, strlen(payload) + 1);
        (void)unused;
        free(pamh.authtok);
        close(res_pipe[1]);
        _exit(0);
    }

    close(slave_fd);
    close(res_pipe[1]);

    int action_done = 0;
    int retry_sent = 0;
    int child_done = 0;
    char child_buf[600] = {0};

    while (!child_done) {
        while (sd_bus_process(srv, NULL) > 0)
            ;

        if (fp.verify_starts >= 1 && !action_done) {
            if (scenario == 1) {
                /* Wait slightly to ensure poll loop started, then type password + Enter */
                usleep(30000);
                ssize_t w = write(master_fd, "s3cr3t!\r", 8);
                (void)w;
                action_done = 1;
            } else if (scenario == 2) {
                if (!retry_sent) {
                    assert(sd_bus_emit_signal(srv, "/net/reactivated/Fprint/Device/0",
                                              "net.reactivated.Fprint.Device", "VerifyStatus",
                                              "sb", "verify-no-match", 1) >= 0);
                    retry_sent = 1;
                } else if (fp.verify_starts >= 2) {
                    assert(sd_bus_emit_signal(srv, "/net/reactivated/Fprint/Device/0",
                                              "net.reactivated.Fprint.Device", "VerifyStatus",
                                              "sb", "verify-match", 1) >= 0);
                    action_done = 1;
                }
            } else if (scenario == 3) {
                usleep(30000);
                char eof = 0x04;
                ssize_t w = write(master_fd, &eof, 1);
                (void)w;
                action_done = 1;
            }
        }

        struct pollfd pfd[3];
        pfd[0].fd = sd_bus_get_fd(srv);
        pfd[0].events = (short)sd_bus_get_events(srv);
        pfd[1].fd = master_fd;
        pfd[1].events = POLLIN;
        pfd[2].fd = res_pipe[0];
        pfd[2].events = POLLIN;

        int pr = poll(pfd, 3, 50);
        if (pr > 0) {
            if (pfd[1].revents & POLLIN) {
                char drain[256];
                ssize_t r = read(master_fd, drain, sizeof(drain));
                (void)r;
            }
            if (pfd[2].revents & (POLLIN | POLLHUP)) {
                ssize_t r = read(res_pipe[0], child_buf, sizeof(child_buf) - 1);
                if (r > 0)
                    child_done = 1;
            }
        }
        int status = 0;
        if (waitpid(child, &status, WNOHANG) == child && !child_done) {
            ssize_t r = read(res_pipe[0], child_buf, sizeof(child_buf) - 1);
            (void)r;
            child_done = 1;
        }
    }

    int status = 0;
    waitpid(child, &status, 0);
    close(master_fd);
    close(res_pipe[0]);
    sd_bus_release_name(srv, "net.reactivated.Fprint");
    sd_bus_unref(srv);

    int rc = -999, echo_ok = 0;
    out_tok[0] = '\0';
    if (out_tok_sz >= 512)
        sscanf(child_buf, "%d|%d|%511[^\n]", &rc, &echo_ok, out_tok);
    *out_rc = rc;
    *out_echo_restored = echo_ok;
    *out_fp = fp;
}

int main(void) {
    void *h = dlopen("./pam_ft_dual.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 1;
    }
    pam_auth_fn auth_fn = (pam_auth_fn)dlsym(h, "pam_sm_authenticate");
    assert(auth_fn != NULL);

    /* Suite 1: Non-TTY fallback (pipe stdin) -> PAM_IGNORE without touching bus */
    {
        int pfd[2];
        assert(pipe(pfd) == 0);
        pid_t c = fork();
        assert(c >= 0);
        if (c == 0) {
            close(pfd[1]);
            dup2(pfd[0], STDIN_FILENO);
            close(pfd[0]);
            struct pam_handle pamh = { .user = "erolox", .service = "sudo", .authtok = NULL };
            int rc = auth_fn(&pamh, 0, 0, NULL);
            _exit(rc == PAM_IGNORE ? 0 : 2);
        }
        close(pfd[0]);
        close(pfd[1]);
        int st = 0;
        assert(waitpid(c, &st, 0) == c);
        assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
        printf("[PASS] Suite 1: non-TTY pipe returns PAM_IGNORE\n");
    }

    char bus_addr[300], sock_path[128];
    pid_t dbus_pid = start_private_dbus(bus_addr, sizeof(bus_addr), sock_path, sizeof(sock_path));

    /* Suite 2: Password typed first -> VerifyStop + Release + PAM_AUTHTOK + PAM_IGNORE */
    {
        int rc = -1, echo_ok = 0;
        char tok[512];
        mock_fprint_t fp;
        run_pty_case(auth_fn, bus_addr, 1, &rc, tok, sizeof(tok), &echo_ok, &fp);
        assert(rc == PAM_IGNORE);
        assert(strcmp(tok, "s3cr3t!") == 0);
        assert(echo_ok == 1);
        assert(fp.claims == 1 && fp.verify_starts == 1);
        assert(fp.verify_stops == 1 && fp.releases == 1);
        printf("[PASS] Suite 2: password typed simultaneously -> PAM_AUTHTOK set, VerifyStop+Release called, ECHO restored\n");
    }

    /* Suite 3: Fingerprint no-match retry then match -> PAM_SUCCESS, no authtok */
    {
        int rc = -1, echo_ok = 0;
        char tok[512];
        mock_fprint_t fp;
        run_pty_case(auth_fn, bus_addr, 2, &rc, tok, sizeof(tok), &echo_ok, &fp);
        assert(rc == PAM_SUCCESS);
        assert(tok[0] == '\0');
        assert(echo_ok == 1);
        assert(fp.claims == 1 && fp.verify_starts == 2);
        assert(fp.verify_stops == 0 && fp.releases == 1);
        printf("[PASS] Suite 3: fingerprint retry + match -> PAM_SUCCESS, Release called, ECHO restored\n");
    }

    /* Suite 4: Ctrl+D abort -> VerifyStop + Release + ECHO restored + PAM_AUTH_ERR */
    {
        int rc = -1, echo_ok = 0;
        char tok[512];
        mock_fprint_t fp;
        run_pty_case(auth_fn, bus_addr, 3, &rc, tok, sizeof(tok), &echo_ok, &fp);
        assert(rc == PAM_AUTH_ERR);
        assert(tok[0] == '\0');
        assert(echo_ok == 1);
        assert(fp.claims == 1 && fp.verify_starts == 1);
        assert(fp.verify_stops == 1 && fp.releases == 1);
        printf("[PASS] Suite 4: Ctrl+D abort -> VerifyStop+Release called, ECHO restored, PAM_AUTH_ERR\n");
    }

    kill(dbus_pid, SIGTERM);
    waitpid(dbus_pid, NULL, 0);
    unlink(sock_path);
    dlclose(h);
    printf("pam_ft_dual tests: ALL 4 SUITES PASSED\n");
    return 0;
}
