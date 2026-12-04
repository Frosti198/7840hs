#define _GNU_SOURCE

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/input.h>
#include <malloc.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <systemd/sd-bus.h>
#include <systemd/sd-event.h>
#include <time.h>
#include <unistd.h>

extern int asm_rfkill_unblock_bt(const char *rfkill_path);
extern int asm_case_eq_17(const char *a, const char *b);

#define BLUEZ_SERVICE       "org.bluez"
#define ADAPTER_IFACE       "org.bluez.Adapter1"
#define DEVICE_IFACE        "org.bluez.Device1"
#define PROPS_IFACE         "org.freedesktop.DBus.Properties"
#define OBJMGR_IFACE        "org.freedesktop.DBus.ObjectManager"
#define LOGIN1_SERVICE      "org.freedesktop.login1"
#define LOGIN1_PATH         "/org/freedesktop/login1"
#define LOGIN1_MGR_IFACE    "org.freedesktop.login1.Manager"
#define HID_UUID            "00001124-0000-1000-8000-00805f9b34fb"

#define MAX_ADAPTERS        8
#define MAX_DEVICES         64
#define PATH_LEN            128

typedef struct {
    bool in_use;
    bool powered;
    bool pairable;
    bool discovering;
    char path[PATH_LEN];
} AdapterInfo;

typedef struct {
    bool in_use;
    bool paired;
    bool trusted;
    bool connected;
    bool has_hid_uuid;
    bool post_pair_connect_done;
    bool has_last_abs;
    bool led_toggled;
    bool connect_in_progress;
    int hid_stage; /* 0=idle, 1=wait_connect_profile, 2=wait_bounce */
    int evdev_fd;
    uint64_t just_paired_until_us;
    uint64_t last_bounce_us;
    uint64_t last_input_us;
    int32_t last_abs[6];
    char path[PATH_LEN];
    char adapter[PATH_LEN];
    char address[18];
    char icon[32];
    char modalias[64];
    sd_event_source *pair_timer;
    sd_event_source *hid_timer;
    sd_event_source *reconnect_timer;
    sd_event_source *keepalive_timer;
} DeviceInfo;

typedef struct {
    sd_bus *bus;
    sd_event *ev;
    AdapterInfo adapters[MAX_ADAPTERS];
    DeviceInfo devices[MAX_DEVICES];
    char sleep_snapshot[MAX_DEVICES][PATH_LEN];
    size_t sleep_snapshot_count;
    unsigned long long last_synced_bt_start;
    sd_event_source *bluez_ready_timer;
    sd_event_source *resume_timer;
    sd_event_source *noctalia_spawn_timer;
    bool fast_timers;
    bool test_bus;
    bool led_keepalive_enabled;
    const char *sys_hid_dir;
    const char *dev_input_dir;
    const char *rfkill_path;
    const char *proc_dir;
} GuardianCtx;

static GuardianCtx g_ctx;

static uint64_t now_mono_us(void) {
    struct timespec ts = {0};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static uint64_t scale_ms(uint64_t normal_ms, uint64_t fast_ms) {
    return (g_ctx.fast_timers ? fast_ms : normal_ms) * 1000ULL;
}

static void free_timer(sd_event_source **src) {
    if (*src) {
        sd_event_source_set_enabled(*src, SD_EVENT_OFF);
        sd_event_source_unref(*src);
        *src = NULL;
    }
}

static void rearm_timer(sd_event_source **src, uint64_t delay_us, sd_event_time_handler_t cb, void *userdata) {
    free_timer(src);
    uint64_t target = now_mono_us() + delay_us;
    int r = sd_event_add_time(g_ctx.ev, src, CLOCK_MONOTONIC, target, 1000ULL, cb, userdata);
    if (r < 0) {
        fprintf(stderr, "[noctalia-bt-guardian] WARN: add_time failed: %s\n", strerror(-r));
    }
}

static AdapterInfo *find_adapter(const char *path, bool create) {
    if (!path || !*path) return NULL;
    AdapterInfo *empty = NULL;
    for (size_t i = 0; i < MAX_ADAPTERS; i++) {
        if (g_ctx.adapters[i].in_use && strcmp(g_ctx.adapters[i].path, path) == 0) {
            return &g_ctx.adapters[i];
        }
        if (!empty && !g_ctx.adapters[i].in_use) {
            empty = &g_ctx.adapters[i];
        }
    }
    if (create && empty) {
        memset(empty, 0, sizeof(*empty));
        empty->in_use = true;
        snprintf(empty->path, sizeof(empty->path), "%s", path);
        return empty;
    }
    return NULL;
}

static DeviceInfo *find_device(const char *path, bool create) {
    if (!path || !*path) return NULL;
    DeviceInfo *empty = NULL;
    for (size_t i = 0; i < MAX_DEVICES; i++) {
        if (g_ctx.devices[i].in_use && strcmp(g_ctx.devices[i].path, path) == 0) {
            return &g_ctx.devices[i];
        }
        if (!empty && !g_ctx.devices[i].in_use) {
            empty = &g_ctx.devices[i];
        }
    }
    if (create && empty) {
        memset(empty, 0, sizeof(*empty));
        empty->in_use = true;
        empty->evdev_fd = -1;
        snprintf(empty->path, sizeof(empty->path), "%s", path);
        /* Derive fallback adapter path from /org/bluez/hciX/dev_... */
        const char *dev_seg = strstr(path, "/dev_");
        if (dev_seg && (size_t)(dev_seg - path) < sizeof(empty->adapter)) {
            size_t len = (size_t)(dev_seg - path);
            memcpy(empty->adapter, path, len);
            empty->adapter[len] = '\0';
        }
        return empty;
    }
    return NULL;
}

static void close_device_evdev(DeviceInfo *dev) {
    if (dev->evdev_fd >= 0) {
        close(dev->evdev_fd);
        dev->evdev_fd = -1;
    }
    dev->has_last_abs = false;
}

static void clear_device(DeviceInfo *dev) {
    if (!dev) return;
    close_device_evdev(dev);
    free_timer(&dev->pair_timer);
    free_timer(&dev->hid_timer);
    free_timer(&dev->reconnect_timer);
    free_timer(&dev->keepalive_timer);
    memset(dev, 0, sizeof(*dev));
    dev->evdev_fd = -1;
}

static bool str_contains_ci(const char *hay, const char *needle) {
    return hay && needle && strcasestr(hay, needle) != NULL;
}

static bool is_hid_or_input(const DeviceInfo *dev) {
    return dev->has_hid_uuid ||
           strncmp(dev->icon, "input-", 6) == 0 ||
           str_contains_ci(dev->modalias, "v054C");
}

static bool is_gamepad(const DeviceInfo *dev) {
    return strcmp(dev->icon, "input-gaming") == 0 ||
           str_contains_ci(dev->modalias, "v054Cp09CC") ||
           str_contains_ci(dev->modalias, "v054Cp05C4") ||
           str_contains_ci(dev->modalias, "v054C");
}

static int on_async_reply_log(sd_bus_message *m, void *userdata, sd_bus_error *ret_error) {
    (void)ret_error;
    const char *label = (const char *)userdata;
    if (sd_bus_message_is_method_error(m, NULL)) {
        const sd_bus_error *e = sd_bus_message_get_error(m);
        if (e && e->name && strcmp(e->name, "org.bluez.Error.NotReady") != 0) {
            fprintf(stderr, "[noctalia-bt-guardian] INFO: %s -> %s (%s)\n",
                    label ? label : "dbus", e->name, e->message ? e->message : "");
        }
    }
    return 0;
}

static void stop_discovery_for_adapter(const char *adapter_path) {
    if (!adapter_path || !*adapter_path) return;
    AdapterInfo *ad = find_adapter(adapter_path, false);
    if (ad && !ad->discovering) return;

    int r = sd_bus_call_method_async(
        g_ctx.bus, NULL,
        BLUEZ_SERVICE, adapter_path, ADAPTER_IFACE, "StopDiscovery",
        on_async_reply_log, (void *)"StopDiscovery", "");
    if (r >= 0 && ad) {
        ad->discovering = false;
        fprintf(stderr, "[noctalia-bt-guardian] Stopped active discovery on %s\n", adapter_path);
    }
}

static void call_device_method_async(const char *dev_path, const char *member, const char *sig, const char *arg0) {
    int r;
    if (sig && *sig) {
        r = sd_bus_call_method_async(
            g_ctx.bus, NULL,
            BLUEZ_SERVICE, dev_path, DEVICE_IFACE, member,
            on_async_reply_log, (void *)member, sig, arg0);
    } else {
        r = sd_bus_call_method_async(
            g_ctx.bus, NULL,
            BLUEZ_SERVICE, dev_path, DEVICE_IFACE, member,
            on_async_reply_log, (void *)member, "");
    }
    if (r < 0) {
        fprintf(stderr, "[noctalia-bt-guardian] WARN: %s(%s) failed to queue: %s\n",
                member, dev_path, strerror(-r));
    }
}

static void set_bool_prop_async(const char *path, const char *iface, const char *prop, bool val) {
    int r = sd_bus_call_method_async(
        g_ctx.bus, NULL,
        BLUEZ_SERVICE, path, PROPS_IFACE, "Set",
        on_async_reply_log, (void *)prop, "ssv", iface, prop, "b", (int)val);
    if (r < 0) {
        fprintf(stderr, "[noctalia-bt-guardian] WARN: Set(%s.%s) failed to queue: %s\n",
                path, prop, strerror(-r));
    }
}

/* Find matching /sys/bus/hid/devices entry for mac17 (optionally Bluetooth 0005: only) */
static bool find_hid_dir_by_mac(const char *mac17, bool bt_only, char *out_dir, size_t out_sz) {
    if (strlen(mac17) != 17) return false;
    DIR *dir = opendir(g_ctx.sys_hid_dir);
    if (!dir) return false;

    bool found = false;
    struct dirent *ent;
    char buf[512];

    while (!found && (ent = readdir(dir)) != NULL) {
        if (ent->d_name[0] == '.') continue;
        if (bt_only && strncmp(ent->d_name, "0005:", 5) != 0) continue;

        /* 1. Inspect uevent for HID_UNIQ=xx:xx:xx:xx:xx:xx */
        snprintf(buf, sizeof(buf), "%s/%s/uevent", g_ctx.sys_hid_dir, ent->d_name);
        FILE *f = fopen(buf, "r");
        if (f) {
            char line[256];
            while (fgets(line, sizeof(line), f)) {
                if (strncmp(line, "HID_UNIQ=", 9) == 0 && asm_case_eq_17(mac17, line + 9)) {
                    found = true;
                    break;
                }
            }
            fclose(f);
        }

        /* 2. Fallback: inspect <hid>/input/input.../uniq */
        if (!found) {
            snprintf(buf, sizeof(buf), "%s/%s/input", g_ctx.sys_hid_dir, ent->d_name);
            DIR *idir = opendir(buf);
            if (idir) {
                struct dirent *ient;
                while (!found && (ient = readdir(idir)) != NULL) {
                    if (strncmp(ient->d_name, "input", 5) != 0) continue;
                    char upath[PATH_MAX];
                    snprintf(upath, sizeof(upath), "%s/%s/input/%s/uniq",
                             g_ctx.sys_hid_dir, ent->d_name, ient->d_name);
                    FILE *uf = fopen(upath, "r");
                    if (uf) {
                        char uniq[64] = {0};
                        if (fgets(uniq, sizeof(uniq), uf) && asm_case_eq_17(mac17, uniq)) {
                            found = true;
                        }
                        fclose(uf);
                    }
                }
                closedir(idir);
            }
        }

        if (found && out_dir && out_sz > 0) {
            snprintf(out_dir, out_sz, "%s/%s", g_ctx.sys_hid_dir, ent->d_name);
        }
    }

    closedir(dir);
    return found;
}

static bool has_kernel_hid_device(const char *mac17) {
    return find_hid_dir_by_mac(mac17, false, NULL, 0);
}

static bool ends_with(const char *str, const char *suffix) {
    size_t slen = strlen(str), suflen = strlen(suffix);
    return slen >= suflen && strcmp(str + slen - suflen, suffix) == 0;
}

static void open_gamepad_evdev(DeviceInfo *dev, const char *hid_dir) {
    if (dev->evdev_fd >= 0) return;

    char inp_dir_path[PATH_MAX];
    snprintf(inp_dir_path, sizeof(inp_dir_path), "%s/input", hid_dir);
    DIR *idir = opendir(inp_dir_path);
    if (!idir) return;

    struct dirent *ient;
    while (dev->evdev_fd < 0 && (ient = readdir(idir)) != NULL) {
        if (strncmp(ient->d_name, "input", 5) != 0) continue;

        char npath[PATH_MAX];
        snprintf(npath, sizeof(npath), "%s/%s/name", inp_dir_path, ient->d_name);
        FILE *nf = fopen(npath, "r");
        if (!nf) continue;
        char name[128] = {0};
        if (!fgets(name, sizeof(name), nf)) {
            fclose(nf);
            continue;
        }
        fclose(nf);
        name[strcspn(name, "\r\n")] = '\0';
        if (!ends_with(name, "Wireless Controller")) continue;

        char ipath[PATH_MAX];
        snprintf(ipath, sizeof(ipath), "%s/%s", inp_dir_path, ient->d_name);
        DIR *evdir = opendir(ipath);
        if (!evdir) continue;
        struct dirent *eent;
        while ((eent = readdir(evdir)) != NULL) {
            if (strncmp(eent->d_name, "event", 5) != 0) continue;
            char devnode[PATH_MAX];
            snprintf(devnode, sizeof(devnode), "%s/%s", g_ctx.dev_input_dir, eent->d_name);
            int fd = open(devnode, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
            if (fd >= 0) {
                dev->evdev_fd = fd;
                break;
            }
        }
        closedir(evdir);
    }
    closedir(idir);
}

static void poll_gamepad_activity(DeviceInfo *dev, const char *hid_dir) {
    open_gamepad_evdev(dev, hid_dir);
    if (dev->evdev_fd < 0) return;

    bool active = false;
    struct input_event evs[64];
    for (int round = 0; round < 64; round++) {
        ssize_t n = read(dev->evdev_fd, evs, sizeof(evs));
        if (n <= 0) break;
        size_t cnt = (size_t)n / sizeof(struct input_event);
        for (size_t i = 0; i < cnt; i++) {
            if (evs[i].type == EV_KEY) {
                active = true;
            } else if (evs[i].type == EV_ABS) {
                if ((evs[i].code == 16 || evs[i].code == 17) && evs[i].value != 0) {
                    active = true;
                } else if (evs[i].code <= 5) {
                    if (!dev->has_last_abs) {
                        dev->last_abs[evs[i].code] = evs[i].value;
                    } else {
                        int32_t d = evs[i].value - dev->last_abs[evs[i].code];
                        if (d < 0) d = -d;
                        if (d >= 6) {
                            dev->last_abs[evs[i].code] = evs[i].value;
                            active = true;
                        }
                    }
                }
            }
        }
        if ((size_t)n < sizeof(evs)) break;
    }

    struct input_absinfo absinfo;
    for (unsigned int ax = 0; ax < 6; ax++) {
        if (ioctl(dev->evdev_fd, EVIOCGABS(ax), &absinfo) == 0) {
            if (!dev->has_last_abs) {
                dev->last_abs[ax] = absinfo.value;
            } else {
                int32_t d = absinfo.value - dev->last_abs[ax];
                if (d < 0) d = -d;
                if (d >= 6) {
                    dev->last_abs[ax] = absinfo.value;
                    active = true;
                }
            }
        }
    }
    dev->has_last_abs = true;

    if (active) {
        dev->last_input_us = now_mono_us();
    }
}

static void pulse_ds4_led_keepalive(DeviceInfo *dev, const char *hid_dir) {
    char leds_dir[PATH_MAX];
    snprintf(leds_dir, sizeof(leds_dir), "%s/leds", hid_dir);
    DIR *ldir = opendir(leds_dir);
    if (!ldir) return;

    char lit_path[PATH_MAX] = {0};
    char blue_path[PATH_MAX] = {0};
    char any_path[PATH_MAX] = {0};
    int lit_val = 0, blue_val = 0, any_val = 0;

    struct dirent *ent;
    while ((ent = readdir(ldir)) != NULL) {
        if (ent->d_name[0] == '.') continue;
        bool is_blue = ends_with(ent->d_name, ":blue");
        bool is_color = is_blue || ends_with(ent->d_name, ":red") || ends_with(ent->d_name, ":green");
        if (!is_color) continue;

        char bpath[PATH_MAX];
        snprintf(bpath, sizeof(bpath), "%s/%s/brightness", leds_dir, ent->d_name);
        FILE *f = fopen(bpath, "r");
        if (!f) continue;
        int val = 0;
        bool ok = (fscanf(f, "%d", &val) == 1);
        fclose(f);
        if (!ok) continue;

        if (val > 0 && !lit_path[0]) {
            snprintf(lit_path, sizeof(lit_path), "%s", bpath);
            lit_val = val;
        }
        if (is_blue && !blue_path[0]) {
            snprintf(blue_path, sizeof(blue_path), "%s", bpath);
            blue_val = val;
        }
        if (!any_path[0]) {
            snprintf(any_path, sizeof(any_path), "%s", bpath);
            any_val = val;
        }
    }
    closedir(ldir);

    const char *target = NULL;
    int cur = 0;
    if (lit_path[0]) { target = lit_path; cur = lit_val; }
    else if (blue_path[0]) { target = blue_path; cur = blue_val; }
    else if (any_path[0]) { target = any_path; cur = any_val; }
    if (!target) return;

    int next;
    if (cur > 1) {
        if (cur >= 255) next = 254;
        else next = dev->led_toggled ? (cur + 1) : (cur - 1);
        if (next > 255) next = 254;
        if (next < 1) next = 2;
    } else {
        next = (cur == 0) ? 1 : 0;
    }

    FILE *wf = fopen(target, "w");
    if (wf) {
        fprintf(wf, "%d\n", next);
        fclose(wf);
        dev->led_toggled = !dev->led_toggled;
    }
}

static int on_keepalive_timer(sd_event_source *s, uint64_t usec, void *userdata) {
    (void)s;
    (void)usec;
    DeviceInfo *dev = (DeviceInfo *)userdata;
    free_timer(&dev->keepalive_timer);

    if (!dev->in_use || !dev->paired || !dev->connected || !is_gamepad(dev)) {
        close_device_evdev(dev);
        return 0;
    }

    char hid_dir[PATH_MAX];
    if (find_hid_dir_by_mac(dev->address, true, hid_dir, sizeof(hid_dir))) {
        poll_gamepad_activity(dev, hid_dir);
        if ((now_mono_us() - dev->last_input_us) <= scale_ms(900000, 600)) {
            pulse_ds4_led_keepalive(dev, hid_dir);
        }
    }

    rearm_timer(&dev->keepalive_timer, scale_ms(90000, 150), on_keepalive_timer, dev);
    return 0;
}

static void schedule_keepalive(DeviceInfo *dev) {
    if (!g_ctx.led_keepalive_enabled) return;
    if (!dev->in_use || !dev->paired || !dev->connected || !is_gamepad(dev)) return;
    if (!dev->keepalive_timer) {
        dev->last_input_us = now_mono_us();
        dev->led_toggled = false;
        dev->has_last_abs = false;
        rearm_timer(&dev->keepalive_timer, scale_ms(90000, 150), on_keepalive_timer, dev);
    }
}

static int on_pair_connect_timer(sd_event_source *s, uint64_t usec, void *userdata) {
    (void)s;
    (void)usec;
    DeviceInfo *dev = (DeviceInfo *)userdata;
    free_timer(&dev->pair_timer);

    if (dev->in_use && dev->paired && !dev->connected && !dev->post_pair_connect_done) {
        dev->post_pair_connect_done = true;
        stop_discovery_for_adapter(dev->adapter);
        fprintf(stderr, "[noctalia-bt-guardian] Post-pair auto-Connect() for %s (%s)\n",
                dev->address, dev->path);
        call_device_method_async(dev->path, "Connect", NULL, NULL);
    }
    return 0;
}

static int on_bounce_reconnect_timer(sd_event_source *s, uint64_t usec, void *userdata) {
    (void)s;
    (void)usec;
    DeviceInfo *dev = (DeviceInfo *)userdata;
    free_timer(&dev->reconnect_timer);

    if (dev->in_use && dev->paired && !dev->connected) {
        stop_discovery_for_adapter(dev->adapter);
        fprintf(stderr, "[noctalia-bt-guardian] Reconnecting %s after white-LED bounce\n",
                dev->address);
        call_device_method_async(dev->path, "Connect", NULL, NULL);
    }
    return 0;
}

static int on_hid_recovery_timer(sd_event_source *s, uint64_t usec, void *userdata);

static int on_connect_profile_reply(sd_bus_message *m, void *userdata, sd_bus_error *ret_error) {
    (void)ret_error;
    DeviceInfo *dev = (DeviceInfo *)userdata;
    if (sd_bus_message_is_method_error(m, NULL)) {
        const sd_bus_error *e = sd_bus_message_get_error(m);
        if (e && e->name) {
            if (strcmp(e->name, "org.bluez.Error.InProgress") == 0 &&
                dev && dev->in_use && dev->paired && dev->connected && dev->hid_stage == 2) {
                dev->connect_in_progress = true;
                rearm_timer(&dev->hid_timer, scale_ms(7000, 250), on_hid_recovery_timer, dev);
                fprintf(stderr, "[noctalia-bt-guardian] ConnectProfile(%s) InProgress; extending HID wait\n",
                        dev->address);
            } else if (strcmp(e->name, "org.bluez.Error.NotReady") != 0) {
                fprintf(stderr, "[noctalia-bt-guardian] INFO: ConnectProfile -> %s (%s)\n",
                        e->name, e->message ? e->message : "");
            }
        }
    }
    return 0;
}

static void connect_profile_async(DeviceInfo *dev) {
    int r = sd_bus_call_method_async(
        g_ctx.bus, NULL,
        BLUEZ_SERVICE, dev->path, DEVICE_IFACE, "ConnectProfile",
        on_connect_profile_reply, dev, "s", HID_UUID);
    if (r < 0) {
        fprintf(stderr, "[noctalia-bt-guardian] WARN: ConnectProfile(%s) failed to queue: %s\n",
                dev->path, strerror(-r));
    }
}

static int on_hid_recovery_timer(sd_event_source *s, uint64_t usec, void *userdata) {
    (void)s;
    (void)usec;
    DeviceInfo *dev = (DeviceInfo *)userdata;
    free_timer(&dev->hid_timer);

    if (!dev->in_use || !dev->paired || !dev->connected || !is_gamepad(dev)) {
        dev->hid_stage = 0;
        dev->connect_in_progress = false;
        return 0;
    }

    if (has_kernel_hid_device(dev->address)) {
        dev->hid_stage = 0;
        dev->connect_in_progress = false;
        return 0;
    }

    stop_discovery_for_adapter(dev->adapter);

    if (dev->hid_stage <= 1) {
        fprintf(stderr, "[noctalia-bt-guardian] Gamepad %s connected without uhid; invoking ConnectProfile(HID)\n",
                dev->address);
        dev->connect_in_progress = false;
        dev->hid_stage = 2;
        connect_profile_async(dev);
        rearm_timer(&dev->hid_timer, scale_ms(5000, 150), on_hid_recovery_timer, dev);
        return 0;
    }

    if (dev->hid_stage == 2) {
        if (dev->connect_in_progress) {
            dev->connect_in_progress = false;
            fprintf(stderr, "[noctalia-bt-guardian] Gamepad %s ConnectProfile InProgress; deferring Disconnect once\n",
                    dev->address);
            rearm_timer(&dev->hid_timer, scale_ms(5000, 200), on_hid_recovery_timer, dev);
            return 0;
        }
        uint64_t now_us = now_mono_us();
        uint64_t cooldown_us = scale_ms(30000, 1000);
        if (dev->last_bounce_us == 0 || (now_us - dev->last_bounce_us) >= cooldown_us) {
            dev->last_bounce_us = now_us;
            dev->hid_stage = 0;
            fprintf(stderr, "[noctalia-bt-guardian] Gamepad %s stuck without uhid (114); bouncing Disconnect -> Connect\n",
                    dev->address);
            call_device_method_async(dev->path, "Disconnect", NULL, NULL);
            rearm_timer(&dev->reconnect_timer, scale_ms(900, 100), on_bounce_reconnect_timer, dev);
        } else {
            dev->hid_stage = 0;
        }
    }
    return 0;
}

static void schedule_hid_verify(DeviceInfo *dev) {
    if (!dev->in_use || !dev->paired || !dev->connected || !is_gamepad(dev)) return;
    if (dev->hid_stage == 0) {
        dev->connect_in_progress = false;
        dev->hid_stage = 1;
        rearm_timer(&dev->hid_timer, scale_ms(6500, 150), on_hid_recovery_timer, dev);
    }
}

static unsigned long long get_proc_starttime(const char *target_comm) {
    DIR *dir = opendir(g_ctx.proc_dir);
    if (!dir) return 0;

    unsigned long long earliest = 0;
    struct dirent *ent;
    char pbuf[PATH_MAX];
    char line[1024];

    while ((ent = readdir(dir)) != NULL) {
        if (!isdigit((unsigned char)ent->d_name[0])) continue;

        snprintf(pbuf, sizeof(pbuf), "%s/%s/comm", g_ctx.proc_dir, ent->d_name);
        FILE *cf = fopen(pbuf, "r");
        if (!cf) continue;
        char comm[64] = {0};
        if (!fgets(comm, sizeof(comm), cf)) {
            fclose(cf);
            continue;
        }
        fclose(cf);
        comm[strcspn(comm, "\r\n")] = '\0';
        if (strcmp(comm, target_comm) != 0) continue;

        snprintf(pbuf, sizeof(pbuf), "%s/%s/stat", g_ctx.proc_dir, ent->d_name);
        FILE *sf = fopen(pbuf, "r");
        if (!sf) continue;
        if (fgets(line, sizeof(line), sf)) {
            char *rp = strrchr(line, ')');
            if (rp && rp[1] == ' ') {
                char *tok = rp + 2;
                int idx = 0;
                char *saveptr = NULL;
                for (char *p = strtok_r(tok, " ", &saveptr); p; p = strtok_r(NULL, " ", &saveptr)) {
                    if (idx == 19) {
                        unsigned long long st = strtoull(p, NULL, 10);
                        if (st > 0 && (earliest == 0 || st < earliest)) earliest = st;
                        break;
                    }
                    idx++;
                }
            }
        }
        fclose(sf);
    }

    closedir(dir);
    return earliest;
}

static void kill_proc_by_comm(const char *target_comm) {
    DIR *dir = opendir(g_ctx.proc_dir);
    if (!dir) return;
    struct dirent *ent;
    char pbuf[PATH_MAX];
    while ((ent = readdir(dir)) != NULL) {
        if (!isdigit((unsigned char)ent->d_name[0])) continue;
        snprintf(pbuf, sizeof(pbuf), "%s/%s/comm", g_ctx.proc_dir, ent->d_name);
        FILE *cf = fopen(pbuf, "r");
        if (!cf) continue;
        char comm[64] = {0};
        if (fgets(comm, sizeof(comm), cf)) {
            comm[strcspn(comm, "\r\n")] = '\0';
            if (strcmp(comm, target_comm) == 0) {
                pid_t pid = (pid_t)strtol(ent->d_name, NULL, 10);
                if (pid > 1) kill(pid, SIGTERM);
            }
        }
        fclose(cf);
    }
    closedir(dir);
}

static int on_spawn_noctalia_timer(sd_event_source *s, uint64_t usec, void *userdata) {
    (void)s;
    (void)usec;
    (void)userdata;
    free_timer(&g_ctx.noctalia_spawn_timer);
    if (get_proc_starttime("noctalia") != 0) return 0;

    pid_t pid = fork();
    if (pid == 0) {
        setsid();
        if (access("/usr/bin/niri", X_OK) == 0) {
            execlp("niri", "niri", "msg", "action", "spawn", "--", "noctalia", (char *)NULL);
        } else {
            execlp("noctalia", "noctalia", (char *)NULL);
        }
        _exit(127);
    } else if (pid > 0) {
        int st = 0;
        waitpid(pid, &st, 0);
        fprintf(stderr, "[noctalia-bt-guardian] Spawned noctalia after bluetoothd restart\n");
    }
    return 0;
}

static void ensure_noctalia_agent_synced(void) {
    const char *skip = getenv("BT_GUARDIAN_NO_NOCTALIA_RESTART");
    if ((skip && strcmp(skip, "1") == 0) ||
        (g_ctx.test_bus && !getenv("BT_GUARDIAN_PROC_DIR"))) {
        return;
    }

    unsigned long long bt_start = get_proc_starttime("bluetoothd");
    unsigned long long noc_start = get_proc_starttime("noctalia");
    if (bt_start == 0 || noc_start == 0) return;
    if (g_ctx.last_synced_bt_start == bt_start) return;

    if (bt_start > noc_start) {
        fprintf(stderr, "[noctalia-bt-guardian] bluetoothd (%llu) > noctalia (%llu); syncing Noctalia agent\n",
                bt_start, noc_start);
        g_ctx.last_synced_bt_start = bt_start;
        kill_proc_by_comm("noctalia");
        rearm_timer(&g_ctx.noctalia_spawn_timer, scale_ms(600, 80), on_spawn_noctalia_timer, NULL);
    }
}

static void unblock_rfkill(void) {
    if (g_ctx.test_bus && !getenv("BT_GUARDIAN_RFKILL_PATH")) return;
    (void)asm_rfkill_unblock_bt(g_ctx.rfkill_path);
}

static void apply_adapter_dict(sd_bus_message *m, AdapterInfo *ad) {
    sd_bus_message_enter_container(m, 'a', "{sv}");
    while (sd_bus_message_enter_container(m, 'e', "sv") > 0) {
        const char *key = NULL;
        const char *contents = NULL;
        char type = 0;
        if (sd_bus_message_read_basic(m, 's', &key) < 0 || !key) break;
        if (sd_bus_message_peek_type(m, &type, &contents) < 0 || type != 'v' || !contents) {
            sd_bus_message_skip(m, NULL);
            sd_bus_message_exit_container(m);
            continue;
        }
        if (strcmp(contents, "b") == 0) {
            sd_bus_message_enter_container(m, 'v', contents);
            int v = 0;
            sd_bus_message_read_basic(m, 'b', &v);
            if (strcmp(key, "Powered") == 0) ad->powered = (v != 0);
            else if (strcmp(key, "Pairable") == 0) ad->pairable = (v != 0);
            else if (strcmp(key, "Discovering") == 0) ad->discovering = (v != 0);
            sd_bus_message_exit_container(m);
        } else {
            sd_bus_message_skip(m, NULL);
        }
        sd_bus_message_exit_container(m);
    }
    sd_bus_message_exit_container(m);
}

static void apply_device_dict(sd_bus_message *m, DeviceInfo *dev, bool is_live_event) {
    bool was_paired = dev->paired;
    bool was_connected = dev->connected;
    bool saw_paired = false;
    bool saw_connected = false;

    sd_bus_message_enter_container(m, 'a', "{sv}");
    while (sd_bus_message_enter_container(m, 'e', "sv") > 0) {
        const char *key = NULL;
        const char *contents = NULL;
        char type = 0;
        if (sd_bus_message_read_basic(m, 's', &key) < 0 || !key) break;
        if (sd_bus_message_peek_type(m, &type, &contents) < 0 || type != 'v' || !contents) {
            sd_bus_message_skip(m, NULL);
            sd_bus_message_exit_container(m);
            continue;
        }
        if (strcmp(contents, "b") == 0) {
            sd_bus_message_enter_container(m, 'v', contents);
            int v = 0;
            sd_bus_message_read_basic(m, 'b', &v);
            if (strcmp(key, "Paired") == 0) {
                dev->paired = (v != 0);
                saw_paired = true;
            } else if (strcmp(key, "Trusted") == 0) {
                dev->trusted = (v != 0);
            } else if (strcmp(key, "Connected") == 0) {
                dev->connected = (v != 0);
                saw_connected = true;
            }
            sd_bus_message_exit_container(m);
        } else if (strcmp(contents, "s") == 0 || strcmp(contents, "o") == 0) {
            sd_bus_message_enter_container(m, 'v', contents);
            const char *sv = NULL;
            sd_bus_message_read_basic(m, contents[0], &sv);
            if (sv) {
                if (strcmp(key, "Adapter") == 0) snprintf(dev->adapter, sizeof(dev->adapter), "%s", sv);
                else if (strcmp(key, "Address") == 0) snprintf(dev->address, sizeof(dev->address), "%s", sv);
                else if (strcmp(key, "Icon") == 0) snprintf(dev->icon, sizeof(dev->icon), "%s", sv);
                else if (strcmp(key, "Modalias") == 0) snprintf(dev->modalias, sizeof(dev->modalias), "%s", sv);
            }
            sd_bus_message_exit_container(m);
        } else if (strcmp(contents, "as") == 0 && strcmp(key, "UUIDs") == 0) {
            sd_bus_message_enter_container(m, 'v', contents);
            sd_bus_message_enter_container(m, 'a', "s");
            const char *u = NULL;
            while (sd_bus_message_read_basic(m, 's', &u) > 0) {
                if (u && strcasecmp(u, HID_UUID) == 0) dev->has_hid_uuid = true;
            }
            sd_bus_message_exit_container(m);
            sd_bus_message_exit_container(m);
        } else {
            sd_bus_message_skip(m, NULL);
        }
        sd_bus_message_exit_container(m);
    }
    sd_bus_message_exit_container(m);

    if (!is_live_event) return;

    /* Fix Noctalia Bug #1: Pair() never calls Connect() (and stop active scan) */
    if (saw_paired && !was_paired && dev->paired) {
        stop_discovery_for_adapter(dev->adapter);
        if (!dev->trusted) {
            set_bool_prop_async(dev->path, DEVICE_IFACE, "Trusted", true);
        }
        dev->post_pair_connect_done = false;
        dev->just_paired_until_us = now_mono_us() + scale_ms(5000, 600);
        if (!dev->connected) {
            rearm_timer(&dev->pair_timer, scale_ms(450, 80), on_pair_connect_timer, dev);
        }
    }

    if (saw_connected && dev->connected && !was_connected) {
        free_timer(&dev->reconnect_timer);
        if (is_hid_or_input(dev)) {
            /* Fix Noctalia Bug #2: stop discovery so hid-playstation Feature Reports don't -EIO */
            stop_discovery_for_adapter(dev->adapter);
        }
        if (dev->paired && is_gamepad(dev)) {
            schedule_hid_verify(dev);
            schedule_keepalive(dev);
        }
    } else if (saw_connected && !dev->connected && was_connected) {
        /* Cancel Stage 1/2 timers & keepalive (leave reconnect_timer intact if bouncing) */
        free_timer(&dev->hid_timer);
        free_timer(&dev->keepalive_timer);
        close_device_evdev(dev);
        dev->connect_in_progress = false;
        dev->hid_stage = 0;
        /* If BlueZ dropped temporary ACL right after Noctalia Pair(), reconnect once */
        if (dev->paired && !dev->post_pair_connect_done &&
            now_mono_us() <= dev->just_paired_until_us) {
            rearm_timer(&dev->pair_timer, scale_ms(150, 30), on_pair_connect_timer, dev);
        }
    } else if (saw_paired && dev->paired && dev->connected && is_gamepad(dev)) {
        schedule_hid_verify(dev);
        schedule_keepalive(dev);
    }
}

static void enforce_adapter_ready(AdapterInfo *ad) {
    if (!ad->powered) {
        fprintf(stderr, "[noctalia-bt-guardian] Setting %s Powered=true\n", ad->path);
        set_bool_prop_async(ad->path, ADAPTER_IFACE, "Powered", true);
    }
    if (!ad->pairable) {
        fprintf(stderr, "[noctalia-bt-guardian] Setting %s Pairable=true\n", ad->path);
        set_bool_prop_async(ad->path, ADAPTER_IFACE, "Pairable", true);
    }
}

static void sync_bluez_objects(bool enforce_ready) {
    sd_bus_error err = SD_BUS_ERROR_NULL;
    sd_bus_message *reply = NULL;
    int r = sd_bus_call_method(
        g_ctx.bus, BLUEZ_SERVICE, "/", OBJMGR_IFACE,
        "GetManagedObjects", &err, &reply, "");
    if (r < 0) {
        fprintf(stderr, "[noctalia-bt-guardian] WARN: GetManagedObjects failed: %s\n",
                err.message ? err.message : strerror(-r));
        sd_bus_error_free(&err);
        return;
    }

    if (sd_bus_message_enter_container(reply, 'a', "{oa{sa{sv}}}") >= 0) {
        while (sd_bus_message_enter_container(reply, 'e', "oa{sa{sv}}") > 0) {
            const char *obj_path = NULL;
            if (sd_bus_message_read_basic(reply, 'o', &obj_path) >= 0 && obj_path &&
                sd_bus_message_enter_container(reply, 'a', "{sa{sv}}") >= 0) {
                while (sd_bus_message_enter_container(reply, 'e', "sa{sv}") > 0) {
                    const char *iface = NULL;
                    if (sd_bus_message_read_basic(reply, 's', &iface) >= 0 && iface) {
                        if (strcmp(iface, ADAPTER_IFACE) == 0) {
                            AdapterInfo *ad = find_adapter(obj_path, true);
                            if (ad) {
                                apply_adapter_dict(reply, ad);
                                if (enforce_ready) enforce_adapter_ready(ad);
                            } else {
                                sd_bus_message_skip(reply, "a{sv}");
                            }
                        } else if (strcmp(iface, DEVICE_IFACE) == 0) {
                            DeviceInfo *dev = find_device(obj_path, true);
                            if (dev) {
                                apply_device_dict(reply, dev, false);
                                if (dev->paired && dev->connected && is_gamepad(dev)) {
                                    schedule_hid_verify(dev);
                                    schedule_keepalive(dev);
                                }
                            } else {
                                sd_bus_message_skip(reply, "a{sv}");
                            }
                        } else {
                            sd_bus_message_skip(reply, "a{sv}");
                        }
                    }
                    sd_bus_message_exit_container(reply);
                }
                sd_bus_message_exit_container(reply);
            }
            sd_bus_message_exit_container(reply);
        }
        sd_bus_message_exit_container(reply);
    }

    sd_bus_message_unref(reply);
    sd_bus_error_free(&err);
    malloc_trim(0);
}

static void fetch_device_props_sync(DeviceInfo *dev) {
    sd_bus_error err = SD_BUS_ERROR_NULL;
    sd_bus_message *reply = NULL;
    int r = sd_bus_call_method(
        g_ctx.bus, BLUEZ_SERVICE, dev->path, PROPS_IFACE,
        "GetAll", &err, &reply, "s", DEVICE_IFACE);
    if (r >= 0 && reply) {
        apply_device_dict(reply, dev, false);
    }
    sd_bus_message_unref(reply);
    sd_bus_error_free(&err);
}

static int on_interfaces_added(sd_bus_message *m, void *userdata, sd_bus_error *ret_error) {
    (void)userdata;
    (void)ret_error;
    const char *obj_path = NULL;
    if (sd_bus_message_read_basic(m, 'o', &obj_path) < 0 || !obj_path) return 0;
    if (sd_bus_message_enter_container(m, 'a', "{sa{sv}}") < 0) return 0;
    while (sd_bus_message_enter_container(m, 'e', "sa{sv}") > 0) {
        const char *iface = NULL;
        if (sd_bus_message_read_basic(m, 's', &iface) >= 0 && iface) {
            if (strcmp(iface, ADAPTER_IFACE) == 0) {
                AdapterInfo *ad = find_adapter(obj_path, true);
                if (ad) {
                    apply_adapter_dict(m, ad);
                    enforce_adapter_ready(ad);
                } else {
                    sd_bus_message_skip(m, "a{sv}");
                }
            } else if (strcmp(iface, DEVICE_IFACE) == 0) {
                DeviceInfo *dev = find_device(obj_path, true);
                if (dev) apply_device_dict(m, dev, true);
                else sd_bus_message_skip(m, "a{sv}");
            } else {
                sd_bus_message_skip(m, "a{sv}");
            }
        }
        sd_bus_message_exit_container(m);
    }
    sd_bus_message_exit_container(m);
    return 0;
}

static int on_interfaces_removed(sd_bus_message *m, void *userdata, sd_bus_error *ret_error) {
    (void)userdata;
    (void)ret_error;
    const char *obj_path = NULL;
    if (sd_bus_message_read_basic(m, 'o', &obj_path) < 0 || !obj_path) return 0;
    if (sd_bus_message_enter_container(m, 'a', "s") < 0) return 0;
    const char *iface = NULL;
    while (sd_bus_message_read_basic(m, 's', &iface) > 0) {
        if (iface && strcmp(iface, DEVICE_IFACE) == 0) {
            clear_device(find_device(obj_path, false));
        } else if (iface && strcmp(iface, ADAPTER_IFACE) == 0) {
            AdapterInfo *ad = find_adapter(obj_path, false);
            if (ad) memset(ad, 0, sizeof(*ad));
        }
    }
    sd_bus_message_exit_container(m);
    return 0;
}

static int on_properties_changed(sd_bus_message *m, void *userdata, sd_bus_error *ret_error) {
    (void)userdata;
    (void)ret_error;
    const char *path = sd_bus_message_get_path(m);
    const char *iface = NULL;
    if (!path || sd_bus_message_read_basic(m, 's', &iface) < 0 || !iface) return 0;

    if (strcmp(iface, ADAPTER_IFACE) == 0) {
        AdapterInfo *ad = find_adapter(path, true);
        if (ad) apply_adapter_dict(m, ad);
        return 0;
    }

    if (strcmp(iface, DEVICE_IFACE) == 0) {
        DeviceInfo *dev = find_device(path, false);
        if (!dev) {
            dev = find_device(path, true);
            if (dev) fetch_device_props_sync(dev);
        }
        if (dev) apply_device_dict(m, dev, true);
    }
    return 0;
}

static int on_bluez_ready_timer(sd_event_source *s, uint64_t usec, void *userdata) {
    (void)s;
    (void)usec;
    (void)userdata;
    free_timer(&g_ctx.bluez_ready_timer);
    for (size_t i = 0; i < MAX_DEVICES; i++) clear_device(&g_ctx.devices[i]);
    memset(g_ctx.adapters, 0, sizeof(g_ctx.adapters));

    unblock_rfkill();
    sync_bluez_objects(true);
    ensure_noctalia_agent_synced();
    return 0;
}

static int on_name_owner_changed(sd_bus_message *m, void *userdata, sd_bus_error *ret_error) {
    (void)userdata;
    (void)ret_error;
    const char *name = NULL, *old_owner = NULL, *new_owner = NULL;
    if (sd_bus_message_read(m, "sss", &name, &old_owner, &new_owner) < 0) return 0;
    if (name && strcmp(name, BLUEZ_SERVICE) == 0 && new_owner && *new_owner) {
        fprintf(stderr, "[noctalia-bt-guardian] org.bluez owner -> %s; scheduling recovery\n", new_owner);
        rearm_timer(&g_ctx.bluez_ready_timer, scale_ms(1000, 80), on_bluez_ready_timer, NULL);
    }
    return 0;
}

static int on_resume_timer(sd_event_source *s, uint64_t usec, void *userdata) {
    (void)s;
    (void)usec;
    (void)userdata;
    free_timer(&g_ctx.resume_timer);

    unblock_rfkill();
    sync_bluez_objects(true);
    ensure_noctalia_agent_synced();

    for (size_t i = 0; i < g_ctx.sleep_snapshot_count; i++) {
        DeviceInfo *dev = find_device(g_ctx.sleep_snapshot[i], false);
        if (dev && dev->in_use && dev->paired && !dev->connected) {
            fprintf(stderr, "[noctalia-bt-guardian] Reconnecting pre-sleep device %s\n", dev->path);
            call_device_method_async(dev->path, "Connect", NULL, NULL);
        }
    }
    g_ctx.sleep_snapshot_count = 0;
    return 0;
}

static int on_prepare_for_sleep(sd_bus_message *m, void *userdata, sd_bus_error *ret_error) {
    (void)userdata;
    (void)ret_error;
    int active = 0;
    if (sd_bus_message_read_basic(m, 'b', &active) < 0) return 0;

    if (active) {
        sync_bluez_objects(false);
        g_ctx.sleep_snapshot_count = 0;
        for (size_t i = 0; i < MAX_DEVICES; i++) {
            if (g_ctx.devices[i].in_use && g_ctx.devices[i].paired && g_ctx.devices[i].connected) {
                snprintf(g_ctx.sleep_snapshot[g_ctx.sleep_snapshot_count++], PATH_LEN,
                         "%s", g_ctx.devices[i].path);
                free_timer(&g_ctx.devices[i].hid_timer);
                free_timer(&g_ctx.devices[i].reconnect_timer);
                free_timer(&g_ctx.devices[i].keepalive_timer);
                close_device_evdev(&g_ctx.devices[i]);
                g_ctx.devices[i].hid_stage = 0;
            }
        }
        fprintf(stderr, "[noctalia-bt-guardian] Pre-sleep snapshot: %zu device(s)\n",
                g_ctx.sleep_snapshot_count);
    } else {
        fprintf(stderr, "[noctalia-bt-guardian] Resumed from sleep; scheduling restore\n");
        rearm_timer(&g_ctx.resume_timer, scale_ms(1500, 120), on_resume_timer, NULL);
    }
    return 0;
}

static int on_exit_signal(sd_event_source *s, const struct signalfd_siginfo *si, void *userdata) {
    (void)s;
    (void)si;
    (void)userdata;
    sd_event_exit(g_ctx.ev, 0);
    return 0;
}

static const char *env_or(const char *key, const char *fallback) {
    const char *v = getenv(key);
    return (v && *v) ? v : fallback;
}

int main(void) {
    mallopt(M_MMAP_THRESHOLD, 32768);
    mallopt(M_TRIM_THRESHOLD, 32768);
    setvbuf(stderr, NULL, _IOLBF, 0);
    for (size_t i = 0; i < MAX_DEVICES; i++) g_ctx.devices[i].evdev_fd = -1;

    const char *fast_env = getenv("BT_GUARDIAN_FAST_TIMERS");
    const char *keepalive_env = getenv("BT_GUARDIAN_LED_KEEPALIVE");
    const char *bus_addr = getenv("BT_GUARDIAN_BUS_ADDR");
    g_ctx.fast_timers = (fast_env && strcmp(fast_env, "1") == 0);
    g_ctx.led_keepalive_enabled = (keepalive_env && strcmp(keepalive_env, "1") == 0);
    g_ctx.test_bus = (bus_addr && *bus_addr);
    g_ctx.sys_hid_dir = env_or("BT_GUARDIAN_SYS_HID_DIR", "/sys/bus/hid/devices");
    g_ctx.dev_input_dir = env_or("BT_GUARDIAN_DEV_INPUT_DIR", "/dev/input");
    g_ctx.rfkill_path = env_or("BT_GUARDIAN_RFKILL_PATH", "/dev/rfkill");
    g_ctx.proc_dir = env_or("BT_GUARDIAN_PROC_DIR", "/proc");

    sigset_t ss;
    sigemptyset(&ss);
    sigaddset(&ss, SIGTERM);
    sigaddset(&ss, SIGINT);
    sigprocmask(SIG_BLOCK, &ss, NULL);

    int r = sd_event_default(&g_ctx.ev);
    if (r < 0) return 1;

    if (g_ctx.test_bus) {
        r = sd_bus_new(&g_ctx.bus);
        if (r >= 0) r = sd_bus_set_address(g_ctx.bus, bus_addr);
        if (r >= 0) r = sd_bus_set_bus_client(g_ctx.bus, 1);
        if (r >= 0) r = sd_bus_start(g_ctx.bus);
    } else {
        r = sd_bus_open_system(&g_ctx.bus);
    }
    if (r < 0) {
        fprintf(stderr, "[noctalia-bt-guardian] FATAL: D-Bus connect failed: %s\n", strerror(-r));
        sd_event_unref(g_ctx.ev);
        return 1;
    }

    r = sd_bus_attach_event(g_ctx.bus, g_ctx.ev, SD_EVENT_PRIORITY_NORMAL);
    if (r < 0) return 1;

    sd_event_source *sig_term = NULL, *sig_int = NULL;
    sd_event_add_signal(g_ctx.ev, &sig_term, SIGTERM, on_exit_signal, NULL);
    sd_event_add_signal(g_ctx.ev, &sig_int, SIGINT, on_exit_signal, NULL);

    sd_bus_slot *slots[5] = {0};
    sd_bus_add_match(g_ctx.bus, &slots[0],
        "type='signal',sender='org.freedesktop.DBus',interface='org.freedesktop.DBus',member='NameOwnerChanged',arg0='org.bluez'",
        on_name_owner_changed, NULL);
    sd_bus_add_match(g_ctx.bus, &slots[1],
        "type='signal',interface='" LOGIN1_MGR_IFACE "',member='PrepareForSleep',path='" LOGIN1_PATH "'",
        on_prepare_for_sleep, NULL);
    sd_bus_add_match(g_ctx.bus, &slots[2],
        "type='signal',interface='" PROPS_IFACE "',member='PropertiesChanged',path_namespace='/org/bluez'",
        on_properties_changed, NULL);
    sd_bus_add_match(g_ctx.bus, &slots[3],
        "type='signal',interface='" OBJMGR_IFACE "',member='InterfacesAdded',path='/'",
        on_interfaces_added, NULL);
    sd_bus_add_match(g_ctx.bus, &slots[4],
        "type='signal',interface='" OBJMGR_IFACE "',member='InterfacesRemoved',path='/'",
        on_interfaces_removed, NULL);

    unblock_rfkill();
    sync_bluez_objects(true);
    ensure_noctalia_agent_synced();

    fprintf(stderr, "[noctalia-bt-guardian] Native daemon started (PID %d)\n", getpid());
    sd_event_loop(g_ctx.ev);

    for (size_t i = 0; i < MAX_DEVICES; i++) clear_device(&g_ctx.devices[i]);
    free_timer(&g_ctx.bluez_ready_timer);
    free_timer(&g_ctx.resume_timer);
    free_timer(&g_ctx.noctalia_spawn_timer);
    for (size_t i = 0; i < 5; i++) sd_bus_slot_unref(slots[i]);
    sd_event_source_unref(sig_term);
    sd_event_source_unref(sig_int);
    sd_bus_flush_close_unref(g_ctx.bus);
    sd_event_unref(g_ctx.ev);
    return 0;
}
