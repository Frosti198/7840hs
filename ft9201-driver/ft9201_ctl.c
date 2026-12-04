#include "ft9201.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_usage(const char *argv0)
{
    fprintf(stderr,
            "Usage:\n"
            "  %s probe [--fw auto|9338|9348|9361]\n"
            "  %s capture <out.pgm> [--crop] [--timeout ms] [--fw auto|9338|9348|9361]\n",
            argv0, argv0);
}

static ft_fw_kind_t parse_fw(const char *s)
{
    if (!s || strcmp(s, "auto") == 0) return FT_FW_AUTO;
    if (strcmp(s, "9338") == 0) return FT_FW_9338;
    if (strcmp(s, "9348") == 0) return FT_FW_9348;
    if (strcmp(s, "9361") == 0) return FT_FW_9361;
    return FT_FW_AUTO;
}

static void explain_err(const char *step, int err)
{
    fprintf(stderr, "ft9201: %s failed: %s (%d)\n", step, strerror(-err), err);
    if (err == -EACCES) {
        fprintf(stderr,
                "Hint: USB node lacks user permissions. Install udev rule first:\n"
                "  sudo ./install_root.sh\n");
    }
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        print_usage(argv[0]);
        return 2;
    }

    const char *cmd = argv[1];
    const char *out_path = NULL;
    bool crop = false;
    int timeout_ms = 15000;
    ft_fw_kind_t fw_kind = FT_FW_AUTO;

    int i = 2;
    if (strcmp(cmd, "capture") == 0) {
        if (argc < 3) {
            print_usage(argv[0]);
            return 2;
        }
        out_path = argv[2];
        i = 3;
    } else if (strcmp(cmd, "probe") != 0) {
        print_usage(argv[0]);
        return 2;
    }

    for (; i < argc; i++) {
        if (strcmp(argv[i], "--crop") == 0) {
            crop = true;
        } else if (strcmp(argv[i], "--timeout") == 0 && i + 1 < argc) {
            timeout_ms = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--fw") == 0 && i + 1 < argc) {
            fw_kind = parse_fw(argv[++i]);
        } else {
            print_usage(argv[0]);
            return 2;
        }
    }

    ft_ctx_t *ctx = NULL;
    int rc = ft9201_open(&ctx);
    if (rc < 0) {
        explain_err("open", rc);
        return 1;
    }

    ft_device_info_t info;
    rc = ft9201_init_sensor(ctx, fw_kind, &info);
    if (rc < 0) {
        explain_err("init_sensor", rc);
        ft9201_close(ctx);
        return 1;
    }

    printf("Device: %04x:%04x | SPI raw=0x%02x variant=%u | AFE=0x%04x | FW=%s (ver=0x%02x) | %ux%u\n",
           info.vid, info.pid, info.spi_raw, info.sensor_variant,
           info.afe_chip_id, info.fw_label, info.fw_version,
           info.width, info.height);

    if (strcmp(cmd, "capture") == 0) {
        printf("Place finger on sensor (timeout %d ms)...\n", timeout_ms);
        uint8_t buf[256 * 256];
        size_t w = 0, h = 0;
        uint8_t q[2] = {0};
        rc = ft9201_capture_frame(ctx, timeout_ms, buf, sizeof(buf),
                                  &w, &h, q);
        if (rc < 0) {
            explain_err("capture", rc);
            ft9201_close(ctx);
            return 1;
        }
        printf("Captured %zux%zu frame (quality bytes: 0x%02x 0x%02x)\n",
               w, h, q[0], q[1]);

        if (crop && w >= FT_CROP_WIDTH && h >= FT_CROP_HEIGHT) {
            uint8_t cropped[FT_CROP_WIDTH * FT_CROP_HEIGHT];
            ft9201_center_crop(buf, w, h, cropped, FT_CROP_WIDTH, FT_CROP_HEIGHT);
            rc = ft9201_write_pgm(out_path, cropped, FT_CROP_WIDTH, FT_CROP_HEIGHT);
        } else {
            rc = ft9201_write_pgm(out_path, buf, w, h);
        }
        if (rc < 0) {
            explain_err("write_pgm", rc);
            ft9201_close(ctx);
            return 1;
        }
        printf("Saved PGM image: %s\n", out_path);
    }

    ft9201_close(ctx);
    return 0;
}
