#define _POSIX_C_SOURCE 200809L
#include "ft9201.h"
#include "ft9201_fw_all.h"

#include <errno.h>
#include <libusb-1.0/libusb.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void sleep_ms(unsigned ms)
{
    struct timespec ts = {
        .tv_sec = (time_t)(ms / 1000U),
        .tv_nsec = (long)(ms % 1000U) * 1000000L,
    };
    nanosleep(&ts, NULL);
}

#define CTRL_TIMEOUT_MS 5000
#define BULK_TIMEOUT_MS 5000

struct ft_ctx {
    libusb_context *usb;
    libusb_device_handle *dev;
    bool iface_claimed;
    ft_device_info_t info;
};

bool ft9201_parse_9368_id(const uint8_t buf[32], uint8_t *out_w, uint8_t *out_h)
{
    if (!buf || buf[19] != 0x93 || buf[20] != 0x68)
        return false;
    if (out_w)
        *out_w = buf[23] ? buf[23] : FT_CROP_WIDTH;
    if (out_h)
        *out_h = buf[24] ? buf[24] : FT_CROP_HEIGHT;
    return true;
}

ft_fw_image_t ft9201_select_fw(ft_fw_kind_t override_kind, uint16_t pid,
                               uint8_t spi_variant)
{
    ft_fw_kind_t chosen = override_kind;
    if (chosen == FT_FW_AUTO) {
        if (spi_variant == 1)
            chosen = FT_FW_9338;
        else if (spi_variant == 2 || spi_variant == 3)
            chosen = FT_FW_9348;
        else if (spi_variant == 4)
            chosen = FT_FW_9361;
        else if (pid == FT9201_PID_9338)
            chosen = FT_FW_9338;
        else
            chosen = FT_FW_9348;
    }

    switch (chosen) {
    case FT_FW_9338:
        return (ft_fw_image_t){
            .data = focalfp_9338_fw_app_data,
            .size = focalfp_9338_fw_app_size,
            .label = "FOCALFP_9338_FW_APP",
            .kind = FT_FW_9338,
        };
    case FT_FW_9361:
        return (ft_fw_image_t){
            .data = focalfp_9361_fw_app_data,
            .size = focalfp_9361_fw_app_size,
            .label = "FOCALFP_9361_FW_APP",
            .kind = FT_FW_9361,
        };
    case FT_FW_9348:
    case FT_FW_AUTO:
    default:
        return (ft_fw_image_t){
            .data = focalfp_9348_fw_app_data,
            .size = focalfp_9348_fw_app_size,
            .label = "FOCALFP_9348_FW_APP",
            .kind = FT_FW_9348,
        };
    }
}

void ft9201_apply_fpn_and_stretch(uint8_t *img, const uint8_t *bg,
                                  size_t len, bool use_bg)
{
    if (!img || len == 0)
        return;

    if (use_bg && bg) {
        for (size_t i = 0; i < len; i++) {
            int v = (int)img[i] - (int)bg[i] + 128;
            if (v < 0)
                v = 0;
            else if (v > 255)
                v = 255;
            img[i] = (uint8_t)v;
        }
    }

    uint8_t lo = 255;
    uint8_t hi = 0;
    for (size_t i = 0; i < len; i++) {
        if (img[i] < lo)
            lo = img[i];
        if (img[i] > hi)
            hi = img[i];
    }
    if (hi > lo) {
        unsigned span = (unsigned)(hi - lo);
        for (size_t i = 0; i < len; i++)
            img[i] = (uint8_t)(((unsigned)(img[i] - lo) * 255U) / span);
    }
}

int ft9201_center_crop(const uint8_t *src, size_t src_w, size_t src_h,
                       uint8_t *dst, size_t dst_w, size_t dst_h)
{
    if (!src || !dst || dst_w == 0 || dst_h == 0 ||
        src_w < dst_w || src_h < dst_h)
        return -EINVAL;

    size_t ox = (src_w - dst_w) / 2;
    size_t oy = (src_h - dst_h) / 2;
    for (size_t y = 0; y < dst_h; y++)
        memcpy(dst + y * dst_w, src + (oy + y) * src_w + ox, dst_w);
    return 0;
}

int ft9201_write_pgm(const char *path, const uint8_t *img,
                     size_t width, size_t height)
{
    if (!path || !img || width == 0 || height == 0)
        return -EINVAL;

    FILE *fp = fopen(path, "wb");
    if (!fp)
        return -errno;

    if (fprintf(fp, "P5\n%zu %zu\n255\n", width, height) < 0 ||
        fwrite(img, 1, width * height, fp) != width * height) {
        int err = errno ? -errno : -EIO;
        fclose(fp);
        return err;
    }
    if (fclose(fp) != 0)
        return -errno;
    return 0;
}

static int usb_to_errno(int rc)
{
    switch (rc) {
    case LIBUSB_ERROR_ACCESS:
        return -EACCES;
    case LIBUSB_ERROR_NO_DEVICE:
        return -ENODEV;
    case LIBUSB_ERROR_TIMEOUT:
        return -ETIMEDOUT;
    case LIBUSB_ERROR_PIPE:
        return -EPIPE;
    case LIBUSB_ERROR_BUSY:
        return -EBUSY;
    default:
        return rc < 0 ? -EIO : rc;
    }
}

static int ctrl_out(ft_ctx_t *ctx, uint8_t req, uint16_t val, uint16_t idx)
{
    uint8_t bm = LIBUSB_ENDPOINT_OUT | LIBUSB_REQUEST_TYPE_VENDOR |
                 LIBUSB_RECIPIENT_DEVICE;
    int rc = libusb_control_transfer(ctx->dev, bm, req, val, idx,
                                     NULL, 0, CTRL_TIMEOUT_MS);
    return rc < 0 ? usb_to_errno(rc) : 0;
}

static int ctrl_in(ft_ctx_t *ctx, uint8_t req, uint16_t val, uint16_t idx,
                   uint8_t *buf, uint16_t len)
{
    uint8_t bm = LIBUSB_ENDPOINT_IN | LIBUSB_REQUEST_TYPE_VENDOR |
                 LIBUSB_RECIPIENT_DEVICE;
    memset(buf, 0, len);
    int rc = libusb_control_transfer(ctx->dev, bm, req, val, idx,
                                     buf, len, CTRL_TIMEOUT_MS);
    if (rc < 0)
        return usb_to_errno(rc);
    return rc;
}

static int bulk_out(ft_ctx_t *ctx, const uint8_t *buf, int len)
{
    int transferred = 0;
    int rc = libusb_bulk_transfer(ctx->dev, FT9201_EP_OUT,
                                  (unsigned char *)(uintptr_t)buf, len,
                                  &transferred, BULK_TIMEOUT_MS);
    if (rc < 0)
        return usb_to_errno(rc);
    return transferred == len ? 0 : -EIO;
}

static int bulk_in(ft_ctx_t *ctx, uint8_t *buf, int len, int timeout_ms,
                   int *actual)
{
    int transferred = 0;
    int rc = libusb_bulk_transfer(ctx->dev, FT9201_EP_IN, buf, len,
                                  &transferred, (unsigned int)timeout_ms);
    if (actual)
        *actual = transferred;
    if (rc < 0)
        return usb_to_errno(rc);
    return 0;
}

int ft9201_open(ft_ctx_t **out_ctx)
{
    if (!out_ctx)
        return -EINVAL;
    *out_ctx = NULL;

    ft_ctx_t *ctx = calloc(1, sizeof(*ctx));
    if (!ctx)
        return -ENOMEM;

    int rc = libusb_init(&ctx->usb);
    if (rc < 0) {
        free(ctx);
        return usb_to_errno(rc);
    }

    libusb_device **list = NULL;
    ssize_t cnt = libusb_get_device_list(ctx->usb, &list);
    if (cnt < 0) {
        ft9201_close(ctx);
        return usb_to_errno((int)cnt);
    }

    int open_err = -ENODEV;
    for (ssize_t i = 0; i < cnt; i++) {
        struct libusb_device_descriptor desc;
        if (libusb_get_device_descriptor(list[i], &desc) != 0)
            continue;
        if (desc.idVendor != FT9201_VID ||
            (desc.idProduct != FT9201_PID_9338 &&
             desc.idProduct != FT9201_PID_93A9))
            continue;

        rc = libusb_open(list[i], &ctx->dev);
        if (rc == 0) {
            ctx->info.vid = desc.idVendor;
            ctx->info.pid = desc.idProduct;
            open_err = 0;
            break;
        }
        open_err = usb_to_errno(rc);
    }
    libusb_free_device_list(list, 1);

    if (open_err != 0) {
        ft9201_close(ctx);
        return open_err;
    }

    libusb_set_auto_detach_kernel_driver(ctx->dev, 1);
    rc = libusb_claim_interface(ctx->dev, 0);
    if (rc < 0) {
        ft9201_close(ctx);
        return usb_to_errno(rc);
    }
    ctx->iface_claimed = true;
    *out_ctx = ctx;
    return 0;
}

void ft9201_close(ft_ctx_t *ctx)
{
    if (!ctx)
        return;
    if (ctx->dev) {
        if (ctx->iface_claimed)
            libusb_release_interface(ctx->dev, 0);
        libusb_close(ctx->dev);
    }
    if (ctx->usb)
        libusb_exit(ctx->usb);
    free(ctx);
}

static int detect_sensor_variant(ft_ctx_t *ctx, uint8_t status_b1,
                                 uint8_t *out_raw, uint8_t *out_variant)
{
    int rc = ctrl_out(ctx, FT_REQ_MCU_DL_MODE, 0, 0);
    if (rc < 0) return rc;

    if (status_b1 == 0xef) {
        uint8_t cb = 0;
        rc = ctrl_in(ctx, FT_REQ_OTP_READ, 0, 0x00cb, &cb, 1);
        if (rc < 0) return rc;

        rc = ctrl_out(ctx, FT_REQ_OTP_WRITE, (uint16_t)(cb | 0x20), 0x00cb);
        if (rc < 0) return rc;
        rc = ctrl_out(ctx, FT_REQ_OTP_WRITE, 0x0011, 0x00fd);
        if (rc < 0) return rc;
        rc = ctrl_out(ctx, FT_REQ_OTP_WRITE, 0x0011, 0x00fe);
        if (rc < 0) return rc;

        uint8_t fe = 0;
        rc = ctrl_in(ctx, FT_REQ_OTP_READ, 0, 0x00fe, &fe, 1);
        if (rc < 0) return rc;

        *out_raw = fe;
        *out_variant = (fe == 0x02) ? 7 : 1;
        return 0;
    }

    uint8_t dummy = 0;
    rc = ctrl_out(ctx, FT_REQ_SPI_WRITE, 0x00df, 0x00c8);
    if (rc < 0) return rc;
    (void)ctrl_in(ctx, FT_REQ_SPI_READ, 0, 0x00c8, &dummy, 1);
    rc = ctrl_out(ctx, FT_REQ_SPI_WRITE, 0x001d, 0x00f1);
    if (rc < 0) return rc;

    uint8_t f4 = 0;
    rc = ctrl_in(ctx, FT_REQ_SPI_READ, 0, 0x00f4, &f4, 1);
    if (rc < 0) return rc;
    rc = ctrl_out(ctx, FT_REQ_SPI_WRITE, (uint16_t)(f4 | 0x01), 0x00f4);
    if (rc < 0) return rc;

    uint8_t f3 = 0;
    rc = ctrl_in(ctx, FT_REQ_SPI_READ, 0, 0x00f3, &f3, 1);
    if (rc < 0) return rc;
    rc = ctrl_out(ctx, FT_REQ_SPI_WRITE, 0x0000, 0x00f4);
    if (rc < 0) return rc;

    *out_raw = f3;
    *out_variant = (uint8_t)((f3 >> 1) & 0x0f);
    return 0;
}

static int query_mcu_ready(ft_ctx_t *ctx)
{
    for (int tries = 0; tries < 250; tries++) {
        uint8_t st[2] = {0};
        int rc = ctrl_in(ctx, FT_REQ_AFE_READ, 0, FT_REG_MCU_STATUS, st, 2);
        if (rc == 2 && st[0] == 0xa5 && st[1] == 0x5a)
            return 0;
        sleep_ms(2);
    }
    return -ETIMEDOUT;
}

static int upload_firmware(ft_ctx_t *ctx, const ft_fw_image_t *fw,
                           uint8_t sensor_variant)
{
    int rc = ctrl_out(ctx, FT_REQ_MCU_DL_MODE, 0, 0);
    if (rc < 0) return rc;

    if (sensor_variant == 1 || sensor_variant == 7) {
        static const uint16_t pre_regs[][2] = {
            { 0x00c8, 0x00ff },
            { 0x00ca, 0x00ff },
            { 0x00cb, 0x00ff },
            { 0x00b9, 0x00bf },
            { 0x00b9, 0x00ff },
        };
        for (size_t i = 0; i < sizeof(pre_regs) / sizeof(pre_regs[0]); i++) {
            rc = ctrl_out(ctx, FT_REQ_HW_REG, pre_regs[i][1], pre_regs[i][0]);
            if (rc < 0) return rc;
        }
        sleep_ms(20);
    }

    rc = ctrl_out(ctx, FT_REQ_BULK_ARM, 0x00ff, 0x0000);
    if (rc < 0) return rc;
    rc = ctrl_out(ctx, FT_REQ_BULK_ARM, 0x0002, 0x0000);
    if (rc < 0) return rc;

    uint8_t ver[2] = {0};
    (void)ctrl_in(ctx, FT_REQ_SUI_VER, 0, 0, ver, sizeof(ver));

    rc = ctrl_out(ctx, FT_REQ_BULK_SIZE, FT_FW_CHUNK_SIZE, 0);
    if (rc < 0) return rc;

    uint8_t chunk[FT_FW_CHUNK_SIZE];
    for (size_t off = 0; off < fw->size; off += FT_FW_CHUNK_SIZE) {
        size_t rem = fw->size - off;
        size_t n = rem < FT_FW_CHUNK_SIZE ? rem : FT_FW_CHUNK_SIZE;
        memset(chunk, 0, sizeof(chunk));
        memcpy(chunk, fw->data + off, n);
        rc = bulk_out(ctx, chunk, FT_FW_CHUNK_SIZE);
        if (rc < 0)
            return rc;
        sleep_ms(1);
    }
    sleep_ms(2);

    if (sensor_variant == 1 || sensor_variant == 7) {
        uint8_t *rb = malloc(fw->size + 2);
        if (!rb) return -ENOMEM;
        rc = ctrl_out(ctx, FT_REQ_BULK_ARM, 0x00ff, 0x0000);
        if (rc == 0) rc = ctrl_out(ctx, FT_REQ_BULK_ARM, 0x0003, 0x0000);
        if (rc == 0) rc = ctrl_out(ctx, FT_REQ_BULK_SIZE, (uint16_t)(fw->size + 2), 0);
        int actual = 0;
        if (rc == 0) rc = bulk_in(ctx, rb, (int)(fw->size + 2), BULK_TIMEOUT_MS, &actual);
        if (getenv("FT9201_DEBUG")) {
            fprintf(stderr, "dbg readback rc=%d actual=%d expected=%zu head=[%02x %02x %02x %02x %02x %02x] fw0=[%02x %02x %02x %02x]\n",
                    rc, actual, fw->size + 2, rb[0], rb[1], rb[2], rb[3], rb[4], rb[5],
                    fw->data[0], fw->data[1], fw->data[2], fw->data[3]);
        }
        if (rc == 0 && ((size_t)actual < fw->size ||
                        (memcmp(rb, fw->data, fw->size) != 0 &&
                         ((size_t)actual < fw->size + 2 || memcmp(rb + 2, fw->data, fw->size) != 0)))) {
            rc = -EIO;
        }
        free(rb);
        sleep_ms(1);
        if (rc < 0) return rc;
    }

    /* ReturnIdleByReset: pulse 0x40 twice, delay, wakeup, then poll 0x20 -> 0xa5 0x5a */
    rc = ctrl_out(ctx, FT_REQ_SENSOR_RESET, 0, 0);
    if (rc < 0) return rc;
    sleep_ms(10);
    rc = ctrl_out(ctx, FT_REQ_SENSOR_RESET, 0, 0);
    if (rc < 0) return rc;
    sleep_ms(sensor_variant == 1 ? 80 : 160);

    rc = ctrl_out(ctx, FT_REQ_WAKEUP, 0x70, 0x70);
    if (rc < 0) return rc;
    rc = ctrl_out(ctx, FT_REQ_WAKEUP, 0x70, 0x70);
    if (rc < 0) return rc;
    sleep_ms(2);

    rc = query_mcu_ready(ctx);
    if (rc < 0) return rc;

    /* InitMcuConfig (strictly AFTER MCU boots firmware) */
    static const uint16_t cfg_regs[][2] = {
        { 0x01, 0x01 },
        { 0x41, 0x0f },
        { 0x30, 0xbb },
    };
    for (size_t i = 0; i < sizeof(cfg_regs) / sizeof(cfg_regs[0]); i++) {
        rc = ctrl_out(ctx, FT_REQ_AFE_WRITE, cfg_regs[i][1], cfg_regs[i][0]);
        if (rc < 0) return rc;
        sleep_ms(1);
    }

    uint8_t r30 = 0;
    (void)ctrl_in(ctx, FT_REQ_AFE_READ, 0, 0x30, &r30, 1);

    if (sensor_variant == 2 || sensor_variant == 4) {
        (void)ctrl_out(ctx, FT_REQ_AFE_WRITE, 0x00, FT_REG_VARIANT_CFG1);
        (void)ctrl_out(ctx, FT_REQ_AFE_WRITE, 0x0e, FT_REG_VARIANT_CFG2);
    }

    /* SwitchNextSensorWorkMode(1): RecordSensorWorkMode(1) + power-on AFE */
    (void)ctrl_out(ctx, FT_REQ_AFE_WRITE, 0x01, 0x76);
    (void)ctrl_out(ctx, FT_REQ_AFE_WRITE, 0x01, FT_REG_POWER_1F);
    (void)ctrl_out(ctx, FT_REQ_AFE_WRITE, 0x01, FT_REG_POWER_1E);
    sleep_ms(10);
    return 0;
}

static int read_9368_data(ft_ctx_t *ctx, uint16_t idx, uint8_t *buf, size_t len)
{
    int rc = ctrl_out(ctx, FT_REQ_BULK_ARM, 0x0003, 0x0000);
    if (rc < 0) return rc;
    rc = ctrl_out(ctx, FT_REQ_9368_READ, (uint16_t)len, idx);
    if (rc < 0 || len == 0) return rc;

    int actual = 0;
    rc = bulk_in(ctx, buf, (int)len, BULK_TIMEOUT_MS, &actual);
    if (rc < 0) return rc;
    return (size_t)actual >= len ? 0 : -EIO;
}

static bool probe_9368(ft_ctx_t *ctx)
{
    uint8_t idbuf[32] = {0};
    if (read_9368_data(ctx, 0xff00, NULL, 0) < 0)
        return false;
    if (read_9368_data(ctx, 0x9180, idbuf, sizeof(idbuf)) < 0)
        return false;

    uint8_t w = 0, h = 0;
    if (!ft9201_parse_9368_id(idbuf, &w, &h))
        return false;

    ctx->info.is_9368 = true;
    ctx->info.sensor_variant = 4;
    ctx->info.afe_chip_id = 0x9368;
    ctx->info.width = w;
    ctx->info.height = h;
    snprintf(ctx->info.fw_label, sizeof(ctx->info.fw_label), "%s", "RESIDENT_FT9368");
    return true;
}

int ft9201_init_sensor(ft_ctx_t *ctx, ft_fw_kind_t fw_override,
                       ft_device_info_t *out_info)
{
    if (!ctx || !ctx->dev)
        return -EINVAL;

    if (fw_override == FT_FW_AUTO && probe_9368(ctx)) {
        if (out_info)
            *out_info = ctx->info;
        return 0;
    }

    uint8_t buf[4] = {0};
    int rc = ctrl_out(ctx, FT_REQ_WAKEUP, 0x70, 0x70);
    if (rc < 0) return rc;
    rc = ctrl_out(ctx, FT_REQ_WAKEUP, 0x70, 0x70);
    if (rc < 0) return rc;
    rc = ctrl_out(ctx, FT_REQ_SUI_CMD, 0x9001, 0x0000);
    if (rc < 0) return rc;
    (void)ctrl_in(ctx, FT_REQ_SUI_READ, 0, 0, buf, 1);

    rc = ctrl_out(ctx, FT_REQ_SUI_CMD, 0x0603, 0x00f9);
    if (rc < 0) return rc;
    rc = ctrl_out(ctx, FT_REQ_BULK_ARM, 0x0002, 0x0000);
    if (rc < 0) return rc;
    rc = ctrl_out(ctx, FT_REQ_BULK_SIZE, 0x0004, 0x85c0);
    if (rc < 0) return rc;

    static const uint8_t magic[] = { 0x11, 0xee, 0x02, 0x00 };
    rc = bulk_out(ctx, magic, sizeof(magic));
    if (rc < 0) return rc;

    rc = ctrl_out(ctx, FT_REQ_HW_REG, 0x0001, 0x00a4);
    if (rc < 0) return rc;
    uint8_t status_b[2] = {0};
    (void)ctrl_in(ctx, FT_REQ_STATUS, 0, 0x85c0, status_b, 2);

    rc = detect_sensor_variant(ctx, status_b[1],
                               &ctx->info.spi_raw, &ctx->info.sensor_variant);
    if (rc < 0)
        return rc;

    ft_fw_image_t fw = ft9201_select_fw(fw_override, ctx->info.pid,
                                        ctx->info.sensor_variant);
    ctx->info.fw_kind = fw.kind;
    snprintf(ctx->info.fw_label, sizeof(ctx->info.fw_label), "%s", fw.label);

    rc = upload_firmware(ctx, &fw, ctx->info.sensor_variant);
    if (rc < 0)
        return rc;

    if (ctx->info.sensor_variant == 1) {
        ctx->info.width = 88;
        ctx->info.height = 88;
    } else {
        uint8_t w[4] = {0}, h[4] = {0};
        if (ctrl_in(ctx, FT_REQ_AFE_READ, 0, FT_REG_DIM_W, w, 4) > 0 && w[0])
            ctx->info.width = w[0];
        else
            ctx->info.width = FT_DEFAULT_WIDTH;
        if (ctrl_in(ctx, FT_REQ_AFE_READ, 0, FT_REG_DIM_H, h, 4) > 0 && h[0])
            ctx->info.height = h[0];
        else
            ctx->info.height = FT_DEFAULT_HEIGHT;
    }

    uint8_t idh = 0, idl = 0, fwv = 0;
    if (ctrl_in(ctx, FT_REQ_AFE_READ, 0, FT_REG_CHIP_ID_H, &idh, 1) > 0 &&
        ctrl_in(ctx, FT_REQ_AFE_READ, 0, FT_REG_CHIP_ID_L, &idl, 1) > 0)
        ctx->info.afe_chip_id = (uint16_t)(((uint16_t)idh << 8) | idl);

    if (ctrl_in(ctx, FT_REQ_AFE_READ, 0, 0x1a, &fwv, 1) > 0)
        ctx->info.fw_version = fwv;

    if (out_info)
        *out_info = ctx->info;
    return 0;
}

static int grab_raw_frame(ft_ctx_t *ctx, uint8_t *raw_with_hdr,
                          size_t img_bytes, int timeout_ms)
{
    int rc = ctrl_out(ctx, FT_REQ_BULK_ARM, 0xff, 0);
    if (rc < 0) return rc;
    sleep_ms(20);

    rc = ctrl_out(ctx, FT_REQ_BULK_ARM, 0x03, 0);
    if (rc < 0) return rc;

    uint16_t total = (uint16_t)(img_bytes + 2);
    rc = ctrl_out(ctx, FT_REQ_BULK_SIZE, total, 0x3400);
    if (rc < 0) return rc;

    int actual = 0;
    rc = bulk_in(ctx, raw_with_hdr, (int)total, timeout_ms, &actual);
    if (rc < 0) return rc;
    if ((size_t)actual < total)
        return -EIO;
    return 0;
}

int ft9201_capture_frame(ft_ctx_t *ctx, int timeout_ms, uint8_t *out_buf,
                         size_t out_cap, size_t *out_w, size_t *out_h,
                         uint8_t out_quality[2])
{
    if (!ctx || !out_buf)
        return -EINVAL;

    size_t w = ctx->info.width ? ctx->info.width : FT_DEFAULT_WIDTH;
    size_t h = ctx->info.height ? ctx->info.height : FT_DEFAULT_HEIGHT;
    size_t img_bytes = w * h;
    if (out_cap < img_bytes)
        return -ENOSPC;

    uint8_t *tmp = malloc(img_bytes + 2);
    uint8_t *bg = malloc(img_bytes);
    if (!tmp || !bg) {
        free(tmp);
        free(bg);
        return -ENOMEM;
    }

    if (ctx->info.is_9368) {
        int elapsed = 0;
        bool finger = false;
        while (timeout_ms <= 0 || elapsed < timeout_ms) {
            uint8_t pin = 0;
            int rc = ctrl_in(ctx, FT_REQ_QUERY_PIN, 0, 0, &pin, 1);
            if (rc < 0) {
                free(tmp);
                free(bg);
                return rc;
            }
            if (pin == 0x01) {
                uint8_t st9180[32] = {0};
                if (read_9368_data(ctx, 0x9180, st9180, sizeof(st9180)) == 0 &&
                    st9180[1] == 0x11 && st9180[2] == 0x11) {
                    finger = true;
                    break;
                }
            }
            sleep_ms(20);
            elapsed += 20;
        }
        if (!finger) {
            free(tmp);
            free(bg);
            return -ETIMEDOUT;
        }
        sleep_ms(50);
        int rc = read_9368_data(ctx, 0xff00, NULL, 0);
        if (rc == 0)
            rc = read_9368_data(ctx, 0x9080, out_buf, img_bytes);
        if (rc == 0) {
            if (out_quality) {
                out_quality[0] = 0xdd;
                out_quality[1] = 0xdd;
            }
            ft9201_apply_fpn_and_stretch(out_buf, NULL, img_bytes, false);
            if (out_w) *out_w = w;
            if (out_h) *out_h = h;
        }
        free(tmp);
        free(bg);
        return rc;
    }

    bool have_bg = (grab_raw_frame(ctx, tmp, img_bytes, 500) == 0);
    if (have_bg)
        memcpy(bg, tmp + 2, img_bytes);

    int elapsed = 0;
    bool finger = false;
    while (timeout_ms <= 0 || elapsed < timeout_ms) {
        uint8_t st[4] = {0};
        int rc = ctrl_in(ctx, FT_REQ_AFE_READ, 0, FT_REG_FINGER, st, 4);
        if (rc < 0) {
            free(tmp);
            free(bg);
            return rc;
        }
        if (st[0] == 0xa0 || st[0] == 0x01) {
            finger = true;
            break;
        }
        sleep_ms(20);
        elapsed += 20;
    }

    if (!finger) {
        free(tmp);
        free(bg);
        return -ETIMEDOUT;
    }

    sleep_ms(50);
    int rc = grab_raw_frame(ctx, tmp, img_bytes, BULK_TIMEOUT_MS);
    if (rc == 0) {
        if (out_quality) {
            out_quality[0] = tmp[0];
            out_quality[1] = tmp[1];
        }
        memcpy(out_buf, tmp + 2, img_bytes);
        ft9201_apply_fpn_and_stretch(out_buf, bg, img_bytes, have_bg);
        if (out_w) *out_w = w;
        if (out_h) *out_h = h;
    }

    free(tmp);
    free(bg);
    return rc;
}
