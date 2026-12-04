#ifndef FT9201_H
#define FT9201_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define FT9201_VID              0x2808
#define FT9201_PID_9338         0x9338
#define FT9201_PID_93A9         0x93a9

#define FT9201_EP_OUT           0x02
#define FT9201_EP_IN            0x83

/* USB control request codes */
#define FT_REQ_HW_REG           0x03
#define FT_REQ_SUI_VER          0x1a
#define FT_REQ_WAKEUP           0x22
#define FT_REQ_STATUS           0x30
#define FT_REQ_BULK_ARM         0x34
#define FT_REQ_BULK_SIZE        0x35
#define FT_REQ_AFE_READ         0x3a
#define FT_REQ_AFE_WRITE        0x3b
#define FT_REQ_SENSOR_RESET     0x40
#define FT_REQ_QUERY_PIN        0x43
#define FT_REQ_MCU_DL_MODE      0x57
#define FT_REQ_SUI_READ         0x60
#define FT_REQ_SUI_CMD          0x64
#define FT_REQ_SPI_READ         0x65
#define FT_REQ_SPI_WRITE        0x66
#define FT_REQ_OTP_READ         0x68
#define FT_REQ_OTP_WRITE        0x69
#define FT_REQ_9368_READ        0x6f

/* AFE register indices */
#define FT_REG_DIM_W            0x14
#define FT_REG_DIM_H            0x15
#define FT_REG_CHIP_ID_H        0x16
#define FT_REG_CHIP_ID_L        0x17
#define FT_REG_FINGER           0x1d
#define FT_REG_POWER_1E         0x1e
#define FT_REG_POWER_1F         0x1f
#define FT_REG_MCU_STATUS       0x20
#define FT_REG_VARIANT_CFG1     0x22
#define FT_REG_VARIANT_CFG2     0x23
#define FT_REG_DATA_READY       0x30

#define FT_DEFAULT_WIDTH        96
#define FT_DEFAULT_HEIGHT       96
#define FT_CROP_WIDTH           64
#define FT_CROP_HEIGHT          80
#define FT_FW_CHUNK_SIZE        64

typedef enum {
    FT_FW_AUTO = 0,
    FT_FW_9338 = 1,
    FT_FW_9348 = 2,
    FT_FW_9361 = 3,
} ft_fw_kind_t;

typedef struct {
    const uint8_t *data;
    size_t size;
    const char *label;
    ft_fw_kind_t kind;
} ft_fw_image_t;

typedef struct {
    uint16_t vid;
    uint16_t pid;
    bool is_9368;
    uint8_t spi_raw;
    uint8_t sensor_variant;
    uint8_t width;
    uint8_t height;
    uint16_t afe_chip_id;
    uint8_t fw_version;
    ft_fw_kind_t fw_kind;
    char fw_label[32];
} ft_device_info_t;

typedef struct ft_ctx ft_ctx_t;

/* Pure helpers (covered by unit tests) */
bool ft9201_parse_9368_id(const uint8_t buf[32], uint8_t *out_w, uint8_t *out_h);
ft_fw_image_t ft9201_select_fw(ft_fw_kind_t override_kind, uint16_t pid,
                               uint8_t spi_variant);
void ft9201_apply_fpn_and_stretch(uint8_t *img, const uint8_t *bg,
                                  size_t len, bool use_bg);
int ft9201_center_crop(const uint8_t *src, size_t src_w, size_t src_h,
                       uint8_t *dst, size_t dst_w, size_t dst_h);
int ft9201_write_pgm(const char *path, const uint8_t *img,
                     size_t width, size_t height);

/* USB device API */
int ft9201_open(ft_ctx_t **out_ctx);
void ft9201_close(ft_ctx_t *ctx);
int ft9201_init_sensor(ft_ctx_t *ctx, ft_fw_kind_t fw_override,
                       ft_device_info_t *out_info);
int ft9201_capture_frame(ft_ctx_t *ctx, int timeout_ms, uint8_t *out_buf,
                         size_t out_cap, size_t *out_w, size_t *out_h,
                         uint8_t out_quality[2]);

#endif
