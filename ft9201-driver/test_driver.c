#include "ft9201.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void test_firmware_selection(void)
{
    ft_fw_image_t f1 = ft9201_select_fw(FT_FW_AUTO, FT9201_PID_9338, 0);
    assert(f1.kind == FT_FW_9338);
    assert(f1.size == 14184U);

    ft_fw_image_t f2 = ft9201_select_fw(FT_FW_AUTO, FT9201_PID_93A9, 1);
    assert(f2.kind == FT_FW_9338);

    ft_fw_image_t f3 = ft9201_select_fw(FT_FW_AUTO, FT9201_PID_9338, 3);
    assert(f3.kind == FT_FW_9348);
    assert(f3.size == 10690U);

    ft_fw_image_t f4 = ft9201_select_fw(FT_FW_AUTO, FT9201_PID_93A9, 4);
    assert(f4.kind == FT_FW_9361);
    assert(f4.size == 10772U);

    ft_fw_image_t f5 = ft9201_select_fw(FT_FW_9338, FT9201_PID_93A9, 3);
    assert(f5.kind == FT_FW_9338);
}

static void test_center_crop(void)
{
    uint8_t src[96 * 96];
    for (size_t y = 0; y < 96; y++) {
        for (size_t x = 0; x < 96; x++)
            src[y * 96 + x] = (uint8_t)((x + y) & 0xff);
    }

    uint8_t dst[64 * 80];
    assert(ft9201_center_crop(src, 96, 96, dst, 64, 80) == 0);
    /* offset x = (96-64)/2 = 16, y = (96-80)/2 = 8 */
    assert(dst[0] == (uint8_t)(16 + 8));
    assert(dst[63] == (uint8_t)(16 + 63 + 8));
    assert(dst[79 * 64 + 63] == (uint8_t)((16 + 63 + 8 + 79) & 0xff));

    assert(ft9201_center_crop(src, 32, 32, dst, 64, 80) < 0);
}

static void test_fpn_and_stretch(void)
{
    uint8_t img[4] = { 100, 120, 140, 200 };
    uint8_t bg[4]  = {  90, 100, 100, 100 };
    /* diff + 128 => {138, 148, 168, 228}, lo=138, hi=228, span=90 */
    ft9201_apply_fpn_and_stretch(img, bg, 4, true);
    assert(img[0] == 0);
    assert(img[3] == 255);
    assert(img[1] > 0 && img[1] < img[2]);
}

static void test_pgm_roundtrip(void)
{
    const char *path = "unit_test_tmp.pgm";
    uint8_t pixels[4 * 3];
    for (size_t i = 0; i < sizeof(pixels); i++)
        pixels[i] = (uint8_t)(i * 20);

    assert(ft9201_write_pgm(path, pixels, 4, 3) == 0);

    FILE *fp = fopen(path, "rb");
    assert(fp != NULL);
    char hdr[32] = {0};
    assert(fread(hdr, 1, 11, fp) == 11);
    assert(memcmp(hdr, "P5\n4 3\n255\n", 11) == 0);

    uint8_t readback[12] = {0};
    assert(fread(readback, 1, 12, fp) == 12);
    assert(memcmp(readback, pixels, 12) == 0);
    fclose(fp);
    unlink(path);
}

static void test_9368_chip_id_parser(void)
{
    static const uint8_t real_dump[32] = {
        0x00, 0x00, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x5f, 0x21, 0x07, 0x00, 0x20,
        0x20, 0x10, 0x19, 0x93, 0x68, 0x0d, 0xaa, 0x40,
        0x50, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    };
    uint8_t w = 0, h = 0;
    assert(ft9201_parse_9368_id(real_dump, &w, &h));
    assert(w == 64 && h == 80);

    uint8_t bad[32] = {0};
    assert(!ft9201_parse_9368_id(bad, &w, &h));
}

int main(void)
{
    test_firmware_selection();
    test_center_crop();
    test_fpn_and_stretch();
    test_pgm_roundtrip();
    test_9368_chip_id_parser();
    printf("ft9201 unit tests: ALL 5 SUITES PASSED\n");
    return 0;
}
