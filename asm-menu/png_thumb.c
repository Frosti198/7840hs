#include <png.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int asm_menu_main(int argc, char** argv, char** envp);

int main(int argc, char** argv, char** envp) {
    return asm_menu_main(argc, argv, envp);
}

#define MAX_CACHE 256
#define THUMB_MAX 48

struct ThumbEntry {
    int loaded; // 0 = not tried, 1 = ok, -1 = failed
    int w, h;
    uint32_t pixels[THUMB_MAX * THUMB_MAX]; // premultiplied ARGB8888
};

static struct ThumbEntry g_cache[MAX_CACHE];

static void load_thumb(struct ThumbEntry* ent, const char* path, int box_sz) {
    ent->loaded = -1;
    if (!path || !path[0]) return;
    if (box_sz > THUMB_MAX) box_sz = THUMB_MAX;

    FILE* fp = fopen(path, "rb");
    if (!fp) return;

    uint8_t sig[8];
    if (fread(sig, 1, 8, fp) != 8 || png_sig_cmp(sig, 0, 8) != 0) {
        fclose(fp);
        return;
    }

    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
    if (!png) { fclose(fp); return; }
    png_infop info = png_create_info_struct(png);
    if (!info) { png_destroy_read_struct(&png, NULL, NULL); fclose(fp); return; }

    png_bytep* rows = NULL;
    uint8_t* raw = NULL;

    if (setjmp(png_jmpbuf(png))) {
        free(rows);
        free(raw);
        png_destroy_read_struct(&png, &info, NULL);
        fclose(fp);
        return;
    }

    png_init_io(png, fp);
    png_set_sig_bytes(png, 8);
    png_read_info(png, info);

    png_uint_32 src_w = png_get_image_width(png, info);
    png_uint_32 src_h = png_get_image_height(png, info);
    int color_type = png_get_color_type(png, info);
    int bit_depth  = png_get_bit_depth(png, info);

    if (src_w == 0 || src_h == 0 || src_w > 8192 || src_h > 8192) {
        png_destroy_read_struct(&png, &info, NULL);
        fclose(fp);
        return;
    }

    if (bit_depth == 16) png_set_strip_16(png);
    if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png);
    if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
    if (color_type == PNG_COLOR_TYPE_RGB || color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_PALETTE)
        png_set_filler(png, 0xFF, PNG_FILLER_AFTER);
    if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA)
        png_set_gray_to_rgb(png);
    png_read_update_info(png, info);

    raw = (uint8_t*)malloc((size_t)src_w * src_h * 4);
    rows = (png_bytep*)malloc((size_t)src_h * sizeof(png_bytep));
    if (!raw || !rows) {
        free(rows); free(raw);
        png_destroy_read_struct(&png, &info, NULL);
        fclose(fp);
        return;
    }
    for (png_uint_32 y = 0; y < src_h; ++y) rows[y] = raw + (size_t)y * src_w * 4;
    png_read_image(png, rows);

    png_destroy_read_struct(&png, &info, NULL);
    fclose(fp);
    free(rows);

    // Aspect-preserving box-filter downscale into box_sz x box_sz
    int tw, th;
    if (src_w >= src_h) {
        tw = box_sz;
        th = (int)((uint64_t)src_h * box_sz / src_w);
        if (th < 1) th = 1;
    } else {
        th = box_sz;
        tw = (int)((uint64_t)src_w * box_sz / src_h);
        if (tw < 1) tw = 1;
    }
    ent->w = tw;
    ent->h = th;

    for (int dy = 0; dy < th; ++dy) {
        uint32_t sy0 = (uint32_t)((uint64_t)dy * src_h / th);
        uint32_t sy1 = (uint32_t)((uint64_t)(dy + 1) * src_h / th);
        if (sy1 <= sy0) sy1 = sy0 + 1;
        if (sy1 > src_h) sy1 = src_h;
        // Sample up to 8x8 points per destination pixel for fast, smooth downscaling
        uint32_t step_y = (sy1 - sy0 > 8) ? (sy1 - sy0) / 8 : 1;

        for (int dx = 0; dx < tw; ++dx) {
            uint32_t sx0 = (uint32_t)((uint64_t)dx * src_w / tw);
            uint32_t sx1 = (uint32_t)((uint64_t)(dx + 1) * src_w / tw);
            if (sx1 <= sx0) sx1 = sx0 + 1;
            if (sx1 > src_w) sx1 = src_w;
            uint32_t step_x = (sx1 - sx0 > 8) ? (sx1 - sx0) / 8 : 1;

            uint32_t sr = 0, sg = 0, sb = 0, sa = 0, cnt = 0;
            for (uint32_t sy = sy0; sy < sy1; sy += step_y) {
                const uint8_t* p = raw + (size_t)sy * src_w * 4;
                for (uint32_t sx = sx0; sx < sx1; sx += step_x) {
                    const uint8_t* q = p + sx * 4;
                    sr += q[0]; sg += q[1]; sb += q[2]; sa += q[3];
                    ++cnt;
                }
            }
            if (cnt == 0) cnt = 1;
            uint32_t r = sr / cnt, g = sg / cnt, b = sb / cnt, a = sa / cnt;
            // Premultiply alpha for Wayland ARGB8888
            r = (r * a + 128) >> 8;
            g = (g * a + 128) >> 8;
            b = (b * a + 128) >> 8;
            ent->pixels[dy * tw + dx] = (a << 24) | (r << 16) | (g << 8) | b;
        }
    }

    free(raw);
    ent->loaded = 1;
}

// Large live preview cache (for currently selected PNG item)
static int g_prev_idx = -1;
static int g_prev_w = 0, g_prev_h = 0;
static uint32_t* g_prev_px = NULL;

void draw_png_preview(uint32_t* fb, int win_w, int win_h, int dst_x, int dst_y,
                      int box_w, int box_h, const char* path, int item_idx) {
    if (!path || !path[0] || box_w <= 0 || box_h <= 0) return;

    if (g_prev_idx != item_idx) {
        free(g_prev_px);
        g_prev_px = NULL;
        g_prev_idx = item_idx;
        g_prev_w = g_prev_h = 0;

        FILE* fp = fopen(path, "rb");
        if (!fp) return;
        uint8_t sig[8];
        if (fread(sig, 1, 8, fp) != 8 || png_sig_cmp(sig, 0, 8) != 0) {
            fclose(fp);
            return;
        }
        png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
        if (!png) { fclose(fp); return; }
        png_infop info = png_create_info_struct(png);
        if (!info) { png_destroy_read_struct(&png, NULL, NULL); fclose(fp); return; }

        png_bytep* rows = NULL;
        uint8_t* raw = NULL;
        if (setjmp(png_jmpbuf(png))) {
            free(rows); free(raw);
            png_destroy_read_struct(&png, &info, NULL);
            fclose(fp);
            return;
        }
        png_init_io(png, fp);
        png_set_sig_bytes(png, 8);
        png_read_info(png, info);

        png_uint_32 sw = png_get_image_width(png, info);
        png_uint_32 sh = png_get_image_height(png, info);
        int ct = png_get_color_type(png, info);
        int bd = png_get_bit_depth(png, info);
        if (sw == 0 || sh == 0 || sw > 8192 || sh > 8192) {
            png_destroy_read_struct(&png, &info, NULL);
            fclose(fp);
            return;
        }
        if (bd == 16) png_set_strip_16(png);
        if (ct == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
        if (ct == PNG_COLOR_TYPE_GRAY && bd < 8) png_set_expand_gray_1_2_4_to_8(png);
        if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
        if (ct == PNG_COLOR_TYPE_RGB || ct == PNG_COLOR_TYPE_GRAY || ct == PNG_COLOR_TYPE_PALETTE)
            png_set_filler(png, 0xFF, PNG_FILLER_AFTER);
        if (ct == PNG_COLOR_TYPE_GRAY || ct == PNG_COLOR_TYPE_GRAY_ALPHA)
            png_set_gray_to_rgb(png);
        png_read_update_info(png, info);

        raw = (uint8_t*)malloc((size_t)sw * sh * 4);
        rows = (png_bytep*)malloc((size_t)sh * sizeof(png_bytep));
        if (!raw || !rows) {
            free(rows); free(raw);
            png_destroy_read_struct(&png, &info, NULL);
            fclose(fp);
            return;
        }
        for (png_uint_32 y = 0; y < sh; ++y) rows[y] = raw + (size_t)y * sw * 4;
        png_read_image(png, rows);
        png_destroy_read_struct(&png, &info, NULL);
        fclose(fp);
        free(rows);

        // Aspect-preserving fit inside box_w x box_h
        int tw = box_w;
        int th = (int)((uint64_t)sh * box_w / sw);
        if (th > box_h) {
            th = box_h;
            tw = (int)((uint64_t)sw * box_h / sh);
        }
        if (tw < 1) tw = 1;
        if (th < 1) th = 1;

        g_prev_px = (uint32_t*)malloc((size_t)tw * th * 4);
        if (!g_prev_px) { free(raw); return; }
        g_prev_w = tw;
        g_prev_h = th;

        for (int dy = 0; dy < th; ++dy) {
            uint32_t sy0 = (uint32_t)((uint64_t)dy * sh / th);
            uint32_t sy1 = (uint32_t)((uint64_t)(dy + 1) * sh / th);
            if (sy1 <= sy0) sy1 = sy0 + 1;
            if (sy1 > sh) sy1 = sh;
            uint32_t step_y = (sy1 - sy0 > 4) ? (sy1 - sy0) / 4 : 1;

            for (int dx = 0; dx < tw; ++dx) {
                uint32_t sx0 = (uint32_t)((uint64_t)dx * sw / tw);
                uint32_t sx1 = (uint32_t)((uint64_t)(dx + 1) * sw / tw);
                if (sx1 <= sx0) sx1 = sx0 + 1;
                if (sx1 > sw) sx1 = sw;
                uint32_t step_x = (sx1 - sx0 > 4) ? (sx1 - sx0) / 4 : 1;

                uint32_t sr = 0, sg = 0, sb = 0, sa = 0, cnt = 0;
                for (uint32_t sy = sy0; sy < sy1; sy += step_y) {
                    const uint8_t* p = raw + (size_t)sy * sw * 4;
                    for (uint32_t sx = sx0; sx < sx1; sx += step_x) {
                        const uint8_t* q = p + sx * 4;
                        sr += q[0]; sg += q[1]; sb += q[2]; sa += q[3];
                        ++cnt;
                    }
                }
                if (!cnt) cnt = 1;
                uint32_t r = sr / cnt, g = sg / cnt, b = sb / cnt, a = sa / cnt;
                r = (r * a + 128) >> 8;
                g = (g * a + 128) >> 8;
                b = (b * a + 128) >> 8;
                g_prev_px[dy * tw + dx] = (a << 24) | (r << 16) | (g << 8) | b;
            }
        }
        free(raw);
    }

    if (!g_prev_px || g_prev_w <= 0 || g_prev_h <= 0) return;
    int ox = dst_x + (box_w - g_prev_w) / 2;
    int oy = dst_y + (box_h - g_prev_h) / 2;

    for (int y = 0; y < g_prev_h; ++y) {
        int py = oy + y;
        if (py < 0 || py >= win_h) continue;
        uint32_t* row = fb + (size_t)py * win_w + ox;
        const uint32_t* src = g_prev_px + y * g_prev_w;
        for (int x = 0; x < g_prev_w; ++x) {
            int px = ox + x;
            if (px < 0 || px >= win_w) continue;
            uint32_t sp = src[x];
            uint32_t sa = sp >> 24;
            if (sa == 0) continue;
            if (sa == 255) {
                row[x] = sp;
            } else {
                uint32_t dp = row[x];
                uint32_t inv = 255 - sa;
                uint32_t oa  = sa + (((dp >> 24) * inv + 128) >> 8);
                uint32_t or_ = ((sp >> 16) & 0xFF) + ((((dp >> 16) & 0xFF) * inv + 128) >> 8);
                uint32_t og  = ((sp >> 8)  & 0xFF) + ((((dp >> 8)  & 0xFF) * inv + 128) >> 8);
                uint32_t ob  = (sp & 0xFF)         + (((dp & 0xFF)         * inv + 128) >> 8);
                if (oa > 255) oa = 255;
                if (or_ > 255) or_ = 255;
                if (og > 255) og = 255;
                if (ob > 255) ob = 255;
                row[x] = (oa << 24) | (or_ << 16) | (og << 8) | ob;
            }
        }
    }
}

// Called from asm_menu.asm:
// rdi=fb, esi=win_w, edx=win_h, ecx=dst_x, r8d=dst_y, r9d=box_sz, [rsp+8]=path, [rsp+16]=item_idx
void draw_png_thumb(uint32_t* fb, int win_w, int win_h, int dst_x, int dst_y,
                    int box_sz, const char* path, int item_idx) {
    if (item_idx < 0 || item_idx >= MAX_CACHE) return;
    struct ThumbEntry* ent = &g_cache[item_idx];
    if (ent->loaded == 0) {
        load_thumb(ent, path, box_sz);
    }
    if (ent->loaded != 1) return;

    int ox = dst_x + (box_sz - ent->w) / 2;
    int oy = dst_y + (box_sz - ent->h) / 2;

    for (int y = 0; y < ent->h; ++y) {
        int py = oy + y;
        if (py < 0 || py >= win_h) continue;
        uint32_t* row = fb + (size_t)py * win_w + ox;
        const uint32_t* src = ent->pixels + y * ent->w;
        for (int x = 0; x < ent->w; ++x) {
            int px = ox + x;
            if (px < 0 || px >= win_w) continue;
            uint32_t sp = src[x];
            uint32_t sa = sp >> 24;
            if (sa == 0) continue;
            if (sa == 255) {
                row[x] = sp;
            } else {
                uint32_t dp = row[x];
                uint32_t inv = 255 - sa;
                uint32_t oa = sa + (((dp >> 24) * inv + 128) >> 8);
                uint32_t or_ = ((sp >> 16) & 0xFF) + ((((dp >> 16) & 0xFF) * inv + 128) >> 8);
                uint32_t og  = ((sp >> 8)  & 0xFF) + ((((dp >> 8)  & 0xFF) * inv + 128) >> 8);
                uint32_t ob  = (sp & 0xFF)         + (((dp & 0xFF)         * inv + 128) >> 8);
                if (oa > 255) oa = 255;
                if (or_ > 255) or_ = 255;
                if (og > 255) og = 255;
                if (ob > 255) ob = 255;
                row[x] = (oa << 24) | (or_ << 16) | (og << 8) | ob;
            }
        }
    }
}
