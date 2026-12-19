#!/usr/bin/env python3
"""Rasterize razor-sharp 2x HiDPI 8-bit AA JetBrains Mono NL Medium (18x36 = 9x18 logical @ scale=2)."""
import sys
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/usr/share/fonts/TTF/JetBrainsMonoNL-Medium.ttf"
OUT_PATH = sys.argv[1] if len(sys.argv) > 1 else "font_data.inc"

CELL_W = 18
CELL_H = 36
FONT_SIZE = 28

font = ImageFont.truetype(FONT_PATH, FONT_SIZE)

codepoints = (
    list(range(0x20, 0x7F))
    + list(range(0x0410, 0x0430))
    + list(range(0x0430, 0x0450))
    + [0x0401, 0x0451]
)

with open(OUT_PATH, "w") as out:
    out.write(f"; Auto-generated {CELL_W}x{CELL_H} 2x HiDPI 8-bit AA JetBrains Mono NL Medium ({len(codepoints)} glyphs)\n")
    out.write(f"%define GLYPH_W {CELL_W}\n")
    out.write(f"%define GLYPH_H {CELL_H}\n")
    out.write(f"%define GLYPH_BYTES {CELL_W * CELL_H}\n")
    out.write("font_aa:\n")
    for idx, cp in enumerate(codepoints):
        ch = chr(cp)
        img = Image.new("L", (CELL_W, CELL_H), 0)
        draw = ImageDraw.Draw(img)
        draw.text((0, 2), ch, fill=255, font=font)
        px = list(img.get_flattened_data()) if hasattr(img, "get_flattened_data") else list(img.getdata())
        out.write(f"    ; idx={idx} U+{cp:04X}\n")
        for r in range(CELL_H):
            row_vals = px[r * CELL_W : (r + 1) * CELL_W]
            out.write("    db " + ",".join(f"{v}" for v in row_vals) + "\n")

print(f"Generated {OUT_PATH}: {len(codepoints)} 2x HiDPI AA glyphs ({len(codepoints)*CELL_W*CELL_H} bytes)")
