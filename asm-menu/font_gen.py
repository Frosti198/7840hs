#!/usr/bin/env python3
"""Rasterize smooth 8-bit anti-aliased JetBrains Mono NL Medium (10x20) ASCII + Cyrillic into NASM inc."""
import sys
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/usr/share/fonts/TTF/JetBrainsMonoNL-Medium.ttf"
OUT_PATH = sys.argv[1] if len(sys.argv) > 1 else "font_data.inc"

CELL_W = 10
CELL_H = 20
FONT_SIZE = 15

font = ImageFont.truetype(FONT_PATH, FONT_SIZE)

# 0..94   : ASCII 0x20..0x7E
# 95..126 : Cyrillic U+0410..U+042F (А..Я)
# 127..158: Cyrillic U+0430..U+044F (а..я)
# 159     : U+0401 (Ё)
# 160     : U+0451 (ё)
codepoints = (
    list(range(0x20, 0x7F))
    + list(range(0x0410, 0x0430))
    + list(range(0x0430, 0x0450))
    + [0x0401, 0x0451]
)

with open(OUT_PATH, "w") as out:
    out.write(f"; Auto-generated {CELL_W}x{CELL_H} 8-bit AA JetBrains Mono NL Medium ({len(codepoints)} glyphs)\n")
    out.write(f"%define GLYPH_W {CELL_W}\n")
    out.write(f"%define GLYPH_H {CELL_H}\n")
    out.write(f"%define GLYPH_BYTES {CELL_W * CELL_H}\n")
    out.write("font_aa:\n")
    for idx, cp in enumerate(codepoints):
        ch = chr(cp)
        img = Image.new("L", (CELL_W, CELL_H), 0)
        draw = ImageDraw.Draw(img)
        # Render with consistent baseline (ascent ~15px)
        draw.text((0, 2), ch, fill=255, font=font)
        px = list(img.getdata())
        # Emit 20 rows of 10 bytes each
        out.write(f"    ; idx={idx} U+{cp:04X}\n")
        for r in range(CELL_H):
            row_vals = px[r * CELL_W : (r + 1) * CELL_W]
            out.write("    db " + ",".join(f"{v}" for v in row_vals) + "\n")

print(f"Generated {OUT_PATH}: {len(codepoints)} AA glyphs ({len(codepoints)*CELL_W*CELL_H} bytes)")
