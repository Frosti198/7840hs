#!/usr/bin/env python3
"""Extract 8x16 ASCII + Russian Cyrillic bitmap glyphs from cyr-sun16.psfu.gz into NASM inc."""
import gzip
import struct
import sys

FONT_PATH = "/usr/share/kbd/consolefonts/cyr-sun16.psfu.gz"
OUT_PATH = sys.argv[1] if len(sys.argv) > 1 else "font_data.inc"

with gzip.open(FONT_PATH, "rb") as f:
    data = f.read()

# Parse PSF1 or PSF2
glyphs = []
unicode_map = {}

if data[:2] == b"\x36\x04":
    # PSF1
    mode, charsize = data[2], data[3]
    num_glyphs = 512 if (mode & 1) else 256
    has_uni = bool(mode & 2)
    off = 4
    for i in range(num_glyphs):
        glyphs.append(data[off : off + charsize])
        off += charsize
    if has_uni:
        for i in range(num_glyphs):
            while off + 2 <= len(data):
                val = struct.unpack_from("<H", data, off)[0]
                off += 2
                if val == 0xFFFF:
                    break
                if val == 0xFFFE:
                    # skip sequence until 0xFFFF
                    while off + 2 <= len(data):
                        v2 = struct.unpack_from("<H", data, off)[0]
                        off += 2
                        if v2 == 0xFFFF:
                            break
                    break
                unicode_map.setdefault(val, i)
elif data[:4] == b"\x72\xb5\x4a\x86":
    # PSF2
    ver, hdr_size, flags, num_glyphs, bpg, height, width = struct.unpack_from("<7I", data, 4)
    off = hdr_size
    for i in range(num_glyphs):
        glyphs.append(data[off : off + bpg])
        off += bpg
    if flags & 1:
        for i in range(num_glyphs):
            end = data.find(b"\xff", off)
            if end == -1:
                break
            chunk = data[off:end]
            off = end + 1
            pos = 0
            while pos < len(chunk):
                if chunk[pos] == 0xFE:
                    break
                # decode UTF-8
                b0 = chunk[pos]
                if b0 < 0x80:
                    cp, step = b0, 1
                elif (b0 & 0xE0) == 0xC0:
                    cp = ((b0 & 0x1F) << 6) | (chunk[pos + 1] & 0x3F)
                    step = 2
                elif (b0 & 0xF0) == 0xE0:
                    cp = ((b0 & 0x0F) << 12) | ((chunk[pos + 1] & 0x3F) << 6) | (chunk[pos + 2] & 0x3F)
                    step = 3
                else:
                    step = 4
                    cp = 0
                if cp:
                    unicode_map.setdefault(cp, i)
                pos += step
else:
    raise RuntimeError("Unknown PSF font format")

# Build table:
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

missing = 0
with open(OUT_PATH, "w") as out:
    out.write("; Auto-generated 8x16 ASCII + Cyrillic bitmap font (161 glyphs x 16 bytes)\n")
    out.write("font_8x16:\n")
    for idx, cp in enumerate(codepoints):
        gi = unicode_map.get(cp)
        if gi is None:
            missing += 1
            g = bytes(16)
        else:
            g = glyphs[gi][:16]
            if len(g) < 16:
                g = g + bytes(16 - len(g))
        hex_bytes = ",".join(f"0x{b:02x}" for b in g)
        out.write(f"    db {hex_bytes} ; idx={idx} U+{cp:04X}\n")

print(f"Generated {OUT_PATH}: {len(codepoints)} glyphs ({len(codepoints)*16} bytes), missing={missing}")
