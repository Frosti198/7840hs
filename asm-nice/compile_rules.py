#!/usr/bin/env python3
"""Compile /etc/ananicy.d/ JSON rules into a compact binary FNV-1a hash table for asm-nice."""

import argparse
import json
import os
import struct
import sys
from pathlib import Path

MAGIC = b"ANIC"
VERSION = 1
NICE_UNSET = 127
ENTRY_STRUCT = struct.Struct("<Q16sbBBB4x")
HEADER_STRUCT = struct.Struct("<4sIII")

IOCLASS_MAP = {
    "none": 0,
    "realtime": 1,
    "rt": 1,
    "best-effort": 2,
    "be": 2,
    "idle": 3,
}


def fnv1a_64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h if h != 0 else 1


def iter_json_objects(path: Path):
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # Strip inline comment outside quotes if any? Ananicy rules use # lines.
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            yield obj


def parse_types(base_dir: Path) -> dict:
    types = {}
    for p in sorted(base_dir.glob("*.types")):
        for obj in iter_json_objects(p):
            tname = obj.get("type")
            if isinstance(tname, str) and tname:
                types[tname] = obj
    return types


def resolve_rule(obj: dict, types: dict):
    name = obj.get("name")
    if not isinstance(name, str) or not name:
        return None
    # Linux /proc/<pid>/comm is truncated to 15 bytes (TASK_COMM_LEN - 1)
    comm = name.encode("utf-8", errors="ignore")[:15]
    if not comm:
        return None

    merged = {}
    tname = obj.get("type")
    if isinstance(tname, str) and tname in types:
        merged.update(types[tname])
    merged.update(obj)

    nice = NICE_UNSET
    if "nice" in merged and merged["nice"] is not None:
        try:
            n = int(merged["nice"])
            nice = max(-20, min(19, n))
        except (TypeError, ValueError):
            pass

    ioclass = 0
    if "ioclass" in merged and isinstance(merged["ioclass"], str):
        ioclass = IOCLASS_MAP.get(merged["ioclass"].strip().lower(), 0)

    ionice = 0
    if "ionice" in merged and merged["ionice"] is not None:
        try:
            ionice = max(0, min(7, int(merged["ionice"])))
            if ioclass == 0:
                ioclass = 2  # best-effort if ionice given without ioclass
        except (TypeError, ValueError):
            pass
    elif ioclass in (1, 2):
        ionice = 4

    if nice == NICE_UNSET and ioclass == 0:
        return None

    return comm, nice, ioclass, ionice


def next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def build_table(base_dir: Path, out_path: Path):
    types = parse_types(base_dir)
    rules = {}
    exact_names = set()

    for p in sorted(base_dir.rglob("*.rules")):
        for obj in iter_json_objects(p):
            raw_name = obj.get("name", "")
            res = resolve_rule(obj, types)
            if res is None:
                continue
            comm, nice, ioclass, ionice = res
            is_exact = len(raw_name.encode("utf-8", errors="ignore")) <= 15
            # Don't let a truncated longer name overwrite an exact <=15-byte rule
            if comm in rules and comm in exact_names and not is_exact:
                continue
            rules[comm] = (nice, ioclass, ionice)
            if is_exact:
                exact_names.add(comm)

    count = len(rules)
    table_len = next_pow2(max(64, int(count * 1.6) + 1))
    mask = table_len - 1
    slots = [None] * table_len

    for comm, (nice, ioclass, ionice) in rules.items():
        h = fnv1a_64(comm)
        idx = h & mask
        while slots[idx] is not None:
            idx = (idx + 1) & mask
        slots[idx] = (h, comm, nice, ioclass, ionice)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(HEADER_STRUCT.pack(MAGIC, VERSION, mask, count))
        empty = b"\x00" * ENTRY_STRUCT.size
        for s in slots:
            if s is None:
                f.write(empty)
            else:
                h, comm, nice, ioclass, ionice = s
                comm_padded = comm.ljust(16, b"\x00")
                f.write(ENTRY_STRUCT.pack(h, comm_padded, nice, ioclass, ionice, len(comm)))

    total_bytes = HEADER_STRUCT.size + table_len * ENTRY_STRUCT.size
    print(
        f"asm-nice compile_rules: {len(types)} types, {count} rules -> "
        f"{table_len} slots ({total_bytes // 1024} KiB) written to {out_path}"
    )


def main():
    ap = argparse.ArgumentParser(description="Compile ananicy.d rules to asm-nice binary table")
    ap.add_argument("--input", default="/etc/ananicy.d", help="ananicy.d directory")
    ap.add_argument(
        "--output",
        default=os.path.expanduser("~/.config/asm-nice.bin"),
        help="Output binary hash table path",
    )
    args = ap.parse_args()
    base = Path(args.input)
    if not base.is_dir():
        print(f"error: input directory not found: {base}", file=sys.stderr)
        sys.exit(1)
    build_table(base, Path(args.output))


if __name__ == "__main__":
    main()
