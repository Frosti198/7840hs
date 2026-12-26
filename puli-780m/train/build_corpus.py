#!/usr/bin/env python3
"""Build a genuinely balanced RU (45%) + Code (30%) + EN/ATEM (25%) corpus
and balanced 24,576-token shortlist for PuliEagleV2 offline distillation."""

import argparse
import json
import os
import random
import struct
import urllib.request

SYSTEM_HDR = (
    "<|begin_of_text|><|start|>system<|message|>"
    "You are a helpful AI assistant and expert software engineer. "
    "Reasoning strength: low.<|eot|>"
)

ATEM_TOOLS_TEMPLATES = [
    (
        "Check disk usage and running GPU processes on my Linux laptop.",
        "User wants disk usage and GPU processes. Use bash tool.",
        "bash",
        '<atem:function_calls><atem:invoke name="bash"><atem:parameter name="command">df -h / /mnt/games &amp;&amp; ps aux | head -n 20</atem:parameter></atem:invoke></atem:function_calls>',
        "Файловая система / занята на 77% (68G свободно), /mnt/games на 71% (56G свободно).",
        "На диске `/` свободно 68 GiB (77% занято), на `/mnt/games` свободно 56 GiB (71% занято).",
    ),
    (
        "Найди все упоминания k_gemv_ternary_sdot4 в проекте puli-780m.",
        "Need to grep for k_gemv_ternary_sdot4 in puli-780m/src.",
        "grep",
        '<atem:function_calls><atem:invoke name="grep"><atem:parameter name="pattern">k_gemv_ternary_sdot4</atem:parameter><atem:parameter name="path">puli-780m/src</atem:parameter></atem:invoke></atem:function_calls>',
        "kernels_puli.hip:880:__global__ void k_gemv_ternary_sdot4(",
        "Кернел `k_gemv_ternary_sdot4` объявлен в `puli-780m/src/kernels_puli.hip:880`.",
    ),
    (
        "Read Makefile and build puli-780m with make -j16.",
        "Let's read Makefile first, then run make.",
        "read",
        '<atem:function_calls><atem:invoke name="read"><atem:parameter name="filePath">puli-780m/Makefile</atem:parameter></atem:invoke></atem:function_calls>',
        "CXX := /opt/rocm/bin/hipcc\nCXXFLAGS := --offload-arch=gfx1103 -O3 -std=c++20",
        "Собрал `puli-780m` через `hipcc --offload-arch=gfx1103 -O3`, 0 предупреждений.",
    ),
    (
        "Объясни коротко разницу между FP16 и INT8 KV-кэшем в LLM.",
        "User asks in Russian about FP16 vs INT8 KV cache. Keep concise and technical.",
        None, None, None,
        "INT8 KV-кэш квантует векторы K и V с по-головым FP16 масштабом, уменьшая объём VRAM почти вдвое (32K контекст в 845 MiB вместо 1.69 GiB) и снижая трафик памяти практически без потери качества.",
    ),
    (
        "Напиши реализацию потокобезопасного кольцевого буфера на C++20.",
        "Provide a clean C++20 ring buffer with std::array and std::mutex.",
        None, None, None,
        "```cpp\n#include <array>\n#include <mutex>\n#include <optional>\n\ntemplate <typename T, std::size_t N>\nclass RingBuffer {\n    std::array<T, N> buf_{};\n    std::size_t head_ = 0, tail_ = 0, count_ = 0;\n    std::mutex mtx_;\npublic:\n    bool push(T val) {\n        std::lock_guard<std::mutex> lk(mtx_);\n        if (count_ == N) return false;\n        buf_[tail_] = std::move(val);\n        tail_ = (tail_ + 1) % N;\n        ++count_;\n        return true;\n    }\n    std::optional<T> pop() {\n        std::lock_guard<std::mutex> lk(mtx_);\n        if (count_ == 0) return std::nullopt;\n        T val = std::move(buf_[head_]);\n        head_ = (head_ + 1) % N;\n        --count_;\n        return val;\n    }\n};\n```",
    ),
    (
        "Напиши Python-скрипт для быстрого подсчёта размера поддиректорий.",
        "Simple Python script using os.scandir and sorting.",
        None, None, None,
        "```python\nimport os, sys\n\ndef dir_size(path: str) -> int:\n    total = 0\n    for root, _, files in os.walk(path):\n        for f in files:\n            try:\n                total += os.path.getsize(os.path.join(root, f))\n            except OSError:\n                pass\n    return total\n\nbase = sys.argv[1] if len(sys.argv) > 1 else '.'\nentries = [(dir_size(e.path), e.name) for e in os.scandir(base) if e.is_dir()]\nfor sz, name in sorted(entries, reverse=True)[:15]:\n    print(f'{sz / (1024**2):8.1f} MiB  {name}')\n```",
    ),
]


def fetch_saiga_dialogues(n_ru: int = 180, n_en: int = 80):
    """Fetch clean Opus-scored Russian & English dialogues from IlyaGusev/saiga_scored."""
    ru_list, en_list = [], []
    offset = 0
    while (len(ru_list) < n_ru or len(en_list) < n_en) and offset < 1200:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=IlyaGusev/saiga_scored&config=default&split=train&offset={offset}&length=100"
        )
        try:
            with urllib.request.urlopen(url, timeout=15) as r:
                data = json.loads(r.read())
        except Exception as e:
            print(f"Warning: saiga fetch offset={offset} failed: {e}")
            break
        rows = data.get("rows", [])
        if not rows:
            break
        for item in rows:
            row = item["row"]
            if row.get("is_bad_by_regex"):
                continue
            if (row.get("opus_score") or 0) < 7:
                continue
            msgs = row.get("messages") or []
            if len(msgs) < 2:
                continue
            lang = row.get("language", "")
            # Format into Puli 1.5 ATEM chat template
            s = SYSTEM_HDR
            valid = False
            for m in msgs[:4]:
                role = m.get("role", "")
                content = (m.get("content") or "").strip()
                if not content or len(content) > 2200:
                    continue
                if role == "user":
                    s += f"<|start|>user<|message|>{content}<|eot|>"
                elif role in ("bot", "assistant"):
                    s += "<|start|>assistant to=self<|message|>Formulating a clear and accurate answer.<|eom|>"
                    s += f"<|start|>assistant to=user<|message|>{content}<|eot|>"
                    valid = True
            if not valid:
                continue
            if lang == "Russian" and len(ru_list) < n_ru:
                ru_list.append(s)
            elif lang == "English" and len(en_list) < n_en:
                en_list.append(s)
        offset += 100
    print(f"Fetched {len(ru_list)} Russian + {len(en_list)} English dialogues from saiga_scored")
    return ru_list, en_list


def format_code_turn(rel_path: str, snippet: str, lang: str) -> str:
    prompts = [
        f"Напиши реализацию модуля `{rel_path}` ({lang}).",
        f"Implement the core logic of `{rel_path}` in {lang}.",
        f"Покажи чистый рабочий код для `{rel_path}` на {lang}.",
    ]
    p = random.choice(prompts)
    return (
        SYSTEM_HDR
        + f"<|start|>user<|message|>{p}<|eot|>"
        + f"<|start|>assistant to=self<|message|>Implementing `{rel_path}` in {lang}.<|eom|>"
        + f"<|start|>assistant to=user<|message|>```{lang}\n{snippet}\n```<|eot|>"
    )


def format_atem_turn(t) -> str:
    user_q, thought, tool_name, tool_xml, tool_out, answer = t
    s = SYSTEM_HDR + f"<|start|>user<|message|>{user_q}<|eot|>"
    s += f"<|start|>assistant to=self<|message|>{thought}<|eom|>"
    if tool_name:
        s += f"<|start|>assistant to={tool_name}<|message|>{tool_xml}<|eot|>"
        s += f'<|start|>tool {tool_name}<|message|><tool_output name="{tool_name}">{tool_out}</tool_output><|eot|>'
        s += "<|start|>assistant to=self<|message|>Got tool output, formulate final concise answer.<|eom|>"
    s += f"<|start|>assistant to=user<|message|>{answer}<|eot|>"
    return s


def build_balanced_shortlist(tokenizer_json: str, teacher_bin: str, out_shortlist: str, short_vocab: int = 24576):
    """Build balanced 24,576-token shortlist:
    1. All ATEM special tokens
    2. 100% of unique tokens appearing in teacher_bin (tok_id + topk_ids)
    3. Fill remaining slots with top BPE-frequency Russian + English + Code tokens from tokenizer.json!
    """
    import numpy as np

    with open(teacher_bin, "rb") as f:
        magic, hdim, topk, ntok, slen = struct.unpack("<8sIIII", f.read(24))
    assert magic == b"PULITEA1", f"Bad magic: {magic}"
    rec = np.dtype([
        ("tok_id", "<i4"),
        ("topk_ids", "<i4", (topk,)),
        ("topk_logits", "<f2", (topk,)),
        ("h_scale", "<f2"),
        ("pad", "<u2"),
        ("h_i8", "i1", (hdim,)),
    ])
    mm = np.memmap(teacher_bin, dtype=rec, mode="r", offset=24, shape=(ntok,))
    full_vocab = 202048
    counts = np.zeros(full_vocab, dtype=np.int64)
    np.add.at(counts, np.clip(mm["tok_id"], 0, full_vocab - 1), 10)
    np.add.at(counts, np.clip(mm["topk_ids"][:, 0], 0, full_vocab - 1), 15)
    for k in range(1, topk):
        np.add.at(counts, np.clip(mm["topk_ids"][:, k], 0, full_vocab - 1), 2)

    must_keep = [200000, 200001, 200007, 200008, 200022, 200023, 140680, 328, 41, 1556, 2540]
    for t in must_keep:
        counts[t] = 10**12

    seen_ids = np.where(counts > 0)[0]
    print(f"Unique tokens seen in teacher_bin: {len(seen_ids):,}")

    # GPT-2 byte-level table to identify Cyrillic tokens in tokenizer.json
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    u2b = {chr(c): b for b, c in zip(bs, cs)}

    def is_cyrillic_tok(tok_str: str) -> bool:
        try:
            raw = bytes(u2b[ch] for ch in tok_str if ch in u2b)
            dec = raw.decode("utf-8", errors="ignore")
            return any("\u0400" <= ch <= "\u04ff" for ch in dec)
        except Exception:
            return False

    tk = json.load(open(tokenizer_json, "r", encoding="utf-8"))
    vocab = tk["model"]["vocab"]
    # Lower token IDs in BPE = higher base corpus frequency!
    # Boost top Russian tokens & top general tokens that weren't in the 65K sample
    cyr_ids = []
    for tok_str, tid in vocab.items():
        if tid < 200000 and is_cyrillic_tok(tok_str):
            cyr_ids.append(tid)
    cyr_ids.sort()
    print(f"Total Cyrillic BPE tokens in tokenizer.json: {len(cyr_ids):,}")

    # Start with seen tokens ordered by frequency, then add top Cyrillic & general BPE tokens
    selected = []
    used = set()

    def add_id(tid: int):
        if tid not in used and 0 <= tid < full_vocab and len(selected) < short_vocab:
            used.add(tid)
            selected.append(tid)

    # First: reserve slot 0 for token 0
    add_id(0)
    for t in must_keep:
        add_id(t)
    # Next: all seen tokens from teacher_bin ordered by descending count
    seen_sorted = seen_ids[np.argsort(-counts[seen_ids])]
    for tid in seen_sorted:
        add_id(int(tid))
    # Next: interleave top Cyrillic BPE tokens (up to 6,000 extra) and top general/code BPE tokens (lower IDs)
    ci, gi = 0, 1
    while len(selected) < short_vocab:
        if ci < len(cyr_ids):
            add_id(cyr_ids[ci])
            ci += 1
        if len(selected) < short_vocab and gi < 200000:
            add_id(gi)
            gi += 1
        if ci >= len(cyr_ids) and gi >= 200000:
            break

    arr = np.array(selected, dtype="<i4")
    assert len(arr) == short_vocab
    # Check teacher top-1 coverage
    f2s = np.zeros(full_vocab, dtype=np.int32)
    f2s[arr] = np.arange(short_vocab, dtype=np.int32)
    cov_tok = (f2s[np.clip(mm["tok_id"], 0, full_vocab - 1)] > 0).mean() * 100.0
    cov_top1 = (f2s[np.clip(mm["topk_ids"][:, 0], 0, full_vocab - 1)] > 0).mean() * 100.0
    with open(out_shortlist, "wb") as f:
        f.write(arr.tobytes())
    print(f"Wrote shortlist {short_vocab} -> {out_shortlist} | tok_cov={cov_tok:.2f}% | top1_cov={cov_top1:.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", default="/home/erolox/Проекты/7840hs")
    ap.add_argument("--out", default="/mnt/games/puli-eagle/corpus_v2.txt")
    ap.add_argument("--target-chars", type=int, default=320000, help="~85K-100K tokens (~3.5 chars/tok with RU)")
    ap.add_argument("--make-shortlist", action="store_true", help="Build shortlist_24k.bin from exported teacher_bin")
    ap.add_argument("--teacher-bin", default="/mnt/games/puli-eagle/teacher_v2.bin")
    ap.add_argument("--tokenizer-json", default="/home/erolox/models/Loyal-Puli-1.5-30B/tokenizer.json")
    ap.add_argument("--out-shortlist", default="/mnt/games/puli-eagle/shortlist_24k.bin")
    ap.add_argument("--short-vocab", type=int, default=24576)
    args = ap.parse_args()

    if args.make_shortlist:
        build_balanced_shortlist(args.tokenizer_json, args.teacher_bin, args.out_shortlist, args.short_vocab)
        return

    random.seed(123)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    ru_dlgs, en_dlgs = fetch_saiga_dialogues(n_ru=180, n_en=75)

    exts = {
        ".cpp": "cpp", ".hpp": "cpp", ".hip": "cpp", ".c": "c", ".h": "c",
        ".py": "python", ".rs": "rust", ".sh": "bash",
    }
    code_dlgs = []
    for root, dirs, files in os.walk(args.src_root):
        dirs[:] = [d for d in dirs if d not in (".git", "build", "target", "node_modules", "__pycache__")]
        for fn in sorted(files):
            ext = os.path.splitext(fn)[1]
            if ext not in exts:
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, args.src_root)
            try:
                with open(full, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
            except OSError:
                continue
            if len(text) < 250:
                continue
            for off in range(0, len(text), 1400):
                seg = text[off : off + 1100].strip()
                if len(seg) >= 250:
                    code_dlgs.append(format_code_turn(rel, seg, exts[ext]))

    random.shuffle(code_dlgs)
    atem_dlgs = [format_atem_turn(t) for t in ATEM_TOOLS_TEMPLATES] * 4

    # Enforce balanced character budgets: 45% Russian, 30% Code, 25% English + ATEM
    def take_budget(items, char_budget):
        out, tot = [], 0
        for s in items:
            out.append(s)
            tot += len(s) + 1
            if tot >= char_budget:
                break
        return out, tot

    ru_pick, ru_c = take_budget(ru_dlgs, int(args.target_chars * 0.45))
    code_pick, code_c = take_budget(code_dlgs, int(args.target_chars * 0.30))
    en_pick, en_c = take_budget(atem_dlgs + en_dlgs, int(args.target_chars * 0.25))

    all_dlgs = ru_pick + code_pick + en_pick
    random.shuffle(all_dlgs)
    text_out = "\n".join(all_dlgs)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text_out)

    cyr = sum(1 for ch in text_out if "\u0400" <= ch <= "\u04ff")
    print(
        f"Wrote {len(all_dlgs)} balanced dialogues ({len(text_out):,} chars: "
        f"RU={ru_c:,}, CODE={code_c:,}, EN+ATEM={en_c:,} | Cyrillic={100.0 * cyr / max(1, len(text_out)):.1f}%) -> {args.out}"
    )


if __name__ == "__main__":
    main()
