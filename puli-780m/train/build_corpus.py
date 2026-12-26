#!/usr/bin/env python3
"""Build a balanced Puli 1.5 ATEM training corpus (code + Russian/English + ATEM tool calls)
for offline teacher-tap distillation of PuliMiniEagle on Google Colab Free T4."""

import argparse
import glob
import os
import random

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
        None,
        None,
        None,
        "INT8 KV-кэш квантует векторы K и V с поблочным или по-головым FP16 масштабом, уменьшая объём VRAM почти вдвое (например, 32K контекст в 845 MiB вместо 1.69 GiB) и снижая трафик памяти при длинном контексте практически без потери качества.",
    ),
    (
        "Write a thread-safe C++20 ring buffer template with push and pop.",
        "Provide a clean, lock-based or atomic C++20 ring buffer with fixed capacity.",
        None,
        None,
        None,
        "```cpp\n#include <array>\n#include <mutex>\n#include <optional>\n\ntemplate <typename T, std::size_t N>\nclass RingBuffer {\n    std::array<T, N> buf_{};\n    std::size_t head_ = 0, tail_ = 0, count_ = 0;\n    std::mutex mtx_;\npublic:\n    bool push(T val) {\n        std::lock_guard<std::mutex> lk(mtx_);\n        if (count_ == N) return false;\n        buf_[tail_] = std::move(val);\n        tail_ = (tail_ + 1) % N;\n        ++count_;\n        return true;\n    }\n    std::optional<T> pop() {\n        std::lock_guard<std::mutex> lk(mtx_);\n        if (count_ == 0) return std::nullopt;\n        T val = std::move(buf_[head_]);\n        head_ = (head_ + 1) % N;\n        --count_;\n        return val;\n    }\n};\n```",
    ),
    (
        "Напиши Python-скрипт для быстрого подсчёта размера поддиректорий и сортировки по убыванию.",
        "Simple Python script using os.scandir and sorting.",
        None,
        None,
        None,
        "```python\nimport os, sys\n\ndef dir_size(path: str) -> int:\n    total = 0\n    for root, _, files in os.walk(path):\n        for f in files:\n            try:\n                total += os.path.getsize(os.path.join(root, f))\n            except OSError:\n                pass\n    return total\n\nbase = sys.argv[1] if len(sys.argv) > 1 else '.'\nentries = [(dir_size(e.path), e.name) for e in os.scandir(base) if e.is_dir()]\nfor sz, name in sorted(entries, reverse=True)[:15]:\n    print(f'{sz / (1024**2):8.1f} MiB  {name}')\n```",
    ),
]


def format_code_turn(rel_path: str, snippet: str, lang: str) -> str:
    prompts = [
        f"Review and explain this code from `{rel_path}`:\n```{lang}\n{snippet}\n```",
        f"Refactor or summarize `{rel_path}` concisely:\n```{lang}\n{snippet}\n```",
        f"Покажи и разбери код из `{rel_path}`:\n```{lang}\n{snippet}\n```",
    ]
    p = random.choice(prompts)
    return (
        SYSTEM_HDR
        + f"<|start|>user<|message|>{p}<|eot|>"
        + f"<|start|>assistant to=self<|message|>Analyzing `{rel_path}` ({len(snippet)} chars). Let's inspect key functions and structure.<|eom|>"
        + f"<|start|>assistant to=user<|message|>Here is the implementation from `{rel_path}`:\n```{lang}\n{snippet}\n```<|eot|>"
    )


def format_atem_turn(t) -> str:
    user_q, thought, tool_name, tool_xml, tool_out, answer = t
    s = SYSTEM_HDR + f"<|start|>user<|message|>{user_q}<|eot|>"
    s += f"<|start|>assistant to=self<|message|>{thought}<|eom|>"
    if tool_name:
        s += f"<|start|>assistant to={tool_name}<|message|>{tool_xml}<|eot|>"
        s += f'<|start|>tool {tool_name}<|message|><tool_output name="{tool_name}">{tool_out}</tool_output><|eot|>'
        s += f"<|start|>assistant to=self<|message|>Got tool output, formulate final concise answer.<|eom|>"
    s += f"<|start|>assistant to=user<|message|>{answer}<|eot|>"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", default="/home/erolox/Проекты/7840hs")
    ap.add_argument("--out", default="/mnt/games/puli-eagle/corpus.txt")
    ap.add_argument("--target-chars", type=int, default=600000, help="~150K tokens (~4 chars/tok)")
    args = ap.parse_args()

    random.seed(42)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    exts = {
        ".cpp": "cpp", ".hpp": "cpp", ".hip": "cpp", ".c": "c", ".h": "c",
        ".py": "python", ".rs": "rust", ".sh": "bash", ".asm": "nasm", ".md": "markdown",
    }
    chunks = []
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
            if len(text) < 200:
                continue
            # Slice into ~1200-char overlapping code windows
            step = 1100
            for off in range(0, len(text), step):
                seg = text[off : off + 1300].strip()
                if len(seg) >= 200:
                    chunks.append(format_code_turn(rel, seg, exts[ext]))

    # Mix in ATEM tool-calling and Russian/English dialogues
    for _ in range(12):
        for t in ATEM_TOOLS_TEMPLATES:
            chunks.append(format_atem_turn(t))

    random.shuffle(chunks)
    out_parts = []
    total = 0
    for c in chunks:
        out_parts.append(c)
        total += len(c) + 1
        if total >= args.target_chars:
            break

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(out_parts))

    print(f"Wrote {len(out_parts)} dialogues ({total:,} chars, ~{total//4:,} est. tokens) -> {args.out}")


if __name__ == "__main__":
    main()
