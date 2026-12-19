#!/usr/bin/env python3
"""Verify 100% Phase 1 parity between metal-lm C++ loader/tokenizer and HuggingFace."""

import subprocess
import sys
from pathlib import Path
from safetensors import safe_open
from transformers import AutoTokenizer

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")
TEST_BIN = Path("build/release/metal_lm_phase1_tests")

TEST_STRINGS = [
    "",
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "I'm don't we've you're she'll he'd IT'S DON'T WE'RE",
    "Numbers: 0 1 42 123 1234567890 3.14159 -99.5 1,000,000",
    "Whitespace:   leading  and   trailing   ",
    "Newlines:\n\n\r\n   \n\t\tindented  \n",
    "Punctuation: !@#$%^&*()_+-=[]{}|;':\",./<>?~`",
    "Code:\ndef fib(n: int) -> int:\n    return n if n <= 1 else fib(n-1) + fib(n-2)\n",
    'JSON: {"key": "value", "nums": [1, 2, 3], "ok": true, "nil": null}',
    "Unicode accents: café naïve résumé über straße",
    "Decomposed NFC check: cafe\u0301 nai\u0308ve",
    "CJK: 你好世界！日本語のテスト。한국어 테스트.",
    "Emoji: 🚀🔥🧠✨👨‍👩‍👧‍👦 🇺🇸",
    "Arabic & Greek & Cyrillic: مرحبا بالعالم αβγδ Привет мир",
    "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\nExplain Apple Silicon unified memory in 2 sentences.<|im_end|>\n"
    "<|im_start|>assistant\n",
    "Inline <|endoftext|> special <|im_start|><|im_end|> adjacent tokens",
    "   \n\n   multiple   spaces   before   newline\n\n   after",
    "a's b't c're d've e'm f'll g'd 's 't 're 've 'm 'll 'd",
    "Supercalifragilisticexpialidocious antidisestablishmentarianism",
]


def fnv1a_64(data: bytes) -> str:
    h = 14695981039346656037
    mask = (1 << 64) - 1
    for b in data:
        h ^= b
        h = (h * 1099511628211) & mask
    return f"{h:016x}"


def verify_tokenizer() -> None:
    hf_tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))

    payload = b"".join(s.encode("utf-8") + b"\x00" for s in TEST_STRINGS)
    proc = subprocess.run(
        [str(TEST_BIN), "--encode", str(MODEL_DIR)],
        input=payload,
        capture_output=True,
        check=True,
    )
    cpp_lines = proc.stdout.decode("utf-8").split("\n")

    mismatches = 0
    for idx, text in enumerate(TEST_STRINGS):
        hf_ids = hf_tok.encode(text, add_special_tokens=False)
        line = cpp_lines[idx].strip()
        cpp_ids = [int(x) for x in line.split()] if line else []
        if cpp_ids != hf_ids:
            mismatches += 1
            print(f"[MISMATCH] case {idx}: {text!r}")
            print(f"  HF  ({len(hf_ids)}): {hf_ids[:20]}")
            print(f"  C++ ({len(cpp_ids)}): {cpp_ids[:20]}")

    if mismatches:
        sys.exit(f"Tokenizer parity FAILED with {mismatches}/{len(TEST_STRINGS)} mismatches!")
    print(f"[PASS] Tokenizer 100% exact parity across {len(TEST_STRINGS)} test cases!")


def verify_safetensors() -> None:
    tensors_to_check = [
        "model.embed_tokens.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.q_proj.bias",
        "model.layers.12.mlp.gate_proj.weight",
        "model.layers.23.mlp.down_proj.weight",
        "model.norm.weight",
    ]
    sf_path = MODEL_DIR / "model.safetensors"
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        for name in tensors_to_check:
            t = f.get_tensor(name)
            raw = t.view(t.dtype).untyped_storage()
            # Slice raw bytes directly for bit-exact hash
            import ctypes
            nbytes = t.numel() * t.element_size()
            buf = (ctypes.c_ubyte * nbytes).from_address(t.data_ptr())
            py_hash = fnv1a_64(bytes(buf))

            proc = subprocess.run(
                [str(TEST_BIN), "--tensor-hash", str(MODEL_DIR), name],
                capture_output=True,
                text=True,
                check=True,
            )
            dt_str, sz_str, cpp_hash = proc.stdout.strip().split()
            if int(sz_str) != nbytes or cpp_hash != py_hash:
                sys.exit(
                    f"[MISMATCH] tensor {name}: py=({nbytes}, {py_hash}) vs cpp=({sz_str}, {cpp_hash})"
                )
            print(f"  [OK] {name} ({dt_str}, {nbytes} B, hash={cpp_hash})")

    print(f"[PASS] Zero-copy safetensors bit-exact parity across {len(tensors_to_check)} tensors!")


if __name__ == "__main__":
    verify_tokenizer()
    verify_safetensors()
