#!/usr/bin/env python3
"""Verify Phase 2 numerical parity against PyTorch FP32 & BF16 on Qwen2.5-0.5B-Instruct."""

import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")
TEST_BIN = Path("build/release/metal_lm_phase2_tests")
LOGITS_BIN = Path("/tmp/metal_lm_phase2_logits.bin")

PROMPT = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\nExplain how Apple Silicon unified memory helps LLM inference in 3 bullet points.<|im_end|>\n"
    "<|im_start|>assistant\n"
)
NUM_GEN = 64


def compare_logits(label: str, a: np.ndarray, b: np.ndarray) -> tuple[float, bool]:
    diff = np.abs(a - b)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    top5_a = np.argsort(a)[-5:][::-1].tolist()
    top5_b = np.argsort(b)[-5:][::-1].tolist()
    print(
        f"  {label:24s}: cos={cos:.7f}  mean={diff.mean():.5f}  "
        f"max={diff.max():.5f}  top5={top5_a} (match={top5_a == top5_b})"
    )
    return cos, (top5_a == top5_b)


def main() -> None:
    print(f"Running metal-lm C++/Metal ({NUM_GEN} greedy tokens)...")
    proc = subprocess.run(
        [str(TEST_BIN), "--parity", str(MODEL_DIR), str(NUM_GEN), str(LOGITS_BIN), PROMPT],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = proc.stdout.strip().split("\n")
    cpp_prompt_ids = [int(x) for x in lines[0].split()]
    cpp_gen_ids = [int(x) for x in lines[1].split()]
    cpp_logits = np.fromfile(LOGITS_BIN, dtype=np.float32)

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    py_prompt_ids = tok.encode(PROMPT, add_special_tokens=False)
    assert py_prompt_ids == cpp_prompt_ids, "Prompt token ID mismatch!"
    input_ids = torch.tensor([py_prompt_ids], dtype=torch.long)

    print("Running PyTorch FP32 & BF16 references...")
    m32 = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.float32)
    m32.eval()
    with torch.no_grad():
        py_f32_logits = m32(input_ids=input_ids).logits[0, -1, :].numpy()
    del m32

    mbf = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16)
    mbf.eval()
    with torch.no_grad():
        py_bf16_logits = mbf(input_ids=input_ids).logits[0, -1, :].float().numpy()

    print("\n[Logits Parity]")
    compare_logits("PyTorch BF16 vs FP32", py_bf16_logits, py_f32_logits)
    cos_f32, top5_f32 = compare_logits("metal-lm  BF16 vs FP32", cpp_logits, py_f32_logits)
    cos_bf16, top5_bf16 = compare_logits("metal-lm  BF16 vs BF16", cpp_logits, py_bf16_logits)

    print("\n[metal-lm Greedy Output]")
    print(tok.decode(cpp_gen_ids, skip_special_tokens=False))

    # Gate: BF16 24-layer cosine similarity > 0.9995 vs FP32 and exact top-5 match
    if cos_f32 < 0.9995 or cos_bf16 < 0.9995 or not top5_f32 or not top5_bf16:
        sys.exit("FAILED Phase 2 numerical parity gate!")

    print("\n[PASS] Phase 2 numerical parity verified (matches PyTorch BF16 precision envelope)!")


if __name__ == "__main__":
    main()
