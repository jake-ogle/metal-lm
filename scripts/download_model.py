#!/usr/bin/env python3
"""Download a HuggingFace model directory locally for metal-lm bring-up and parity tests."""

import argparse
from pathlib import Path
from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="HuggingFace repo ID to download",
    )
    parser.add_argument(
        "--out",
        default="models/Qwen2.5-0.5B-Instruct",
        help="Output local directory",
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {args.repo} -> {out_dir} ...")
    snapshot_download(
        repo_id=args.repo,
        local_dir=str(out_dir),
        allow_patterns=[
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "*.safetensors",
            "*.safetensors.index.json",
        ],
    )
    print("Done.")


if __name__ == "__main__":
    main()
