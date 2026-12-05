#!/usr/bin/env python3
"""Export prompts from the official RCO calibration dataset loader."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export decoded prompts from the official RCO calibration pipeline."
    )
    parser.add_argument("--rco-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", choices=("c4", "wikitext2", "fineweb_edu"), default="c4")
    parser.add_argument("--tokens", type=int, default=32768)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = args.rco_root.expanduser().resolve()
    model_dir = args.model.expanduser().resolve()
    if not (root / "src" / "data.py").is_file():
        raise SystemExit(f"Not an RCO checkout: {root}")
    if not model_dir.is_dir():
        raise SystemExit(f"Model directory not found: {model_dir}")
    if args.tokens < args.sequence_length or args.sequence_length < 16:
        raise SystemExit("--tokens must be >= --sequence-length >= 16.")

    sys.path.insert(0, str(root / "src"))
    from data import get_data
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        local_files_only=True,
        use_fast=False,
    )
    sequences = get_data(
        args.dataset,
        args.tokens,
        args.sequence_length,
        tokenizer,
        train=True,
        seed=args.seed,
    )
    if isinstance(sequences, tuple):
        raise SystemExit(
            "This exporter expects a plain-text RCO calibration dataset, not a masked chat dataset."
        )
    if not sequences:
        raise RuntimeError("The official RCO loader returned no calibration sequences.")

    prompts = []
    for sequence in sequences:
        row = sequence.reshape(-1).tolist()
        prompts.append(tokenizer.decode(row, skip_special_tokens=False))

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n\n".join(prompts) + "\n", encoding="utf-8")
    print(f"Dataset: {args.dataset}")
    print(f"Sequences: {len(prompts)}")
    print(f"Tokens per sequence: {args.sequence_length}")
    print(f"Output: {output}")
    print(f"Bytes: {output.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
