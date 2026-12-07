#!/usr/bin/env python3
"""Install the Gemma 4 A4B RCO adapter into an official RCO checkout."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rco", type=Path, required=True, help="Path to the official IST-DASLab/RCO checkout.")
    parser.add_argument("--adapter", type=Path, required=True, help="Path to rco_gemma4.py.")
    parser.add_argument(
        "--rtn",
        type=Path,
        default=None,
        help="Path to the zero-token RTN implementation; defaults to rco_rtn.py beside the adapter.",
    )
    args = parser.parse_args()

    root = args.rco.resolve()
    if not (root / "run_quantize.py").is_file() or not (root / "src" / "quant" / "quantizer.py").is_file():
        raise SystemExit(f"{root} is not a supported IST-DASLab/RCO checkout.")

    target = root / "src" / "quant" / "gemma4_support.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.adapter, target)

    rtn_source = args.rtn.resolve() if args.rtn is not None else args.adapter.resolve().with_name("rco_rtn.py")
    if not rtn_source.is_file():
        raise SystemExit(f"Missing zero-token RTN implementation: {rtn_source}")
    rtn_target = target.parent / "rco_rtn.py"
    shutil.copy2(rtn_source, rtn_target)

    print(f"Installed RCO Gemma 4 A4B support: {target}")
    print(f"Installed RCO zero-token RTN fallback: {rtn_target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
