#!/usr/bin/env python3
"""Install the Gemma 4 A4B GSQ adapter into an official GSQ checkout."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

try:
    from .fp32_gsq_patch import apply_fp32_runtime
except ImportError:
    from fp32_gsq_patch import apply_fp32_runtime


def patch_layer_scalar_save(source: str) -> str:
    """Fix upstream's layer-scalar save path without changing other prefixes."""
    old = '''            if "layer_scalar" in pfx:
                to_save = {}
                to_save[pfx] = current_layer.layer_scalar
'''
    new = '''            if "layer_scalar" in pfx:
                current_layer = self.get_layer_module(self.current_layer_idx)
                to_save = {}
                to_save[pfx] = current_layer.layer_scalar
'''
    if new in source:
        return source
    if old not in source:
        raise SystemExit("Could not locate the upstream Gemma 4 layer_scalar save block.")
    return source.replace(old, new, 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gsq", type=Path, required=True, help="Path to the official IST-DASLab/GSQ checkout.")
    parser.add_argument("--adapter", type=Path, required=True, help="Path to gsq_gemma4_a4b.py.")
    args = parser.parse_args()

    root = args.gsq.resolve()
    main_py = root / "main.py"
    if not main_py.is_file() or not (root / "src" / "models" / "gemma4.py").is_file():
        raise SystemExit(f"{root} is not a supported IST-DASLab/GSQ checkout.")

    target = root / "src" / "models" / "gemma4_a4b.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.adapter, target)

    gemma4_py = root / "src" / "models" / "gemma4.py"
    gemma4_source = gemma4_py.read_text(encoding="utf-8")
    patched_gemma4_source = patch_layer_scalar_save(gemma4_source)
    if patched_gemma4_source != gemma4_source:
        gemma4_py.write_text(patched_gemma4_source, encoding="utf-8")

    source = main_py.read_text(encoding="utf-8")
    marker = "elif 'gemma-4-31b' in name_lower:"
    insertion = (
        "elif ('gemma-4-26b' in name_lower or 'gemma-4-a4b' in name_lower "
        "or ('gemma-4' in name_lower and 'a4b' in name_lower)):\n"
        "        from src.models.gemma4_a4b import Gemma4A4BWrapper\n"
        "        return Gemma4A4BWrapper(model_name, tokenizer, batch_size, seqlen, device, dtype)\n"
    )
    if "from src.models.gemma4_a4b import Gemma4A4BWrapper" not in source:
        if marker not in source:
            raise SystemExit("Could not locate the upstream Gemma 4 model dispatch anchor in main.py.")
        source = source.replace(marker, insertion + "    " + marker, 1)
        main_py.write_text(source, encoding="utf-8")

    apply_fp32_runtime(root)

    print(f"Installed GSQ Gemma 4 A4B adapter: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
