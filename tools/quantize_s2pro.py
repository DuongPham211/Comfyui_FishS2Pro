"""Quantize a Fish S2 Pro checkpoint to W8A8 or W4A8.

Example:
    python tools/quantize_s2pro.py \
        --model-dir ComfyUI/models/fish_s2pro/s2-pro \
        --scheme w4a8 --group-size 16

The packed tensors and a JSON manifest are written to
``<model-dir>/quant/<output-name>.safetensors`` and ``.json``. The TTS nodes
pick them up automatically when the matching quantization is selected.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_VENDOR = _REPO / "_vendor"
if str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

from nodes.model_management import resolve_device  # noqa: E402
from nodes.quantization import apply_quantization, save_quant_state  # noqa: E402
from nodes.runtime import load_transformer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--scheme", choices=["w8a8", "w4a8"], default="w4a8")
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument(
        "--output-name",
        default="",
        help="File name under <model-dir>/quant (default: the scheme name)",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=8192,
        help="Context cap used while building the model (0 = checkpoint max)",
    )
    args = parser.parse_args()

    model_dir = args.model_dir.resolve()
    if not (model_dir / "config.json").is_file():
        raise SystemExit(f"{model_dir} does not look like an S2 Pro checkpoint")

    device = resolve_device(args.device)
    print(f"[quantize] loading {model_dir} on CPU, quantizing on {device}")
    model = load_transformer(model_dir, device=None, max_seq_len=args.max_seq_len)

    names = apply_quantization(
        model, args.scheme, group_size=args.group_size, compute_device=device
    )
    target = args.output_name.strip() or args.scheme
    path = save_quant_state(model, model_dir / "quant", target)
    print(f"[quantize] {len(names)} layers -> {args.scheme}; saved {path}")


if __name__ == "__main__":
    main()
