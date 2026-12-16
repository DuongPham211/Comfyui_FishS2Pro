"""Quantization nodes for Fish S2 Pro (W8A8 / W4A8)."""

from __future__ import annotations

from .common import model_params
from .model_management import empty_cache, load_for_quantization


class FishS2ProQuantizeModel:
    """Quantize an S2 Pro checkpoint and save it next to the base model."""

    @classmethod
    def INPUT_TYPES(cls):
        params = model_params()
        # Quantization is the operation itself; no need to select one.
        params.pop("quantization")
        params.pop("keep_model_loaded")
        params.pop("dtype")
        params.pop("kv_cache")
        params.pop("int8_decode")
        return {
            "required": {
                **params,
                "scheme": (
                    ["w8a8", "w4a8"],
                    {
                        "default": "w4a8",
                        "tooltip": (
                            "Quantization scheme. w4a8 stores grouped INT4 weights "
                            "with INT8 activations; w8a8 stores INT8 weights."
                        ),
                    },
                ),
                "output_name": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": (
                            "File name under <model>/quant/. Empty uses the scheme "
                            "name, which is what the TTS nodes look for."
                        ),
                    },
                ),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("info",)
    FUNCTION = "run"
    CATEGORY = "Fish S2 Pro"
    DESCRIPTION = "Quantize Fish S2 Pro to W8A8 or W4A8 and save the packed weights."

    def run(
        self,
        model,
        scheme,
        output_name="",
        device="auto",
        group_size=16,
        max_seq_len=8192,
    ):
        import gc

        from .quantization import apply_quantization, save_quant_state

        loaded, model_dir, compute_device = load_for_quantization(
            model, device, max_seq_len
        )
        try:
            names = apply_quantization(
                loaded,
                scheme,
                group_size=group_size,
                compute_device=compute_device,
            )
            target = output_name.strip() or scheme
            path = save_quant_state(loaded, model_dir / "quant", target)
        finally:
            del loaded
            gc.collect()
            empty_cache()
        hint = (
            f"Select '{scheme}' as the quantization in a TTS node."
            if target == scheme
            else f"Saved as '{target}'; TTS nodes look for '{scheme}.safetensors'."
        )
        return (f"Quantized {len(names)} layers to {scheme} and saved {path}. {hint}",)
