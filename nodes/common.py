"""Shared input definitions for the Fish S2 Pro nodes."""

from __future__ import annotations

from .model_management import get_model_names

DEVICE_OPTIONS = ["auto", "cuda", "cpu", "mps", "xpu"]
DTYPE_OPTIONS = ["auto", "bf16", "fp16", "fp32"]
QUANT_OPTIONS = ["none", "w8a8", "w4a8"]


def model_params() -> dict:
    return {
        "model": (
            get_model_names(),
            {
                "tooltip": (
                    "Fish S2 Pro checkpoint. Models live in "
                    "ComfyUI/models/fish_s2pro/."
                )
            },
        ),
        "device": (
            DEVICE_OPTIONS,
            {
                "default": "auto",
                "tooltip": "Compute device. 'auto' follows ComfyUI's device policy.",
            },
        ),
        "dtype": (
            DTYPE_OPTIONS,
            {
                "default": "auto",
                "tooltip": "Model precision. 'auto' follows ComfyUI's dtype policy.",
            },
        ),
        "quantization": (
            QUANT_OPTIONS,
            {
                "default": "none",
                "tooltip": (
                    "Weight quantization. w8a8 = INT8 weights; w4a8 = grouped INT4 "
                    "weights with INT8 activations. Saved quantizations are reused "
                    "from <model>/quant/, otherwise they are computed on load."
                ),
            },
        ),
        "group_size": (
            "INT",
            {
                "default": 16,
                "min": 16,
                "max": 128,
                "step": 16,
                "tooltip": "Group size for w4a8 weight quantization.",
            },
        ),
        "max_seq_len": (
            "INT",
            {
                "default": 8192,
                "min": 0,
                "max": 32768,
                "step": 1024,
                "tooltip": (
                    "KV-cache length cap in tokens. 0 uses the checkpoint maximum "
                    "(32768). Lower values save a lot of VRAM."
                ),
            },
        ),
        "kv_cache": (
            ["int8", "bf16"],
            {
                "default": "int8",
                "tooltip": (
                    "Storage dtype for the AR KV cache. int8 halves KV VRAM "
                    "(per-head scales, dequantized before attention) at a small "
                    "precision cost; bf16 keeps full precision."
                ),
            },
        ),
        "keep_model_loaded": (
            "BOOLEAN",
            {
                "default": True,
                "tooltip": (
                    "Keep the model resident between runs. It is still moved to "
                    "system RAM by ComfyUI when another model needs VRAM. Disable "
                    "to offload right after every run."
                ),
            },
        ),
        "int8_decode": (
            "BOOLEAN",
            {
                "default": True,
                "tooltip": (
                    "Use Comfy's INT8 kernel for single-token decode too (~2x "
                    "faster). It quantizes activations every step, so disable it "
                    "to keep the accurate BF16 decode path."
                ),
            },
        ),
    }


def sampling_params() -> dict:
    return {
        "max_new_tokens": (
            "INT",
            {
                "default": 1024,
                "min": 64,
                "max": 8192,
                "step": 64,
                "tooltip": "Maximum new audio tokens per text chunk.",
            },
        ),
        "top_p": (
            "FLOAT",
            {"default": 0.7, "min": 0.1, "max": 1.0, "step": 0.05},
        ),
        "top_k": (
            "INT",
            {"default": 30, "min": 1, "max": 200, "step": 1},
        ),
        "temperature": (
            "FLOAT",
            {"default": 0.7, "min": 0.1, "max": 1.0, "step": 0.05},
        ),
        "chunk_length": (
            "INT",
            {
                "default": 200,
                "min": 0,
                "max": 1000,
                "step": 10,
                "tooltip": (
                    "Text bytes per generation batch. 0 disables chunking."
                ),
            },
        ),
        "seed": (
            "INT",
            {
                "default": 0,
                "min": 0,
                "max": 2**31 - 1,
                "control_after_generate": True,
                "tooltip": "Random seed. 0 = random.",
            },
        ),
    }


def load_kwargs(kwargs: dict) -> dict:
    return {
        "model_name": kwargs["model"],
        "device_choice": kwargs.get("device", "auto"),
        "dtype_choice": kwargs.get("dtype", "auto"),
        "quantization": kwargs.get("quantization", "none"),
        "group_size": kwargs.get("group_size", 16),
        "max_seq_len": kwargs.get("max_seq_len", 0),
        "kv_cache": kwargs.get("kv_cache", "int8"),
        "keep_loaded": kwargs.get("keep_model_loaded", True),
    }


def sampling_kwargs(kwargs: dict) -> dict:
    keys = (
        "max_new_tokens",
        "top_p",
        "top_k",
        "temperature",
        "chunk_length",
        "seed",
    )
    return {key: kwargs[key] for key in keys if key in kwargs}
