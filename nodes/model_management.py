"""Model discovery, loading and caching for Fish S2 Pro.

Models live in ``ComfyUI/models/fish_s2pro/<model>/`` and are registered with
ComfyUI's native ``folder_paths`` model management. A model folder is a
HuggingFace-style S2 Pro checkout: ``config.json``, the tokenizer files, the
safetensors shards and ``codec.pth``.
"""

from __future__ import annotations

import gc
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .runtime import (
    SAMPLE_RATE,
    decode_codes,
    encode_reference,
    generate_codes,
    load_codec,
    load_transformer,
)

logger = logging.getLogger("FishS2Pro")

MODELS_FOLDER_NAME = "fish_s2pro"
_AUTO_SUFFIX = " (auto download)"
_WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth"}

HF_MODELS = {
    "s2-pro": {
        "repo_id": "fishaudio/s2-pro",
        "description": "Fish Audio S2 Pro (4B dual-AR + DAC codec, ~11 GB)",
    }
}

_cache_lock = threading.Lock()
_cached: "LoadedS2Pro | None" = None
_offloaded = False


def _comfy_modules():
    try:
        import comfy.model_management as mm
        import comfy.model_patcher as mp
        return mm, mp
    except ImportError:
        return None, None


class _WholeModelPatcher:
    """Thin ModelPatcher that swaps the whole model between VRAM and RAM.

    ComfyUI's dynamic loader pages individual weights on demand, which needs
    every module to go through ``comfy.ops``. The S2 Pro quantized linears are
    plain modules, so this patcher only participates in ComfyUI's residency
    bookkeeping: the model is registered with ``load_models_gpu`` so other
    models can evict it to system RAM, and it is brought back on the next run.
    """

    @staticmethod
    def build(model, codec, device: torch.device):
        mm, mp = _comfy_modules()
        if mm is None:
            return None

        container = torch.nn.Module()
        container.transformer = model
        container.codec = codec
        container.device = device
        container.model_loaded_weight_memory = 0

        class WholeModelPatcher(mp.ModelPatcher):
            def is_dynamic(self):
                return False

            def model_patches_models(self):
                return []

            def load(self, device_to=None, lowvram_model_memory=0,
                     force_patch_weights=False, full_load=False):
                device_to = device_to or self.load_device
                self.model.to(device_to)
                self.model.device = device_to
                self.model.model_loaded_weight_memory = self.model_size()

            def partially_load(self, device_to, extra_memory=0,
                               force_patch_weights=False):
                self.model.to(device_to)
                self.model.device = device_to
                self.model.model_loaded_weight_memory = self.model_size()
                return 0

            def partially_unload(self, device_to, memory_to_free=0,
                                 force_patch_weights=False):
                freed = self.model.model_loaded_weight_memory
                self.model.to(device_to)
                self.model.device = device_to
                self.model.model_loaded_weight_memory = 0
                return freed

            def detach(self, unpatch_all=True):
                self.model.to(self.offload_device)
                self.model.device = self.offload_device
                self.model.model_loaded_weight_memory = 0
                return self.model

        patcher = WholeModelPatcher(
            container,
            load_device=device,
            offload_device=torch.device("cpu"),
        )
        patcher.model.model_loaded_weight_memory = patcher.model_size()
        return patcher


@dataclass
class LoadedS2Pro:
    model: Any
    codec: Any
    tokenizer: Any
    device: torch.device
    dtype: torch.dtype
    key: tuple
    model_dir: Path
    patcher: Any = None


# ---------------------------------------------------------------------------
# Folder registration / discovery
# ---------------------------------------------------------------------------

def _folder_paths():
    try:
        import folder_paths
        return folder_paths
    except ImportError:
        return None


def models_root() -> Path:
    fp = _folder_paths()
    if fp is not None:
        root = Path(fp.models_dir) / MODELS_FOLDER_NAME
    else:
        root = Path(__file__).resolve().parent.parent / "models" / MODELS_FOLDER_NAME
    root.mkdir(parents=True, exist_ok=True)
    return root


def register_folder() -> None:
    fp = _folder_paths()
    if fp is None:
        return
    try:
        fp.add_model_folder_path(
            MODELS_FOLDER_NAME, str(models_root()), is_default=True
        )
        logger.info("Fish S2 Pro models folder registered: %s", models_root())
    except Exception as error:  # noqa: BLE001 - folder registration is best effort
        logger.warning("Could not register Fish S2 Pro models folder: %s", error)


def _search_roots() -> list[Path]:
    fp = _folder_paths()
    if fp is None:
        return [models_root()]
    try:
        roots = [Path(path) for path in fp.get_folder_paths(MODELS_FOLDER_NAME)]
    except Exception:  # noqa: BLE001
        roots = [models_root()]
    return roots or [models_root()]


def is_model_dir(path: Path) -> bool:
    if not (path / "config.json").is_file():
        return False
    if not any(
        (path / name).is_file()
        for name in ("tokenizer.json", "tokenizer.model", "vocab.json")
    ):
        return False
    if (path / "model.safetensors.index.json").is_file():
        return True
    try:
        return any(
            file.suffix in _WEIGHT_SUFFIXES and file.name != "codec.pth"
            for file in path.iterdir()
            if file.is_file()
        )
    except OSError:
        return False


def _iter_model_dirs() -> list[Path]:
    found: dict[str, Path] = {}
    for root in _search_roots():
        if not root.exists():
            continue
        if is_model_dir(root):
            found[root.name] = root
        try:
            entries = sorted(root.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.is_dir() and is_model_dir(entry):
                found[entry.name] = entry
    return list(found.values())


def get_model_names() -> list[str]:
    names = [f"{name}{_AUTO_SUFFIX}" for name in HF_MODELS]
    names.extend(path.name for path in _iter_model_dirs())
    if not names:
        names = ["s2-pro"]
    return names


def _strip_auto(name: str) -> str:
    return name[: -len(_AUTO_SUFFIX)] if name.endswith(_AUTO_SUFFIX) else name


def auto_download_model(name: str) -> Path:
    key = _strip_auto(name)
    if key not in HF_MODELS:
        raise ValueError(f"Unknown downloadable model: {name}")
    destination = models_root() / key
    if is_model_dir(destination):
        return destination
    from huggingface_hub import snapshot_download

    logger.info("Downloading %s from HuggingFace to %s", key, destination)
    snapshot_download(
        repo_id=HF_MODELS[key]["repo_id"],
        local_dir=str(destination),
        ignore_patterns=["*.msgpack", "flax_model*", "tf_model*", "*.h5", "overview.png"],
    )
    return destination


def resolve_model_dir(name: str) -> Path:
    if name.endswith(_AUTO_SUFFIX):
        return auto_download_model(name)
    stripped = _strip_auto(name)
    for path in _iter_model_dirs():
        if path.name == stripped:
            return path
    candidate = models_root() / stripped
    if is_model_dir(candidate):
        return candidate
    raise FileNotFoundError(
        f"Fish S2 Pro model '{name}' was not found. Put an S2 Pro checkout in "
        f"{models_root()} (config.json, tokenizer files, safetensors, codec.pth)."
    )


def resolve_codec_path(model_dir: Path) -> Path:
    """Find ``codec.pth`` for a model, allowing a shared S2 Pro codec.

    Fine-tuned checkpoints often ship without the codec. Like upstream Fish
    Speech, fall back to a sibling ``s2-pro/codec.pth`` and then to any codec
    found under the same models root.
    """
    direct = model_dir / "codec.pth"
    if direct.is_file():
        return direct
    sibling = model_dir.parent / "s2-pro" / "codec.pth"
    if sibling.is_file():
        logger.info("Using the shared S2 Pro codec at %s", sibling)
        return sibling
    for candidate in sorted(model_dir.parent.glob("*/codec.pth")):
        logger.info("Using the shared codec at %s", candidate)
        return candidate
    raise FileNotFoundError(
        f"codec.pth is missing from {model_dir}; S2 Pro needs it for audio "
        "encoding and decoding."
    )


# ---------------------------------------------------------------------------
# Device / dtype
# ---------------------------------------------------------------------------

def resolve_device(choice: str) -> torch.device:
    if choice != "auto":
        return torch.device(choice)
    try:
        import comfy.model_management as mm
        if mm.cpu_mode():
            return torch.device("cpu")
        return torch.device(mm.get_torch_device())
    except ImportError:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(choice: str, device: torch.device) -> torch.dtype:
    if choice == "bf16":
        return torch.bfloat16
    if choice == "fp16":
        return torch.float16
    if choice == "fp32":
        return torch.float32
    if device.type == "cpu":
        return torch.float32
    if device.type == "cuda":
        try:
            import comfy.model_management as mm
            return torch.bfloat16 if mm.should_use_bf16(device) else torch.float16
        except (ImportError, AttributeError):
            return torch.bfloat16
    if device.type == "mps":
        return torch.float16
    return torch.bfloat16


def _codec_dtype(dtype: torch.dtype, device: torch.device) -> torch.dtype:
    # The DAC codec is numerically happier in fp32 on CPU and bf16 on GPU.
    if device.type == "cpu":
        return torch.float32
    if dtype == torch.float16:
        return torch.float16
    return torch.bfloat16


# ---------------------------------------------------------------------------
# Cache / loading
# ---------------------------------------------------------------------------

def _soft_empty_cache() -> None:
    try:
        import comfy.model_management as mm
        mm.soft_empty_cache()
        return
    except (ImportError, AttributeError):
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()


def _unload_locked() -> None:
    global _cached, _offloaded
    if _cached is None:
        return
    if _cached.patcher is not None:
        try:
            _cached.patcher.detach()
        except Exception as error:  # noqa: BLE001 - teardown is best effort
            logger.warning("Could not detach Fish S2 Pro from ComfyUI memory: %s", error)
    for module in (_cached.model, _cached.codec):
        try:
            module.to("cpu")
        except Exception:  # noqa: BLE001 - best effort during teardown
            pass
    _cached = None
    _offloaded = False
    gc.collect()
    _soft_empty_cache()
    gc.collect()
    mm, _ = _comfy_modules()
    if mm is not None:
        mm.cleanup_models()


def unload_model() -> None:
    with _cache_lock:
        _unload_locked()


def offload_model() -> None:
    global _offloaded
    with _cache_lock:
        if _cached is None or _offloaded:
            return
        if _cached.patcher is not None:
            _cached.patcher.partially_unload(torch.device("cpu"), 1e32)
        else:
            _cached.model.to("cpu")
            _cached.codec.to("cpu")
        _offloaded = True
        _soft_empty_cache()
        gc.collect()


def _ensure_resident(loaded: LoadedS2Pro) -> None:
    """Ask ComfyUI to make room and bring the model to its compute device."""
    global _offloaded
    if loaded.patcher is None:
        _offloaded = False
        return
    mm, _ = _comfy_modules()
    if mm is None:
        return
    mm.load_models_gpu([loaded.patcher], force_full_load=True)
    _offloaded = False


def _load_model(
    model_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    quantization: str,
    group_size: int,
    max_seq_len: int,
    kv_cache: str,
) -> LoadedS2Pro:
    logger.info("Loading Fish S2 Pro from %s on %s (%s)", model_dir, device, dtype)

    kv_cache_dtype = torch.int8 if kv_cache == "int8" else None
    model = load_transformer(
        model_dir,
        device=None,
        max_seq_len=max_seq_len,
        kv_cache_dtype=kv_cache_dtype,
    )

    if quantization != "none":
        from .quantization import apply_quantization, load_quant_state

        compute_device = (
            device
            if device.type in ("cuda", "xpu", "mps")
            else torch.device("cpu")
        )
        quant_dir = model_dir / "quant"
        weights = quant_dir / f"{quantization}.safetensors"
        manifest = quant_dir / f"{quantization}.json"
        if weights.is_file() and manifest.is_file():
            load_quant_state(
                model, weights, manifest, compute_device=compute_device
            )
        else:
            apply_quantization(
                model,
                quantization,
                group_size=group_size,
                compute_device=compute_device,
            )
        _soft_empty_cache()

    model = model.to(device=torch.device("cpu"), dtype=dtype)

    codec_path = resolve_codec_path(model_dir)
    codec = load_codec(codec_path, torch.device("cpu"), _codec_dtype(dtype, device))
    patcher = _WholeModelPatcher.build(model, codec, device)
    return LoadedS2Pro(
        model=model,
        codec=codec,
        tokenizer=model.tokenizer,
        device=device,
        dtype=dtype,
        key=(str(model_dir), str(device), str(dtype), quantization, group_size, max_seq_len, kv_cache),
        model_dir=model_dir,
        patcher=patcher,
    )


def get_or_load_model(
    model_name: str,
    device_choice: str = "auto",
    dtype_choice: str = "auto",
    quantization: str = "none",
    group_size: int = 16,
    max_seq_len: int = 0,
    kv_cache: str = "int8",
    keep_loaded: bool = True,
) -> LoadedS2Pro:
    global _cached
    device = resolve_device(device_choice)
    dtype = resolve_dtype(dtype_choice, device)
    model_dir = resolve_model_dir(model_name)
    key = (
        str(model_dir),
        str(device),
        str(dtype),
        quantization,
        group_size,
        max_seq_len,
        kv_cache,
    )

    with _cache_lock:
        if _cached is not None and _cached.key == key:
            _ensure_resident(_cached)
            return _cached
        if _cached is not None:
            logger.info("Model settings changed - unloading the cached S2 Pro model")
            _unload_locked()

        _cached = _load_model(
            model_dir, device, dtype, quantization, group_size, max_seq_len, kv_cache
        )
        _ensure_resident(_cached)
        return _cached


def release_after_run(keep_loaded: bool) -> None:
    """Offload the cached model after a run when keep_loaded is false."""
    if not keep_loaded:
        offload_model()


def empty_cache() -> None:
    _soft_empty_cache()


def load_for_quantization(
    model_name: str,
    device_choice: str = "auto",
    max_seq_len: int = 8192,
):
    """Load only the transformer on CPU for layer-by-layer quantization."""
    device = resolve_device(device_choice)
    model_dir = resolve_model_dir(model_name)
    unload_model()
    model = load_transformer(model_dir, device=None, max_seq_len=max_seq_len)
    return model, model_dir, device


# ---------------------------------------------------------------------------
# High-level synthesis
# ---------------------------------------------------------------------------

@torch.inference_mode()
def synthesize(
    loaded: LoadedS2Pro,
    text: str,
    references: list[tuple[Any, int, str, int]] | None = None,
    max_new_tokens: int = 1024,
    top_p: float = 0.7,
    top_k: int = 30,
    temperature: float = 0.7,
    chunk_length: int = 200,
    seed: int = 0,
    progress: Any = None,
) -> tuple[torch.Tensor, int]:
    """Run TTS and return ``(waveform [1, 1, T], sample_rate)``.

    ``references`` is a list of ``(waveform, sample_rate, transcript,
    speaker_index)`` where waveform is a ComfyUI ``[B, C, T]`` tensor.
    """
    from .runtime import _check_interrupt

    _ensure_resident(loaded)
    _check_interrupt()
    if seed:
        _set_seed(seed)

    prompt_tokens = []
    prompt_texts = []
    skipped = 0
    for waveform, sample_rate, transcript, speaker in references or []:
        if waveform is None:
            continue
        if not transcript:
            skipped += 1
            continue
        prompt_tokens.append(encode_reference(loaded.codec, waveform, sample_rate))
        prompt_texts.append((speaker, transcript))
    if skipped:
        logger.warning(
            "Ignored %d reference clip(s) without a transcript; connect ASR text "
            "to ref_text to enable voice cloning.",
            skipped,
        )

    if prompt_tokens:
        tagged = []
        for index, (speaker, transcript) in enumerate(prompt_texts):
            if f"<|speaker:{speaker}|>" in transcript:
                tagged.append(transcript)
            else:
                tagged.append(f"<|speaker:{speaker}|>{transcript}")
        prompt_texts = tagged
    else:
        prompt_texts = []
        prompt_tokens = []

    codes = generate_codes(
        loaded.model,
        text,
        prompt_texts=prompt_texts,
        prompt_tokens=prompt_tokens,
        max_new_tokens=max_new_tokens,
        top_p=top_p,
        top_k=top_k,
        temperature=temperature,
        chunk_length=chunk_length,
        progress=progress,
    )
    audio = decode_codes(loaded.codec, codes)
    return audio.reshape(1, 1, -1), SAMPLE_RATE


def _set_seed(seed: int) -> None:
    import random
    import numpy as np

    if seed < 0:
        seed = -seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
