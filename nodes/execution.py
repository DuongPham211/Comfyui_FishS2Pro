"""Shared execution helpers for the Fish S2 Pro nodes."""

from __future__ import annotations

from .audio_utils import comfy_audio_to_waveform, waveform_to_comfy
from .common import load_kwargs, sampling_kwargs
from .model_management import (
    get_or_load_model,
    release_after_run,
    synthesize,
)
from .quantization import int8_decode


def _progress_callback():
    try:
        from comfy.utils import ProgressBar
    except ImportError:
        return None

    bar = ProgressBar(100)
    state = {"last": 0}

    def callback(done: int, total: int) -> None:
        percent = int(100 * done / max(1, total))
        if percent > state["last"]:
            bar.update(percent - state["last"])
            state["last"] = percent

    return callback


def reference_from_inputs(audio, text: str, speaker: int = 0):
    if audio is None:
        return None
    waveform, sample_rate = comfy_audio_to_waveform(audio)
    return waveform, sample_rate, text or "", speaker


def run_tts(
    kwargs: dict,
    text: str,
    references: list | None = None,
):
    loaded = get_or_load_model(**load_kwargs(kwargs))
    keep_loaded = kwargs.get("keep_model_loaded", True)
    try:
        from .runtime import normalize_speaker_tags

        with int8_decode(bool(kwargs.get("int8_decode", True))):
            audio, sample_rate = synthesize(
                loaded,
                normalize_speaker_tags(text),
                references=[ref for ref in (references or []) if ref is not None],
                progress=_progress_callback(),
                **sampling_kwargs(kwargs),
            )
    finally:
        release_after_run(keep_loaded)
    return (waveform_to_comfy(audio, sample_rate),)
