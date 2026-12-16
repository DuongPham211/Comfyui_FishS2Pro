"""ComfyUI AUDIO <-> tensor helpers."""

from __future__ import annotations

import numpy as np
import torch


def comfy_audio_to_waveform(audio: dict) -> tuple[torch.Tensor, int]:
    waveform = audio["waveform"]
    if isinstance(waveform, np.ndarray):
        waveform = torch.from_numpy(waveform)
    waveform = waveform.float()
    if waveform.dim() == 2:
        waveform = waveform.unsqueeze(0)
    return waveform, int(audio["sample_rate"])


def waveform_to_comfy(waveform: torch.Tensor, sample_rate: int) -> dict:
    return {
        "waveform": waveform.float().contiguous(),
        "sample_rate": int(sample_rate),
    }
