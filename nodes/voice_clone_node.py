"""Fish S2 Pro voice cloning from a reference clip."""

from __future__ import annotations

from .common import model_params, sampling_params
from .execution import reference_from_inputs, run_tts


class FishS2ProVoiceCloneTTS:
    """Clone a voice from a reference clip and synthesize new speech."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                **model_params(),
                "text": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "This sentence is spoken with the cloned voice.",
                        "tooltip": "Text to synthesize in the cloned voice.",
                    },
                ),
                "ref_audio": (
                    "AUDIO",
                    {"tooltip": "Reference audio, 10-30 seconds works best."},
                ),
                "ref_text": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": (
                            "Transcript of the reference audio. Connect an ASR "
                            "text output or type it. Cloning requires both the "
                            "audio and its transcript."
                        ),
                    },
                ),
                **sampling_params(),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "run"
    CATEGORY = "Fish S2 Pro"
    DESCRIPTION = "Fish S2 Pro zero-shot voice cloning."

    def run(self, text, ref_audio, ref_text, **kwargs):
        references = [reference_from_inputs(ref_audio, ref_text, 0)]
        return run_tts(kwargs, text, references)
