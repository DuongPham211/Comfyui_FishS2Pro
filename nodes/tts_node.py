"""Fish S2 Pro long-form TTS with optional voice cloning and inline tags."""

from __future__ import annotations

from .common import model_params, sampling_params
from .execution import reference_from_inputs, run_tts


class FishS2ProTTS:
    """Text to speech with S2 Pro, inline control tags and optional reference."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                **model_params(),
                "text": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": (
                            "Hello! This is Fish Audio S2 Pro running locally in ComfyUI. "
                            "[whisper] Inline tags control emotion and prosody."
                        ),
                        "tooltip": (
                            "Text to synthesize. Supports inline tags such as "
                            "[whisper], [laughing], [sigh] and speaker tags like "
                            "<|speaker:0|> or [Speaker_1]:."
                        ),
                    },
                ),
                **sampling_params(),
            },
            "optional": {
                "ref_audio": (
                    "AUDIO",
                    {
                        "tooltip": (
                            "Optional reference clip. A transcript is needed for "
                            "cloning."
                        )
                    },
                ),
                "ref_text": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": (
                            "Transcript of ref_audio. Connect an ASR text output "
                            "or type it. Empty means the reference is ignored."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "run"
    CATEGORY = "Fish S2 Pro"
    DESCRIPTION = "Fish S2 Pro text-to-speech with inline control tags."

    def run(self, text, ref_audio=None, ref_text="", **kwargs):
        references = [reference_from_inputs(ref_audio, ref_text, 0)]
        return run_tts(kwargs, text, references)
