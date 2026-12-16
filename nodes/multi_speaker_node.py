"""Fish S2 Pro multi-speaker dialogue.

Use ``[Speaker_1]:`` / ``[Speaker_2]:`` lines (converted to the model's
``<|speaker:N|>`` tags) or write the tags directly. Speaker N's reference clip
is connected to ``speaker_N_audio``.
"""

from __future__ import annotations

from .common import model_params, sampling_params
from .execution import reference_from_inputs, run_tts

MAX_SPEAKERS = 4


class FishS2ProMultiSpeakerTTS:
    """Generate a conversation between several cloned voices in one pass."""

    @classmethod
    def INPUT_TYPES(cls):
        optional = {}
        for index in range(1, MAX_SPEAKERS + 1):
            optional[f"speaker_{index}_audio"] = (
                "AUDIO",
                {"tooltip": f"Reference audio for speaker {index}."},
            )
            optional[f"speaker_{index}_ref_text"] = (
                "STRING",
                {
                    "multiline": True,
                    "default": "",
                    "tooltip": f"Transcript of speaker {index}'s reference audio.",
                },
            )
        return {
            "required": {
                **model_params(),
                "text": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": (
                            "[Speaker_1]: Hello, I am speaker one.\n"
                            "[Speaker_2]: And I am speaker two!"
                        ),
                        "tooltip": (
                            "Dialogue text. Use [Speaker_N]: lines or the model's "
                            "<|speaker:N|> tags. Speaker numbers start at 1 in "
                            "the bracket form."
                        ),
                    },
                ),
                **sampling_params(),
            },
            "optional": optional,
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "run"
    CATEGORY = "Fish S2 Pro"
    DESCRIPTION = "Fish S2 Pro multi-speaker dialogue with per-speaker references."

    def run(self, text, **kwargs):
        references = []
        for index in range(1, MAX_SPEAKERS + 1):
            references.append(
                reference_from_inputs(
                    kwargs.pop(f"speaker_{index}_audio", None),
                    kwargs.pop(f"speaker_{index}_ref_text", ""),
                    index - 1,
                )
            )
        return run_tts(kwargs, text, references)
