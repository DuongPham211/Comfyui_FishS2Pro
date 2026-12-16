"""ComfyUI nodes for Fish Audio S2 Pro.

Nodes:
  - Fish S2 Pro TTS              -- text -> speech, inline control tags,
                                    optional reference clip
  - Fish S2 Pro Voice Clone TTS  -- reference clip + transcript -> cloned voice
  - Fish S2 Pro Multi-Speaker    -- dialogue between several cloned voices
  - Fish S2 Pro Quantize Model   -- save W8A8 / W4A8 packed weights

Models live in ``ComfyUI/models/fish_s2pro/<model>/`` and are registered with
ComfyUI's native model folder management.
"""

__version__ = "0.1.0"

import logging
import sys
from pathlib import Path
from typing import Any, Dict

_HERE = Path(__file__).resolve().parent
_VENDOR = _HERE / "_vendor"
if str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

logger = logging.getLogger("FishS2Pro")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[FishS2Pro] %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
logger.propagate = False


def _check_dependencies() -> tuple[bool, list[str]]:
    missing = []
    for module in ("torch", "transformers", "safetensors", "soundfile", "dac", "audiotools"):
        try:
            __import__(module)
        except Exception:  # noqa: BLE001 - report any broken dependency
            missing.append(module)
    return not missing, missing


_deps_ready, _missing = _check_dependencies()
if not _deps_ready:
    logger.error(
        "Fish S2 Pro is missing dependencies: %s. Run install.py or "
        "pip install -r requirements.txt.",
        ", ".join(_missing),
    )
else:
    try:
        from .nodes.model_management import register_folder

        register_folder()
    except Exception as error:  # noqa: BLE001
        logger.error("Failed to register the Fish S2 Pro models folder: %s", error)

_V3_API = False
try:
    from comfy_api.latest import ComfyExtension as _ComfyExtension  # noqa: F401

    _V3_API = True
except ImportError:
    pass

if _V3_API:

    async def comfy_entrypoint():
        from .nodes.v3_nodes import FishS2ProExtension

        return FishS2ProExtension(deps_ready=_deps_ready)

    __all__ = ["comfy_entrypoint", "__version__"]
else:
    NODE_CLASS_MAPPINGS: Dict[str, Any] = {}
    NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {}

    if _deps_ready:
        from .nodes.multi_speaker_node import FishS2ProMultiSpeakerTTS
        from .nodes.quant_nodes import FishS2ProQuantizeModel
        from .nodes.tts_node import FishS2ProTTS
        from .nodes.voice_clone_node import FishS2ProVoiceCloneTTS

        NODE_CLASS_MAPPINGS.update(
            {
                "FishS2ProTTS": FishS2ProTTS,
                "FishS2ProVoiceCloneTTS": FishS2ProVoiceCloneTTS,
                "FishS2ProMultiSpeakerTTS": FishS2ProMultiSpeakerTTS,
                "FishS2ProQuantizeModel": FishS2ProQuantizeModel,
            }
        )
        NODE_DISPLAY_NAME_MAPPINGS.update(
            {
                "FishS2ProTTS": "Fish S2 Pro TTS",
                "FishS2ProVoiceCloneTTS": "Fish S2 Pro Voice Clone TTS",
                "FishS2ProMultiSpeakerTTS": "Fish S2 Pro Multi-Speaker TTS",
                "FishS2ProQuantizeModel": "Fish S2 Pro Quantize Model",
            }
        )

    __all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "__version__"]
