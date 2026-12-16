"""V3 (comfy_entrypoint) wrappers for the Fish S2 Pro nodes.

ComfyUI 0.4x+ loads custom nodes through the V3 API. Each schema is generated
from the matching legacy ``INPUT_TYPES`` so both APIs stay in sync; older
ComfyUI builds keep using ``NODE_CLASS_MAPPINGS``.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

from comfy_api.latest import ComfyExtension, io

_ALLOWED_ARGS: dict[str, set[str]] = {
    "STRING": {"display_name", "optional", "tooltip", "default", "multiline"},
    "INT": {"display_name", "optional", "tooltip", "default", "min", "max", "step"},
    "FLOAT": {"display_name", "optional", "tooltip", "default", "min", "max", "step"},
    "BOOLEAN": {"display_name", "optional", "tooltip", "default"},
    "COMBO": {"display_name", "optional", "tooltip", "default"},
    "SOCKET": {"display_name", "optional", "tooltip"},
}

_WIDGET_CLASSES = {
    "STRING": io.String.Input,
    "INT": io.Int.Input,
    "FLOAT": io.Float.Input,
    "BOOLEAN": io.Boolean.Input,
}


def _filtered(options: dict[str, Any], allowed: Iterable[str]) -> dict[str, Any]:
    return {key: value for key, value in options.items() if key in allowed}


def _convert_input(name: str, spec: tuple, optional: bool) -> io.Input:
    type_spec = spec[0]
    options = dict(spec[1]) if len(spec) > 1 and isinstance(spec[1], dict) else {}

    if isinstance(type_spec, (list, tuple)):
        return io.Combo.Input(
            name,
            options=list(type_spec),
            optional=optional,
            **_filtered(options, _ALLOWED_ARGS["COMBO"]),
        )

    kind = str(type_spec).upper()
    widget = _WIDGET_CLASSES.get(kind)
    if widget is not None:
        return widget(name, optional=optional, **_filtered(options, _ALLOWED_ARGS[kind]))

    if kind == "AUDIO":
        return io.Audio.Input(
            name, optional=optional, **_filtered(options, _ALLOWED_ARGS["SOCKET"])
        )

    return io.Custom(str(type_spec)).Input(
        name, optional=optional, **_filtered(options, _ALLOWED_ARGS["SOCKET"])
    )


def _convert_output(io_type: str, display_name: str) -> io.Output:
    if io_type == "AUDIO":
        return io.Audio.Output(display_name=display_name)
    if io_type == "STRING":
        return io.String.Output(display_name=display_name)
    if io_type == "INT":
        return io.Int.Output(display_name=display_name)
    if io_type == "FLOAT":
        return io.Float.Output(display_name=display_name)
    return io.Custom(io_type).Output(display_name=display_name)


def schema_from_legacy(
    legacy_cls: type,
    *,
    node_id: str | None = None,
    display_name: str | None = None,
) -> io.Schema:
    legacy_inputs = legacy_cls.INPUT_TYPES()
    inputs: list[io.Input] = []
    for section, optional in (("required", False), ("optional", True)):
        for name, spec in legacy_inputs.get(section, {}).items():
            inputs.append(_convert_input(name, spec, optional))

    return_types = tuple(getattr(legacy_cls, "RETURN_TYPES", ()))
    return_names = tuple(getattr(legacy_cls, "RETURN_NAMES", return_types))
    outputs = [
        _convert_output(
            io_type, return_names[index] if index < len(return_names) else io_type
        )
        for index, io_type in enumerate(return_types)
    ]

    return io.Schema(
        node_id=node_id or legacy_cls.__name__,
        display_name=display_name,
        category=getattr(legacy_cls, "CATEGORY", "Fish S2 Pro"),
        description=getattr(legacy_cls, "DESCRIPTION", ""),
        inputs=inputs,
        outputs=outputs,
    )


def _run_legacy(legacy_cls: type, kwargs: dict[str, Any]) -> io.NodeOutput:
    node = legacy_cls()
    function: Callable = getattr(node, legacy_cls.FUNCTION)
    return io.NodeOutput(*function(**kwargs))


class FishS2ProTTSV3(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        from .tts_node import FishS2ProTTS

        return schema_from_legacy(FishS2ProTTS, display_name="Fish S2 Pro TTS")

    @classmethod
    def execute(cls, **kwargs) -> io.NodeOutput:
        from .tts_node import FishS2ProTTS

        return _run_legacy(FishS2ProTTS, kwargs)


class FishS2ProVoiceCloneTTSV3(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        from .voice_clone_node import FishS2ProVoiceCloneTTS

        return schema_from_legacy(
            FishS2ProVoiceCloneTTS, display_name="Fish S2 Pro Voice Clone TTS"
        )

    @classmethod
    def execute(cls, **kwargs) -> io.NodeOutput:
        from .voice_clone_node import FishS2ProVoiceCloneTTS

        return _run_legacy(FishS2ProVoiceCloneTTS, kwargs)


class FishS2ProMultiSpeakerTTSV3(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        from .multi_speaker_node import FishS2ProMultiSpeakerTTS

        return schema_from_legacy(
            FishS2ProMultiSpeakerTTS, display_name="Fish S2 Pro Multi-Speaker TTS"
        )

    @classmethod
    def execute(cls, **kwargs) -> io.NodeOutput:
        from .multi_speaker_node import FishS2ProMultiSpeakerTTS

        return _run_legacy(FishS2ProMultiSpeakerTTS, kwargs)


class FishS2ProQuantizeModelV3(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        from .quant_nodes import FishS2ProQuantizeModel

        return schema_from_legacy(
            FishS2ProQuantizeModel, display_name="Fish S2 Pro Quantize Model"
        )

    @classmethod
    def execute(cls, **kwargs) -> io.NodeOutput:
        from .quant_nodes import FishS2ProQuantizeModel

        return _run_legacy(FishS2ProQuantizeModel, kwargs)


class FishS2ProExtension(ComfyExtension):
    def __init__(self, deps_ready: bool = True):
        self._deps_ready = deps_ready

    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        if not self._deps_ready:
            return []
        return [
            FishS2ProTTSV3,
            FishS2ProVoiceCloneTTSV3,
            FishS2ProMultiSpeakerTTSV3,
            FishS2ProQuantizeModelV3,
        ]
