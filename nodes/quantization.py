"""Weight quantization for the S2 Pro transformer.

Two schemes are supported:

* ``w8a8`` - INT8 weights with per-output-channel scales, dynamic INT8
  activations at inference time.
* ``w4a8`` - grouped INT4 weights (symmetric, 16 levels) with per-group and
  per-channel scales, decoded to an INT8 grid for the same INT8 matmul.

Both schemes use ``torch._int_mm`` when the activation batch is large enough
(prefill); small batches (autoregressive decode) fall back to a dequantized
linear so single-token steps stay fast.

Packed tensors are saved with safetensors and described by a JSON manifest, so
a quantized model can be reloaded without redoing the quantization.
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

logger = logging.getLogger("FishS2Pro")

_INT8_MIN_M = 17  # torch._int_mm needs M > 16 on CUDA
_INT8_DECODE = False


@contextmanager
def int8_decode(enabled: bool):
    """Allow the INT8 kernel for single-token decode for this run."""
    global _INT8_DECODE
    previous = _INT8_DECODE
    _INT8_DECODE = bool(enabled)
    try:
        yield
    finally:
        _INT8_DECODE = previous


_CK_INT8 = None
_CK_INT8_CHECKED = False


def _ck_int8_linear():
    global _CK_INT8, _CK_INT8_CHECKED
    if not _CK_INT8_CHECKED:
        _CK_INT8_CHECKED = True
        try:
            import comfy_kitchen as ck
        except ImportError:
            ck = None
        _CK_INT8 = ck.int8_linear if ck is not None and hasattr(ck, "int8_linear") else None
    return _CK_INT8


# ---------------------------------------------------------------------------
# INT8 helpers
# ---------------------------------------------------------------------------

def _quantize_rows(x: Tensor) -> tuple[Tensor, Tensor]:
    """Per-row symmetric INT8 quantization of a 2D tensor."""
    scale = (x.abs().amax(dim=-1, keepdim=True).float() / 127.0).clamp(min=1e-30)
    q = (x.float() / scale).round().clamp_(-127, 127).to(torch.int8)
    return q, scale


def _int8_mm(
    x: Tensor,
    weight: Tensor,
    weight_scale: Tensor,
    bias: Tensor | None,
    out_dtype: torch.dtype,
) -> Tensor:
    """``x @ weight.T`` with INT8 weights and per-row scales.

    ``weight_scale`` is ``[out_features, 1]``.
    """
    shape = x.shape
    x2d = x.reshape(-1, shape[-1])
    if x2d.is_cuda and (x2d.shape[0] >= _INT8_MIN_M or _INT8_DECODE):
        kernel = _ck_int8_linear()
        if kernel is not None:
            y = kernel(
                x2d, weight, weight_scale.reshape(-1), bias, out_dtype
            )
            return y.reshape(*shape[:-1], y.shape[-1])
        xq, x_scale = _quantize_rows(x2d)
        result = torch._int_mm(xq, weight.t())
        y = result.float().mul_(x_scale).mul_(weight_scale.t().to(result.device))
        y = y.to(out_dtype)
        if bias is not None:
            y = y + bias.to(y.dtype)
    else:
        w = weight.to(x2d.dtype) * weight_scale.to(x2d.dtype)
        y = F.linear(x2d, w, bias.to(x2d.dtype) if bias is not None else None)
    return y.reshape(*shape[:-1], y.shape[-1])


# ---------------------------------------------------------------------------
# Quantized linear layers
# ---------------------------------------------------------------------------

class QuantLinearBase(nn.Module):
    scheme = "none"
    quant_tensor_names: tuple[str, ...] = ()

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_parameter("bias", None)

    def _take_bias(self, linear: nn.Linear) -> None:
        if linear.bias is not None:
            self.bias = nn.Parameter(
                linear.bias.detach().clone(), requires_grad=False
            )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"scheme={self.scheme}"
        )

    def _apply(self, fn, recurse=True):
        # Keep quantization scales in float32 when the model is cast to fp16/bf16.
        scales = {
            name: getattr(self, name)
            for name in ("weight_scale", "weight_s_rel", "weight_s_channel")
            if isinstance(getattr(self, name, None), Tensor)
        }
        result = super()._apply(fn, recurse)
        for name, old in scales.items():
            new = getattr(self, name, None)
            if isinstance(new, Tensor) and new.dtype != old.dtype:
                self._buffers[name] = new.to(old.dtype)
        return result

    def load_quant_tensors(self, tensors: dict[str, Tensor]) -> None:
        for name in self.quant_tensor_names:
            value = tensors[name].detach().contiguous()
            if name == "weight":
                self.weight = nn.Parameter(value, requires_grad=False)
            else:
                self.register_buffer(name, value)

    def quant_tensors(self) -> dict[str, Tensor]:
        out = {}
        for name in self.quant_tensor_names:
            value = getattr(self, name)
            if value is not None:
                out[name] = value.detach().cpu().contiguous()
        return out


class QuantLinearW8A8(QuantLinearBase):
    scheme = "w8a8"
    quant_tensor_names = ("weight", "weight_scale")

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features)
        self.weight = None
        self.register_buffer("weight_scale", None)

    @torch.no_grad()
    def from_linear(self, linear: nn.Linear) -> "QuantLinearW8A8":
        weight = linear.weight.detach().float()
        scale = (weight.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-30)
        quantized = (weight / scale).round().clamp_(-127, 127).to(torch.int8)
        self.weight = nn.Parameter(quantized.contiguous(), requires_grad=False)
        self.register_buffer("weight_scale", scale.contiguous())
        self._take_bias(linear)
        return self

    def forward(self, x: Tensor) -> Tensor:
        return _int8_mm(
            x,
            self.weight,
            self.weight_scale,
            self.bias,
            x.dtype,
        )


class QuantLinearW4A8(QuantLinearBase):
    scheme = "w4a8"
    quant_tensor_names = ("weight", "weight_s_rel", "weight_s_channel")

    def __init__(self, in_features: int, out_features: int, group_size: int = 16):
        super().__init__(in_features, out_features)
        self.group_size = group_size
        self.weight = None
        self.register_buffer("weight_s_rel", None)
        self.register_buffer("weight_s_channel", None)

    @staticmethod
    def _pack(values: Tensor) -> Tensor:
        """Pack an unsigned [N, K] int4 grid into [N, K//2] int8."""
        high = (values[:, 1::2] & 0xF) << 4
        low = values[:, 0::2] & 0xF
        return (high | low).to(torch.int8).contiguous()

    @staticmethod
    def _unpack(packed: Tensor) -> Tensor:
        raw = packed.to(torch.int32) & 0xFF
        out = torch.empty(
            (raw.shape[0], raw.shape[1] * 2), dtype=torch.int32, device=packed.device
        )
        out[:, 0::2] = raw & 0xF
        out[:, 1::2] = (raw >> 4) & 0xF
        return out

    @torch.no_grad()
    def from_linear(self, linear: nn.Linear) -> "QuantLinearW4A8":
        weight = linear.weight.detach().float()
        n, k = weight.shape
        if k % self.group_size:
            raise ValueError(
                f"in_features={k} is not divisible by group_size={self.group_size}"
            )
        groups = k // self.group_size
        grouped = weight.view(n, groups, self.group_size)
        group_scale = (grouped.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(
            min=1e-8
        )
        signed = (grouped / group_scale).round().clamp_(-7, 7)
        shifted = signed * group_scale
        channel_scale = (shifted.abs().amax(dim=(1, 2)) / 127.0).clamp(min=1e-8)
        s_rel = (group_scale.squeeze(-1) / channel_scale[:, None]).float()
        packed = self._pack((signed + 8).to(torch.int32).view(n, k))
        self.weight = nn.Parameter(packed, requires_grad=False)
        self.register_buffer("weight_s_rel", s_rel.contiguous())
        self.register_buffer("weight_s_channel", channel_scale.contiguous())
        self._take_bias(linear)
        return self

    def _dequant_weight(self, dtype: torch.dtype) -> Tensor:
        """Unpack the grouped INT4 weight directly to a float weight."""
        values = self._unpack(self.weight).float() - 8.0
        grouped = values.view(
            values.shape[0], -1, self.group_size
        ) * self.weight_s_rel.float().unsqueeze(-1)
        weight = grouped.view(values.shape[0], -1) * self.weight_s_channel.float().unsqueeze(-1)
        return weight.to(dtype)

    def _decode_grid(self) -> tuple[Tensor, Tensor]:
        """Decode to an INT8 grid for the large-batch INT8 matmul path.

        The grid is intentionally not cached: keeping it would use more VRAM
        than the packed INT4 weights and defeat the purpose of W4.
        """
        values = self._unpack(self.weight).float() - 8.0
        grouped = values.view(
            values.shape[0], -1, self.group_size
        ) * self.weight_s_rel.float().unsqueeze(-1)
        grid = (
            grouped.view(values.shape[0], -1)
            .round()
            .clamp_(-127, 127)
            .to(torch.int8)
        )
        return grid, self.weight_s_channel.float().reshape(-1, 1)

    def forward(self, x: Tensor) -> Tensor:
        shape = x.shape
        x2d = x.reshape(-1, shape[-1])
        if x2d.is_cuda and x2d.shape[0] >= _INT8_MIN_M:
            grid, row_scale = self._decode_grid()
            return _int8_mm(x2d, grid, row_scale, self.bias, x.dtype).reshape(
                *shape[:-1], self.out_features
            )
        weight = self._dequant_weight(x2d.dtype)
        bias = self.bias.to(x2d.dtype) if self.bias is not None else None
        y = F.linear(x2d, weight, bias)
        return y.reshape(*shape[:-1], y.shape[-1])


# ---------------------------------------------------------------------------
# Applying / saving / loading
# ---------------------------------------------------------------------------

_QUANT_CLASS = {"w8a8": QuantLinearW8A8, "w4a8": QuantLinearW4A8}


def _module_by_name(root: nn.Module, name: str) -> tuple[nn.Module, str]:
    parent_name, _, attr = name.rpartition(".")
    parent = root.get_submodule(parent_name) if parent_name else root
    return parent, attr


def apply_quantization(
    model: nn.Module,
    scheme: str,
    group_size: int = 16,
    skip: tuple[str, ...] = (),
    compute_device: torch.device | str | None = None,
) -> list[str]:
    """Replace eligible ``nn.Linear`` layers with quantized equivalents.

    Layers are quantized one at a time on ``compute_device`` (default CPU) and
    left there, so a 4B model can be quantized on a small GPU without ever
    holding a full float copy on the device.
    """
    if scheme not in _QUANT_CLASS:
        raise ValueError(f"Unknown quantization scheme: {scheme}")
    compute_device = torch.device(compute_device or "cpu")

    targets = [
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and not any(part in name for part in skip)
    ]
    quantized: list[str] = []
    for name in targets:
        linear = model.get_submodule(name)
        k, n = linear.in_features, linear.out_features
        if k < 64 or n < 8:
            continue
        if scheme == "w4a8" and k % group_size:
            logger.warning("Skipping %s: in_features=%d not divisible by %d", name, k, group_size)
            continue
        if linear.weight.device != compute_device:
            linear.weight.data = linear.weight.data.to(compute_device)
            if linear.bias is not None:
                linear.bias.data = linear.bias.data.to(compute_device)
        cls = _QUANT_CLASS[scheme]
        if scheme == "w4a8":
            module = cls(k, n, group_size)
        else:
            module = cls(k, n)
        module = module.from_linear(linear)
        parent, attr = _module_by_name(model, name)
        setattr(parent, attr, module)
        del linear, module
        quantized.append(name)
    logger.info("Quantized %d linear layers to %s", len(quantized), scheme)
    return quantized


def collect_quant_state(model: nn.Module) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Collect packed tensors and a manifest from a quantized model."""
    tensors: dict[str, Tensor] = {}
    modules: dict[str, Any] = {}
    for name, module in model.named_modules():
        if not isinstance(module, QuantLinearBase):
            continue
        meta = {"scheme": module.scheme}
        if isinstance(module, QuantLinearW4A8):
            meta["group_size"] = module.group_size
        modules[name] = meta
        for tensor_name, tensor in module.quant_tensors().items():
            tensors[f"{name}.{tensor_name}"] = tensor
    schemes = {meta["scheme"] for meta in modules.values()}
    manifest = {
        "format": "fish-s2pro-quant-v1",
        "scheme": schemes.pop() if len(schemes) == 1 else "mixed",
        "group_size": _uniform_group_size(modules),
        "modules": modules,
    }
    return tensors, manifest


def _uniform_group_size(modules: dict[str, Any]) -> int:
    sizes = {meta.get("group_size") for meta in modules.values() if "group_size" in meta}
    return sizes.pop() if len(sizes) == 1 else 0


def save_quant_state(model: nn.Module, directory: str | Path, name: str) -> str:
    """Save a quantized model as ``<directory>/<name>.safetensors`` + manifest."""
    from safetensors.torch import save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tensors, manifest = collect_quant_state(model)
    if not tensors:
        raise RuntimeError("The model has no quantized layers to save")
    weight_path = directory / f"{name}.safetensors"
    manifest_path = directory / f"{name}.json"
    save_file(tensors, str(weight_path), metadata={"format": manifest["format"]})
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    logger.info(
        "Saved %s quantization (%d tensors) to %s",
        manifest["scheme"],
        len(tensors),
        weight_path,
    )
    return str(weight_path)


def read_quant_manifest(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_quant_state(
    model: nn.Module,
    weights_path: str | Path,
    manifest_path: str | Path,
    compute_device: torch.device | str | None = None,
) -> list[str]:
    """Apply a saved quantization manifest to an unquantized model."""
    from safetensors import safe_open

    compute_device = torch.device(compute_device or "cpu")
    manifest = read_quant_manifest(manifest_path)
    applied: list[str] = []
    with safe_open(str(weights_path), framework="pt", device="cpu") as handle:
        by_module: dict[str, list[str]] = {}
        for key in handle.keys():
            by_module.setdefault(key.rsplit(".", 1)[0], []).append(key)
        for name, meta in manifest.get("modules", {}).items():
            parent, attr = _module_by_name(model, name)
            linear = getattr(parent, attr)
            if not isinstance(linear, nn.Linear):
                logger.warning("Skipping %s: not a plain Linear in this model", name)
                continue
            scheme = meta["scheme"]
            if scheme == "w4a8":
                module = QuantLinearW4A8(
                    linear.in_features,
                    linear.out_features,
                    int(meta.get("group_size", 16)),
                )
            else:
                module = QuantLinearW8A8(linear.in_features, linear.out_features)
            local = {
                key.rsplit(".", 1)[1]: handle.get_tensor(key).to(compute_device)
                for key in by_module.get(name, [])
            }
            module.load_quant_tensors(local)
            if linear.bias is not None:
                module.bias = nn.Parameter(
                    linear.bias.detach().to(compute_device).clone(),
                    requires_grad=False,
                )
            setattr(parent, attr, module)
            applied.append(name)
    logger.info("Loaded %d quantized layers from %s", len(applied), weights_path)
    return applied
