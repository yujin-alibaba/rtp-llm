"""Opt-in dense Qwen3 W8A8 plans. Build once before graph capture."""

import copy
import json
import logging
import math
import os

import torch
from torch import nn

from rtp_llm.models_py.kernels.cuda.fp8_kernel import scaled_fp8_per_tensor_quant
from rtp_llm.models_py.model_desc.rq_fp8_ops import project
from rtp_llm.models_py.modules.base.cuda.activation import FusedSiluAndMul
from rtp_llm.models_py.modules.factory.linear.impl.cuda.f16_linear import CudaF16Linear
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_per_tensor_linear import (
    CudaFp8PerTensorLinear,
)


def _clone(module):
    # Share immutable weights, never mutate the BF16 fallback's child modules.
    result = copy.copy(module)
    result._modules = module._modules.copy()
    return result


class FusedProjection(nn.Module):
    def __init__(self, linear, producer, mode, scale):
        super().__init__()
        self.kind = "plain"
        self.eps = 0.0
        self.gamma = None
        if producer is not None:
            if isinstance(producer, FusedSiluAndMul):
                self.kind = "silu"
            else:
                self.kind = "norm"
                self.gamma = producer.weight
                self.eps = producer.variance_epsilon
        self.w = linear.weight.T.contiguous()
        n, k = self.w.shape
        if (
            linear.bias is not None
            or linear.weight_scale.numel() != 1
            or self.w.dtype != torch.float8_e4m3fn
            or k % 16
            or n % 16
            or k > 16384
            or not min(n, k)
        ):
            raise ValueError("RQ FP8 requires aligned bias-free E4M3 dense weights")
        if self.gamma is not None and (
            self.gamma.numel() != k
            or not self.gamma.is_contiguous()
            or self.gamma.device != self.w.device
        ):
            raise ValueError("Invalid RMSNorm parameters for RQ FP8")
        if (
            linear.weight_scale.dtype != torch.float32
            or linear.weight_scale.device != self.w.device
        ):
            raise ValueError(
                "RQ FP8 requires a float32 weight scale on the same device"
            )
        if mode == "static" and (
            scale is None or scale.numel() != 1 or scale.device != self.w.device
        ):
            raise ValueError("RQ FP8 static scale must be a scalar on the same device")
        self.ws = linear.weight_scale.reshape(1)
        if mode == "row":
            self.ws = self.ws.expand(n).contiguous().view(1, n)
        if mode == "group" and (k % 128 or self.kind == "norm"):
            raise ValueError(
                "Group quantization requires K % 128 == 0 and no fused RMS"
            )
        self.mode = mode
        self.scale = scale

    def forward(self, x):
        return project(
            x, self.w, self.ws, self.gamma, self.scale, self.kind, self.eps, self.mode
        )


def build_plan(model):
    """Return (phase, layers). Native checkpoints already contain W8 weights."""
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (12, 0)
        or os.getenv("PPU_HOME")
        or torch.version.hip
    ):
        raise ValueError("RQ FP8 requires NVIDIA SM120")
    mode = os.getenv("RQ_FP8_MODE", "dynamic")
    phase = os.getenv("RQ_FP8_PHASE", "all")
    keys = set(os.getenv("RQ_FP8_TARGETS", "qkv,o,up,down").split(","))
    fused_silu = os.getenv("RQ_FP8_FUSE_SILU") == "1"
    fused_norm = os.getenv("RQ_FP8_FUSE_RMS") == "1"
    if phase not in ("prefill", "decode", "all") or mode not in (
        "static",
        "dynamic",
        "row",
        "group",
    ):
        raise ValueError("Unknown RQ_FP8_PHASE or RQ_FP8_MODE")
    if not keys <= {"qkv", "o", "up", "down"}:
        raise ValueError("Unknown RQ_FP8_TARGETS")
    if (fused_silu and "down" not in keys) or (fused_norm and not keys & {"qkv", "up"}):
        raise ValueError("Requested producer is not in RQ_FP8_TARGETS")
    if mode == "dynamic" and (fused_silu or fused_norm):
        raise ValueError("Global dynamic amax cannot be fused. Choose static or row.")
    if mode == "group" and fused_norm:
        raise ValueError("RMS requires whole rows. Choose static or row.")
    scales = {}
    if mode == "static":
        with open(os.environ["RQ_FP8_SCALES"], encoding="utf8") as f:
            scales = json.load(f)
    layers = []
    converted = 0
    for i, original in enumerate(model.layers):
        layer = _clone(original)
        layer.self_attn = attn = _clone(original.self_attn)
        layer.mlp = mlp = _clone(original.mlp)
        for name, owner, attr, norm in (
            ("qkv", attn, "qkv_proj", "input_layernorm"),
            ("o", attn, "o_proj", None),
            ("up", mlp, "up_proj", "post_attention_layernorm"),
            ("down", mlp, "down_proj", None),
        ):
            linear = getattr(owner, attr)
            if isinstance(linear, CudaFp8PerTensorLinear):
                if phase != "all" or name not in keys:
                    raise ValueError(
                        "Selective BF16 fallback requires a BF16 checkpoint"
                    )
            elif name not in keys:
                continue
            elif (
                isinstance(linear, CudaF16Linear)
                and linear.weight.dtype == torch.bfloat16
            ):
                # Mixed mode only: retain exact BF16 and quantize once at load.
                with torch.no_grad():
                    weight, ws = scaled_fp8_per_tensor_quant(linear.weight.contiguous())
                linear = CudaFp8PerTensorLinear(weight, ws, bias=linear.bias)
                converted += 1
            else:
                raise ValueError("Unsupported RQ FP8 projection")
            scale = None
            if mode == "static":
                value = float(scales[f"{i}.{name}"])
                if not math.isfinite(value) or not 1e-9 <= value <= 1e30:
                    raise ValueError("Invalid calibrated FP8 scale")
                scale = torch.tensor(
                    [value], dtype=torch.float32, device=linear.weight.device
                )
            producer = None
            if norm and fused_norm:
                producer = getattr(layer, norm)
                setattr(layer, norm, nn.Identity())
            if name == "down" and fused_silu:
                producer = mlp.act_fn
                if not isinstance(producer, FusedSiluAndMul):
                    raise ValueError("RQ FP8 SiLU requires gated SwiGLU")
                mlp.act_fn = nn.Identity()
            if producer is not None or mode in ("row", "group"):
                impl = FusedProjection(linear, producer, mode, scale)
            else:
                impl = CudaFp8PerTensorLinear(
                    linear.weight.T,
                    linear.weight_scale,
                    input_scales=scale,
                    bias=linear.bias,
                )
            setattr(owner, attr, impl)
        layers.append(layer)
    logging.getLogger(__name__).info(
        "RQ FP8 plan phase=%s mode=%s targets=%s silu=%s rms=%s converted=%d",
        phase,
        mode,
        sorted(keys),
        fused_silu,
        fused_norm,
        converted,
    )
    return phase, nn.ModuleList(layers)
