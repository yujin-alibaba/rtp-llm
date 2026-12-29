"""Experimental SM120 Qwen3 per-phase projections over a BF16 checkpoint."""

import logging
import math
import os

import torch
from torch import nn
from torch.nn import functional as F

from rtp_llm.models_py.kernels.cuda.fp8_kernel import scaled_fp8_per_tensor_quant
from rtp_llm.models_py.model_desc.rq_fp8 import _clone
from rtp_llm.models_py.modules.base import FusedSiluAndMul
from rtp_llm.models_py.modules.factory.linear.impl.cuda.f16_linear import CudaF16Linear


def parse_plan(value):
    if value in ("bf16", "fp8", "nvfp4"):
        return (value,) * 4
    parts = tuple(value.split(","))
    if len(parts) != 4 or not set(parts) <= {"bf16", "fp8", "nvfp4"}:
        raise ValueError("Expected one precision or QKV,O,GateUp,Down precisions")
    return parts


def _pack4(x, scale):
    from flashinfer import fp4_quantize

    q, s = fp4_quantize(x.contiguous(), scale)
    return q.view(torch.float4_e2m1fn_x2), s.flatten().view(torch.float8_e4m3fn)


class PackedLinear(nn.Module):
    """Prepack once. Only the activation is quantized inside the decode graph."""

    def __init__(self, linear, mode, scale, fuse_silu=False, norm=None, plain_fp8=False):
        super().__init__()
        w = linear.weight
        if (
            not isinstance(linear, CudaF16Linear)
            or linear.bias is not None
            or w.dtype != torch.bfloat16
            or not w.is_cuda
            or w.ndim != 2
            or any(d % 128 or d <= 0 for d in w.shape)
        ):
            raise ValueError("Expected an aligned bias-free CUDA BF16 linear")
        if not math.isfinite(scale) or not 1e-9 <= scale <= 1e9:
            raise ValueError("Invalid calibrated activation scale")
        self.register_buffer("source", w, persistent=False)
        self.mode = mode
        self.fuse_silu = fuse_silu
        self.norm = norm
        # Match the reciprocal multiply in the CUDA producer. A power-of-two
        # scale also has an exact reciprocal for the supported scale range.
        self.plain_fp8 = (
            plain_fp8 and mode == "fp8" and norm is None and not fuse_silu
            and math.frexp(scale)[0] == 0.5
        )
        if norm is not None and (
            mode != "fp8" or fuse_silu or w.size(1) > 8192
            or norm.weight.shape != (w.size(1),)
            or norm.weight.device != w.device
            or norm.weight.dtype not in (torch.bfloat16, torch.float32)
            or not norm.weight.is_contiguous()
            or not math.isfinite(norm.variance_epsilon)
            or norm.variance_epsilon <= 0
        ):
            raise ValueError("Invalid FP8 RMSNorm producer")
        if fuse_silu and mode != "fp8":
            raise ValueError("Only FP8 down supports fused SwiGLU")
        sx = torch.tensor([scale], device=w.device, dtype=torch.float32)
        self.register_buffer("sx", sx, persistent=False)
        with torch.no_grad():
            if mode == "fp8":
                qw, sw = scaled_fp8_per_tensor_quant(w.contiguous())
            elif mode == "nvfp4":
                qw, sw = _pack4(w, sx.reciprocal())
            else:
                raise ValueError("Expected fp8 or nvfp4")
        self.register_buffer("qw", qw.T, persistent=False)
        self.register_buffer("sw", sw, persistent=False)

    def forward(self, x):
        k = self.source.size(1)
        if x.dtype != torch.bfloat16 or x.size(-1) != k * (2 if self.fuse_silu else 1):
            raise ValueError("Invalid packed projection input")
        grad = torch.is_grad_enabled() and (
            x.requires_grad or self.source.requires_grad
            or (self.norm is not None and self.norm.weight.requires_grad)
        )
        if grad or not x.numel():
            ref = x
            if self.norm is not None:
                from rtp_llm.models_py.model_desc.rq_fp8_ops import _reference

                ref = _reference(
                    x, self.norm.weight, "norm", self.norm.variance_epsilon
                ).to(x.dtype)
            if self.fuse_silu:
                gate, up = x.chunk(2, dim=-1)
                ref = F.silu(gate) * up
            ref = F.linear(ref, self.source)
            if not x.numel():
                return ref

        flat = x.reshape(-1, x.size(-1)).contiguous()
        if grad:
            flat = flat.detach()
        if self.fuse_silu or self.norm is not None or self.plain_fp8:
            from rtp_llm.models_py.model_desc.rq_fp8_ops import _produce

            m = flat.size(0)
            q = flat.new_empty((m, k), dtype=torch.float8_e4m3fn)
            s = self.sx
            if self.norm is not None:
                # RMS requires one reduction over the complete row.
                block = 1 << (k - 1).bit_length()
                _produce[(m,)](
                    flat, self.norm.weight, q, s, k, "norm",
                    self.norm.variance_epsilon, "static", block, num_warps=4,
                )
            else:
                _produce[(m * ((k + 1023) // 1024),)](
                    flat, None, q, s, k, "plain" if self.plain_fp8 else "silu",
                    0.0, "static", 1024, num_warps=4,
                )
        elif self.mode == "fp8":
            q, s = scaled_fp8_per_tensor_quant(flat, self.sx)
        else:
            q, s = _pack4(flat, self.sx)
        y = torch._scaled_mm(
            q,
            self.qw,
            scale_a=s,
            scale_b=self.sw,
            out_dtype=x.dtype,
            use_fast_accum=self.mode == "fp8",
        )
        y = y.reshape(*x.shape[:-1], self.source.size(0))
        if grad:
            # Straight-through surrogate for X and W. Repack after weight updates.
            return y + (ref - ref.detach())
        return y


def phase_plans(model):
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (12, 0)
        or torch.version.hip
        or os.getenv("PPU_HOME")
    ):
        raise ValueError("RQ phase plans require NVIDIA SM120")
    pre, dec = (
        parse_plan(os.getenv("RQ_SM120_" + name + "_PLAN", "bf16"))
        for name in ("PREFILL", "DECODE")
    )
    scale = float(os.environ["RQ_SM120_ACT_SCALE"])
    fuse = os.getenv("RQ_SM120_FUSE_DOWN") == "1"
    if fuse and "fp8" not in (pre[3], dec[3]):
        raise ValueError("Fused SwiGLU needs an FP8 down projection")
    cast_o = os.getenv("RQ_SM120_FP8_O_PRODUCER") == "1"
    merge_o = (
        os.getenv("RQ_SM120_MERGE_FP8_O") == "1"
        and math.frexp(scale)[0] == 0.5
    )
    fuse_rms = os.getenv("RQ_SM120_FUSE_RMS") == "1"
    if fuse_rms and "fp8" not in (pre[0], pre[2], dec[0], dec[2]):
        raise ValueError("RMS fusion needs an FP8 QKV or GateUp projection")
    cache = {}

    def build(plan):
        if plan == ("bf16",) * 4:
            return model.layers
        result = []
        for i, orig in enumerate(model.layers):
            layer = _clone(orig)
            layer.self_attn = _clone(orig.self_attn)
            layer.mlp = _clone(orig.mlp)
            for mode, (owner, attr) in zip(
                plan,
                (
                    (layer.self_attn, "qkv_proj"),
                    (layer.self_attn, "o_proj"),
                    (layer.mlp, "up_proj"),
                    (layer.mlp, "down_proj"),
                ),
            ):
                if mode == "bf16":
                    continue
                fused = fuse and attr == "down_proj" and mode == "fp8"
                if fused:
                    if not isinstance(owner.act_fn, FusedSiluAndMul):
                        raise ValueError("Fused down requires SwiGLU")
                    owner.act_fn = nn.Identity()
                norm = None
                if fuse_rms and mode == "fp8" and attr in ("qkv_proj", "up_proj"):
                    name = (
                        "input_layernorm" if attr == "qkv_proj"
                        else "post_attention_layernorm"
                    )
                    norm = getattr(layer, name)
                    setattr(layer, name, nn.Identity())
                key = (i, attr, mode)
                if key not in cache:
                    cache[key] = PackedLinear(
                        getattr(owner, attr), mode, scale, fused, norm,
                        plain_fp8=cast_o and attr == "o_proj",
                    )
                setattr(owner, attr, cache[key])
                if merge_o and attr == "o_proj" and mode == "fp8":
                    owner.rq_merge_o = True
            result.append(layer)
        return nn.ModuleList(result)

    p = build(pre)
    d = p if pre == dec else build(dec)
    logging.getLogger(__name__).info(
        "RQ_SM120_PLAN prefill=%s decode=%s packed=%d", pre, dec, len(cache)
    )
    return p, d
