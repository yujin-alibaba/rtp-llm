"""Numerical checks for frozen inference plans on SM120."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
    "SM120 only",
)
class TestPrecision(unittest.TestCase):
    def test_packed(self):
        from rtp_llm.models_py.model_desc.rq_precision import (
            CudaF16Linear,
            PackedLinear,
        )

        torch.manual_seed(317)
        for mode, fused in [("fp8", False), ("nvfp4", False), ("fp8", True)]:
            k, n = 3072 if fused else 1024, 256
            w = torch.randn((k, n), dtype=torch.bfloat16, device="cuda") / 32
            w.requires_grad_()
            op = PackedLinear(CudaF16Linear(w), mode, 0.0625, fused)
            for m in [0, 1, 17, 100, 129, 400]:
                x = torch.randn(
                    (m, 2 * k * (2 if fused else 1)), dtype=w.dtype, device=w.device
                )[:, ::2].requires_grad_()
                y = op(x)
                r = x
                if fused:
                    a, b = x.chunk(2, -1)
                    r = F.silu(a) * b
                ref = r @ w
                dy = torch.randn_like(y)
                expected = torch.autograd.grad(ref, (x, w), dy)
                actual = torch.autograd.grad(y, (x, w), dy, retain_graph=True)
                for got, want in zip(actual, expected):
                    torch.testing.assert_close(got, want)
                err = (y.float() - ref.float()).norm() / ref.float().norm().clamp_min(
                    1e-6
                )
                self.assertLess(float(err.detach()), 0.25 if mode == "nvfp4" else 0.07)
                with torch.no_grad():
                    torch.testing.assert_close(y, op(x.contiguous()), atol=0, rtol=0)
                    self.assertFalse(torch.count_nonzero(op(torch.zeros_like(x))))

    def test_fp8_o_producer(self):
        from rtp_llm.models_py.model_desc.rq_precision import (
            CudaF16Linear,
            PackedLinear,
        )

        torch.manual_seed(91)
        for k, n in ((128, 128), (1152, 256), (2048, 1024)):
            w = torch.randn((k, n), dtype=torch.bfloat16, device="cuda") / 32
            w.requires_grad_()
            proj = CudaF16Linear(w)
            plain = PackedLinear(proj, "fp8", 0.0625)
            fast = PackedLinear(proj, "fp8", 0.0625, plain_fp8=True)
            self.assertTrue(fast.plain_fp8)
            self.assertFalse(plain.plain_fp8)
            self.assertFalse(PackedLinear(proj, "fp8", 0.07, plain_fp8=True).plain_fp8)
            for m in (0, 1, 17, 100, 200, 736):
                x = torch.randn((m, 2*k), device=w.device, dtype=w.dtype)[:, ::2]
                x[::5] *= 64  # exercise saturation
                x.requires_grad_()
                y = fast(x)
                with torch.no_grad():
                    torch.testing.assert_close(y, plain(x), rtol=0, atol=0)
                    torch.testing.assert_close(y, fast(x.contiguous()), rtol=0, atol=0)
                dy = torch.randn_like(y)
                ref = torch.autograd.grad(x @ w, (x, w), dy)
                for got, want in zip(torch.autograd.grad(y, (x, w), dy), ref):
                    torch.testing.assert_close(got, want)

    def test_plan_sharing_and_fallback(self):
        from rtp_llm.models_py.model_desc.rq_precision import (
            CudaF16Linear,
            PackedLinear,
            phase_plans,
        )

        def proj():
            return CudaF16Linear(
                torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
            )

        model = torch.nn.Module()
        layer = torch.nn.Module()
        layer.self_attn = torch.nn.Module()
        layer.self_attn.qkv_proj = proj()
        layer.self_attn.o_proj = proj()
        layer.mlp = torch.nn.Module()
        layer.mlp.up_proj = proj()
        layer.mlp.down_proj = proj()
        model.layers = torch.nn.ModuleList([layer])
        with patch.dict(
            os.environ,
            RQ_SM120_ACT_SCALE="0.0625",
            RQ_SM120_FUSE_DOWN="0",
            RQ_SM120_FUSE_RMS="0",  # This stub has no RMSNorm weights.
            RQ_SM120_PREFILL_PLAN="fp8,bf16,nvfp4,bf16",
            RQ_SM120_DECODE_PLAN="fp8,bf16,fp8,bf16",
        ):
            pre, dec = phase_plans(model)
        self.assertIsInstance(pre[0].self_attn.qkv_proj, PackedLinear)
        self.assertIs(pre[0].self_attn.qkv_proj, dec[0].self_attn.qkv_proj)
        self.assertIsNot(pre[0].mlp.up_proj, dec[0].mlp.up_proj)
        self.assertIs(pre[0].mlp.down_proj, layer.mlp.down_proj)
        self.assertIsInstance(layer.self_attn.qkv_proj, CudaF16Linear)
        self.assertIsInstance(layer.mlp.up_proj, CudaF16Linear)

    def test_invalid(self):
        from rtp_llm.models_py.model_desc.rq_precision import parse_plan, phase_plans

        for plan in ("", "fp4", "nvfp4,fp8", "fp8,fp8,nvfp4,auto"):
            with self.assertRaises(ValueError):
                parse_plan(plan)
        with (
            patch.dict(
                os.environ,
                RQ_SM120_ACT_SCALE="1",
                RQ_SM120_FUSE_DOWN="1",
                RQ_SM120_DECODE_PLAN="bf16",
                RQ_SM120_PREFILL_PLAN="nvfp4",
            ),
            self.assertRaises(ValueError),
        ):
            phase_plans(SimpleNamespace(layers=[]))


if __name__ == "__main__":
    unittest.main()
