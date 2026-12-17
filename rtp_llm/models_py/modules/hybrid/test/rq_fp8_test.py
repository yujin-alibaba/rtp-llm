"""Run with the SM120 CUDA wheel. Compare to independent eager PyTorch references."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch


def check(m, k, n, kind, mode):
    from rtp_llm.models_py.model_desc.rq_fp8_ops import project

    x = torch.randn(
        (m, k * (2 if kind == "silu" else 1)),
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    g = (
        torch.randn(k, device=x.device, dtype=x.dtype, requires_grad=True)
        if kind == "norm"
        else None
    )
    w = (
        (torch.randn((n, k), device=x.device) * 75)
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
    )
    ws = torch.full((1, n) if mode == "row" else (1,), 0.00025, device=x.device)
    s = torch.full((1,), 0.004, device=x.device) if mode == "static" else None
    out = project(x, w, ws, g, s, kind, 1e-6, mode)
    z = x.float()
    if kind == "norm":
        z = torch.nn.functional.rms_norm(z, (k,), g.float(), 1.0e-6)
    elif kind == "silu":
        gate, up = z.chunk(2, dim=-1)
        z = torch.nn.functional.silu(gate) * up
    a = z.bfloat16().float().reshape(m, k)
    if mode == "group":
        s = (
            a.view(m, k // 128, 128)
            .abs()
            .amax(-1)
            .div(448)
            .clamp_min(1e-9)
            .repeat_interleave(128, 1)
        )
    elif mode == "row":
        s = a.abs().amax(-1, keepdim=True).div(448).clamp_min(1e-9)
    q = (a / s).clamp(-448, 448).to(w.dtype)
    ref = (q.float() * s) @ (w.float() * ws.reshape(-1, 1)).T
    yclip = torch.clamp(z, -448 * s, 448 * s) if mode == "static" else z
    surrogate = yclip @ (w.float() * ws.reshape(-1, 1)).T
    dy = torch.randn_like(out)
    vars = (x, g) if g is not None else (x,)
    got = torch.autograd.grad(out, vars, dy)
    want = torch.autograd.grad(surrogate, vars, dy.float())
    err = float(
        (ref.detach() - out.detach().float()).norm()
        / ref.detach().norm().clamp_min(1e-6)
    )
    grad = max(
        float((a - b).float().norm() / b.float().norm().clamp_min(1e-6))
        for a, b in zip(got, want)
    )
    assert out.shape == ref.shape and err < 0.015 and grad < 0.001, (
        m,
        k,
        n,
        kind,
        mode,
        err,
        grad,
    )
    with torch.no_grad():
        zeros = project(
            x.zero_(), w, ws, g, None if mode != "static" else s, kind, 1e-6, mode
        )
        assert not torch.count_nonzero(zeros)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
    "SM120 only",
)
class RqFp8Test(unittest.TestCase):
    def test_backward_and_forward(self):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.cuda.manual_seed(287)
            for mode in ("static", "row", "group"):
                for kind in ("norm", "silu", "plain"):
                    if mode == "group" and kind == "norm":
                        continue
                    for m in (0, 1, 17, 100, 129):
                        with self.subTest(mode=mode, kind=kind, m=m):
                            check(m, 3072 if kind == "silu" else 1024, 256, kind, mode)

    def test_reject_incompatible_plans(self):
        from rtp_llm.models_py.model_desc.rq_fp8 import build_plan

        for env in [
            {"RQ_FP8_MODE": "dynamic", "RQ_FP8_FUSE_SILU": "1"},
            {"RQ_FP8_MODE": "group", "RQ_FP8_FUSE_RMS": "1"},
            {"RQ_FP8_MODE": "fp4"},
            {"RQ_FP8_PHASE": "bad"},
            {"RQ_FP8_TARGETS": "attention"},
            {"RQ_FP8_MODE": "row", "RQ_FP8_TARGETS": "o", "RQ_FP8_FUSE_SILU": "1"},
        ]:
            with (
                self.subTest(env=env),
                patch.dict(os.environ, env, clear=True),
                self.assertRaises(ValueError),
            ):
                build_plan(SimpleNamespace(layers=[]))

    def test_shared_scale_loader(self):
        from rtp_llm.model_loader.static_fp8_quant_weight import (
            CompositeWeight,
        )
        from rtp_llm.model_loader.static_fp8_quant_weight import (
            Fp8PerTensorCompressedWeight as Loader,
        )
        from rtp_llm.utils.model_weight import W

        for name in (W.ffn_w13, W.attn_qkv_w):
            loader = object.__new__(Loader)
            loader.dynamic = True
            loader.kernel = SimpleNamespace(name=name)
            key = loader.FP8_SCALE_MAP[name]
            for valid, values in [
                (True, [0.01, 0.01]),
                (False, [0.01, 0.02]),
                (False, []),
                (False, [0.0]),
                (False, [float("inf")]),
            ]:
                src = {name: torch.zeros(2), key: torch.tensor(values)}
                with (
                    patch.dict(os.environ, RQ_FP8_SHARED_SCALES="1"),
                    patch.object(CompositeWeight, "_postprocess", return_value=src),
                ):
                    if valid:
                        result = Loader._postprocess(loader, None, "cuda", None)
                        self.assertEqual(result[key].shape, (1,))
                        self.assertAlmostEqual(result[key].item(), 0.01)
                    else:
                        with self.assertRaises(ValueError):
                            Loader._postprocess(loader, None, "cuda", None)


if __name__ == "__main__":
    unittest.main()
