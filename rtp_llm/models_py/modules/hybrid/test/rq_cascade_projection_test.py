import unittest

import torch


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
    "SM120 only",
)
class TestCascadeProjection(unittest.TestCase):
    def test_merge_projection_and_backward(self):
        from rtp_llm.models_py.model_desc.rq_fp8_ops import (
            _merge_quantize,
            cascade_projection,
        )
        from rtp_llm.models_py.model_desc.rq_precision import (
            CudaF16Linear,
            PackedLinear,
            scaled_fp8_per_tensor_quant,
        )
        from rtp_llm.models_py.modules.factory.attention.cuda_impl.py_flashinfer_mha import (
            _rq_cascade_merge,
        )

        torch.manual_seed(4219)
        merge = _rq_cascade_merge()
        h, d = 16, 128
        w = torch.randn(h*d, 256, device="cuda", dtype=torch.bfloat16) / 32
        w.requires_grad_()
        proj = PackedLinear(CudaF16Linear(w), "fp8", 0.0625, plain_fp8=True)
        for m in (0, 1, 17, 100, 200, 300, 400):
            v = torch.randn(m, h, d, device="cuda", dtype=w.dtype)
            p = torch.randn_like(v)
            v[::5] *= 64
            l, r = torch.randn(2, m, h, device="cuda").unbind()
            mask = torch.arange(m, device="cuda") % 3 != 0
            p[~mask] = float("nan")
            r[~mask] = float("nan")
            if m:
                z = v.clone()
                merge(z, l.clone(), p, r, mask)
                expected = scaled_fp8_per_tensor_quant(z.flatten(1), proj.sx)[0]
                got = _merge_quantize(v, l, p, r, mask, proj.sx)
                self.assertTrue(torch.equal(got.view(torch.uint8), expected.view(torch.uint8)))
            with torch.no_grad():
                y = cascade_projection(v, l, p, r, mask, proj)
                if m:
                    self.assertTrue(torch.equal(y, proj(z.flatten(1))))
            # Two candidate rows can share the same prefix state. Verify
            # accumulation into the source rather than independent copies.
            rows = torch.arange(m, device="cuda") // 2
            t = v.detach().requires_grad_()
            u = torch.randn_like(p).requires_grad_()
            a = l.detach().requires_grad_()
            b = torch.randn_like(l).requires_grad_()
            args = (t, a, u, b, w)
            y = cascade_projection(t, a, u[rows], b[rows], mask, proj)
            beta = torch.where(mask[:, None], torch.sigmoid((b[rows]-a)*0.6931471805599453), 0.0)
            x = (1-beta[..., None])*t.float() + beta[..., None]*u[rows].float()
            ref = x.to(w.dtype).flatten(1) @ w
            dy = torch.randn_like(y)
            for actual, target in zip(
                torch.autograd.grad(y, args, dy), torch.autograd.grad(ref, args, dy)
            ):
                torch.testing.assert_close(actual, target, atol=2e-5, rtol=2e-5)

    def test_graph_updates(self):
        from rtp_llm.models_py.model_desc.rq_fp8_ops import _merge_quantize

        v, p = torch.randn(2, 100, 16, 128, device="cuda", dtype=torch.bfloat16).unbind()
        l, r = torch.randn(2, 100, 16, device="cuda").unbind()
        mask = torch.zeros(100, device="cuda", dtype=torch.bool)
        scale = torch.tensor([0.0625], device="cuda")
        _merge_quantize(v, l, p, r, mask, scale)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y = _merge_quantize(v, l, p, r, mask, scale)
        for n in (0, 99, 23, 100):
            mask.zero_()
            mask[:n] = True
            r.normal_()
            g.replay()
            expected = _merge_quantize(v, l, p, r, mask, scale)
            self.assertTrue(torch.equal(expected.view(torch.uint8), y.view(torch.uint8)))


if __name__ == "__main__":
    unittest.main()
