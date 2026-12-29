"""Independent checks for the opt-in RQ Prefill and response paths."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch


def inputs(lengths):
    return SimpleNamespace(
        is_prefill=True, is_target_verify=False, is_s_padded=False,
        is_cuda_graph=False, cache_store_inputs=None, sequence_lengths=torch.empty(0),
        input_lengths=torch.tensor(lengths, dtype=torch.int32),
        prefix_lengths=torch.zeros(len(lengths), dtype=torch.int32),
        kv_cache_kernel_block_id_device_by_group=[], position_ids=None,
        dtype=torch.bfloat16,
    )


class TestPipeline(unittest.TestCase):
    def test_admission_with_changing_traffic(self):
        from rtp_llm.models_py.model_desc.rq_prefill_graph import PrefillGraphs

        with patch.dict(os.environ, RQ_SM120_MODE="auto"):
            g = PrefillGraphs(capacity=1, window=5)
        with patch.dict(os.environ, RQ_SM120_MODE="replay"):
            frozen = PrefillGraphs(capacity=1, window=5)
        a, b = (13, 20), (20, 13)
        for key in [a, a] + [(i,) for i in range(1, 50)] + [b, a, b, a]:
            self.assertFalse(g._admit(key))
            self.assertFalse(frozen._admit(key))
            self.assertLessEqual(sum(g.seen.values()), 5)
        self.assertTrue(g._admit(b))
        self.assertFalse(frozen._admit(b))
        g.entries[b] = object()
        self.assertFalse(g._admit(a))
        g.entries.clear()
        g.remaining = 0
        self.assertFalse(g._admit(a))

    def test_hot_layout_policy(self):
        from rtp_llm.models_py.model_desc.rq_prefill_graph import PrefillGraphs

        with patch.dict(os.environ, RQ_SM120_MODE="auto", RQ_SM120_SHARED_EXECUTION="1",
                        RQ_SM120_PREFILL_GRAPH_MIN_HITS="4",
                        RQ_SM120_PREFILL_GRAPH_MAX_TOKENS="809",
                        RQ_SM120_PREFILL_GRAPH_RESERVE_MB="3072"):
            g = PrefillGraphs(capacity=2, window=6)
            self.assertEqual((g.max_tokens, g.reserve_mb), (809, 3072))
            a, b = (11, 23), (23, 11)
            self.assertEqual([g._admit(k) for k in (a,b,a,b,a,b,a,a)],
                             [False]*7+[True])
            with self.assertRaises(ValueError):
                PrefillGraphs(capacity=1, window=3)

    def test_graph_capacity(self):
        from rtp_llm.models_py.model_desc.rq_prefill_graph import PrefillGraphs

        with patch.dict(os.environ):
            os.environ.pop("RQ_SM120_PREFILL_GRAPH_SHARED", None)
            os.environ.pop("RQ_SM120_PREFILL_GRAPH_WINDOW", None)
            os.environ.pop("RQ_SM120_PREFILL_GRAPH_CAPACITY", None)
            self.assertEqual(PrefillGraphs().capacity, 2)
            for val in ("1", "6", "10"):
                os.environ["RQ_SM120_PREFILL_GRAPH_CAPACITY"] = val
                cache = PrefillGraphs()
                self.assertEqual(cache.capacity, int(val))
                self.assertEqual(cache.remaining, 32)
                self.assertEqual(PrefillGraphs(capacity=1).capacity, 1)
            for val in ("0", "11", "-1", "auto"):
                os.environ["RQ_SM120_PREFILL_GRAPH_CAPACITY"] = val
                with self.assertRaises(ValueError):
                    PrefillGraphs()

    def test_graph_window(self):
        from rtp_llm.models_py.model_desc.rq_prefill_graph import PrefillGraphs

        with patch.dict(os.environ, RQ_SM120_PREFILL_GRAPH_CAPACITY="10"):
            for val in ("32", "256", "1024"):
                os.environ["RQ_SM120_PREFILL_GRAPH_WINDOW"] = val
                cache = PrefillGraphs()
                self.assertEqual(cache.remaining, int(val))
                self.assertEqual(cache.capacity, 10)
                self.assertEqual(PrefillGraphs(window=0).remaining, 0)
            for val in ("-1", "31", "1025", "auto"):
                os.environ["RQ_SM120_PREFILL_GRAPH_WINDOW"] = val
                with self.assertRaises(ValueError):
                    PrefillGraphs()

    def test_shared_graph_limits(self):
        from rtp_llm.models_py.model_desc.rq_prefill_graph import PrefillGraphs

        with patch.dict(os.environ, RQ_SM120_PREFILL_GRAPH_SHARED="1",
                        RQ_SM120_PREFILL_GRAPH_CAPACITY="32"):
            cache = PrefillGraphs()
            self.assertTrue(cache.share_scratch)
            self.assertIsNone(cache.scratch)
            self.assertEqual(cache.capacity, 32)
            os.environ["RQ_SM120_PREFILL_GRAPH_CAPACITY"] = "65"
            with self.assertRaises(ValueError):
                PrefillGraphs()

    def test_layout(self):
        from rtp_llm.models_py.model_desc.rq_prefill_graph import _layout

        self.assertNotEqual(_layout(inputs([13, 20]), 33), _layout(inputs([20, 13]), 33))
        for lens in ([], [0], [1, 0], [-1, 2], [2, 4]):
            self.assertIsNone(_layout(inputs(lens), 1))
        for k, v in [
            ("prefix_lengths", torch.ones(1)), ("is_cuda_graph", True),
            ("is_s_padded", True), ("is_target_verify", True),
            ("cache_store_inputs", object()), ("sequence_lengths", torch.ones(1)),
            ("position_ids", torch.ones(1)), ("combo_position_ids", torch.ones(1)),
            ("context_parallel_info", object()), ("kv_cache_kernel_block_id_device_by_group", [0, 1]),
        ]:
            a = inputs([7])
            setattr(a, k, v)
            self.assertIsNone(_layout(a, 7))

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
        "SM120 only",
    )
    @torch.inference_mode()
    @patch.dict(os.environ, RQ_SM120_PREFILL_GRAPH_SHARED="1")
    def test_shared_replay(self):
        from rtp_llm.models_py.model_desc.rq_prefill_graph import PrefillGraphs
        from rtp_llm.models_py.modules.factory.attention.cuda_impl.py_flashinfer_mha import (
            PyFlashinferPrefillImpl,
        )

        cache = PrefillGraphs(window=9, capacity=3)
        dst = torch.zeros(16, 4, device="cuda", dtype=torch.bfloat16)
        buffers, outputs = [], []
        for j, n in enumerate((1, 2, 1, 2, 1, 2, 2, 1, 2)):
            a = inputs([n])
            x = torch.full((n, 4), j + 1, dtype=dst.dtype, device="cuda")
            ids = torch.tensor([j], device="cuda", dtype=torch.int32)
            impl = object.__new__(PyFlashinferPrefillImpl)
            impl.need_rope_kv_cache = True
            impl.rope_impl = None
            impl.fmha_impl = SimpleNamespace(
                q_dtype=torch.bfloat16, kv_dtype=torch.bfloat16, page_size=64, plan_ragged=lambda *_: None,
                g_workspace_buffer=torch.empty(4, device="cuda", dtype=dst.dtype),
                use_graph_scratch=lambda buf: buffers.append(buf) is None,
            )
            impl.fmha_params = SimpleNamespace(page_indice_d=ids, qo_indptr_d=None)

            def fn(z):
                scratch = buffers[-1]
                scratch.copy_(z.sum(0))
                dst.index_copy_(0, ids.long(), scratch[None])
                return z + scratch

            y = cache.run(a, impl, dst, x, fn)
            if j < 4:
                self.assertIsNone(y)
            else:
                outputs.append((y, x * (1 + n)))
                torch.testing.assert_close(dst[j], x.sum(0))
        self.assertEqual(len(buffers), 2)
        self.assertIs(buffers[0], buffers[1])
        for y, expected in outputs:
            torch.testing.assert_close(y, expected)
        with torch.cuda.stream(torch.cuda.Stream()):
            self.assertIsNone(cache.run(a, impl, dst, x, fn))
        # Low free memory must not strand a future request or evict a live graph.
        cache.remaining = 3
        with patch("torch.cuda.mem_get_info", return_value=(1, 2)):
            for _ in range(3):
                self.assertIsNone(cache.run(inputs([3]), impl, dst, x.new_zeros(3, 4), fn))
            self.assertEqual(cache.remaining, 0)
            self.assertEqual(len(cache.entries), 2)
            self.assertIsNotNone(cache.run(a, impl, dst, x, fn))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA only")
    @torch.inference_mode()
    def test_replay_moves_pages_and_preserves_outputs(self):
        from rtp_llm.models_py.model_desc.rq_prefill_graph import PrefillGraphs
        from rtp_llm.models_py.modules.factory.attention.cuda_impl.py_flashinfer_mha import (
            PyFlashinferPrefillImpl,
        )

        cache = PrefillGraphs(window=6, capacity=1)
        dst = torch.zeros(8, 4, device="cuda", dtype=torch.bfloat16)
        snapshots = []
        for j in range(6):
            a = inputs([1, 1])
            x = torch.full((2, 4), j + 1, dtype=dst.dtype, device="cuda")
            impl = object.__new__(PyFlashinferPrefillImpl)
            impl.need_rope_kv_cache = True
            impl.rope_impl = None
            impl.fmha_impl = SimpleNamespace(q_dtype=torch.bfloat16, kv_dtype=torch.bfloat16, page_size=64, plan_ragged=lambda *_: None)
            ids = torch.tensor([j, j + 1], device="cuda")
            impl.fmha_params = SimpleNamespace(page_indice_d=ids, qo_indptr_d=None)

            def fn(z):
                dst.index_copy_(0, ids, z)
                return z * 2

            y = cache.run(a, impl, dst, x, fn)
            if j < 2:
                self.assertIsNone(y)
            else:
                snapshots.append(y)
                torch.testing.assert_close(dst[j:j + 2], x)
        for i, y in enumerate(snapshots):
            torch.testing.assert_close(y, torch.full_like(y, (i + 3) * 2))
        self.assertEqual(len(snapshots), 4)
        self.assertEqual(cache.entries[(1, 1)].hits, 4)
        torch.testing.assert_close(dst[2], torch.full_like(dst[2], 3))
        self.assertIsNone(cache.run(inputs([2]), impl, dst, x, fn))

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
        "SM120 only",
    )
    def test_rms_quantization_and_ste(self):
        from rtp_llm.models_py.model_desc.rq_precision import CudaF16Linear, PackedLinear
        from rtp_llm.models_py.modules.base.cuda.norm import RMSNorm

        torch.manual_seed(7363)
        for k in (128, 1024, 1536):
            w = (torch.randn(k, 256, device="cuda", dtype=torch.bfloat16) / k**0.5).requires_grad_()
            g = torch.randn(k, device="cuda", dtype=w.dtype, requires_grad=True)
            op = PackedLinear(CudaF16Linear(w), "fp8", 0.0625, norm=RMSNorm(g))
            for m in (0, 1, 19, 100, 337):
                x = torch.randn(m, k * 2, device="cuda", dtype=w.dtype)[:, ::2].requires_grad_()
                r = x.float()
                r = (r * torch.rsqrt(r.square().mean(-1, keepdim=True) + 1e-6) * g.float()).to(w.dtype) @ w
                y = op(x)
                err = (y.float() - r.float()).norm() / r.float().norm().clamp_min(1e-6)
                self.assertLess(err.detach().item(), 0.07)
                dy = torch.randn_like(y)
                grad = torch.autograd.grad(y, (x, g, w), dy)
                for got, want in zip(grad, torch.autograd.grad(r, (x, g, w), dy)):
                    torch.testing.assert_close(got, want)
                with torch.no_grad():
                    torch.testing.assert_close(y, op(x.contiguous()), atol=0, rtol=0)
                    self.assertFalse(torch.count_nonzero(op(torch.zeros_like(x))))


if __name__ == "__main__":
    unittest.main()
