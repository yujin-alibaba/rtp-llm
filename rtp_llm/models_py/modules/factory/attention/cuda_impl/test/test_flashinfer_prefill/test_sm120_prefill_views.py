"""Verify the opt-in SM120 ragged prefill shortcut and its fallback."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from rtp_llm.models_py.modules.factory.attention.cuda_impl import (
    py_flashinfer_mha as mha,
)


class TestSm120DecodePlan(unittest.TestCase):
    def test_graph_scratch_bounds(self):
        # Synthetic scheduler offsets in bytes. Even without a split, the
        # wrapper requires valid storage. The shape is not a live KV length.
        info = [64, 0, 64 * 16 * 128 * 4, 0, 256, 512, 800, 784, 1, 1]
        size = mha._rq_decode_workspace_bytes
        self.assertEqual(size("0.6.6", info, 16, 128), (528384, 4096))
        self.assertEqual(size("0.6.6", iter(info), 16, 128), (528384, 4096))
        self.assertEqual(size("0.6.6", info[:-1] + [0], 16, 128), (4096, 4096))
        info[6] = 4095
        self.assertEqual(size("0.6.6", info, 16, 128)[1], 8192)
        for invalid in (None, info[:-1], info + [0], info[:-2] + [0, 1],
                        info[:-1] + [2], [-1] + info[1:], [0] + info[1:]):
            self.assertIsNone(size("0.6.6", invalid, 16, 128))
        self.assertIsNone(size("unverified", info, 16, 128))
        self.assertIsNone(size("0.6.6", info, 16, 64))

    def test_compact_storage_never_enters_full_size_pool(self):
        release = mha.PyFlashinferDecodeAttnOp.__del__
        with patch.object(mha, "release_py_flashinfer_workspace_buffer") as put:
            buf = object()
            release(SimpleNamespace(_rq_compact=True, g_workspace_buffer=buf))
            release(SimpleNamespace(_rq_compact=False))
            put.assert_not_called()
            release(SimpleNamespace(_rq_compact=False, g_workspace_buffer=buf))
            put.assert_called_once_with(buf)

    def test_refresh_only_when_required(self):
        params = SimpleNamespace(
            decode_page_indptr_h=object(),
            page_indice_d=object(),
            paged_kv_last_page_len_h=object(),
        )
        for info, refresh in (
            ([0] * 8 + [1, 0], False),
            ([0] * 8 + [1, 1], True),
            (None, True),
            ([0] * 9, True),
        ):
            wrapper = SimpleNamespace(_plan_info=info, plan=Mock())
            op = SimpleNamespace(
                decode_wrapper=wrapper,
                fmha_params=params,
                local_head_num=16,
                local_kv_head_num=8,
                head_dim_qk=128,
                seq_size_per_block=64,
            )
            with self.subTest(info=info):
                mha.PyFlashinferDecodeAttnOp._refresh_partitioned_decode(op)
                if refresh:
                    wrapper.plan.assert_called_once_with(
                        params.decode_page_indptr_h,
                        params.page_indice_d,
                        params.paged_kv_last_page_len_h,
                        16, 8, 128, 64,
                        q_data_type=torch.bfloat16,
                        kv_data_type=torch.bfloat16,
                        non_blocking=True,
                    )
                else:
                    wrapper.plan.assert_not_called()


class TestSm120Views(unittest.TestCase):
    @staticmethod
    def op():
        # Skip the GPU workspace and JIT for the routing tests.
        return SimpleNamespace(
            direct_qkv=True,
            local_head_num=16,
            local_kv_head_num=8,
            head_dim_qk=128,
            head_dim_vo=128,
        )

    @staticmethod
    def tensors(size, device="cpu"):
        x = torch.randn(size, 32, 128, dtype=torch.bfloat16, device=device)
        return x.split((16, 8, 8), dim=1)

    def test_strides(self):
        op = self.op()
        accept = mha.PyFlashinferPrefillAttnOp.supports_views
        for m in (0, 1, 7, 65):
            q, k, v = self.tensors(m)
            self.assertTrue(accept(op, q, k, v))
            self.assertFalse(accept(op, q.float(), k, v))
            self.assertFalse(accept(op, q, k, v[:, :4]))
            if m > 1:
                self.assertFalse(accept(op, q, k, v.contiguous()))
            op.direct_qkv = False
            self.assertFalse(accept(op, q, k, v))
            op.direct_qkv = True

    def test_cache_order_and_fallback(self):
        q, k, v = self.tensors(17)

        class Fake(mha.PyFlashinferPrefillAttnOp):
            def __init__(self):
                self.__dict__.update(vars(TestSm120Views.op()))
                self.prefill_wrapper = SimpleNamespace(run=self.run)

            def run(self, a, b, c):
                calls.append("run")
                for received, source in zip((a, b, c), (q, k, v)):
                    torch.testing.assert_close(received, source, rtol=0, atol=0)
                return a

            def __del__(self):
                pass

        op = Fake()

        def pack(*args):
            calls.append("pack")
            return torch.cat(args, 1)

        impl = SimpleNamespace(
            need_rope_kv_cache=True,
            rope_impl=None,
            _split_qkv=lambda _: (q, k, v),
            kv_cache_write_op=SimpleNamespace(
                forward=lambda *args: calls.append("write")
            ),
            fmha_impl=op,
            _prepare_fmha_input=pack,
            write_cache_store_impl=None,
            attn_inputs=None,
        )
        with patch.object(
            mha.common, "apply_write_cache_store", lambda *args: calls.append("store")
        ):
            for direct in (True, False):
                calls = []
                op.direct_qkv = direct
                result = mha.PyFlashinferPrefillImplBase.forward(impl, None, None)
                self.assertEqual(
                    calls, ["write"] + ([] if direct else ["pack"]) + ["store", "run"]
                )
                torch.testing.assert_close(result, q)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
        "SM120",
    )
    def test_flashinfer_ragged(self):
        torch.manual_seed(481)
        ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        wrapper = mha.BatchPrefillWithRaggedKVCacheWrapper(ws, backend="fa2")
        for lens in ((97,), (31, 83), (256, 13, 77)):
            ptr = torch.tensor([0, *lens], dtype=torch.int32).cumsum(
                0, dtype=torch.int32
            )
            for no_split in (True, False):
                wrapper.plan(
                    ptr,
                    ptr,
                    16,
                    8,
                    128,
                    128,
                    causal=True,
                    q_data_type=torch.bfloat16,
                    disable_split_kv=no_split,
                )
                q, k, v = self.tensors(sum(lens), "cuda")
                ref = wrapper.run(*torch.cat((q, k, v), dim=1).split((16, 8, 8), dim=1))
                torch.testing.assert_close(wrapper.run(q, k, v), ref, rtol=0, atol=0)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
        "SM120",
    )
    @patch.dict(
        "os.environ",
        RQ_SM120_SPLIT_PREFIX="1",
        RQ_SM120_PREFIX_GROUP="50",
        RQ_CASCADE_SM120_JIT="1",
        RQ_CASCADE_ASYNC_METADATA="1",
    )
    def test_split_prefix_replay(self):
        with patch.dict("os.environ", RQ_SM120_TAIL_SINGLE_CTA="0"):
            self._check_cascade(False)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
        "SM120",
    )
    @patch.dict(
        "os.environ",
        RQ_SM120_SPLIT_PREFIX="1",
        RQ_SM120_PREFIX_GROUP="50",
        RQ_CASCADE_SM120_JIT="1",
        RQ_CASCADE_ASYNC_METADATA="1",
        RQ_SM120_TAIL_SINGLE_CTA="1",
    )
    def test_single_cta_tail_replay(self):
        import flashinfer

        self._check_cascade(flashinfer.__version__ == "0.6.6")


    def test_small_page_route(self):
        for enabled in ("0", "1"):
            with patch.dict("os.environ", RQ_SM120_SMALL_PAGE_CASCADE=enabled):
                for size in (8, 16, 32, 48, 64, 128):
                    self.assertEqual(
                        mha._rq_cascade_page_supported(size),
                        size == 64 or (size in (16, 32) and enabled == "1"),
                    )

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
        "SM120",
    )
    @patch.dict(
        "os.environ",
        RQ_SM120_SPLIT_PREFIX="1",
        RQ_SM120_PREFIX_GROUP="50",
        RQ_CASCADE_SM120_JIT="1",
        RQ_CASCADE_ASYNC_METADATA="1",
        RQ_SM120_SMALL_PAGE_CASCADE="1",
    )
    def test_small_page_replay(self):
        import flashinfer

        for size in (16, 32):
            for flag in ("0", "1"):
                with patch.dict("os.environ", RQ_SM120_TAIL_SINGLE_CTA=flag):
                    self._check_cascade(
                        flag == "1" and flashinfer.__version__ == "0.6.6", size
                    )

    def _check_cascade(self, expect_single_cta, page_size=64):
        from flashinfer import BatchDecodeWithPagedKVCacheWrapper

        torch.manual_seed(200)
        ws = torch.empty(128 * 1024**2, dtype=torch.uint8, device="cuda")

        def run(m):
            cas = mha.RqCascadeDecodeGraph(ws, m, 24)
            plain = BatchDecodeWithPagedKVCacheWrapper(ws, "HND")
            q = torch.randn(m, 16, 128, dtype=torch.bfloat16, device="cuda")
            kv = torch.randn((m * 22, 2, 8, page_size, 128), dtype=q.dtype, device=q.device)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for j, n in enumerate((0, 19, 4, 16, 19, 19, 0)):
                    pages = n + 1
                    ptr = torch.arange(m + 1, dtype=torch.int32) * pages
                    ids = torch.arange(m * pages, dtype=torch.int32).reshape(m, pages)
                    for k in range(0, m, 100):
                        ids[k : k + 100, :n] = ids[k, :n].clone()
                    if j == 3:
                        ids[-20:, 0] += 7
                    ids = (ids.flatten() + j * 17) % (22 * m)
                    lens = torch.full((m,), 1 + (j * 8) % page_size, dtype=torch.int32)
                    if j == 4:
                        lens = torch.arange(m, dtype=torch.int32) % page_size + 1
                    if j == 5:
                        # Different tail lengths per row, same graph and KV pool.
                        # Remove a full page from alternating rows.
                        keep = torch.ones((m, pages), dtype=torch.bool)
                        keep[::2, -2] = False
                        ids = ids.reshape(m, pages)[keep]
                        ptr[1:] = keep.sum(1).cumsum(0).int()
                    if j == 6:
                        # Empty padded query at the end of a bucket.
                        ptr[-1] = ptr[-2]
                        ids = ids[:-1]
                        lens[-1] = 0
                    plain.plan(
                        ptr,
                        ids,
                        lens,
                        16,
                        8,
                        128,
                        page_size,
                        q_data_type=q.dtype,
                        kv_data_type=q.dtype,
                    )
                    ref = plain.run(q, kv)
                    cas.plan(ptr, ids, lens, 16, 8, 128, page_size)
                    self.assertEqual(
                        cas.prefix_offsets[1], (n - int(j == 5)) if n * page_size >= 256 else 1
                    )
                    self.assertEqual(cas.single_cta_active, expect_single_cta)
                    for _ in range(3):
                        eager = cas.run(q, kv)
                    if j == 0:
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, stream=stream):
                            out = cas.run(q, kv)
                    g.replay()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(out, eager, atol=0, rtol=0)
                    torch.testing.assert_close(out, ref, atol=0.01, rtol=0.02)

        for m in (100, 200, 300, 400):
            run(m)


if __name__ == "__main__":
    unittest.main()
