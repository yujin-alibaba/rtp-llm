"""Check PG planner fallbacks and shared graph scratch ownership."""

import unittest
from unittest.mock import patch

import torch
from rtp_llm.models_py.modules.factory.attention.cuda_impl import (
    py_flashinfer_mha as mha,
)


class TestGraphScratch(unittest.TestCase):
    def test_release_only_owned_buffer(self):
        op = object.__new__(mha.PyFlashinferPrefillAttnOp)
        op.backend = "auto"
        owned = torch.empty(128, dtype=torch.uint8)
        scratch = torch.empty_like(owned)
        op.g_workspace_buffer = owned
        with patch.object(mha, "release_py_flashinfer_workspace_buffer") as put, patch.object(
            mha, "BatchPrefillWithRaggedKVCacheWrapper"
        ) as wrapper:
            self.assertFalse(op.use_graph_scratch(owned))
            self.assertFalse(op.use_graph_scratch(scratch[:1]))
            wrapper.assert_not_called()
            put.assert_not_called()
            self.assertTrue(op.use_graph_scratch(scratch))
            wrapper.assert_called_once_with(scratch, backend="auto")
            self.assertIsNone(op.g_workspace_buffer)
            self.assertFalse(op.use_graph_scratch(scratch))
            del op
            put.assert_called_once_with(owned)


class TestDecodeWorkspace(unittest.TestCase):
    def test_graph_bound_and_reject_unknown_abi(self):
        plan = (124, 0, 1015808, 0, 496, 992, 1504, 1492, 1, 1)
        size = mha._rq_decode_workspace_bytes
        ver = "0.6.9+e87d610f"
        self.assertEqual(size(ver, plan, 16, 128), (1024000, 4096))
        self.assertEqual(size(ver, (600, 0, 0, 0, 2400, 4800, 0, 7204, 1, 0),
                              16, 128), (4096, 12288))
        for changed in (None, plan[:-1], plan[:-2] + (0, 1),
                        plan[:-1] + (2,), (-1,) + plan[1:]):
            self.assertIsNone(size(ver, changed, 16, 128))
        self.assertIsNone(size("0.6.6", plan, 16, 128))
        self.assertIsNone(size(ver, plan, 16, 64))

    def test_cascade_float_bounds_require_known_non_split_prefix(self):
        ver = "0.6.9+e87d610f"
        size = mha._cascade_workspace_bytes
        prefix = (0,) * 13 + (1, 0)
        tail = (124, 0, 1015808, 0, 496, 992, 1504, 1492, 1, 1)
        self.assertEqual(size(ver, prefix, tail, 16, 128), 1024000)
        for invalid in (None, (), prefix[:-1], prefix[:-1] + (1,), (0,) * 15):
            self.assertIsNone(size(ver, invalid, tail, 16, 128))
        self.assertIsNone(size("unknown", prefix, tail, 16, 128))
        self.assertIsNone(size(ver, prefix, tail[:-1], 16, 128))
        self.assertIsNone(size(ver, prefix, tail, 16, 64))

    def test_no_compact_buffers_in_shared_pool(self):
        with patch.object(mha, "release_py_flashinfer_workspace_buffer") as put:
            for compact in (True, False):
                op = object.__new__(mha.PyFlashinferDecodeAttnOp)
                op._rq_compact = compact
                op.g_workspace_buffer = torch.empty(4096, dtype=torch.uint8)
                del op
                self.assertEqual(put.call_count, int(not compact))


class TestUnifiedCascade(unittest.TestCase):
    def test_uniform_and_fallback(self):
        graph = object.__new__(mha.RqCascadeDecodeGraph)
        graph.rows, graph.group_size, graph.min_prefix_pages = 3, 2, 2
        for lengths, ids in [
            ([0, 3, 6, 9], [1, 2, 3, 1, 2, 4, 7, 8, 9]),
            ([0, 3, 6, 9], [1, 2, 3, 1, 4, 4, 7, 8, 9]),
            ([0, 2, 5, 7], [1, 2, 1, 2, 3, 2, 3]),
        ]:
            args = (torch.tensor(lengths), torch.tensor(ids))
            graph.fast_layout = False
            expected = graph._build_layout(*args)
            graph.fast_layout = True
            self.assertEqual(graph._build_layout(*args), expected)


if __name__ == "__main__":
    unittest.main()
