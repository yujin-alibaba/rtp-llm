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
