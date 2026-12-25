import logging
import math
import sys
import unittest
from typing import List

import torch
from attention_ref import compute_flashinfer_decode_reference
from base_attention_test import BaseAttentionTest, compare_tensors

from rtp_llm.models_py.modules.factory.attention.cuda_impl.py_flashinfer_mha import (
    PyFlashinferDecodeAttnOp,
    RqCascadeDecodeGraph,
    _Sm120XQAOp,
)
from rtp_llm.ops.compute_ops import PyAttentionInputs, fill_mla_params, get_typemeta, rtp_llm_ops

logging.basicConfig(level=logging.INFO, format="%(message)s")


class TestRqCascadeLayout(unittest.TestCase):
    """Check page ownership without allocating a GPU workspace."""

    @staticmethod
    def layout(rows):
        graph = RqCascadeDecodeGraph.__new__(RqCascadeDecodeGraph)
        graph.rows = len(rows)
        offsets, pages = [0], []
        for row in rows:
            pages.extend(row)
            offsets.append(len(pages))
        return graph._build_layout(torch.tensor(offsets), torch.tensor(pages))

    def test_mixed_groups_and_noncontiguous_pages(self):
        prefix = [5, 2, 100, 0]
        rows = [prefix + [20 + i] for i in range(20)]
        rows += [[1, 2, 4, i + 30, i + 50] for i in range(20)]
        rows += [[7, 9, 12, 4, 6], [7, 9, 12, 4, 18, 19]]
        po, to, pp, tp, mask = self.layout(rows)
        self.assertEqual(mask, [True] * 20 + [False] * 20 + [True] * 2)
        self.assertEqual(po, [0, 4, 5, 9])
        for i, expected in enumerate(rows):
            g = i // 20
            shared = pp[po[g] : po[g + 1]] if mask[i] else []
            tail = tp[to[i] : to[i + 1]]
            self.assertTrue(tail)
            self.assertEqual(shared + tail, expected)

    def test_last_page_remains_private_and_padding_is_masked(self):
        # Even equal final page IDs do not guarantee a full shared page.
        rows = [[1, 2, 3, 4]] * 20 + [[5, 6, 7, 8, 9]] * 20 + [[]]
        _, _, _, tails, mask = self.layout(rows)
        self.assertEqual(mask, [False] * 20 + [True] * 20 + [False])
        self.assertEqual(tails, [1, 2, 3, 4] * 20 + [9] * 20)

    def test_uniform_layout_matches_generic(self):
        import random
        rng = random.Random(76)
        graph = RqCascadeDecodeGraph.__new__(RqCascadeDecodeGraph)
        for page_size in (16, 32, 64):
            for group_size in (1, 7, 20, 50):
                graph.group_size = group_size
                for n in (1, 17, 100, 113):
                    graph.rows = n
                    for case in range(6):
                        width = (256 // page_size) + 2
                        rows = []
                        for i in range(n):
                            if i % group_size == 0:
                                shared = rng.sample(range(2048), width)
                            row = shared + [rng.randrange(2048)]
                            if case == 1 and i == n // 2:
                                row[-2] += 1
                            if case == 2 and i == n - 1:
                                row = []
                            if case == 3:
                                row = row[:2]
                            if case == 4:
                                row = row[:rng.randrange(width + 1)]
                            if case == 5:
                                row[-1] = 0
                            rows.append(row)
                        offsets, pages = [0], []
                        for row in rows:
                            pages.extend(row)
                            offsets.append(len(pages))
                        args = torch.tensor(offsets), torch.tensor(pages), page_size
                        graph.fast_layout = False
                        expected = graph._build_layout(*args)
                        graph.fast_layout = True
                        self.assertEqual(expected, graph._build_layout(*args))
                        if case in (0, 5):
                            self.assertEqual(expected, graph._uniform_layout(offsets, pages, page_size))

    def test_metadata_extent(self):
        graph = RqCascadeDecodeGraph.__new__(RqCascadeDecodeGraph)
        graph.rows = 2
        for offsets in ([0, 1], [1, 1, 1], [0, 1, 3]):
            with self.assertRaises(ValueError):
                graph._build_layout(torch.tensor(offsets), torch.tensor([2, 3]))


class TestPyFlashinferDecodeAttnOp(BaseAttentionTest):
    """Test suite for PyFlashinferDecodeAttnOp with correctness verification"""

    def _create_attention_inputs(
        self,
        batch_size: int,
        sequence_lengths: List[int],
        seq_size_per_block: int,
        dtype: torch.dtype = torch.float16,
    ) -> PyAttentionInputs:
        """Helper to create PyAttentionInputs for decode"""
        attn_inputs = self._create_attention_inputs_base(
            batch_size=batch_size,
            sequence_lengths=sequence_lengths,
            seq_size_per_block=seq_size_per_block,
        )
        attn_inputs.dtype = get_typemeta(torch.zeros([1], dtype=dtype))
        return attn_inputs

    def _check_params(
        self,
        attn_inputs: PyAttentionInputs,
        batch_size: int,
        sequence_lengths: List[int],
        seq_size_per_block: int,
    ):
        """Check that the prepared parameters match expected values

        This validates that fill_mla_params correctly generates:
        - decode_page_indptr: cumulative count of pages per sequence
        - page_indice: sequential block IDs for all sequences
        - paged_kv_last_page_len: last page length for each sequence
        """
        # Call fill_mla_params to get the actual params
        mla_params = fill_mla_params(
            attn_inputs.prefix_lengths,
            attn_inputs.sequence_lengths,
            attn_inputs.input_lengths,
            attn_inputs.kv_cache_block_id_host,
            seq_size_per_block,
        )

        # Calculate expected values
        expected_page_indptr = [0]
        expected_page_indices = []
        expected_last_page_len = []

        block_offset = 0
        for seq_len in sequence_lengths:
            num_blocks = math.ceil(seq_len / seq_size_per_block)
            expected_page_indptr.append(expected_page_indptr[-1] + num_blocks)

            # Add all block indices for this sequence
            for j in range(num_blocks):
                expected_page_indices.append(block_offset + j)

            # Last page length is the remainder, or full block size if perfectly aligned
            expected_last_page_len.append(
                seq_len % seq_size_per_block or seq_size_per_block
            )
            block_offset += num_blocks

        # Get actual values from mla_params
        actual_page_indptr = mla_params.decode_page_indptr_h.tolist()
        actual_page_indices = mla_params.page_indice_h.tolist()[
            : len(expected_page_indices)
        ]
        actual_last_page_len = mla_params.paged_kv_last_page_len_h.tolist()

        # Verify each parameter
        if actual_page_indptr != expected_page_indptr:
            error_msg = f"page_indptr mismatch:\n  Expected: {expected_page_indptr}\n  Got: {actual_page_indptr}"
            logging.error(error_msg)
            raise AssertionError(error_msg)

        if actual_page_indices != expected_page_indices:
            error_msg = f"page_indices mismatch:\n  Expected: {expected_page_indices}\n  Got: {actual_page_indices}"
            logging.error(error_msg)
            raise AssertionError(error_msg)

        if actual_last_page_len != expected_last_page_len:
            error_msg = f"last_page_len mismatch:\n  Expected: {expected_last_page_len}\n  Got: {actual_last_page_len}"
            logging.error(error_msg)
            raise AssertionError(error_msg)

        # All checks passed
        logging.info(f"✓ fill_mla_params check passed:")
        logging.info(f"  decode_page_indptr: {actual_page_indptr}")
        logging.info(f"  page_indice: {actual_page_indices}")
        logging.info(f"  paged_kv_last_page_len: {actual_last_page_len}")

    def _test_decode_correctness(
        self,
        batch_size: int,
        sequence_lengths: List[int],
        head_num: int = 32,
        head_num_kv: int = 8,
        size_per_head: int = 128,
        seq_size_per_block: int = 64,
    ):
        """Test decode correctness by comparing with flashinfer reference implementation"""

        config = self._create_config(
            head_num=head_num,
            head_num_kv=head_num_kv,
            size_per_head=size_per_head,
            seq_size_per_block=seq_size_per_block,
        )

        attn_inputs = self._create_attention_inputs(
            batch_size, sequence_lengths, config.seq_size_per_block
        )

        # Create PyFlashinferDecodeAttnOp instance
        attn_op = PyFlashinferDecodeAttnOp(config.attn_configs, attn_inputs)

        # Check that prepared parameters match expected values BEFORE calling prepare
        self._check_params(
            attn_inputs, batch_size, sequence_lengths, config.seq_size_per_block
        )

        fmha_params = rtp_llm_ops.FlashInferMlaAttnParams()
        attn_op.set_params(fmha_params)
        params = attn_op.prepare(attn_inputs)

        # Create query input [batch_size, head_num, head_dim]
        local_head_num = config.head_num // config.tp_size
        local_kv_head_num = config.head_num_kv // config.tp_size
        q = self._create_query_tensor(batch_size, local_head_num, config.size_per_head)

        # Create KV cache
        total_blocks = self._calculate_total_blocks(
            sequence_lengths, config.seq_size_per_block
        )
        kv_cache, k_cache, v_cache = self._create_kv_cache(
            total_blocks,
            config.seq_size_per_block,
            local_kv_head_num,
            config.size_per_head,
            dtype=torch.float16,
        )

        # Forward pass through PyFlashinferDecodeAttnOp
        output = attn_op.forward(q, kv_cache, params)

        # Generate block_id_list from attn_inputs for reference computation
        block_id_list = self._generate_block_id_list(
            attn_inputs, sequence_lengths, config.seq_size_per_block
        )

        # Compute reference outputs using flashinfer's single_decode_with_kv_cache
        ref_output_stacked = compute_flashinfer_decode_reference(
            q,
            k_cache,
            v_cache,
            sequence_lengths,
            block_id_list,
            config.seq_size_per_block,
        )

        # Compare outputs
        compare_tensors(
            output,
            ref_output_stacked,
            rtol=1e-2,
            atol=1e-2,
            name=f"Decode output (batch={batch_size}, seq_lens={sequence_lengths})",
        )

        logging.info(
            f"✓ Test passed: batch_size={batch_size}, sequence_lengths={sequence_lengths}"
        )

    def test_sm120_bf16_xqa(self):
        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires SM120 image with BF16 XQA cache")
        cfg = self._create_config(
            head_num=16, head_num_kv=8, size_per_head=128, seq_size_per_block=64
        ).attn_configs
        for lengths in ([1], [63, 64, 65, 127, 128, 129], [737] * 100):
            batch = len(lengths)
            inputs = self._create_attention_inputs(batch, lengths, 64, torch.bfloat16)
            pages = self._calculate_total_blocks(lengths, 64)
            kv, _, _ = self._create_kv_cache(pages, 64, 8, 128, dtype=torch.bfloat16)
            q = torch.randn(batch, 16, 128, device="cuda", dtype=torch.bfloat16)
            results = []
            for cls in (PyFlashinferDecodeAttnOp, _Sm120XQAOp):
                op = cls(cfg, inputs)
                op.set_params(rtp_llm_ops.FlashInferMlaAttnParams())
                params = op.prepare(inputs)
                results.append(op.forward(q, kv, params))
            torch.testing.assert_close(results[1], results[0], rtol=0.02, atol=0.02)

    def test_single_batch_decode(self):
        """Test decode for a single batch"""
        logging.info("\n=== Testing single batch decode ===")
        for head_dim in [128, 256]:
            logging.info(f"\n--- Testing head_dim={head_dim} ---")
            self._test_decode_correctness(
                batch_size=1,
                sequence_lengths=[128],
                size_per_head=head_dim,
            )

    def test_multi_batch_decode(self):
        """Test decode for multiple batches with varying sequence lengths"""
        logging.info("\n=== Testing multi-batch decode ===")
        for head_dim in [128, 256]:
            logging.info(f"\n--- Testing head_dim={head_dim} ---")
            self._test_decode_correctness(
                batch_size=4,
                sequence_lengths=[64, 128, 256, 512],
                size_per_head=head_dim,
            )

    def test_different_block_sizes(self):
        """Test with different block sizes"""
        logging.info("\n=== Testing different block sizes ===")
        for head_dim in [128, 256]:
            for block_size in [16, 32, 64, 128]:
                logging.info(
                    f"\n--- Testing head_dim={head_dim}, block_size={block_size} ---"
                )
                self._test_decode_correctness(
                    batch_size=2,
                    sequence_lengths=[100, 200],
                    size_per_head=head_dim,
                    seq_size_per_block=block_size,
                )

    def test_different_head_configurations(self):
        """Test with different head configurations (GQA)"""
        logging.info("\n=== Testing different head configurations ===")
        test_cases = [
            (32, 32, "MHA"),  # MHA: head_num == head_num_kv (group_size=1)
            (32, 8, "GQA"),  # GQA: head_num > head_num_kv (group_size=4)
            (32, 4, "GQA-4"),  # GQA with group_size=8
        ]

        for head_dim in [128, 256]:
            for head_num, head_num_kv, name in test_cases:
                logging.info(
                    f"\n--- Testing {name}: head_num={head_num}, head_num_kv={head_num_kv}, head_dim={head_dim} ---"
                )
                self._test_decode_correctness(
                    batch_size=2,
                    sequence_lengths=[100, 200],
                    head_num=head_num,
                    head_num_kv=head_num_kv,
                    size_per_head=head_dim,
                )

    def test_edge_case_sequence_lengths(self):
        """Test edge cases with sequence lengths"""
        logging.info("\n=== Testing edge case sequence lengths ===")

        for head_dim in [128, 256]:
            # Sequence length exactly equal to block size
            logging.info(
                f"\n--- Testing seq_len == block_size, head_dim={head_dim} ---"
            )
            self._test_decode_correctness(
                batch_size=1,
                sequence_lengths=[64],
                size_per_head=head_dim,
                seq_size_per_block=64,
            )

            # Sequence length slightly more than block size
            logging.info(f"\n--- Testing seq_len > block_size, head_dim={head_dim} ---")
            self._test_decode_correctness(
                batch_size=1,
                sequence_lengths=[65],
                size_per_head=head_dim,
                seq_size_per_block=64,
            )

            # Very short sequences
            logging.info(f"\n--- Testing short sequences, head_dim={head_dim} ---")
            self._test_decode_correctness(
                batch_size=2,
                sequence_lengths=[10, 20],
                size_per_head=head_dim,
                seq_size_per_block=64,
            )


class TestPyFlashinferDecodeCudaGraph(BaseAttentionTest):
    """Test CUDA graph buffer management for PyFlashinferDecodeAttnOp.

    Verifies the critical invariants that the C++ CUDA graph runner depends on:
    1. prepare() with is_cuda_graph=True sets _fixed_batch_size and wires up
       the decode_wrapper's internal buffers for graph capture.
    2. prepare_for_cuda_graph_replay() only calls fill_params (no plan()),
       correctly updating page tables without reallocating buffers.

    Full forward correctness under CUDA graph capture/replay cannot be tested
    at the Python UT level — that path is exercised by smoke tests with real
    model inference via cuda_graph_runner.cc.
    """

    def _create_cuda_graph_inputs(
        self,
        batch_size: int,
        sequence_lengths: List[int],
        seq_size_per_block: int,
        dtype: torch.dtype = torch.float16,
    ) -> PyAttentionInputs:
        """Create inputs with is_cuda_graph=True, mimicking cuda_graph_runner.cc."""
        attn_inputs = PyAttentionInputs()
        attn_inputs.is_prefill = False
        attn_inputs.is_cuda_graph = True

        seq_t = torch.tensor(sequence_lengths, dtype=torch.int32)
        attn_inputs.sequence_lengths = (seq_t - 1).pin_memory()
        attn_inputs.input_lengths = torch.ones(batch_size, dtype=torch.int32).pin_memory()
        attn_inputs.prefix_lengths = torch.empty(0, dtype=torch.int32).pin_memory()

        kv_cache_block_id = self._create_kv_cache_block_ids(
            batch_size, sequence_lengths, seq_size_per_block
        )
        attn_inputs.kv_cache_kernel_block_id_host = kv_cache_block_id
        attn_inputs.kv_cache_kernel_block_id_device = kv_cache_block_id.cuda()

        attn_inputs.cu_seqlens = torch.arange(
            0, batch_size + 1, dtype=torch.int32, device="cuda"
        )
        attn_inputs.dtype = get_typemeta(torch.zeros([1], dtype=dtype))
        return attn_inputs

    def test_capture_sets_fixed_batch_size(self):
        """prepare() with is_cuda_graph=True must set _fixed_batch_size."""
        config = self._create_config()
        capture_bs = 4
        seq_lens = [64, 128, 256, 512]
        inputs = self._create_cuda_graph_inputs(
            capture_bs, seq_lens, config.seq_size_per_block,
        )

        attn_op = PyFlashinferDecodeAttnOp(config.attn_configs, inputs)
        self.assertTrue(attn_op.enable_cuda_graph)
        self.assertEqual(attn_op.decode_wrapper._fixed_batch_size, 0)

        fmha_params = rtp_llm_ops.FlashInferMlaAttnParams()
        attn_op.set_params(fmha_params)
        attn_op.prepare(inputs)

        self.assertEqual(attn_op.decode_wrapper._fixed_batch_size, capture_bs)
        self.assertTrue(attn_op.decode_wrapper._use_cuda_graph)
        logging.info("_fixed_batch_size correctly set after prepare()")

    def test_replay_does_not_replan(self):
        """prepare_for_cuda_graph_replay() must not call plan().

        Verifies that only fill_params is called by checking that the
        _fixed_batch_size remains unchanged (plan() would reset it).
        """
        config = self._create_config()
        capture_bs = 8
        capture_seq_lens = [64, 128, 256, 512, 64, 128, 256, 512]

        capture_inputs = self._create_cuda_graph_inputs(
            capture_bs, capture_seq_lens, config.seq_size_per_block,
        )
        attn_op = PyFlashinferDecodeAttnOp(config.attn_configs, capture_inputs)
        fmha_params = rtp_llm_ops.FlashInferMlaAttnParams()
        attn_op.set_params(fmha_params)
        attn_op.prepare(capture_inputs)

        self.assertEqual(attn_op.decode_wrapper._fixed_batch_size, capture_bs)

        run_bs = 3
        run_seq_lens = [100, 200, 300]
        run_inputs = self._create_cuda_graph_inputs(
            run_bs, run_seq_lens, config.seq_size_per_block,
        )
        attn_op.prepare_for_cuda_graph_replay(run_inputs)

        # _fixed_batch_size must stay at capture_bs (replay doesn't replan)
        self.assertEqual(attn_op.decode_wrapper._fixed_batch_size, capture_bs)

        # fill_params must have updated the page table buffers on the device
        page_indptr = fmha_params.decode_page_indptr_h
        self.assertIsNotNone(page_indptr)
        # The indptr for run_bs=3 should have run_bs+1 meaningful entries
        # (the rest is padding from capture_bs allocation)
        self.assertGreaterEqual(len(page_indptr), run_bs + 1)
        logging.info(
            f"Replay OK: _fixed_batch_size={attn_op.decode_wrapper._fixed_batch_size}, "
            f"page_indptr[:4]={page_indptr[:run_bs+1].tolist()}"
        )

    def test_replay_updates_page_tables(self):
        """Page table buffers must reflect the replay inputs, not capture inputs."""
        import math

        config = self._create_config(seq_size_per_block=64)
        capture_bs = 4
        capture_seq_lens = [64, 128, 256, 512]
        run_bs = 2
        run_seq_lens = [100, 200]

        capture_inputs = self._create_cuda_graph_inputs(
            capture_bs, capture_seq_lens, config.seq_size_per_block,
        )
        attn_op = PyFlashinferDecodeAttnOp(config.attn_configs, capture_inputs)
        fmha_params = rtp_llm_ops.FlashInferMlaAttnParams()
        attn_op.set_params(fmha_params)
        attn_op.prepare(capture_inputs)

        run_inputs = self._create_cuda_graph_inputs(
            run_bs, run_seq_lens, config.seq_size_per_block,
        )
        attn_op.prepare_for_cuda_graph_replay(run_inputs)

        # Verify page_indptr matches run_seq_lens
        page_indptr = fmha_params.decode_page_indptr_h.tolist()
        expected_blocks = [math.ceil(s / 64) for s in run_seq_lens]
        expected_indptr = [0]
        for nb in expected_blocks:
            expected_indptr.append(expected_indptr[-1] + nb)

        for i in range(run_bs + 1):
            self.assertEqual(
                page_indptr[i], expected_indptr[i],
                f"page_indptr[{i}] mismatch: expected {expected_indptr[i]}, got {page_indptr[i]}",
            )

        # Verify last_page_len
        last_page_len = fmha_params.paged_kv_last_page_len_h.tolist()
        for i, seq_len in enumerate(run_seq_lens):
            expected = seq_len % 64 or 64
            self.assertEqual(
                last_page_len[i], expected,
                f"last_page_len[{i}] mismatch: expected {expected}, got {last_page_len[i]}",
            )
        logging.info(f"Page table update OK: indptr={expected_indptr}, last_page_len={[s % 64 or 64 for s in run_seq_lens]}")


if __name__ == "__main__":
    unittest.main()
