"""Exercise the packed attention metadata transfer in a fresh process."""
import unittest

import torch
from rtp_llm.ops.compute_ops import rtp_llm_ops


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestPageIndexTransfer(unittest.TestCase):
    def test_live_views(self):
        # Grow, shrink, then regrow within a fixed allocation. Change IDs
        # every call so that a stale page table cannot satisfy the check.
        for prefill in (True, False):
            p = rtp_llm_ops.FlashInferMlaAttnParams()
            for iteration, n in enumerate((300, 1, 2, 33, 256, 299, 300)):
                index = torch.arange(n, dtype=torch.int32)
                table = torch.arange(n * 16, dtype=torch.int32).view(n, 16)
                table += iteration * 10000
                empty = torch.empty(0, dtype=torch.int32)
                if prefill:
                    prefix = (index % 3) * 64
                    inputs = 1 + index % 7
                    lengths = prefix + inputs
                    sequence = empty
                else:
                    prefix = empty
                    sequence = (index * 17 + iteration + 62) % 900
                    lengths = sequence + 1
                    inputs = torch.ones_like(index)
                p.fill_params(prefix, sequence, inputs, table, 64, iteration > 0)
                if not iteration:
                    base = p.page_indice_d.data_ptr()
                self.assertEqual(base, p.page_indice_d.data_ptr())
                valid = torch.arange(16)[None, :] * 64 < lengths[:, None]
                self.assertTrue(torch.equal(p.page_indice_d.cpu(), table[valid]))
                fields = (
                    "batch_indice", "decode_page_indptr", "qo_indptr", "positions",
                    "kvlen", "paged_kv_last_page_len", "prefill_ragged_kv_len_indptr",
                    "reuse_cache_page_indice", "batch_reuse_info_vec",
                )
                for key in fields:
                    self.assertTrue(torch.equal(getattr(p, key + "_d").cpu(), getattr(p, key + "_h")), key)


if __name__ == "__main__":
    unittest.main()
