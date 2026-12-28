import unittest
from argparse import Namespace

from rtp_llm.server.server_args.rq_sm120_preset import (
    PRESET,
    apply_rq_sm120_preset,
    validate_rq_sm120_args,
)


class RqPresetTest(unittest.TestCase):
    def test_default_off(self):
        for given in ({}, {PRESET: "0", "RQ_FP8_ENABLE": "1"}):
            env = given.copy()
            self.assertFalse(apply_rq_sm120_preset(env))
            self.assertEqual(env, given)

    def test_exact_widths_and_dependent_flags(self):
        env = {PRESET: "1"}
        self.assertTrue(apply_rq_sm120_preset(env))
        self.assertEqual(
            list(map(int, env["DECODE_CAPTURE_CONFIG"].split(","))),
            [*range(1, 101), 200, 300, 400],
        )
        for flag in ("DUAL_STREAM", "KV_TAIL_COPY", "CSR_ASYNC_UPLOAD",
                     "REFRESH_DECODE_PLAN", "COMPACT_DECODE_WORKSPACE"):
            self.assertEqual(env["RQ_SM120_" + flag], "1")
        self.assertEqual(env["RQ_ENABLE_CASCADE_GRAPH"], "0")
        self.assertNotIn("KV_CACHE_MEM_MB", env)
        self.assertNotIn("MAX_BATCH_SIZE", env)
        self.assertNotIn("RQ_FP8_ENABLE", env)

    def test_explicit_overrides_and_reentry(self):
        given = {
            PRESET: "1",
            "ENABLE_CUDA_GRAPH": "0",
            "DECODE_CAPTURE_CONFIG": "100,200",
            "RQ_SM120_COMPACT_DECODE_WORKSPACE": "0",
            "RQ_SM120_DUAL_STREAM": "0",
            "RQ_SM120_KV_TAIL_COPY": "0",
            "KV_CACHE_MEM_MB": "4096",
        }
        env = given.copy()
        apply_rq_sm120_preset(env)
        self.assertTrue(given.items() <= env.items())
        snapshot = env.copy()
        apply_rq_sm120_preset(env)
        self.assertEqual(env, snapshot)

    def test_incompatible_overrides_are_atomic(self):
        for key, val in (
            ("RQ_ENABLE_CASCADE_GRAPH", "1"),
            ("RQ_SM120_REFRESH_DECODE_PLAN", "0"),
            ("RQ_SM120_FLASHINFER_DECODE_KV", "0"),
            ("RQ_SM120_PREFILL_PLAN", "fp8"),
            ("RQ_SM120_DECODE_PLAN", "nvfp4"),
            ("RQ_SM120_XQA", "1"),
        ):
            env = {PRESET: "1", key: val}
            with self.assertRaisesRegex(ValueError, key):
                apply_rq_sm120_preset(env)
            self.assertEqual(env, {PRESET: "1", key: val})

    def test_final_cli_values(self):
        validate_rq_sm120_args(Namespace(enable_xqa=False, act_type="BF16"))
        for xqa, dtype in ((True, "bf16"), (False, "fp16")):
            with self.assertRaisesRegex(ValueError, PRESET):
                validate_rq_sm120_args(Namespace(enable_xqa=xqa, act_type=dtype))


if __name__ == "__main__":
    unittest.main()
