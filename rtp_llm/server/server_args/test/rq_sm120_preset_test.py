import unittest
from argparse import Namespace

from rtp_llm.server.server_args.rq_sm120_preset import (
    PRESET,
    configure_decode_inventory,
    graph_cli_overrides,
    apply_rq_sm120_preset,
    bound_rq_decode_graphs,
    validate_rq_sm120_args,
    validate_rq_profile,
)


class RqPresetTest(unittest.TestCase):
    def test_rq_pg_contracts(self):
        for profile in ("rq", "pg"):
            pg = profile == "pg"
            env = {"RQ_PROFILE": profile}
            self.assertFalse(apply_rq_sm120_preset(env))
            self.assertNotIn("RQ_SM120_DUAL_STREAM", env)
            for key in ("ENABLE_PROMPT_GENERATOR", "ENABLE_OUTPUT_VOCAB_PRUNING",
                        "RQ_COMPACT_CSR", "RQ_LEGACY_MASKED_NORMALIZATION"):
                self.assertEqual(env[key], str(int(pg)))
                with self.assertRaisesRegex(ValueError, key):
                    apply_rq_sm120_preset({**env, key: str(int(not pg))})
            args = Namespace(enable_prompt_generator=pg, enable_output_vocab_pruning=pg)
            validate_rq_profile(args, env)
            args.enable_prompt_generator = not pg
            with self.assertRaises(ValueError):
                validate_rq_profile(args, env)

    def test_auto_uses_the_same_execution_settings_without_selecting_a_writer(self):
        shared = []
        for profile in ("rq", "pg"):
            e = {"RQ_PROFILE": profile, "RQ_SM120_MODE": "auto"}
            self.assertTrue(apply_rq_sm120_preset(e))
            shared.append({k: v for k, v in e.items() if k.startswith("RQ_SM120_")})
            self.assertEqual(e["RQ_SM120_KV_TAIL_COPY"], "1")
            self.assertEqual(e["RQ_SM120_KV_DELTA"], "0")
            self.assertEqual(e["RQ_SM120_BEAM_LAST_TOKEN"], "1")
            self.assertEqual(e["RQ_SM120_PREFILL_GRAPH"], "1")
            for key in ("RQ_ENABLE_CASCADE_GRAPH", "RQ_SM120_FLASHINFER_DECODE_KV",
                        "DECODE_CAPTURE_CONFIG", "KV_CACHE_MEM_MB", "CONCURRENCY_LIMIT",
                        "RQ_SM120_FUSED_QK", "WARM_UP"):
                self.assertNotIn(key, e)
            again = dict(e)
            apply_rq_sm120_preset(again)
            self.assertEqual(again, e)
        self.assertEqual(*shared)

    def test_auto_preserves_graph_and_rollback_controls(self):
        e = dict(RQ_PROFILE="pg", RQ_SM120_MODE="auto", RQ_ENABLE_CASCADE_GRAPH="1",
                 RQ_SM120_FLASHINFER_DECODE_KV="0", ENABLE_FULL_PREFILL_CUDA_GRAPH="1",
                 RQ_SM120_KV_COPY="off", RQ_SM120_BEAM_IO="off",
                 DECODE_CAPTURE_CONFIG="128,256", PREFILL_CAPTURE_CONFIG="2048:128")
        given = dict(e)
        apply_rq_sm120_preset(e)
        self.assertTrue(given.items() <= e.items())
        self.assertNotIn("RQ_SM120_PREFILL_GRAPH", e)
        self.assertEqual(e["RQ_SM120_KV_TAIL_COPY"], "0")
        self.assertEqual(e["RQ_SM120_BEAM_LAST_TOKEN"], "0")
        with self.assertRaisesRegex(ValueError, "RQ_PROFILE"):
            apply_rq_sm120_preset({"RQ_SM120_MODE": "auto"})
        with self.assertRaisesRegex(ValueError, "REFRESH_DECODE_PLAN"):
            apply_rq_sm120_preset(dict(RQ_PROFILE="rq", RQ_SM120_MODE="auto",
                RQ_SM120_FLASHINFER_DECODE_KV="1", RQ_SM120_REFRESH_DECODE_PLAN="0"))

    def test_grouped_settings(self):
        for mode in ("single", "throughput"):
            env = {"RQ_PROFILE": "pg", "RQ_SM120_MODE": mode, "RQ_ENABLE_CASCADE_GRAPH": "1",
                   "RQ_SM120_KV_COPY": "tail", "RQ_SM120_BEAM_IO": "packed"}
            self.assertTrue(apply_rq_sm120_preset(env))
            self.assertEqual(env["RQ_SM120_DUAL_SINGLE_PREFILL"], str(int(mode == "single")))
            self.assertEqual(env["RQ_SM120_BEAM_PACK_OUTPUT"], "1")
            self.assertEqual(env["RQ_SM120_KV_DELTA"], "0")
            self.assertNotIn("RQ_SM120_COMPACT_DECODE_WORKSPACE", env)
            again = env.copy()
            apply_rq_sm120_preset(again)
            self.assertEqual(again, env)
        for bad in ({"RQ_SM120_KV_COPY": "typo"}, {"RQ_PROFILE": "typo"},
                    {"RQ_SM120_MODE": "off", PRESET: "1"},
                    {"RQ_SM120_BEAM_IO": "off", "RQ_SM120_BEAM_ASYNC_IO": "1"},
                    {"RQ_SM120_COMPACT_DECODE_WORKSPACE": "1"}):
            snapshot = bad.copy()
            with self.assertRaises(ValueError):
                apply_rq_sm120_preset(bad)
            self.assertEqual(snapshot, bad)

    def test_single_prefill_replay(self):
        env = {"RQ_PROFILE": "rq", "RQ_SM120_MODE": "replay"}
        apply_rq_sm120_preset(env)
        self.assertEqual(env["RQ_SM120_DUAL_SINGLE_PREFILL"], "1")
        self.assertEqual(env["RQ_SM120_BEAM_PACK_OUTPUT"], "1")
        self.assertEqual(env["RQ_SM120_PREFILL_GRAPH_SHARED"], "1")
        self.assertEqual(env["RQ_SM120_PREFILL_GRAPH_CAPACITY"], "64")
        self.assertEqual(env["RQ_SM120_PREFILL_GRAPH_WINDOW"], "512")
        self.assertEqual(env["RQ_LEGACY_MASKED_NORMALIZATION"], "0")
        self.assertNotIn("KV_CACHE_MEM_MB", env)
        self.assertNotIn("CUDA_MPS_PIPE_DIRECTORY", env)

    def test_replay_alignment_is_rq_only_and_overridable(self):
        expected = {
            "RQ_SM120_FUSED_QK": "1",
            "RQ_SM120_COMPACT_DECODE_WORKSPACE": "1",
            "ENABLE_FLASHINFER_TRT_FMHA_V2": "0",
            "ENABLE_PAGED_FLASHINFER_TRT_FMHA_V2": "0",
        }
        for profile in ("rq", "pg"):
            for mode in ("off", "single", "throughput", "replay"):
                env = {"RQ_PROFILE": profile, "RQ_SM120_MODE": mode}
                apply_rq_sm120_preset(env)
                for k, v in expected.items():
                    if (profile, mode) == ("rq", "replay"):
                        self.assertEqual(env[k], v)
                    else:
                        self.assertNotIn(k, env)
        for k, v in expected.items():
            override = "0" if v == "1" else "1"
            env = {"RQ_PROFILE": "rq", "RQ_SM120_MODE": "replay", k: override}
            apply_rq_sm120_preset(env)
            self.assertEqual(env[k], override)
        for k in ("RQ_SM120_FUSED_QK", "RQ_SM120_COMPACT_DECODE_WORKSPACE"):
            for profile, flag in (("pg", "1"), ("rq", "typo")):
                env = {"RQ_PROFILE": profile, "RQ_SM120_MODE": "replay", k: flag}
                old = env.copy()
                with self.assertRaises(ValueError):
                    apply_rq_sm120_preset(env)
                self.assertEqual(env, old)

    def test_shared_policy_uses_graph_backend_not_business_name(self):
        for profile in ("rq", "pg"):
            for full in ("0", "1"):
                env = dict(RQ_PROFILE=profile, RQ_SM120_MODE="auto",
                           ENABLE_FULL_PREFILL_CUDA_GRAPH=full,
                           RQ_SM120_SHARED_EXECUTION="1", MAX_SEQ_LEN="2048")
                apply_rq_sm120_preset(env)
                self.assertEqual(env["RQ_SM120_COMPACT_DECODE_WORKSPACE"], "1")
                for name in ("RQ_SM120_FLASHINFER_DECODE_KV", "RQ_SM120_FUSED_QK",
                             "RQ_ENABLE_CASCADE_GRAPH", "DECODE_CAPTURE_CONFIG"):
                    self.assertNotIn(name, env)
                if full == "1":
                    self.assertEqual(list(map(int, env["PREFILL_CAPTURE_CONFIG"].split(","))),
                                     list(range(64, 2049, 64)))
                    self.assertNotIn("RQ_SM120_PREFILL_GRAPH", env)
                    self.assertNotIn("RQ_SM120_DEFER_PREFILL_PLAN", env)
                else:
                    self.assertNotIn("PREFILL_CAPTURE_CONFIG", env)
                    self.assertEqual(env["RQ_SM120_PREFILL_GRAPH"], "1")
                    self.assertEqual(env["RQ_SM120_DEFER_PREFILL_PLAN"], "1")
                before = env.copy()
                apply_rq_sm120_preset(env)
                self.assertEqual(before, env)

    def test_shared_policy_respects_explicit_resources_and_bounds(self):
        base = dict(RQ_PROFILE="pg", RQ_SM120_MODE="auto",
                    RQ_SM120_SHARED_EXECUTION="1", ENABLE_FULL_PREFILL_CUDA_GRAPH="1")
        for cap in (1, 3, 32, 64):
            for length in (1, 31, 1055, 4096, 8193):
                env = dict(base, MAX_SEQ_LEN=str(length),
                           RQ_SM120_PREFILL_GRAPH_CAPACITY=str(cap))
                apply_rq_sm120_preset(env)
                keys = list(map(int, env["PREFILL_CAPTURE_CONFIG"].split(",")))
                self.assertEqual(keys, sorted(set(keys)))
                self.assertLessEqual(len(keys), cap)
                self.assertEqual(keys[-1], length)
                self.assertGreater(keys[0], 0)
        env = dict(base, PREFILL_CAPTURE_CONFIG="2048:128",
                   RQ_SM120_COMPACT_DECODE_WORKSPACE="0", RQ_ENABLE_CASCADE_GRAPH="1")
        apply_rq_sm120_preset(env)
        self.assertEqual(env["PREFILL_CAPTURE_CONFIG"], "2048:128")
        self.assertEqual(env["RQ_SM120_COMPACT_DECODE_WORKSPACE"], "0")
        self.assertEqual(env["RQ_ENABLE_CASCADE_GRAPH"], "1")
        env = dict(base, ENABLE_CUDA_GRAPH="0")
        apply_rq_sm120_preset(env)
        self.assertNotIn("PREFILL_CAPTURE_CONFIG", env)
        self.assertNotIn("RQ_SM120_COMPACT_DECODE_WORKSPACE", env)

    def test_shared_policy_conflicts_are_atomic(self):
        for k, v in (("RQ_SM120_PREFILL_GRAPH_CAPACITY", "0"),
                     ("RQ_SM120_PREFILL_GRAPH_CAPACITY", "65"),
                     ("MAX_SEQ_LEN", "-1"), ("RQ_SM120_MODE", "replay"),
                     ("RQ_SM120_SHARED_EXECUTION", "true"),
                     ("RQ_SM120_PREFILL_GRAPH", "1")):
            env = dict(RQ_PROFILE="rq", RQ_SM120_MODE="auto",
                       RQ_SM120_SHARED_EXECUTION="1", ENABLE_FULL_PREFILL_CUDA_GRAPH="1")
            env[k] = v
            before = env.copy()
            with self.assertRaises(ValueError):
                apply_rq_sm120_preset(env)
            self.assertEqual(before, env)

    def test_tuning_cli_and_atomic_validation(self):
        env = dict(RQ_SM120_MODE="auto", RQ_PROFILE="rq", RQ_SM120_SHARED_EXECUTION="1",
                   RQ_SM120_PREFILL_GRAPH_WINDOW="64")
        cli = graph_cli_overrides(["--model_type", "qwen_3",
                                   "--rq_sm120_prefill_graph_window", "128",
                                   "--rq_sm120_prefill_graph_min_hits=5"])
        apply_rq_sm120_preset(env, overrides=cli)
        self.assertEqual(env["RQ_SM120_PREFILL_GRAPH_MIN_HITS"], "5")
        self.assertEqual(env["RQ_SM120_PREFILL_GRAPH_WINDOW"], "128")
        for key, value in [("PREFILL_GRAPH_MIN_HITS", "129"), ("PREFILL_GRAPH_MIN_HITS", "1"),
                           ("PREFILL_GRAPH_RESERVE_MB", "2047"), ("PREFILL_GRAPH_MAX_TOKENS", "0"),
                           ("DECODE_GRID_BUDGET", "-1"), ("DECODE_GRID_BUDGET", "33"),
                           ("DECODE_GRID_BUDGET", "2+2"), ("PREFILL_GRAPH_WINDOW", "10")]:
            before = env.copy()
            with self.assertRaises(ValueError):
                apply_rq_sm120_preset(env, overrides={"RQ_SM120_"+key:value})
            self.assertEqual(before, env)

    def test_grid_uses_native_capacity_and_backend(self):
        def resolve(limit, budget, manual=(), **kw):
            env = dict(RQ_SM120_SHARED_EXECUTION="1", RQ_SM120_FLASHINFER_DECODE_KV="1",
                       RQ_SM120_DECODE_GRID_BUDGET=str(budget))
            env.update(kw)
            hw = Namespace(enable_cuda_graph=True, decode_capture_batch_sizes=list(manual))
            config = Namespace(py_hw_kernel_config=hw, concurrency_config=Namespace(concurrency_limit=limit))
            configure_decode_inventory(config, env)
            return list(hw.decode_capture_batch_sizes)

        for limit in (1, 77, 146, 333, 600, 1024, 4097):
            old = [n for n in [*range(1,101), *range(200,601,100)] if n <= limit]
            self.assertEqual(resolve(limit, 0), old)
            for budget in (1, 4, 9, 32):
                keys = resolve(limit, budget)
                self.assertEqual(keys, sorted(set(keys)))
                self.assertTrue(set(old).issubset(keys))
                self.assertLessEqual(len(keys)-len(old), budget)
                self.assertLessEqual(max(keys), limit)
                self.assertEqual(keys, resolve(limit, budget, RQ_PROFILE="pg"))
        self.assertEqual(resolve(600, 9), sorted(set(resolve(600,0)).union(range(64,601,64))))
        self.assertEqual(resolve(600, 9, [8, 22]), [8, 22])
        for kv in ({"RQ_SM120_FLASHINFER_DECODE_KV":"0"}, {"RQ_ENABLE_CASCADE_GRAPH":"1"},
                   {"RQ_SM120_SHARED_EXECUTION":"0"}):
            self.assertEqual(resolve(600, 9, **kv), [])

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
                     "REFRESH_DECODE_PLAN", "KV_DELTA"):
            self.assertEqual(env["RQ_SM120_" + flag], "1")
        self.assertEqual(env["RQ_ENABLE_CASCADE_GRAPH"], "0")
        self.assertNotIn("KV_CACHE_MEM_MB", env)
        self.assertNotIn("MAX_BATCH_SIZE", env)
        self.assertNotIn("RQ_FP8_ENABLE", env)

    def test_throughput_requires_both_flags(self):
        flag = "RQ_SM120_BF16_THROUGHPUT"
        only = {flag: "1"}
        self.assertFalse(apply_rq_sm120_preset(only))
        self.assertEqual(only, {flag: "1"})
        for value in ("0", "1", "0"):
            env = {PRESET: "1", flag: value}
            apply_rq_sm120_preset(env)
            self.assertNotIn("CONCURRENCY_LIMIT", env)
            self.assertNotIn("MAX_BATCH_SIZE", env)
            enabled = value == "1"
            self.assertEqual(env["RQ_SM120_DUAL_SINGLE_PREFILL"], "0" if enabled else "1")
            self.assertEqual(env.get("RQ_SM120_DEFER_PREFILL_PLAN"), "1" if enabled else None)
            widths = list(map(int, env["DECODE_CAPTURE_CONFIG"].split(",")))
            self.assertEqual(widths, [*range(1, 101), *range(200, 601 if enabled else 401, 100)])
            hw = Namespace(enable_cuda_graph=True, decode_capture_batch_sizes=widths)
            cfg = Namespace(py_hw_kernel_config=hw, concurrency_config=Namespace(concurrency_limit=300))
            bound_rq_decode_graphs(cfg)
            self.assertEqual(hw.decode_capture_batch_sizes, [*range(1, 101), 200, 300])

    def test_throughput_respects_explicit_overrides(self):
        env = {PRESET: "1", "RQ_SM120_BF16_THROUGHPUT": "1",
               "RQ_SM120_DUAL_SINGLE_PREFILL": "1", "DECODE_CAPTURE_CONFIG": "77",
               "RQ_SM120_DEFER_PREFILL_PLAN": "0", "CONCURRENCY_LIMIT": "99"}
        original = env.copy()
        apply_rq_sm120_preset(env)
        self.assertTrue(original.items() <= env.items())
        snapshot = env.copy()
        apply_rq_sm120_preset(env)
        self.assertEqual(env, snapshot)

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

    def test_rq_graph_capacity(self):
        hw = Namespace(enable_cuda_graph=True, decode_capture_batch_sizes=[])
        cfg = Namespace(
            py_hw_kernel_config=hw,
            concurrency_config=Namespace(concurrency_limit=128),
        )
        for limit in (1, 32, 100, 128, 200, 300, 400, 1024):
            env = {PRESET: "1"}
            apply_rq_sm120_preset(env)
            requested = list(map(int, env["DECODE_CAPTURE_CONFIG"].split(",")))
            hw.decode_capture_batch_sizes = requested.copy()
            cfg.concurrency_config.concurrency_limit = limit
            bound_rq_decode_graphs(cfg)
            bound_rq_decode_graphs(cfg)
            self.assertEqual(hw.decode_capture_batch_sizes, [n for n in requested if n <= limit])
            self.assertEqual(cfg.concurrency_config.concurrency_limit, limit)

    def test_rq_graph_overrides(self):
        hw = Namespace(enable_cuda_graph=True, decode_capture_batch_sizes=[])
        cfg = Namespace(
            py_hw_kernel_config=hw,
            concurrency_config=Namespace(concurrency_limit=128),
        )
        bound_rq_decode_graphs(cfg)
        self.assertEqual(hw.decode_capture_batch_sizes, [])
        hw.decode_capture_batch_sizes = [64, 128, 200]
        bound_rq_decode_graphs(cfg)
        self.assertEqual(hw.decode_capture_batch_sizes, [64, 128])
        hw.decode_capture_batch_sizes = [200, 300]
        with self.assertRaisesRegex(ValueError, "concurrency_limit=128"):
            bound_rq_decode_graphs(cfg)
        hw.enable_cuda_graph = False
        bound_rq_decode_graphs(cfg)
        self.assertEqual(hw.decode_capture_batch_sizes, [200, 300])

    def test_final_cli_values(self):
        validate_rq_sm120_args(Namespace(enable_xqa=False, act_type="BF16"))
        for xqa, dtype in ((True, "bf16"), (False, "fp16")):
            with self.assertRaisesRegex(ValueError, PRESET):
                validate_rq_sm120_args(Namespace(enable_xqa=xqa, act_type=dtype))


if __name__ == "__main__":
    unittest.main()
