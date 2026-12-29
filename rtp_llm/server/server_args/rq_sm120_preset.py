"""Shared RQ/PG contracts and opt-in SM120 BF16 execution settings."""

import argparse
import logging
from typing import MutableMapping

PRESET = "RQ_SM120_BF16_PRESET"

# Keep individual switches usable for attribution and rollback. Never modify
# scheduler limits, memory budgets, model paths, or request-level beam widths.
_DEFAULTS = {
    "ACT_TYPE": "bf16",
    "ENABLE_XQA": "0",
    "ENABLE_CUDA_GRAPH": "1",
    "DECODE_CAPTURE_CONFIG": ",".join(map(str, [*range(1, 101), 200, 300, 400])),
    "RQ_ENABLE_CASCADE_GRAPH": "0",
    "RQ_SM120_PHASE_ENABLE": "1",
    "RQ_SM120_PREFILL_PLAN": "bf16",
    "RQ_SM120_DECODE_PLAN": "bf16",
    "RQ_SM120_PREFILL_GRAPH": "1",
    "RQ_SM120_PREFILL_GRAPH_CAPACITY": "10",
    "RQ_SM120_FLASHINFER_DECODE_KV": "1",
    "RQ_SM120_REFRESH_DECODE_PLAN": "1",
    "RQ_SM120_DUAL_STREAM": "1",
    "RQ_SM120_DUAL_EARLY_FINISH": "1",
    "RQ_SM120_DUAL_SINGLE_PREFILL": "1",
    "RQ_SM120_KV_TRIM_H2D": "1",
    "RQ_SM120_CSR_ASYNC_UPLOAD": "1",
    "RTP_LLM_BATCHED_TERMINAL_OUTPUT": "1",
}


# No timer and no admission-limit override. The normal scheduler drains
# ready requests together. Batch-dependent scores/order may differ.
_THROUGHPUT = {
    **_DEFAULTS,
    "RQ_SM120_DUAL_SINGLE_PREFILL": "0",
    "RQ_SM120_DEFER_PREFILL_PLAN": "1",
    "DECODE_CAPTURE_CONFIG": ",".join(map(str, [*range(1, 101), *range(200, 601, 100)])),
}


# Process-scoped, never inferred from checkpoint names or request fields.
_CONTRACT_KEYS = (
    "ENABLE_PROMPT_GENERATOR", "ENABLE_OUTPUT_VOCAB_PRUNING",
    "RQ_COMPACT_CSR", "RQ_LEGACY_MASKED_NORMALIZATION",
)
_KV = {"off": "0000", "tail": "1101", "delta": "1111"}
_BEAM = {"off": "000", "async": "100", "packed": "111"}


def _group(env, name, default, choices, fields):
    value = env.get(name, default)
    if value is None:
        return
    if value not in choices:
        raise ValueError(f"{name} must be one of {list(choices)}")
    for field, enabled in zip(fields, choices[value]):
        key = "RQ_SM120_" + field
        if name in env and env.get(key, enabled) != enabled:
            raise ValueError(f"{name} conflicts with {key}")
        env.setdefault(key, enabled)


_REPLAY = {
    **_THROUGHPUT,
    "RQ_SM120_DUAL_SINGLE_PREFILL": "1",
    "RQ_SM120_PREFILL_GRAPH_SHARED": "1",
    "RQ_SM120_PREFILL_GRAPH_CAPACITY": "64",
    "RQ_SM120_PREFILL_GRAPH_WINDOW": "512",
    "WARM_UP": "0",
}
# Auto is an overlay on the deployed attention / graph policy. Do not
# infer the writer, score contract or capture buckets from a model name.
_AUTO = {k: _REPLAY[k] for k in (
    "ACT_TYPE", "ENABLE_XQA", "ENABLE_CUDA_GRAPH", "RQ_SM120_PHASE_ENABLE",
    "RQ_SM120_PREFILL_PLAN", "RQ_SM120_DECODE_PLAN", "RQ_SM120_DUAL_STREAM",
    "RQ_SM120_DUAL_EARLY_FINISH", "RQ_SM120_DUAL_SINGLE_PREFILL",
    "RQ_SM120_KV_TRIM_H2D", "RQ_SM120_CSR_ASYNC_UPLOAD",
    "RTP_LLM_BATCHED_TERMINAL_OUTPUT", "RQ_SM120_PREFILL_GRAPH_SHARED",
    "RQ_SM120_PREFILL_GRAPH_WINDOW",
)}
_MODES = {"single": _DEFAULTS, "throughput": _THROUGHPUT, "replay": _REPLAY, "auto": _AUTO}


# Keep the knobs in one place. They are launch-time budgets, not a
# request-level list of supported Beam widths or token lengths.
_GRAPH_OPTIONS = {
    "RQ_SM120_DECODE_GRID_BUDGET": (0, 32, "Extra exact Decode graphs"),
    "RQ_SM120_PREFILL_GRAPH_CAPACITY": (1, 64, "Prefill graph inventory budget"),
    "RQ_SM120_PREFILL_GRAPH_WINDOW": (32, 1024, "Recent eligible layouts"),
    "RQ_SM120_PREFILL_GRAPH_MIN_HITS": (2, 1024, "Occurrences before exact capture"),
    "RQ_SM120_PREFILL_GRAPH_MAX_TOKENS": (1, 2147483647, "Exact capture token ceiling"),
    "RQ_SM120_PREFILL_GRAPH_RESERVE_MB": (2048, 2147483647, "Minimum free MiB before capture"),
}


def add_graph_options(parser):
    for name, (low, high, description) in _GRAPH_OPTIONS.items():
        parser.add_argument("--" + name.lower(), default=None, type=str,
                            help=f"{description} ({low}..{high}, {name})")


def graph_cli_overrides(argv):
    # Presets must be resolved before EnvArgumentParser binds CUDA settings.
    # Leave native CLI flags (explicit graph lists included) to that parser.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    add_graph_options(parser)
    args, _ = parser.parse_known_args(argv)
    return {k.upper(): v for k, v in vars(args).items() if v is not None}


def _graph_resources(env):
    for name, (low, high, _) in _GRAPH_OPTIONS.items():
        if name in env:
            raw = env[name]
            if not raw.isascii() or not raw.isdecimal() or not low <= int(raw) <= high:
                raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    if env.get("ENABLE_FULL_PREFILL_CUDA_GRAPH", "0") != "1":
        window = int(env.get("RQ_SM120_PREFILL_GRAPH_WINDOW", "512"))
        if int(env.get("RQ_SM120_PREFILL_GRAPH_MIN_HITS", "3")) > window:
            raise ValueError("Prefill graph minimum hits exceeds observation window")
        if (env.get("RQ_SM120_PREFILL_GRAPH_SHARED", "1") != "1"
                and int(env.get("RQ_SM120_PREFILL_GRAPH_CAPACITY", "10")) > 10):
            raise ValueError("Private Prefill graphs support at most 10 entries")


def configure_decode_inventory(config, env):
    """Run after CLI binding, using the effective concurrency limit and manual keys."""
    hw = config.py_hw_kernel_config
    if (env.get("RQ_SM120_SHARED_EXECUTION") != "1"
            or env.get("RQ_SM120_FLASHINFER_DECODE_KV") != "1"
            or env.get("RQ_ENABLE_CASCADE_GRAPH") == "1"
            or "RQ_SM120_DECODE_GRID_BUDGET" not in env or not hw.enable_cuda_graph
            or hw.decode_capture_batch_sizes):
        return
    budget = int(env["RQ_SM120_DECODE_GRID_BUDGET"])
    limit = int(config.concurrency_config.concurrency_limit)
    if not 0 <= budget <= 32:
        raise ValueError("Invalid Decode graph budget")
    if limit <= 0:
        raise ValueError("Exact Decode graphs require a positive concurrency limit")
    # Keep legacy keys within the real allocation. Additional keys use the
    # native concurrency bound, independent of the workload or its profile.
    legacy = _THROUGHPUT["DECODE_CAPTURE_CONFIG"]
    widths = {n for n in map(int, legacy.split(",")) if n <= limit}
    stride = 1
    while limit // stride > budget:
        stride *= 2
    original = len(widths)
    widths.update(range(stride, limit + 1, stride))
    hw.decode_capture_batch_sizes = sorted(widths)
    logging.info("SM120 exact Decode limit=%d budget=%d added=%d keys=%d",
                 limit, budget, len(widths) - original, len(widths))


def _shared_graph_policy(env):
    """Choose resources by graph capability without changing the writer or scores."""
    _graph_resources(env)
    if env.get("ENABLE_CUDA_GRAPH", "1") != "1":
        return
    full = env.get("ENABLE_FULL_PREFILL_CUDA_GRAPH", "0") == "1"
    # Preserve explicitly supplied inventories. Native graphs reserve all keys
    # before serving, whereas exact graphs allocate only on a hot layout.
    if full:
        if env.get("RQ_SM120_PREFILL_GRAPH") == "1":
            raise ValueError("Full and exact Prefill graphs cannot both own capture")
        if "PREFILL_CAPTURE_CONFIG" not in env:
            limit = int(env.get("MAX_SEQ_LEN", "2048"))
            budget = int(env.get("RQ_SM120_PREFILL_GRAPH_CAPACITY", "32"))
            if limit <= 0 or not 1 <= budget <= 64:
                raise ValueError("Full Prefill requires positive MAX_SEQ_LEN and 1..64 graphs")
            # Cover the entire range, including non-divisible final buckets.
            step = (limit + 16 * budget - 1) // (16 * budget) * 16
            keys = [*range(step, limit, step), limit]
            env["PREFILL_CAPTURE_CONFIG"] = ",".join(map(str, keys))
            logging.info("SM120 full Prefill limit=%d budget=%d keys=%d", limit, budget, len(keys))
    elif env.get("RQ_SM120_PREFILL_GRAPH", "1") == "1":
        env.setdefault("RQ_SM120_DEFER_PREFILL_PLAN", "1")
        shared = env.get("RQ_SM120_PREFILL_GRAPH_SHARED", "1") == "1"
        env.setdefault("RQ_SM120_PREFILL_GRAPH_CAPACITY", "64" if shared else "10")
    # The concrete wrapper still checks device, plan layout and capture state.
    env.setdefault("RQ_SM120_COMPACT_DECODE_WORKSPACE", "1")


def _resolve(env):
    profile = env.get("RQ_PROFILE")
    if profile is not None:
        if profile not in ("rq", "pg"):
            raise ValueError("RQ_PROFILE must be rq or pg")
        value = "1" if profile == "pg" else "0"
        for key in _CONTRACT_KEYS:
            if env.setdefault(key, value) != value:
                raise ValueError(f"RQ_PROFILE={profile} conflicts with {key}")
        env.setdefault("RQ_LEGACY_BEAM_WIDTH", "0")
        env.setdefault("RQ_FAST_CSR_BUILD", "1")
    mode = env.get("RQ_SM120_MODE")
    if mode is None:
        mode = "off"
        if env.get(PRESET) == "1":
            mode = "throughput" if env.get("RQ_SM120_BF16_THROUGHPUT") == "1" else "single"
    elif mode != "off" and mode not in _MODES:
        raise ValueError("RQ_SM120_MODE must be off, single, throughput, replay or auto")
    else:
        for key, active in ((PRESET, mode != "off"),
                            ("RQ_SM120_BF16_THROUGHPUT", mode == "throughput")):
            if key in env and env[key] != str(int(active)):
                raise ValueError(f"RQ_SM120_MODE conflicts with {key}")
    enabled = mode != "off"
    adaptive = mode == "auto"
    policy = env.get("RQ_SM120_SHARED_EXECUTION", "0")
    if policy not in ("0", "1") or (policy == "1" and not adaptive):
        raise ValueError("RQ_SM120_SHARED_EXECUTION requires 0 or 1 and auto when enabled")
    if adaptive and profile is None:
        raise ValueError("RQ_SM120_MODE=auto requires RQ_PROFILE")
    kv_policy = "tail" if adaptive else "delta"
    _group(env, "RQ_SM120_KV_COPY", kv_policy if enabled else None, _KV,
           ("KV_TAIL_COPY", "KV_LONG_TAIL", "KV_DELTA", "KV_LAYER_BASES"))
    beam = "packed" if mode in ("replay", "auto") else "async"
    _group(env, "RQ_SM120_BEAM_IO", beam if enabled else None, _BEAM,
           ("BEAM_ASYNC_IO", "BEAM_OUTPUT_VIEWS", "BEAM_PACK_OUTPUT"))
    if policy == "1":
        _shared_graph_policy(env)
    if adaptive:
        # Sampler validates pinned buffers, single group and equal lengths.
        env.setdefault("RQ_SM120_BEAM_LAST_TOKEN", env["RQ_SM120_BEAM_ASYNC_IO"])
        if env.get("ENABLE_CUDA_GRAPH", "1") == "1" and env.get("ENABLE_FULL_PREFILL_CUDA_GRAPH", "0") == "0":
            env.setdefault("RQ_SM120_PREFILL_GRAPH", "1")
            env.setdefault("RQ_SM120_PREFILL_GRAPH_CAPACITY", "10")
    # PG already performs host CSR traversal and uses split Q/K/V prefill.
    if "RQ_FAST_BEAM_RESPONSE" in env:
        env.setdefault("RTP_LLM_BATCHED_TERMINAL_OUTPUT", env["RQ_FAST_BEAM_RESPONSE"])
    # D27 on SM120 used fused Q/K normalization and FlashInfer prefill.
    # Keep the PG defaults and allow individual overrides for attribution.
    if profile == "rq" and mode == "replay":
        env.setdefault("RQ_SM120_FUSED_QK", "1")
        env.setdefault("ENABLE_FLASHINFER_TRT_FMHA_V2", "0")
        env.setdefault("ENABLE_PAGED_FLASHINFER_TRT_FMHA_V2", "0")
        env.setdefault("RQ_SM120_COMPACT_DECODE_WORKSPACE", "1")
    for key in ("RQ_SM120_COMPACT_DECODE_WORKSPACE", "RQ_SM120_FUSED_QK"):
        if key in env and env[key] not in ("0", "1"):
            raise ValueError(f"{key} must be 0 or 1")
        if env.get(key) == "1" and policy != "1" and not (profile == "rq" and enabled):
            raise ValueError(f"{key} requires an enabled RQ SM120 profile")
    for key in ("RQ_SM120_XQA",
                "RQ_SM120_TRT_PREFILL", "RQ_SM120_TAIL_SINGLE_CTA"):
        if env.get(key) == "1":
            raise ValueError(f"{key} is not supported by this FlashInfer build")
    if not enabled:
        return False
    conflicts = [
        k for k in ("RQ_FP8_ENABLE", "RQ_SM120_FUSE_DOWN", "RQ_SM120_FUSE_RMS",
                    "RQ_LEGACY_NUMERICS", "ENABLE_XQA")
        if env.get(k) == "1"
    ]
    if not adaptive and profile != "pg" and env.get("RQ_ENABLE_CASCADE_GRAPH") == "1":
        conflicts.append("RQ_ENABLE_CASCADE_GRAPH")
    for key in ("RQ_SM120_PREFILL_PLAN", "RQ_SM120_DECODE_PLAN"):
        if env.get(key, "bf16") not in ("bf16", "bf16,bf16,bf16,bf16"):
            conflicts.append(key)
    for key in ("RQ_SM120_REFRESH_DECODE_PLAN", "RQ_SM120_FLASHINFER_DECODE_KV"):
        if not adaptive and env.get(key, "1") != "1":
            conflicts.append(key)
    if adaptive and env.get("RQ_SM120_FLASHINFER_DECODE_KV") == "1":
        if env.setdefault("RQ_SM120_REFRESH_DECODE_PLAN", "1") != "1":
            conflicts.append("RQ_SM120_REFRESH_DECODE_PLAN")
    if conflicts:
        raise ValueError(f"{PRESET} conflicts with {', '.join(conflicts)}")
    defaults = _MODES[mode]
    for key, value in defaults.items():
        env.setdefault(key, value)
    logging.info("RQ_PROFILE=%s SM120 BF16 mode=%s", profile or "legacy", mode)
    return True


def apply_rq_sm120_preset(env: MutableMapping[str, str], *, overrides=None) -> bool:
    """Resolve in isolation, so conflicts never partially update the process."""
    proposed = dict(env)
    if overrides:
        if proposed.get("RQ_SM120_SHARED_EXECUTION") != "1" or not set(overrides) <= _GRAPH_OPTIONS.keys():
            raise ValueError("Graph CLI tuning requires RQ_SM120_SHARED_EXECUTION=1")
        proposed.update(overrides)
    enabled = _resolve(proposed)
    env.update({k: v for k, v in proposed.items() if env.get(k) != v})
    return enabled


def validate_rq_profile(args, env):
    if "RQ_PROFILE" in env:
        pg = env["RQ_PROFILE"] == "pg"
        if args.enable_prompt_generator != pg or args.enable_output_vocab_pruning != pg:
            raise ValueError("CLI prompt generator / vocabulary pruning conflicts with RQ_PROFILE")


def validate_rq_sm120_args(args) -> None:
    # Check final parser values, including CLI arguments overriding the env.
    if args.enable_xqa or str(args.act_type).lower() != "bf16":
        raise ValueError(f"{PRESET} requires ENABLE_XQA=0 and ACT_TYPE=bf16")


def bound_rq_decode_graphs(config) -> None:
    """Keep graph keys within CudaGraphRunner's allocated row capacity."""
    hw = config.py_hw_kernel_config
    if not hw.enable_cuda_graph:
        return
    limit = config.concurrency_config.concurrency_limit
    widths = list(hw.decode_capture_batch_sizes)
    if not widths:
        return  # The native default is bounded by max_bs_.
    valid = [width for width in widths if 0 < width <= limit]
    if not valid:
        raise ValueError(
            f"{PRESET}: no positive decode capture width fits concurrency_limit={limit}"
        )
    if len(valid) != len(widths):
        logging.warning(
            "%s dropping %d oversized decode graph keys (capacity=%d), "
            "using eager execution on misses",
            PRESET, len(widths) - len(valid), limit,
        )
        hw.decode_capture_batch_sizes = valid
