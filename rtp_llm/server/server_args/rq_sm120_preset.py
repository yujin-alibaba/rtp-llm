"""Opt-in defaults for the single-GPU Qwen3 RQ BF16 server."""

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
    # phase_plans reads the scale even with no packed projection.
    "RQ_SM120_ACT_SCALE": "0.0625",
    "RQ_SM120_PREFILL_GRAPH": "1",
    "RQ_SM120_PREFILL_GRAPH_CAPACITY": "10",
    "RQ_SM120_PREFILL_DIRECT_QKV": "1",
    "RQ_SM120_FLASHINFER_DECODE_KV": "1",
    "RQ_SM120_REFRESH_DECODE_PLAN": "1",
    "RQ_SM120_COMPACT_DECODE_WORKSPACE": "1",
    "RQ_SM120_DUAL_STREAM": "1",
    "RQ_SM120_DUAL_EARLY_FINISH": "1",
    "RQ_SM120_DUAL_SINGLE_PREFILL": "1",
    "RQ_SM120_KV_TAIL_COPY": "1",
    "RQ_SM120_KV_LONG_TAIL": "1",
    "RQ_SM120_KV_DELTA": "1",
    "RQ_SM120_KV_LAYER_BASES": "1",
    "RQ_SM120_KV_TRIM_H2D": "1",
    "RQ_SM120_CSR_HOST_STEP": "1",
    "RQ_SM120_CSR_ASYNC_UPLOAD": "1",
    "RQ_SM120_BEAM_ASYNC_IO": "1",
    "RQ_FAST_BEAM_RESPONSE": "1",
}


def apply_rq_sm120_preset(env: MutableMapping[str, str]) -> bool:
    if env.get(PRESET) != "1":
        return False
    conflicts = [
        key
        for key in (
            "RQ_FP8_ENABLE",
            "RQ_ENABLE_CASCADE_GRAPH",
            "RQ_SM120_XQA",
            "RQ_SM120_TRT_PREFILL",
            "RQ_SM120_FUSE_DOWN",
            "RQ_SM120_FUSE_RMS",
        )
        if env.get(key) == "1"
    ]
    for key in ("RQ_SM120_PREFILL_PLAN", "RQ_SM120_DECODE_PLAN"):
        if env.get(key, "bf16") not in ("bf16", "bf16,bf16,bf16,bf16"):
            conflicts.append(key)
    for key in ("RQ_SM120_REFRESH_DECODE_PLAN", "RQ_SM120_FLASHINFER_DECODE_KV"):
        if env.get(key, "1") != "1":
            conflicts.append(key)
    if conflicts:
        raise ValueError(f"{PRESET} conflicts with {', '.join(conflicts)}")
    overrides = [k for k, v in _DEFAULTS.items() if k in env and env[k] != v]
    for key, value in _DEFAULTS.items():
        env.setdefault(key, value)
    logging.info("%s enabled, explicit overrides: %s", PRESET, overrides)
    return True


def validate_rq_sm120_args(args) -> None:
    # Check final parser values, including CLI arguments overriding the env.
    if args.enable_xqa or str(args.act_type).lower() != "bf16":
        raise ValueError(f"{PRESET} requires ENABLE_XQA=0 and ACT_TYPE=bf16")
