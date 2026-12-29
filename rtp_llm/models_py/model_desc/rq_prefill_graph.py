"""Bounded, opt-in, exact-layout graphs for single-stream Qwen3 RQ Prefill."""

import logging
import os
import threading
from collections import Counter, deque
from dataclasses import dataclass

import torch


@dataclass
class _Replay:
    graph: torch.cuda.CUDAGraph
    hidden: torch.Tensor
    output: torch.Tensor
    pages: torch.Tensor
    # Keep the FlashInfer workspace, indptr, RoPE and KV allocations alive.
    owners: tuple
    hits: int = 0

    def run(self, hidden, pages):
        self.hidden.copy_(hidden)
        self.pages.copy_(pages)
        self.graph.replay()
        self.hits += 1
        if self.hits == 1:
            logging.info("RQ_PREFILL_REPLAY tokens=%d", hidden.size(0))
        # C++ consumes this request's result after Python returns.
        return self.output.clone()


def _layout(a, tokens):
    positions = getattr(a, "position_ids", None)
    if positions is None:
        positions = getattr(a, "combo_position_ids", None)
    if (
        not a.is_prefill
        or a.is_target_verify
        or a.is_s_padded
        or a.is_cuda_graph
        or getattr(a, "context_parallel_info", None) is not None
        or a.cache_store_inputs is not None
        or a.sequence_lengths.numel()
        or (positions is not None and positions.numel())
        or a.input_lengths.device.type != "cpu"
        or a.prefix_lengths.device.type != "cpu"
        or a.input_lengths.ndim != 1
        or len(getattr(a, "kv_cache_kernel_block_id_device_by_group", None) or ()) > 1
        or any(a.prefix_lengths.tolist())
    ):
        return None
    lengths = tuple(a.input_lengths.tolist())
    if not lengths or min(lengths) <= 0 or sum(lengths) != tokens:
        return None
    return lengths


class PrefillGraphs:
    """Capture hot ordered layouts without padding, evicting graphs or delaying admission."""

    def __init__(self, capacity=None, window=None, max_tokens=None):
        self.share_scratch = os.getenv("RQ_SM120_PREFILL_GRAPH_SHARED") == "1"
        self.scratch = None
        if capacity is None:
            capacity = int(os.getenv("RQ_SM120_PREFILL_GRAPH_CAPACITY", "2"))
            limit = 64 if self.share_scratch else 10
            if not 1 <= capacity <= limit:
                raise ValueError(f"RQ_SM120_PREFILL_GRAPH_CAPACITY must be in [1, {limit}]")
        if window is None:
            # Number of eligible calls, not a delay. Serve every miss eagerly.
            window = int(os.getenv("RQ_SM120_PREFILL_GRAPH_WINDOW", "32"))
            if not 32 <= window <= 1024:
                raise ValueError("RQ_SM120_PREFILL_GRAPH_WINDOW must be in [32, 1024]")
        self.capacity = capacity
        self.remaining = window
        tuning = os.getenv("RQ_SM120_SHARED_EXECUTION") == "1"
        self.min_hits = int(os.getenv("RQ_SM120_PREFILL_GRAPH_MIN_HITS", "3")) if tuning else 3
        self.reserve_mb = int(os.getenv("RQ_SM120_PREFILL_GRAPH_RESERVE_MB", "2048")) if tuning else 2048
        if max_tokens is None:
            max_tokens = int(os.getenv("RQ_SM120_PREFILL_GRAPH_MAX_TOKENS", "2048")) if tuning else 2048
        self.max_tokens = max_tokens
        if tuning:
            if not (2 <= self.min_hits <= window and self.reserve_mb >= 2048 and max_tokens > 0):
                raise ValueError("Invalid exact Prefill graph policy")
            logging.info("SM120 exact Prefill capacity=%d window=%d min_hits=%d max_tokens=%d reserve_mb=%d",
                         capacity, window, self.min_hits, max_tokens, self.reserve_mb)
        self.seen = Counter()
        self.recent = deque(maxlen=window) if os.getenv("RQ_SM120_MODE") == "auto" else None
        self.entries = {}
        self.owner = None

    def _admit(self, key):
        # Auto keeps learning even when the first window contained only
        # cold shapes. Never evict live CUDA allocations or retry on low VRAM.
        if not self.remaining or len(self.entries) >= self.capacity:
            return False
        if self.recent is None:
            self.remaining -= 1
        else:
            if len(self.recent) == self.recent.maxlen:
                old = self.recent.popleft()
                self.seen[old] -= 1
                if not self.seen[old]:
                    del self.seen[old]
            self.recent.append(key)
        if key in self.entries and self.recent is None:
            return False
        self.seen[key] += 1
        return key not in self.entries and self.seen[key] >= self.min_hits

    def run(self, a, impl, kv, hidden, forward):
        from rtp_llm.models_py.modules.factory.attention.cuda_impl.py_flashinfer_mha import (
            PyFlashinferPrefillImpl,
        )

        if (
            type(impl) is not PyFlashinferPrefillImpl
            or impl.fmha_impl.q_dtype != torch.bfloat16
            or impl.fmha_impl.kv_dtype != torch.bfloat16
            or os.getenv("RQ_LEGACY_NUMERICS") == "1"
            or not torch.is_inference_mode_enabled()
            or not impl.need_rope_kv_cache
            or kv is None
            or not hidden.is_cuda
            or hidden.dtype != torch.bfloat16
            or hidden.ndim != 2
            or hidden.size(0) > self.max_tokens
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        key = _layout(a, hidden.size(0))
        if key is None:
            return None
        stream = torch.cuda.current_stream(hidden.device)
        signature = (threading.get_ident(), hidden.device, stream.cuda_stream, id(kv))
        if self.owner is None:
            self.owner = signature
        if self.owner != signature:
            return None
        p = impl.fmha_params
        pages = p.page_indice_d
        if pages.numel() != sum(
            (n + impl.fmha_impl.page_size - 1) // impl.fmha_impl.page_size for n in key
        ):
            return None
        capture_allowed = self._admit(key)
        entry = self.entries.get(key)
        if entry is not None:
            if entry.pages.shape != pages.shape or entry.hidden.shape != hidden.shape:
                return None
            return entry.run(hidden, pages)
        if not capture_allowed:
            return None

        if self.share_scratch:
            # Only this model, worker and stream replay these graphs. The
            # private capture stream waits on that owner below, and the owner
            # joins it before replay. Never lend the scratch to eager or decode.
            if torch.cuda.get_device_capability(hidden.device) != (12, 0):
                return None
            if torch.cuda.mem_get_info(hidden.device)[0] < self.reserve_mb * 1024**2:
                self.remaining = 0
                logging.warning("RQ Prefill stopped new captures below %d MiB free", self.reserve_mb)
                return None
            if self.scratch is None:
                self.scratch = torch.empty_like(impl.fmha_impl.g_workspace_buffer)
            if not impl.fmha_impl.use_graph_scratch(self.scratch):
                return None

        # The ragged plan is immutable for this *ordered* length tuple. The
        # only varying KV writer field is page_indice_d. Clone page IDs into
        # captured storage on every replay, even with identical input lengths.
        # Use the retained MLA buffer, not request-owned cu_seqlens which
        # may be recycled before the next graph replay.
        impl.fmha_impl.plan_ragged(p.qo_indptr_d, a.dtype)
        graph = torch.cuda.CUDAGraph()
        capture = torch.cuda.Stream(device=hidden.device)
        capture.wait_stream(stream)
        with torch.cuda.stream(capture):
            buf = hidden.clone()
            # Warm libraries on the capture stream. The same pages are then
            # overwritten by the first replay before the result is consumed.
            forward(buf)
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                out = forward(buf)
            finally:
                graph.capture_end()
        stream.wait_stream(capture)
        entry = _Replay(
            graph, buf, out, pages,
            (capture, impl.fmha_impl, impl.rope_impl, p, kv),
        )
        self.entries[key] = entry
        logging.info("RQ_PREFILL_CAPTURE tokens=%d batch=%d", hidden.size(0), len(key))
        return entry.run(hidden, pages)
