import os
_RQ_LEGACY = os.environ.get("RQ_LEGACY_NUMERICS") == "1"
from typing import Any, Optional

import torch
from flashinfer.cascade import merge_state_in_place
if _RQ_LEGACY:
    from rtp_llm.rq_compat.decode import LegacyWrapper as BatchDecodeWithPagedKVCacheWrapper
else:
    from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper
from flashinfer.prefill import (
    BatchPrefillWithPagedKVCacheWrapper,
    BatchPrefillWithRaggedKVCacheWrapper,
)

from rtp_llm.models_py.modules.factory.attention import common
from rtp_llm.models_py.modules.factory.attention.cuda_impl.flashinfer_rotary_emb import (
    MhaRotaryEmbeddingOp,
)
from rtp_llm.models_py.modules.factory.attention.cuda_impl.kv_cache_write_op import (
    KVCacheWriteOp,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashinfer_mla import (
    check_attention_inputs,
)
from rtp_llm.models_py.modules.factory.attention.fmha_impl_base import FMHAImplBase
from rtp_llm.models_py.utils.arch import is_sm10x, is_sm90
from rtp_llm.ops import AttentionConfigs, KvCacheDataType, ParallelismConfig, RopeStyle
from rtp_llm.ops.compute_ops import (
    FusedRopeKVCacheDecodeOp,
    LayerKVCache,
    ParamsBase,
    PyAttentionInputs,
    fill_mla_params,
    rtp_llm_ops,
)

# Constants
# Large beam-search graph buckets can exceed FlashInfer's default workspace.
# Allocate the configured capacity before capture so replay never reallocates it.
DEFAULT_PY_FLASHINFER_WORKSPACE_SIZE_MB = int(
    os.environ.get("PY_FLASHINFER_WORKSPACE_SIZE_MB", "128")
)
if DEFAULT_PY_FLASHINFER_WORKSPACE_SIZE_MB <= 0:
    raise ValueError("PY_FLASHINFER_WORKSPACE_SIZE_MB must be positive")

# FP8 KV cache uses a unit quantization scale: K/V are cast
# directly to float8_e4m3fn and FA3 FP8 kernels run with scale_q/k/v = 1.0.
FP8_UNIT_SCALE = 1.0
_g_fp8_unit_scale_tensors: dict[torch.device, torch.Tensor] = {}


def _get_fp8_unit_scale_tensor(device: torch.device) -> torch.Tensor:
    scale = _g_fp8_unit_scale_tensors.get(device)
    if scale is None:
        scale = torch.tensor([FP8_UNIT_SCALE], dtype=torch.float32, device=device)
        _g_fp8_unit_scale_tensors[device] = scale
    return scale


def quantize_to_fp8_if_needed(
    tensor: torch.Tensor, target_dtype: torch.dtype
) -> torch.Tensor:
    """Return a matching tensor or quantize it to the supported FP8 dtype."""
    if tensor.dtype == target_dtype:
        return tensor
    if target_dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"unsupported dtype conversion from {tensor.dtype} to {target_dtype}; "
            "only quantization to torch.float8_e4m3fn is supported"
        )

    # per_tensor_quant_fp8 requires contiguous input; packed-QKV split
    # views are strided, so materialize them first.
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    output = torch.empty_like(tensor, dtype=target_dtype)
    rtp_llm_ops.per_tensor_quant_fp8(
        tensor, output, _get_fp8_unit_scale_tensor(tensor.device), True
    )
    return output


# Global workspace buffer pool
_g_py_flashinfer_workspace_pool: list[torch.Tensor] = []
_g_py_flashinfer_pool_lock = __import__("threading").Lock()


def get_py_flashinfer_workspace_buffer(device: str = "cuda") -> torch.Tensor:
    """Get a PyFlashInfer workspace buffer from the pool.

    This function manages workspace buffers to support multiple concurrent instances.
    """
    with _g_py_flashinfer_pool_lock:
        if _g_py_flashinfer_workspace_pool:
            return _g_py_flashinfer_workspace_pool.pop()
    return torch.zeros(
        DEFAULT_PY_FLASHINFER_WORKSPACE_SIZE_MB * 1024 * 1024,
        dtype=torch.uint8,
        device=device,
    )


def release_py_flashinfer_workspace_buffer(buffer: torch.Tensor) -> None:
    """Release a PyFlashInfer workspace buffer back to the pool."""
    with _g_py_flashinfer_pool_lock:
        _g_py_flashinfer_workspace_pool.append(buffer)


def _host_i32(t):
    """Lift a possibly CUDA-resident tensor to host for the host fill path.

    The C++ fillParams reads raw host pointers; hybrid-attention models
    (qwen3-next) and the MTP device-state fast path can hand in CUDA-resident
    lengths/block tables even when input_lengths stays on the host.
    """
    return t.cpu() if t is not None and t.numel() > 0 and t.is_cuda else t


def _device_or(device_tensor, host_tensor):
    """Prefer the *_device mirror; fall back to the base field.

    Unit tests (and some callers) construct PyAttentionInputs with only the
    base fields populated (possibly already CUDA-resident), so the device
    mirror may be missing.
    """
    if device_tensor is not None and device_tensor.numel() >= 0:
        return device_tensor
    return host_tensor


def attn_kv_dtype(attn_configs: AttentionConfigs) -> torch.dtype:
    # Use one dtype source for both plan() and forward().
    if attn_configs.kv_cache_dtype == KvCacheDataType.FP8:
        return torch.float8_e4m3fn
    return attn_configs.dtype


def attn_q_dtype(attn_configs: AttentionConfigs) -> torch.dtype:
    # FA3 FP8 (Hopper wgmma) requires Q/KV in the same FP8 dtype and is
    # SM90-only with head_dim 64/128/256;
    # Otherwise keep Q in fp16/bf16 (FA2 KV-dequant path)
    # Q uses the same unit-scale FP8 contract as the KV cache on this path.
    if (
        attn_configs.kv_cache_dtype == KvCacheDataType.FP8
        and is_sm90()
        and attn_configs.size_per_head in (64, 128, 256)
    ):
        return torch.float8_e4m3fn
    return attn_configs.dtype


class PyFlashinferPrefillPagedAttnOp(object):
    """FlashInfer Prefill Attention Op with Paged KV Cache support"""

    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        backend: str = "auto",
    ) -> None:
        self.g_workspace_buffer = get_py_flashinfer_workspace_buffer()
        self.local_head_num = attn_configs.head_num
        self.local_kv_head_num = attn_configs.kv_head_num
        self.head_dim_qk = attn_configs.size_per_head
        self.head_dim_vo = attn_configs.size_per_head
        self.page_size = attn_configs.kernel_tokens_per_block
        self.dtype = attn_configs.dtype
        self.kv_dtype = attn_kv_dtype(attn_configs)
        self.q_dtype = attn_q_dtype(attn_configs)
        self.max_seq_len = attn_configs.max_seq_len
        self.is_causal = attn_configs.is_causal
        self.fmha_params = rtp_llm_ops.FlashInferMlaAttnParams()
        self.enable_cuda_graph = attn_inputs.is_cuda_graph
        self.prefill_cuda_graph_copy_params = None
        # Pre-allocated buffers for CUDA graph copy path (avoid per-forward allocation)
        self._aligned_q_buf = None
        # reserve buffer for q cast
        self._aligned_q_cast_buf = None
        self._compact_out_buf = None
        # Use Paged KV Cache wrapper
        self.prefill_wrapper = BatchPrefillWithPagedKVCacheWrapper(
            self.g_workspace_buffer,
            "HND",
            backend=backend,
        )

    def __del__(self):
        release_py_flashinfer_workspace_buffer(self.g_workspace_buffer)

    def set_params(self, params: rtp_llm_ops.FlashInferMlaAttnParams):
        """Set the params object to be used by this op."""
        self.fmha_params = params

    def prepare(
        self,
        attn_inputs: PyAttentionInputs,
        forbid_realloc: bool = False,
    ) -> ParamsBase:
        """
        Prepare the prefill wrapper with paged KV cache parameters.

        forbid_realloc: True only when called from prepare_cuda_graph (replay); forbids buffer realloc.
        """
        check_attention_inputs(attn_inputs)
        block_id_host = attn_inputs.kv_cache_kernel_block_id
        if block_id_host is None or block_id_host.numel() == 0:
            block_id_host = attn_inputs.kv_cache_kernel_block_id_device
        # Keep the same fill path for capture and replay: the host fill sizes
        # buffers exactly while the device fill sizes for the worst case, so
        # switching paths between capture and replay forces a (forbidden)
        # reallocation during graph replay.
        if attn_inputs.input_lengths.is_cuda:
            self.fmha_params.fill_params_mha_device(
                _device_or(
                    attn_inputs.prefix_lengths_device, attn_inputs.prefix_lengths
                ),
                attn_inputs.sequence_lengths,
                _device_or(attn_inputs.input_lengths_device, attn_inputs.input_lengths),
                _device_or(
                    attn_inputs.kv_cache_kernel_block_id_device,
                    attn_inputs.kv_cache_kernel_block_id,
                ),
                self.page_size,
                forbid_realloc,
            )
        else:
            self.fmha_params.fill_params(
                _host_i32(attn_inputs.prefix_lengths),
                _host_i32(attn_inputs.sequence_lengths),
                _host_i32(attn_inputs.input_lengths),
                _host_i32(block_id_host),
                self.page_size,
                forbid_realloc,
            )
        # Store CUDA graph copy parameters
        # Define qo_indptr early for CUDA graph initialization
        if attn_inputs.prefill_cuda_graph_copy_params is not None:
            # For CUDA graph mode, create a buffer that will be filled later
            self.input_lengths = attn_inputs.input_lengths
            self.cu_seq_lens = attn_inputs.cu_seqlens_device
            qo_indptr = attn_inputs.cu_seqlens_device.clone()
        else:
            qo_indptr = attn_inputs.cu_seqlens_device[
                : attn_inputs.input_lengths.size(0) + 1
            ]

        if self.enable_cuda_graph and self.prefill_wrapper._qo_indptr_buf is None:
            self.prefill_wrapper._use_cuda_graph = True
            self.prefill_wrapper._qo_indptr_buf = qo_indptr
            self.prefill_wrapper._paged_kv_indptr_buf = (
                self.fmha_params.decode_page_indptr_d
            )
            self.prefill_wrapper._paged_kv_last_page_len_buf = (
                self.fmha_params.paged_kv_last_page_len_d
            )
            self.prefill_wrapper._paged_kv_indices_buf = self.fmha_params.page_indice_d
            self.prefill_wrapper._fixed_batch_size = (
                len(attn_inputs.cu_seqlens_device) - 1
            )
            if attn_inputs.prefill_cuda_graph_copy_params is not None:
                self.prefill_cuda_graph_copy_params = (
                    attn_inputs.prefill_cuda_graph_copy_params
                )
                # input_lengths and cu_seq_lens were already set above
                self.qo_indptr = qo_indptr
                # Fill with cumulative sequence: [0, max_seq_len, 2*max_seq_len, ...]
                self.qo_indptr.copy_(
                    torch.arange(
                        self.qo_indptr.size(0),
                        device=self.qo_indptr.device,
                        dtype=self.qo_indptr.dtype,
                    )
                    * self.prefill_cuda_graph_copy_params.max_seq_len
                )

        # Update buffers for subsequent calls if in CUDA graph mode
        if self.prefill_cuda_graph_copy_params is not None:
            assert attn_inputs.prefill_cuda_graph_copy_params is not None
            assert self.input_lengths is not None
            assert self.cu_seq_lens is not None
            self.prefill_cuda_graph_copy_params.cuda_graph_prefill_batch_size[0] = (
                attn_inputs.prefill_cuda_graph_copy_params.cuda_graph_prefill_batch_size
            )
            self.input_lengths[: attn_inputs.input_lengths.size(0)] = (
                attn_inputs.input_lengths
            )
            self.cu_seq_lens[: attn_inputs.cu_seqlens_device.size(0)] = (
                attn_inputs.cu_seqlens_device
            )
            qo_indptr = self.qo_indptr

        self.prefill_wrapper.plan(
            qo_indptr,
            self.fmha_params.decode_page_indptr_d,
            self.fmha_params.page_indice_d,
            self.fmha_params.paged_kv_last_page_len_d,
            self.local_head_num,
            self.local_kv_head_num,
            self.head_dim_qk,
            self.page_size,
            causal=self.is_causal,
            q_data_type=self.q_dtype,
            kv_data_type=self.kv_dtype,
            o_data_type=self.dtype,
        )
        return self.fmha_params

    @staticmethod
    def support(attn_inputs: PyAttentionInputs) -> bool:
        return True

    def forward(
        self, q: torch.Tensor, kv_cache: Optional[LayerKVCache]
    ) -> torch.Tensor:
        """
        Forward pass with paged KV cache

        Args:
            q: Query tensor [total_tokens, num_heads, head_dim]
            kv_cache: Paged KV cache [num_pages, 2, page_size, kv_heads, head_dim]
            params: Parameters (not used currently)

        Returns:
            output: [total_tokens, num_heads, head_dim]
        """
        from rtp_llm.ops.compute_ops import (
            cuda_graph_copy_large2small,
            cuda_graph_copy_small2large,
        )

        assert kv_cache is not None, "kv_cache is required for paged attention"
        assert (
            q.dim() == 3
        ), f"Expected q to be 3D tensor [total_tokens, num_heads, head_dim], got {q.dim()}D"

        paged_kv_cache = kv_cache.kv_cache_base
        if paged_kv_cache.dim() == 2:
            paged_kv_cache = common.reshape_paged_kv_cache(
                paged_kv_cache, self.local_kv_head_num, self.page_size, self.head_dim_qk
            )
        # CUDA graph copy logic for prefill
        if self.prefill_cuda_graph_copy_params:
            assert (
                self.input_lengths is not None
            ), "input_lengths is required for CUDA graph copy"
            assert (
                self.cu_seq_lens is not None
            ), "cu_seq_lens is required for CUDA graph copy"

            # Reshape from 3D [token_num, head_num, head_size] to 2D [token_num, hidden_size]
            token_num, head_num, head_size = q.shape
            hidden_size = head_num * head_size

            # Pre-allocate buffers on first use (avoid per-forward GPU allocation)
            total_len = (
                self.prefill_cuda_graph_copy_params.max_seq_len
                * self.prefill_cuda_graph_copy_params.max_batch_size
            )
            if self._aligned_q_buf is None or self._aligned_q_buf.shape != (
                total_len,
                hidden_size,
            ):
                self._aligned_q_buf = torch.zeros(
                    (total_len, hidden_size), dtype=q.dtype, device=q.device
                )
            if self._compact_out_buf is None or self._compact_out_buf.shape != (
                token_num,
                hidden_size,
            ):
                self._compact_out_buf = torch.zeros(
                    (token_num, hidden_size), dtype=q.dtype, device=q.device
                )

            q_2d = q.view(token_num, hidden_size).contiguous()
            self._aligned_q_buf.zero_()

            # Copy small to large (compact -> aligned)
            cuda_graph_copy_small2large(
                q_2d,
                self._aligned_q_buf,
                self.prefill_cuda_graph_copy_params.cuda_graph_prefill_batch_size,
                self.prefill_cuda_graph_copy_params.max_batch_size,
                self.prefill_cuda_graph_copy_params.max_seq_len,
                self.input_lengths,
                hidden_size,
                self.cu_seq_lens,
            )

            # Reshape back to 3D for FlashInfer
            q_aligned = self._aligned_q_buf.view(total_len, head_num, head_size)
            if q_aligned.dtype != self.q_dtype:
                if (
                    self._aligned_q_cast_buf is None
                    or self._aligned_q_cast_buf.shape != q_aligned.shape
                    or self._aligned_q_cast_buf.dtype != self.q_dtype
                    or self._aligned_q_cast_buf.device != q_aligned.device
                ):
                    self._aligned_q_cast_buf = torch.empty(
                        q_aligned.shape,
                        dtype=self.q_dtype,
                        device=q_aligned.device,
                    )
                rtp_llm_ops.per_tensor_quant_fp8(
                    q_aligned,
                    self._aligned_q_cast_buf,
                    _get_fp8_unit_scale_tensor(q_aligned.device),
                    True,
                )
                q_aligned = self._aligned_q_cast_buf

            # Paged FP8 defaults to unit scales and the output dtype from plan().
            result = self.prefill_wrapper.run(q_aligned, paged_kv_cache)

            # Reshape result to 2D for copy back (ensure contiguous)
            result_2d = result.view(total_len, hidden_size).contiguous()
            self._compact_out_buf.zero_()

            # Copy large to small (aligned -> compact)
            cuda_graph_copy_large2small(
                result_2d,
                self._compact_out_buf,
                self.prefill_cuda_graph_copy_params.cuda_graph_prefill_batch_size,
                self.prefill_cuda_graph_copy_params.max_batch_size,
                self.prefill_cuda_graph_copy_params.max_seq_len,
                self.input_lengths,
                hidden_size,
                self.cu_seq_lens,
            )

            # Reshape back to 3D
            result = self._compact_out_buf.view(token_num, head_num, head_size)
        else:
            # No CUDA graph copy, direct execution
            # Paged FP8 defaults to unit scales and the output dtype from plan().
            result = self.prefill_wrapper.run(
                quantize_to_fp8_if_needed(q, self.q_dtype), paged_kv_cache
            )

        return result


class PyFlashinferPrefillAttnOp(object):
    def __init__(
        self,
        attn_configs: AttentionConfigs,
        backend: str = "auto",
    ) -> None:
        self.g_workspace_buffer = get_py_flashinfer_workspace_buffer()
        # attn_configs.head_num and kv_head_num are already divided by tp_size in ModelConfig::getAttentionConfigs
        self.local_head_num = attn_configs.head_num
        self.local_kv_head_num = attn_configs.kv_head_num
        self.head_dim_qk = attn_configs.size_per_head
        self.page_size = attn_configs.kernel_tokens_per_block
        # TODO: maybe use v_head_dim
        self.head_dim_vo = attn_configs.size_per_head
        self.backend = backend
        self.defer_plan = (
            os.getenv("RQ_SM120_DEFER_PREFILL_PLAN") == "1"
            and os.getenv("RQ_SM120_PREFILL_GRAPH") == "1"
            and not _RQ_LEGACY
            and torch.is_inference_mode_enabled()
        )
        self.pending_plan = None
        self.prefill_wrapper = None
        if not self.defer_plan:
            self._init_wrapper()
        self.dtype = attn_configs.dtype
        self.q_dtype = attn_q_dtype(attn_configs)
        self.kv_dtype = attn_kv_dtype(attn_configs)
        self.is_causal = attn_configs.is_causal
        self.fmha_params = rtp_llm_ops.FlashInferMlaAttnParams()

    def _init_wrapper(self):
        self.prefill_wrapper = BatchPrefillWithRaggedKVCacheWrapper(
            self.g_workspace_buffer, backend=self.backend
        )

    def use_graph_scratch(self, scratch):
        """Give a retained graph its own plan but borrow the owner's split-K scratch."""
        if self.g_workspace_buffer is None or self.backend not in ("auto", "fa2"):
            return False
        buf = self.g_workspace_buffer
        if (
            buf.device != scratch.device
            or buf.dtype != scratch.dtype
            or buf.shape != scratch.shape
            or buf.data_ptr() == scratch.data_ptr()
        ):
            return False
        # Construct separately, never patch FlashInfer internals. The graph
        # replans below before any run. Its integer plan buffer stays private.
        self.prefill_wrapper = BatchPrefillWithRaggedKVCacheWrapper(
            scratch, backend=self.backend
        )
        self.g_workspace_buffer = None
        release_py_flashinfer_workspace_buffer(buf)
        return True

    def __del__(self):
        buf = getattr(self, "g_workspace_buffer", None)
        if buf is not None:
            release_py_flashinfer_workspace_buffer(buf)

    def set_params(self, params: rtp_llm_ops.FlashInferMlaAttnParams):
        """Set the params object to be used by this op."""
        self.fmha_params = params

    def prepare(self, attn_inputs: PyAttentionInputs) -> ParamsBase:
        """
        Prepare the prefill wrapper

        Args:
            attn_inputs: Attention inputs containing sequence information
        """
        if _RQ_LEGACY:
            self._rq_cu = attn_inputs.cu_seqlens_device[:attn_inputs.input_lengths.size(0) + 1]
            self._rq_max = int(attn_inputs.input_lengths.max().item())
        batch_size = attn_inputs.input_lengths.size(0)
        cu_seqlens = attn_inputs.cu_seqlens_device[: batch_size + 1]

        # Encoder-only models (BERT) have no paged kv cache; fill_params
        # pybind requires a Tensor, so substitute an empty int32 tensor.
        kv_block_id = attn_inputs.kv_cache_kernel_block_id
        if kv_block_id is None or kv_block_id.numel() == 0:
            kv_block_id = attn_inputs.kv_cache_kernel_block_id_device
        if kv_block_id is None:
            kv_block_id = torch.empty(0, dtype=torch.int32)

        self.fmha_params.fill_params(
            _host_i32(attn_inputs.prefix_lengths),
            _host_i32(attn_inputs.sequence_lengths),
            _host_i32(attn_inputs.input_lengths),
            _host_i32(kv_block_id),
            self.page_size,
        )

        if self.defer_plan:
            self.pending_plan = (cu_seqlens, self.dtype)
        else:
            self.plan_ragged(cu_seqlens, self.dtype)
        return self.fmha_params

    def plan_ragged(self, cu_seqlens, dtype):
        if self.prefill_wrapper is None:
            self._init_wrapper()
        self.pending_plan = None
        self.prefill_wrapper.plan(
            cu_seqlens,
            cu_seqlens,
            self.local_head_num,
            self.local_kv_head_num,
            self.head_dim_qk,
            self.head_dim_vo,
            causal=self.is_causal,
            q_data_type=self.q_dtype,
            kv_data_type=self.kv_dtype,
            o_data_type=self.dtype,
        )

    @staticmethod
    def support(attn_inputs: PyAttentionInputs) -> bool:
        return (
            attn_inputs.prefix_lengths.numel() <= 0
            or attn_inputs.prefix_lengths.sum().item() == 0
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kv_cache: Optional[LayerKVCache] = None,
    ) -> torch.Tensor:
        if self.pending_plan is not None:
            self.plan_ragged(*self.pending_plan)
        q = quantize_to_fp8_if_needed(q, self.q_dtype)
        k = quantize_to_fp8_if_needed(k, self.kv_dtype)
        v = quantize_to_fp8_if_needed(v, self.kv_dtype)
        if q.dtype == torch.float8_e4m3fn:
            # FlashInfer's FA3 FP8 need scale_q, scale_k, scale_v and an output matching the planned dtype.
            out = torch.empty(
                q.shape[:-1] + v.shape[-1:], dtype=self.dtype, device=q.device
            )
            return self.prefill_wrapper.run(
                q,
                k,
                v,
                FP8_UNIT_SCALE,
                FP8_UNIT_SCALE,
                FP8_UNIT_SCALE,
                out=out,
            )
        if _RQ_LEGACY:
            from flash_attn import flash_attn_varlen_func
            return flash_attn_varlen_func(q.contiguous(), k.contiguous(), v.contiguous(),
                                         self._rq_cu, self._rq_cu, self._rq_max, self._rq_max,
                                         dropout_p=0.0, causal=self.is_causal)
        return self.prefill_wrapper.run(q, k, v)


class PyFlashinferHybridPrefillAttnOp(object):
    """FlashInfer hybrid prefill op.

    It evaluates attention over the newest ragged KV segment and the existing
    prefix paged KV cache sequentially on the current CUDA stream, then merges
    the two attention states with FlashInfer's LSE merge.
    """

    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        backend: str = "auto",
    ) -> None:
        self.g_workspace_buffer = get_py_flashinfer_workspace_buffer()
        self.local_head_num = attn_configs.head_num
        self.local_kv_head_num = attn_configs.kv_head_num
        self.head_dim_qk = attn_configs.size_per_head
        self.head_dim_vo = attn_configs.size_per_head
        self.page_size = attn_configs.kernel_tokens_per_block
        self.dtype = attn_configs.dtype
        self.kv_dtype = attn_kv_dtype(attn_configs)
        self.q_dtype = attn_q_dtype(attn_configs)
        self.is_causal = attn_configs.is_causal
        self.fmha_params = rtp_llm_ops.FlashInferMlaAttnParams()
        # The serial ragged/write/paged flow can share one workspace buffer.
        self.ragged_wrapper = BatchPrefillWithRaggedKVCacheWrapper(
            self.g_workspace_buffer,
            backend=backend,
        )
        self.prefix_paged_wrapper = BatchPrefillWithPagedKVCacheWrapper(
            self.g_workspace_buffer,
            "HND",
            backend=backend,
        )

    def __del__(self):
        release_py_flashinfer_workspace_buffer(self.g_workspace_buffer)

    def set_params(self, params: rtp_llm_ops.FlashInferMlaAttnParams):
        """Set the params object to be used by this op."""
        self.fmha_params = params

    def prepare(
        self,
        attn_inputs: PyAttentionInputs,
        forbid_realloc: bool = False,
    ) -> ParamsBase:
        """Prepare ragged-new and paged-prefix FlashInfer wrappers."""
        block_table = attn_inputs.kv_cache_kernel_block_id
        if block_table is None or block_table.numel() == 0:
            block_table = attn_inputs.kv_cache_kernel_block_id_device
        assert (
            block_table is not None and block_table.numel() > 0
        ), "hybrid prefill requires a non-empty kv_cache_kernel_block_id"
        self.fmha_params.fill_params(
            _host_i32(attn_inputs.prefix_lengths),
            _host_i32(attn_inputs.sequence_lengths),
            _host_i32(attn_inputs.input_lengths),
            _host_i32(block_table),
            self.page_size,
            forbid_realloc,
        )

        batch_size = attn_inputs.input_lengths.size(0)
        qo_indptr = attn_inputs.cu_seqlens_device[: batch_size + 1]

        self.ragged_wrapper.plan(
            qo_indptr,
            qo_indptr,
            self.local_head_num,
            self.local_kv_head_num,
            self.head_dim_qk,
            self.head_dim_vo,
            causal=self.is_causal,
            q_data_type=self.q_dtype,
            kv_data_type=self.kv_dtype,
            o_data_type=self.dtype,
        )

        # batch_reuse_info_vec_h columns are defined in FlashInferMlaParams.cc.
        prefix_len_col = 1
        page_start_col = 2
        reuse_info = self.fmha_params.batch_reuse_info_vec_h
        prefix_lengths = reuse_info[:, prefix_len_col]
        if (prefix_lengths <= 0).any().item():
            raise ValueError(
                "hybrid prefill requires a non-empty prefix cache per batch item"
            )

        prefix_paged_kv_indptr = torch.empty(
            batch_size + 1, dtype=torch.int32, device="cpu"
        )
        prefix_paged_kv_indptr[:-1].copy_(reuse_info[:, page_start_col])
        prefix_paged_kv_indptr[-1] = self.fmha_params.reuse_cache_page_indice_h.numel()
        prefix_paged_kv_last_page_len = (prefix_lengths - 1) % self.page_size + 1

        self.prefix_paged_wrapper.plan(
            qo_indptr,
            prefix_paged_kv_indptr,
            self.fmha_params.reuse_cache_page_indice_d,
            prefix_paged_kv_last_page_len,
            self.local_head_num,
            self.local_kv_head_num,
            self.head_dim_qk,
            self.page_size,
            causal=False,
            q_data_type=self.q_dtype,
            kv_data_type=self.kv_dtype,
            o_data_type=self.dtype,
        )
        return self.fmha_params

    @staticmethod
    def support(attn_inputs: PyAttentionInputs) -> bool:
        block_table = attn_inputs.kv_cache_kernel_block_id
        if block_table is None or block_table.numel() == 0:
            block_table = attn_inputs.kv_cache_kernel_block_id_device
        prefix_lengths = attn_inputs.prefix_lengths
        return (
            block_table is not None
            and block_table.numel() > 0
            and prefix_lengths is not None
            and prefix_lengths.numel() > 0
            and prefix_lengths.min().item() > 0
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        kv_cache_write_op: Optional[KVCacheWriteOp] = None,
    ) -> torch.Tensor:
        assert kv_cache is not None, "kv_cache is required for hybrid prefill"
        paged_kv_cache = kv_cache.kv_cache_base
        if paged_kv_cache.dim() == 2:
            paged_kv_cache = common.reshape_paged_kv_cache(
                paged_kv_cache, self.local_kv_head_num, self.page_size, self.head_dim_qk
            )

        q = quantize_to_fp8_if_needed(q, self.q_dtype)
        k = quantize_to_fp8_if_needed(k, self.kv_dtype)
        v = quantize_to_fp8_if_needed(v, self.kv_dtype)
        if q.dtype == torch.float8_e4m3fn:
            # Positional scale_q/scale_k/scale_v; see FP8_UNIT_SCALE.
            out = torch.empty(
                q.shape[:-1] + v.shape[-1:], dtype=self.dtype, device=q.device
            )
            new_out, new_lse = self.ragged_wrapper.run(
                q,
                k,
                v,
                FP8_UNIT_SCALE,
                FP8_UNIT_SCALE,
                FP8_UNIT_SCALE,
                out=out,
                return_lse=True,
            )
        else:
            new_out, new_lse = self.ragged_wrapper.run(q, k, v, return_lse=True)

        if kv_cache_write_op is not None:
            kv_cache_write_op.forward(k, v, kv_cache)

        # Paged FP8 defaults to unit scales and the output dtype from plan().
        prefix_out, prefix_lse = self.prefix_paged_wrapper.run(
            q, paged_kv_cache, return_lse=True
        )
        merge_state_in_place(new_out, new_lse, prefix_out, prefix_lse)
        return new_out


class PyFlashinferPrefillImplBase(FMHAImplBase):
    """Base class for FlashInfer prefill implementations (Ragged and Paged)."""

    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        parallelism_config: Optional[ParallelismConfig] = None,
    ) -> None:
        """Initialize prefill implementation with common setup.

        Args:
            attn_configs: Attention configuration
            attn_inputs: Attention inputs
        """
        # Store configs and inputs
        self.need_rope_kv_cache = attn_configs.need_rope_kv_cache
        self.attn_configs = attn_configs
        self.attn_inputs = attn_inputs

        self.fmha_impl = self._create_fmha_impl(attn_configs, attn_inputs)
        self.rope_impl = self._create_rope_impl(attn_configs)
        # Create KV cache write op
        self.kv_cache_write_op = KVCacheWriteOp(
            num_kv_heads=attn_configs.kv_head_num,
            head_size=attn_configs.size_per_head,
            token_per_block=attn_configs.kernel_tokens_per_block,
        )
        self.create_params(attn_inputs)
        self.fmha_impl.prepare(attn_inputs)
        self.write_cache_store_impl = common.create_write_cache_store_impl(attn_inputs)

    def prepare_cuda_graph(self, attn_inputs: PyAttentionInputs):
        self.fmha_impl.prepare(attn_inputs, forbid_realloc=True)

    def create_params(self, attn_inputs: PyAttentionInputs):
        """Create FlashInfer MLA attention parameters.

        Similar to MLA implementation, this creates and initializes the params
        that will be used for both FMHA and RoPE operations.
        """
        self.fmha_params = rtp_llm_ops.FlashInferMlaAttnParams()
        self.rope_params = self.fmha_params
        # Pass the shared params to all ops
        self.fmha_impl.set_params(self.fmha_params)
        if self.rope_impl is not None:
            self.rope_impl.set_params(self.rope_params)
        # KV cache write always needs params (even without RoPE)
        self.kv_cache_write_op.set_params(self.rope_params)

    def _create_fmha_impl(
        self, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs
    ) -> Any:
        """Create FMHA implementation. To be overridden by subclasses."""
        raise NotImplementedError("Subclass must implement _create_fmha_impl")

    def _create_rope_impl(self, attn_configs: AttentionConfigs) -> Any:
        """Create RoPE implementation. To be overridden by subclasses."""
        raise NotImplementedError("Subclass must implement _create_rope_impl")

    def _split_qkv(
        self, qkv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split QKV tensor into query, key, value.

        Args:
            qkv: QKV tensor [total_tokens, (num_heads + 2*num_kv_heads) * head_dim]

        Returns:
            Tuple of (query, key, value) tensors
        """
        qkv = qkv.reshape(qkv.shape[0], -1)
        num_heads = self.attn_configs.head_num
        num_kv_heads = self.attn_configs.kv_head_num
        head_dim = self.attn_configs.size_per_head

        q, k, v = torch.split(
            qkv,
            [
                head_dim * num_heads,
                head_dim * num_kv_heads,
                head_dim * num_kv_heads,
            ],
            dim=-1,
        )

        query = q.reshape(q.shape[0], num_heads, head_dim)
        key = k.reshape(k.shape[0], num_kv_heads, head_dim)
        value = v.reshape(v.shape[0], num_kv_heads, head_dim)

        return query, key, value

    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        layer_idx: int = 0,
    ) -> torch.Tensor:
        """Common forward implementation for all prefill implementations."""
        if self.need_rope_kv_cache and self.rope_impl is not None:
            query, key, value = self.rope_impl.forward(qkv)
        else:
            query, key, value = self._split_qkv(qkv)

        # Cast K/V once so the KV cache write and the attention op share
        # the same tensors.
        kv_dtype = attn_kv_dtype(self.attn_configs)
        key = quantize_to_fp8_if_needed(key, kv_dtype)
        value = quantize_to_fp8_if_needed(value, kv_dtype)

        if self.need_rope_kv_cache:
            self.kv_cache_write_op.forward(key, value, kv_cache)

        fmha_inputs = self._prepare_fmha_input(query, key, value)

        # Apply write cache store if needed
        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )

        # Execute FMHA forward
        return self.fmha_impl.forward(*fmha_inputs, kv_cache)

    def _prepare_fmha_input(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """Positional args for fmha_impl.forward; kv_cache is appended by forward().

        Default: only query (paged layout, KV is read from the cache).
        """
        return (query,)


class PyFlashinferPagedPrefillImpl(PyFlashinferPrefillImplBase):
    """FlashInfer prefill implementation with paged KV cache layout using MhaRotaryEmbeddingOp."""

    def _create_fmha_impl(
        self, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs
    ) -> Any:
        """Create paged FMHA implementation."""
        return PyFlashinferPrefillPagedAttnOp(attn_configs, attn_inputs)

    def _create_rope_impl(self, attn_configs: AttentionConfigs) -> Any:
        """Create RoPE implementation for paged layout."""
        if attn_configs.rope_config.style == RopeStyle.No:
            return None
        return MhaRotaryEmbeddingOp(attn_configs)

    def _prepare_fmha_input(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """For paged layout, only pass query (KV is already in cache)."""
        return (query,)

    @staticmethod
    def support(attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs) -> bool:
        """Check if paged prefill implementation is supported.

        Returns True if:
        1. Not running on SM10x datacenter Blackwell, where TRTLLMGen is preferred.
           SM12x consumer Blackwell keeps this FlashInfer paged fallback because
           TRTLLMGen/XQA do not have sm_120a support in this build.
        2. The underlying paged FMHA op supports the inputs
        3. MhaRotaryEmbeddingOp supports the inputs
        """
        return (
            not is_sm10x()
            and PyFlashinferPrefillPagedAttnOp.support(attn_inputs)
            and attn_configs.rope_config.style != RopeStyle.Mrope
        )

    def support_cuda_graph(self) -> bool:
        return True


class PyFlashinferHybridPrefillImpl(PyFlashinferPrefillImplBase):
    """FlashInfer hybrid prefill implementation.

    The current qkv chunk first attends to the new ragged KV, appends that KV to
    the cache, and then attends to the existing prefix through its prefix-only
    page table. The two attention states are merged via LSE.
    """

    def _create_fmha_impl(
        self, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs
    ) -> Any:
        """Create hybrid FMHA implementation."""
        return PyFlashinferHybridPrefillAttnOp(attn_configs, attn_inputs)

    def _create_rope_impl(self, attn_configs: AttentionConfigs) -> Any:
        """Create RoPE implementation for hybrid layout."""
        if attn_configs.rope_config.style == RopeStyle.No:
            return None
        return MhaRotaryEmbeddingOp(attn_configs)

    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        layer_idx: int = 0,
    ) -> torch.Tensor:
        """Run ragged attention, append KV, then run paged prefix attention."""
        # Single-stream flow: RoPE -> ragged attention -> KV write -> paged attention.
        # Hybrid always needs the new K/V for its ragged half.
        if self.need_rope_kv_cache and self.rope_impl is not None:
            query, key, value = self.rope_impl.forward(qkv)
        else:
            query, key, value = self._split_qkv(qkv)

        query = quantize_to_fp8_if_needed(query, attn_q_dtype(self.attn_configs))
        kv_dtype = attn_kv_dtype(self.attn_configs)
        key = quantize_to_fp8_if_needed(key, kv_dtype)
        value = quantize_to_fp8_if_needed(value, kv_dtype)

        # Write new K/V after ragged attention and before paged attention.
        kv_cache_write_op = self.kv_cache_write_op if self.need_rope_kv_cache else None
        result = self.fmha_impl.forward(
            query,
            key,
            value,
            kv_cache,
            kv_cache_write_op,
        )
        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )
        return result

    @staticmethod
    def support(attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs) -> bool:
        """Check if hybrid prefill implementation is supported."""
        return (
            not attn_inputs.is_cuda_graph
            and not is_sm10x()
            and PyFlashinferHybridPrefillAttnOp.support(attn_inputs)
            and attn_configs.rope_config.style != RopeStyle.Mrope
        )

    def support_cuda_graph(self) -> bool:
        return False


class PyFlashinferPrefillImpl(PyFlashinferPrefillImplBase):
    """FlashInfer prefill implementation with ragged KV cache layout using MhaRotaryEmbeddingOp."""

    def _create_fmha_impl(
        self, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs
    ) -> Any:
        """Create ragged FMHA implementation."""
        return PyFlashinferPrefillAttnOp(attn_configs)

    def _create_rope_impl(self, attn_configs: AttentionConfigs) -> Any:
        """Create RoPE implementation for ragged layout."""
        if attn_configs.rope_config.style == RopeStyle.No:
            return None
        return MhaRotaryEmbeddingOp(attn_configs)

    def _prepare_fmha_input(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """For ragged layout, pass Q/K/V directly to the ragged wrapper."""
        return query, key, value

    def support_cuda_graph(self) -> bool:
        return False

    @staticmethod
    def support(attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs) -> bool:
        """Check if ragged prefill implementation is supported.

        Returns True if:
        1. The underlying ragged FMHA op supports the inputs
           (requires prefix_lengths to be empty or zero)
        2. MhaRotaryEmbeddingOp supports the inputs
        3. Mrope is not used

        Note: Unlike the paged variant, ragged prefill is kept enabled on
        Blackwell: TRT-LLM Gen prefill requires a paged kv cache and
        therefore does not cover BERT-style encoder-only inputs that lack
        one. Without this fallback, sm_120 has no usable prefill impl for
        such cases.
        """
        return (
            PyFlashinferPrefillAttnOp.support(attn_inputs)
            and attn_configs.rope_config.style != RopeStyle.Mrope
        )


def determine_use_tensor_core_from_configs(attn_configs: AttentionConfigs) -> bool:
    """Determine whether to use tensor cores based on attention configs."""
    # Use tensor cores for larger head dimensions and when kv_head_num matches requirements
    return attn_configs.head_num // attn_configs.kv_head_num >= 4


class RqCascadeDecodeGraph:
    """Run shared-prefix FA2 and Paged Decode tail in a fixed Decode Graph bucket."""

    # RQ's 100/200-beam Decode steps end on a group boundary before
    # graph bucket padding. Keeping the group size fixed preserves the
    # FA2 query layout and plan reuse across graph replays.
    group_size = 20
    min_prefix_pages = 4
    fast_layout = False

    def __init__(self, workspace, rows, max_pages):
        self.group_size = int(os.getenv("RQ_CASCADE_GROUP_SIZE", self.group_size))
        self.min_prefix_pages = int(os.getenv("RQ_CASCADE_MIN_PAGES", self.min_prefix_pages))
        if self.group_size <= 0 or self.min_prefix_pages <= 0:
            raise ValueError("Cascade group size and minimum prefix pages must be positive")
        self.fast_layout = os.getenv("RQ_SM120_CASCADE_FAST_LAYOUT") == "1"
        self.rows = rows
        self.groups = (rows + self.group_size - 1) // self.group_size
        self.q_offsets = torch.tensor(
            [*range(0, rows, self.group_size), rows], dtype=torch.int32
        )
        self.merge_mask = torch.empty(rows, dtype=torch.bool, device=workspace.device)
        self.logged_shared_prefix = False
        self.async_metadata = os.environ.get("RQ_CASCADE_ASYNC_METADATA") == "1"
        self.native_planner = (
            getattr(rtp_llm_ops.FlashInferMlaAttnParams, "cascade_group_layout", None)
            if os.environ.get("RQ_CASCADE_NATIVE_PLAN") == "1"
            else None
        )
        self.decode_flattener = (
            getattr(rtp_llm_ops.FlashInferMlaAttnParams, "cascade_decode_metadata", None)
            if os.environ.get("RQ_CASCADE_HOST_ONLY_PLAN") == "1"
            else None
        )
        self.native_max_pages = max_pages

        def buffer(size):
            return torch.empty(size, dtype=torch.int32, device=workspace.device)

        self.prefix_indices = buffer(self.groups * max_pages)
        self.tail_indices = buffer(rows * max_pages)
        self.tail_last_page_len = buffer(rows)
        self.prefix_offsets = None
        self.tail_offsets = None
        self.prefix = BatchPrefillWithPagedKVCacheWrapper(
            workspace,
            "HND",
            use_cuda_graph=True,
            qo_indptr_buf=buffer(self.groups + 1),
            paged_kv_indptr_buf=buffer(self.groups + 1),
            paged_kv_indices_buf=self.prefix_indices,
            paged_kv_last_page_len_buf=buffer(self.groups),
            backend="fa2",
        )
        self.tail = BatchDecodeWithPagedKVCacheWrapper(
            workspace,
            "HND",
            use_cuda_graph=True,
            paged_kv_indptr_buffer=buffer(rows + 1),
            paged_kv_indices_buffer=self.tail_indices,
            paged_kv_last_page_len_buffer=self.tail_last_page_len,
        )

    def _upload_cached_layout(self, prefix_pages, tail_pages, merge_mask, last_page_len):
        # CPU staging is pinned and allocated by Torch's host allocator so each
        # nonblocking copy records the source lifetime on the current stream.
        prefix_count = len(prefix_pages)
        tail_count = len(tail_pages)
        total_ids = prefix_count + tail_count + self.rows
        host = torch.empty(total_ids + (self.rows + 3) // 4, dtype=torch.int32, pin_memory=True)
        prefix = host[:prefix_count]
        tail = host[prefix_count : prefix_count + tail_count]
        last = host[prefix_count + tail_count : total_ids]
        mask = host[total_ids:].view(torch.bool)[:self.rows]
        prefix.copy_(torch.tensor(prefix_pages, dtype=torch.int32))
        tail.copy_(torch.tensor(tail_pages, dtype=torch.int32))
        last.copy_(last_page_len)
        mask.copy_(torch.tensor(merge_mask, dtype=torch.bool))
        self.prefix_indices[:prefix_count].copy_(prefix, non_blocking=True)
        self.tail_indices[:tail_count].copy_(tail, non_blocking=True)
        self.tail_last_page_len.copy_(last, non_blocking=True)
        self.merge_mask.copy_(mask, non_blocking=True)

    def _uniform_layout(self, offsets, pages):
        # Verify the actual physical prefix of every row in each group.
        # Never carry page IDs across steps or include the private last page.
        if not self.rows:
            return None
        width = offsets[1]
        count = width - 1
        if (count <= 0 or count < self.min_prefix_pages
                or offsets[-1] != width * self.rows
                or offsets != list(range(0, offsets[-1] + 1, width))):
            return None
        prefix, prefix_offsets = [], [0]
        for begin in range(0, self.rows, self.group_size):
            first = offsets[begin]
            shared = pages[first:first + count]
            stop = offsets[min(self.rows, begin + self.group_size)]
            # List slices compare in native code, avoiding a Python iteration
            # per page and per Beam in the common, rectangular case.
            for start in range(first + width, stop, width):
                if pages[start:start + count] != shared:
                    return None
            prefix.extend(shared)
            prefix_offsets.append(len(prefix))
        return (prefix_offsets, list(range(self.rows + 1)), prefix,
                pages[count::width], [True] * self.rows)

    def _build_layout(self, indptr, indices):
        offsets = indptr.tolist()
        page_ids = indices[: offsets[-1]].tolist()
        if self.fast_layout:
            layout = self._uniform_layout(offsets, page_ids)
            if layout is not None:
                return layout
        prefix_offsets, tail_offsets = [0], [0]
        prefix_pages, tail_pages, merge_mask = [], [], []
        for begin in range(0, self.rows, self.group_size):
            end = min(begin + self.group_size, self.rows)
            first = offsets[begin]
            shared = min(offsets[row + 1] - offsets[row] - 1 for row in range(begin, end))
            count = 0
            while count < shared:
                page = page_ids[first + count]
                if any(page_ids[offsets[row] + count] != page for row in range(begin + 1, end)):
                    break
                count += 1
            if count < self.min_prefix_pages:
                count = 0

            # Keep a valid nonempty graph segment even when this group does not
            # share pages. The per-row merge mask then selects the full tail.
            if count:
                prefix_pages.extend(page_ids[first : first + count])
            else:
                prefix_pages.append(page_ids[first] if first < offsets[begin + 1] else 0)
            prefix_offsets.append(len(prefix_pages))
            merge_mask.extend([count != 0] * (end - begin))
            for row in range(begin, end):
                tail_pages.extend(page_ids[offsets[row] + count : offsets[row + 1]])
                tail_offsets.append(len(tail_pages))

        return prefix_offsets, tail_offsets, prefix_pages, tail_pages, merge_mask

    def plan(self, indptr, indices, last_page_len, heads, kv_heads, dim, page_size):
        layout = None
        if self.native_planner is not None and not torch.cuda.is_current_stream_capturing():
            native_layout = self.native_planner(
                indptr, indices, self.rows, self.group_size, self.min_prefix_pages, self.native_max_pages
            )
            if native_layout is not None:
                prefix_offsets, tail_offsets, *data = native_layout
                layout = prefix_offsets.tolist(), tail_offsets.tolist(), *data
        native = layout is not None
        if layout is None:
            layout = self._build_layout(indptr, indices)
        prefix_offsets, tail_offsets, prefix_pages, tail_pages, merge_mask = layout

        def host(values):
            return torch.as_tensor(values, dtype=torch.int32)

        shape = (heads, kv_heads, dim, page_size)
        dtype = {"q_data_type": torch.bfloat16, "kv_data_type": torch.bfloat16}
        # Replays with unchanged topology only update the contents of the
        # captured buffers. Enqueue on the same stream as the graph replay.
        if (self.async_metadata and self.prefix_offsets == prefix_offsets
                and self.tail_offsets == tail_offsets and last_page_len.device.type == "cpu"
                and not torch.cuda.is_current_stream_capturing()):
            if native:
                self.prefix_indices[:len(prefix_pages)].copy_(prefix_pages, non_blocking=True)
                self.tail_indices[:len(tail_pages)].copy_(tail_pages, non_blocking=True)
                # FlashInfer refreshes its host mirror in place. Use a private
                # snapshot so the next plan cannot race this nonblocking copy.
                last = torch.empty_like(last_page_len, pin_memory=True)
                last.copy_(last_page_len)
                self.tail_last_page_len.copy_(last, non_blocking=True)
                self.merge_mask.copy_(merge_mask, non_blocking=True)
            else:
                self._upload_cached_layout(prefix_pages, tail_pages, merge_mask, last_page_len)
            return

        self.merge_mask.copy_(torch.as_tensor(merge_mask, dtype=torch.bool))
        # A repeated page topology keeps the graph plan valid even when the
        # scheduler assigns new physical page IDs. Prefix pages are always full.
        prefix_ids = host(prefix_pages)
        if self.prefix_offsets == prefix_offsets:
            self.prefix_indices[: len(prefix_pages)].copy_(prefix_ids)
        else:
            self.prefix.plan(
                self.q_offsets, host(prefix_offsets), prefix_ids,
                host([page_size] * self.groups), *shape, disable_split_kv=True, **dtype,
            )
            self.prefix_offsets = prefix_offsets

        tail_ids = host(tail_pages)
        if self.tail_offsets == tail_offsets:
            self.tail_indices[: len(tail_pages)].copy_(tail_ids)
            self.tail_last_page_len.copy_(last_page_len)
        else:
            self.tail.plan(
                host(tail_offsets), tail_ids, last_page_len,
                *shape, disable_split_kv=True, **dtype,
            )
            self.tail_offsets = tail_offsets
        if any(merge_mask) and not self.logged_shared_prefix and (any(prefix_pages) or any(tail_pages)):
            self.logged_shared_prefix = True
            print(
                f"RQ_CASCADE_GRAPH_ACTIVE bucket={self.rows} shared_rows={sum(merge_mask)}",
                flush=True,
            )

    def run(self, q, kv_cache, projection=None):
        output, lse = self.tail.run(q, kv_cache, return_lse=True)
        prefix, prefix_lse = self.prefix.run(q, kv_cache, return_lse=True)
        if projection is not None:
            from rtp_llm.models_py.model_desc.rq_fp8_ops import cascade_projection

            return cascade_projection(
                output, lse, prefix, prefix_lse, self.merge_mask, projection
            )
        merge_state_in_place(output, lse, prefix, prefix_lse, self.merge_mask)
        return output


def _rq_decode_workspace_bytes(version, plan, heads, dim):
    """Byte bounds from FlashInfer DecodePlanInfo for the pinned CUDA-core ABI."""
    # scheduler.cuh uses padded rows fixed by occupancy/batch for graph mode.
    # The tensor-core (prefill) and Cascade planners have different layouts.
    if version != "0.6.9+e87d610f" or dim != 128 or heads <= 0:
        return None
    try:
        fields = tuple(plan)
    except TypeError:
        return None
    if len(fields) != 10 or not all(isinstance(v, int) and v >= 0 for v in fields):
        return None
    rows, v, lse, req, tile, out, mask, chunk, graph, split = fields
    if not rows or graph != 1 or split not in (0, 1):
        return None
    # Allow 64-bit indices, float32 partial attention output and log-sum-exp.
    ints = max(req + 8 * rows, tile + 8 * rows, out + 8 * (rows + 1),
               mask + rows if split else 0, chunk + 8)
    floats = max(v + 4 * rows * heads * dim, lse + 4 * rows * heads) if split else 0
    return tuple(max(4096, ((n + 4095) // 4096) * 4096) for n in (floats, ints))


def _cascade_workspace_bytes(version, prefix, tail, heads, dim):
    """FA2 runs after CUDA-core Decode on the same scratch allocation.

    The pinned FA2 PrefillPlan uses *no* float scratch with disable_split_kv.
    Decode still gets its own occupancy-based bound even if its API accepted
    disable_split_kv. Keep both wrappers' integer workspaces private.
    """
    try:
        prefix = tuple(prefix)
    except TypeError:
        return None
    if len(prefix) != 15 or prefix[-2:] != (1, 0):
        return None
    sizes = _rq_decode_workspace_bytes(version, tail, heads, dim)
    return sizes[0] if sizes else None


class PyFlashinferDecodeAttnOp(object):
    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
    ) -> None:
        self._rq_compact = False
        self.g_workspace_buffer = get_py_flashinfer_workspace_buffer()
        # attn_configs already has head_num and kv_head_num divided by tp_size
        self.local_head_num = attn_configs.head_num
        self.local_kv_head_num = attn_configs.kv_head_num
        self.head_dim_qk = attn_configs.size_per_head
        self.head_dim_vo = attn_configs.size_per_head
        self.seq_size_per_block = attn_configs.kernel_tokens_per_block
        self.use_tensor_core = determine_use_tensor_core_from_configs(attn_configs)
        self.dtype = attn_configs.dtype
        self.kv_dtype = attn_kv_dtype(attn_configs)
        # CUDA-core decode dequantizes FP8 KV; tensor-core decode uses the
        # batch-prefill path and therefore shares attn_q_dtype().
        self.q_dtype = (
            attn_q_dtype(attn_configs) if self.use_tensor_core else self.dtype
        )
        self.refresh_decode = (
            os.getenv("RQ_SM120_REFRESH_DECODE_PLAN") == "1"
            and os.getenv("RQ_SM120_FLASHINFER_DECODE_KV") == "1"
            and torch.cuda.get_device_capability() == (12, 0)
        )
        self.enable_cuda_graph = attn_inputs.is_cuda_graph
        self.cascade_graph = None
        rows = attn_inputs.input_lengths.size(0)
        if (
            os.environ.get("RQ_ENABLE_CASCADE_GRAPH") == "1"
            and self.enable_cuda_graph
            and 128 <= rows <= 512
            and not _RQ_LEGACY
            and not self.use_tensor_core
            and self.q_dtype == self.kv_dtype == torch.bfloat16
        ):
            self.cascade_graph = RqCascadeDecodeGraph(
                self.g_workspace_buffer,
                rows,
                attn_inputs.kv_cache_kernel_block_id.size(1),
            )
        self._shared_graphs = (
            os.getenv("RQ_SM120_SHARED_EXECUTION") == "1"
            and os.getenv("RQ_SM120_MODE") == "auto"
            and self.enable_cuda_graph and not self.use_tensor_core and not _RQ_LEGACY
            and self.q_dtype == self.kv_dtype == self.dtype == torch.bfloat16
            and os.getenv("RQ_SM120_COMPACT_DECODE_WORKSPACE") == "1"
            and torch.cuda.get_device_capability(self.g_workspace_buffer.device) == (12, 0)
        )
        # Cascade already owns two wrappers. Do not retain a third unused
        # Decode wrapper (including its device and pinned plan buffers).
        self.decode_wrapper = None
        if self.cascade_graph is None or not self._shared_graphs:
            self.decode_wrapper = BatchDecodeWithPagedKVCacheWrapper(
                self.g_workspace_buffer,
                "HND",
                use_tensor_cores=self.use_tensor_core,
            )
        # Snapshot of the page indptr used by the last CUDA-core graph plan.
        # Dtype, head counts, and page size are fixed for this op's lifetime.
        self._cuda_core_plan_page_indptr_h: Optional[torch.Tensor] = None
        self.fmha_params = rtp_llm_ops.FlashInferMlaAttnParams()

    def __del__(self):
        buf = getattr(self, "g_workspace_buffer", None)
        if buf is not None and not self._rq_compact:
            release_py_flashinfer_workspace_buffer(buf)

    def _compact_cascade_workspace(self):
        """Rebuild before capture, never mutate a graph-bound pointer."""
        import flashinfer
        import logging

        original = self.cascade_graph
        prefix = getattr(original.prefix, "_plan_info", None)
        tail = getattr(original.tail, "_plan_info", None)
        size = _cascade_workspace_bytes(
            flashinfer.__version__, prefix, tail, self.local_head_num, self.head_dim_qk
        )
        old = self.g_workspace_buffer
        if size is None or size >= old.numel():
            logging.info("Cascade workspace unchanged rows=%d version=%s prefix=%s tail=%s",
                         original.rows, flashinfer.__version__, prefix, tail)
            return
        torch.cuda.current_stream(old.device).synchronize()
        scratch = torch.zeros(size, dtype=torch.uint8, device=old.device)
        candidate = RqCascadeDecodeGraph(scratch, original.rows, original.native_max_pages)
        self._plan_cascade_graph(candidate)
        if (tuple(candidate.prefix._plan_info) != tuple(prefix)
                or tuple(candidate.tail._plan_info) != tuple(tail)):
            logging.warning("Cascade plan changed, keeping original workspace")
            return
        self.cascade_graph = candidate
        self.g_workspace_buffer = scratch
        self._rq_compact = True
        release_py_flashinfer_workspace_buffer(old)
        logging.info("RQ_COMPACT_CASCADE rows=%d float=%d original=%d",
                     candidate.rows, size, old.numel())

    def _compact_graph_workspace(self, attn_inputs):
        # Only before capture. Never replace captured buffers on replay, and
        # never put right-sized allocations into the shared full-size pool.
        import flashinfer
        import logging

        wrapper = self.decode_wrapper
        info = getattr(wrapper, "_plan_info", None)
        sizes = _rq_decode_workspace_bytes(
            flashinfer.__version__, info, self.local_head_num, self.head_dim_qk
        )
        if sizes is None:
            logging.warning("RQ compact decode skipped for FlashInfer %s", flashinfer.__version__)
            return
        old = self.g_workspace_buffer
        fp_bytes, idx_bytes = sizes
        if fp_bytes >= old.numel() or idx_bytes > wrapper._int_workspace_buffer.numel():
            return
        # plan() copies from pinned memory asynchronously. Finish it before
        # reset_workspace_buffer replaces the wrapper's host allocation.
        torch.cuda.current_stream(old.device).synchronize()
        fp = torch.zeros(fp_bytes, dtype=torch.uint8, device=old.device)
        idx = torch.empty(idx_bytes, dtype=torch.uint8, device=old.device)
        wrapper.reset_workspace_buffer(fp, idx)
        self._rq_compact = True
        self.g_workspace_buffer = fp
        release_py_flashinfer_workspace_buffer(old)
        self._plan_decode_wrapper(attn_inputs)
        if tuple(wrapper._plan_info) != tuple(info):
            raise RuntimeError("FlashInfer layout changed during graph workspace resize")
        logging.info("RQ_COMPACT_DECODE rows=%d float=%d index=%d",
                     wrapper._fixed_batch_size, fp_bytes, idx_bytes)

    def set_params(self, params: rtp_llm_ops.FlashInferMlaAttnParams) -> None:
        """Install params before initial prepare and invalidate the plan snapshot."""
        if (self.decode_wrapper is not None and self.decode_wrapper._fixed_batch_size != 0) or (
            self.decode_wrapper is None and self.cascade_graph.prefix_offsets is not None
        ):
            raise RuntimeError(
                "FlashInfer decode params cannot be replaced after CUDA graph buffers "
                "have been bound"
            )
        self.fmha_params = params
        self._cuda_core_plan_page_indptr_h = None

    def _tensor_core_cuda_graph_needs_replan(self) -> bool:
        # FlashInfer BatchDecode routes tensor-core decode through BatchPrefill.
        # Its plan derives kv_lens from both page indptr and last-page lengths,
        # so the pinned 0.2.5/0.6.9/0.6.15.post1 implementations must replan
        # every replay.
        return self.enable_cuda_graph and self.use_tensor_core

    def _uses_cuda_core_graph_plan_cache(self) -> bool:
        return self.enable_cuda_graph and not self.use_tensor_core

    def _cuda_core_cuda_graph_needs_replan(self) -> bool:
        if not self._uses_cuda_core_graph_plan_cache():
            return False
        current_page_indptr = self.fmha_params.decode_page_indptr_h
        return self._cuda_core_plan_page_indptr_h is None or not torch.equal(
            self._cuda_core_plan_page_indptr_h,
            current_page_indptr,
        )

    def _cuda_graph_replay_needs_replan(self) -> bool:
        return (
            getattr(self, "refresh_decode", False)
            or self._tensor_core_cuda_graph_needs_replan()
            or self._cuda_core_cuda_graph_needs_replan()
        )

    def _plan_cascade_graph(self, graph=None) -> None:
        if graph is None:
            graph = self.cascade_graph
        graph.plan(
            self.fmha_params.decode_page_indptr_h,
            self.fmha_params.page_indice_h,
            self.fmha_params.paged_kv_last_page_len_h,
            self.local_head_num,
            self.local_kv_head_num,
            self.head_dim_qk,
            self.seq_size_per_block,
        )

    def _plan_decode_wrapper(self, attn_inputs: PyAttentionInputs) -> None:
        use_cuda_core_graph_plan_cache = self._uses_cuda_core_graph_plan_cache()
        if self.use_tensor_core:
            # Tensor-core decode plans from host mirrors in both eager and graph
            # modes; only replay decides whether another plan call is required.
            page_indptr = self.fmha_params.decode_page_indptr_h
            page_indice = self.fmha_params.page_indice_h
            last_page_len = self.fmha_params.paged_kv_last_page_len_h
            plan_kwargs = {"non_blocking": True}
        elif use_cuda_core_graph_plan_cache:
            # FlashInfer 0.2.5/0.6.9/0.6.15.post1 CUDA-core BatchDecode derives
            # its work partition from page indptr. The last-page-length values
            # are read by the kernel at runtime; their tensor length still
            # matches the graph's fixed batch size. Keep both metadata tensors
            # on host to avoid a D2H copy. Indices stay on device and alias the
            # graph-bound buffer refreshed by fill_params() before each replay.
            # It is the same tensor as the wrapper's indices buffer, so the
            # plan-internal copy is a no-op; forbid_realloc=True guarantees
            # that its capture-time capacity remains valid during replay.
            page_indptr = self.fmha_params.decode_page_indptr_h
            page_indice = self.fmha_params.page_indice_d
            last_page_len = self.fmha_params.paged_kv_last_page_len_h
            plan_kwargs = {"non_blocking": True}
        else:
            page_indptr = self.fmha_params.decode_page_indptr_d
            page_indice = self.fmha_params.page_indice_d
            last_page_len = self.fmha_params.paged_kv_last_page_len_d
            plan_kwargs = {}

        self.decode_wrapper.plan(
            page_indptr,
            page_indice,
            last_page_len,
            self.local_head_num,
            self.local_kv_head_num,
            self.head_dim_qk,
            self.seq_size_per_block,
            q_data_type=self.q_dtype,
            kv_data_type=self.kv_dtype,
            o_data_type=self.dtype,
            **plan_kwargs,
        )
        if use_cuda_core_graph_plan_cache:
            self._cuda_core_plan_page_indptr_h = (
                self.fmha_params.decode_page_indptr_h.clone()
            )

    def prepare(
        self,
        attn_inputs: PyAttentionInputs,
        forbid_realloc: bool = False,
    ) -> ParamsBase:
        """
        Prepare the decode wrapper with paged KV cache parameters.

        forbid_realloc: True only when called from prepare_cuda_graph (replay); forbids buffer realloc.
        """
        # Graph planning uses HOST mirrors for tensor-core decode and for the
        # CUDA-core topology cache. The device fill leaves those mirrors at
        # their stale capacity sizes (MIN_CACHE_BATCH_SIZE), which corrupts
        # the plan's batch size, so both graph backends use the host fill.
        if (
            attn_inputs.input_lengths.is_cuda
            and not self.use_tensor_core
            and not self.enable_cuda_graph
        ):
            self.fmha_params.fill_params_mha_device(
                _device_or(
                    attn_inputs.prefix_lengths_device, attn_inputs.prefix_lengths
                ),
                attn_inputs.sequence_lengths,
                _device_or(attn_inputs.input_lengths_device, attn_inputs.input_lengths),
                _device_or(
                    attn_inputs.kv_cache_kernel_block_id_device,
                    attn_inputs.kv_cache_kernel_block_id,
                ),
                self.seq_size_per_block,
                forbid_realloc=forbid_realloc,
            )
        else:
            block_id_host = attn_inputs.kv_cache_kernel_block_id
            if block_id_host is None or block_id_host.numel() == 0:
                block_id_host = attn_inputs.kv_cache_kernel_block_id_device
            self.fmha_params.fill_params(
                _host_i32(attn_inputs.prefix_lengths),
                _host_i32(attn_inputs.sequence_lengths),
                _host_i32(attn_inputs.input_lengths),
                _host_i32(block_id_host),
                self.seq_size_per_block,
                forbid_realloc=forbid_realloc,
            )

        if self.cascade_graph is not None:
            first_plan = self.cascade_graph.prefix_offsets is None
            self._plan_cascade_graph()
            if (first_plan and not forbid_realloc and self._shared_graphs
                    and not torch.cuda.is_current_stream_capturing()):
                self._compact_cascade_workspace()
            return self.fmha_params

        first_graph_plan = self.enable_cuda_graph and self.decode_wrapper._fixed_batch_size == 0
        if first_graph_plan:
            batch_size = attn_inputs.input_lengths.size(0)
            self.decode_wrapper._use_cuda_graph = True
            # Both decode backends read these buffers during run(); replay only
            # updates fmha_params in-place, so the wrapper must hold these views.
            self.decode_wrapper._paged_kv_indptr_buf = (
                self.fmha_params.decode_page_indptr_d
            )
            self.decode_wrapper._paged_kv_last_page_len_buf = (
                self.fmha_params.paged_kv_last_page_len_d
            )
            self.decode_wrapper._paged_kv_indices_buf = self.fmha_params.page_indice_d
            self.decode_wrapper._fixed_batch_size = batch_size
            if self.use_tensor_core:
                self.decode_wrapper._qo_indptr_buf = torch.arange(
                    batch_size + 1,
                    dtype=torch.int32,
                    device=self.g_workspace_buffer.device,
                )

        self._plan_decode_wrapper(attn_inputs)
        if (
            first_graph_plan and not forbid_realloc
            and not self.use_tensor_core and not _RQ_LEGACY
            and self.cascade_graph is None and self.q_dtype == self.kv_dtype == torch.bfloat16
            and (self._shared_graphs or (
                os.getenv("RQ_SM120_SHARED_EXECUTION") != "1"
                and self.refresh_decode and os.getenv("RQ_PROFILE") == "rq"
            ))
            and not torch.cuda.is_current_stream_capturing()
            and os.getenv("RQ_SM120_COMPACT_DECODE_WORKSPACE") == "1"
        ):
            self._compact_graph_workspace(attn_inputs)
        return self.fmha_params

    def prepare_for_cuda_graph_replay(self, attn_inputs: PyAttentionInputs) -> None:
        """Refresh FlashInfer runtime buffers before replaying the captured graph."""
        if (self.cascade_graph is not None or getattr(self, "refresh_decode", False)
                or not attn_inputs.sequence_lengths.is_cuda):
            # Host pipeline: refresh the host mirrors and re-plan when the
            # selected backend's cached metadata no longer matches them.
            block_id_host = attn_inputs.kv_cache_kernel_block_id
            if block_id_host is None or block_id_host.numel() == 0:
                block_id_host = attn_inputs.kv_cache_kernel_block_id_device
            if (self.cascade_graph is not None and self.cascade_graph.decode_flattener is not None
                and os.getenv("RQ_SM120_FLASHINFER_DECODE_KV") != "1"
                and not attn_inputs.is_prefill and not attn_inputs.is_target_verify
                and (attn_inputs.prefix_lengths is None or attn_inputs.prefix_lengths.numel() == 0)
                and not torch.cuda.is_current_stream_capturing()):
                metadata = None
                if block_id_host is not None:
                    metadata = self.cascade_graph.decode_flattener(
                        attn_inputs.sequence_lengths, block_id_host, self.cascade_graph.rows, self.seq_size_per_block
                    )
                if metadata is not None:
                    self.cascade_graph.plan(*metadata, self.local_head_num,
                                            self.local_kv_head_num, self.head_dim_qk, self.seq_size_per_block)
                    return
            self.fmha_params.fill_params(
                _host_i32(attn_inputs.prefix_lengths),
                _host_i32(attn_inputs.sequence_lengths),
                _host_i32(attn_inputs.input_lengths),
                _host_i32(block_id_host),
                self.seq_size_per_block,
                forbid_realloc=True,
            )
            if self.cascade_graph is not None:
                self._plan_cascade_graph()
            elif self._cuda_graph_replay_needs_replan():
                self._plan_decode_wrapper(attn_inputs)
            return

        # Device-metadata compatibility path inherited from the base
        # implementation. CudaGraphRunner routes graph replay through the
        # pinned host mirrors above.
        seq_plus_1 = attn_inputs.sequence_lengths_plus_1_device
        if seq_plus_1 is None or not seq_plus_1.is_cuda:
            seq_plus_1 = (attn_inputs.sequence_lengths.to(torch.int32) + 1).cuda()
        block_id = _device_or(
            attn_inputs.kv_cache_kernel_block_id_device,
            attn_inputs.kv_cache_kernel_block_id,
        )
        if block_id is not None and not block_id.is_cuda:
            block_id = block_id.cuda()
        self.fmha_params.fill_decode_cuda_graph_params(
            seq_plus_1,
            block_id,
            self.seq_size_per_block,
        )

    def support(self, attn_inputs: PyAttentionInputs) -> bool:
        return True

    def forward(
        self, q: torch.Tensor, kv_cache: Optional[LayerKVCache], params: ParamsBase, projection=None
    ) -> torch.Tensor:
        assert kv_cache is not None, "kv_cache is required"
        q = quantize_to_fp8_if_needed(
            q.reshape(q.shape[0], self.local_head_num, self.head_dim_qk),
            self.q_dtype,
        )
        paged_kv_cache = kv_cache.kv_cache_base
        if paged_kv_cache is not None and paged_kv_cache.dim() == 2:
            paged_kv_cache = common.reshape_paged_kv_cache(
                paged_kv_cache,
                self.local_kv_head_num,
                self.seq_size_per_block,
                self.head_dim_qk,
            )
        # Decode FP8 defaults to unit scales and the output dtype from plan().
        if self.cascade_graph is not None:
            if projection is not None:
                return self.cascade_graph.run(q, paged_kv_cache, projection)
            return self.cascade_graph.run(q, paged_kv_cache)
        return self.decode_wrapper.run(q, paged_kv_cache)


class PyFlashinferDecodeImpl(FMHAImplBase):
    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        parallelism_config: Optional[ParallelismConfig] = None,
    ) -> None:
        # Create implementations
        self.need_rope_kv_cache = attn_configs.need_rope_kv_cache
        self.fmha_impl = PyFlashinferDecodeAttnOp(attn_configs, attn_inputs)
        self.attn_configs = attn_configs

        # Store input info
        self.attn_inputs = attn_inputs

        self.fmha_params = rtp_llm_ops.FlashInferMlaAttnParams()
        self.fmha_impl.set_params(self.fmha_params)
        self.fmha_impl.prepare(attn_inputs)
        self.separate_kv = (
            os.getenv("RQ_SM120_FLASHINFER_DECODE_KV") == "1"
            and self.need_rope_kv_cache
            and torch.cuda.get_device_capability() == (12, 0)
        )
        if self.separate_kv:
            if (
                attn_configs.rope_config.style in (RopeStyle.No, RopeStyle.Mrope)
                or attn_configs.kv_cache_dtype != KvCacheDataType.BASE
            ):
                raise ValueError("SM120 split decode requires RoPE and unquantized KV")
            self.decode_rotary = MhaRotaryEmbeddingOp(attn_configs)
            self.decode_rotary.set_params(self.fmha_params)
            self.decode_writer = KVCacheWriteOp(
                attn_configs.kv_head_num,
                attn_configs.size_per_head,
                attn_configs.kernel_tokens_per_block,
            )
            self.decode_writer.set_params(self.fmha_params)
        else:
            self.rope_impl = FusedRopeKVCacheDecodeOp(attn_configs)
            self.rope_params = self.rope_impl.prepare(attn_inputs)
        self.write_cache_store_impl = common.create_write_cache_store_impl(attn_inputs)

    def prepare_cuda_graph(self, attn_inputs: PyAttentionInputs) -> None:
        """Prepare FlashInfer/RoPE buffers and metadata for CUDA graph replay."""
        self.fmha_impl.prepare_for_cuda_graph_replay(attn_inputs)
        if getattr(self, "separate_kv", False):
            return
        if self.need_rope_kv_cache:
            # Update rope params for correct position encoding during replay.
            new_rope_params = self.rope_impl.prepare(
                attn_inputs, forbid_reallocation=True
            )
            common.copy_kv_cache_offset(
                self.rope_params.kv_cache_offset, new_rope_params.kv_cache_offset
            )
            self.rope_params.sequence_lengths = new_rope_params.sequence_lengths

    def support_cuda_graph(self) -> bool:
        return True

    @classmethod
    def support(
        cls, attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs
    ) -> bool:
        return not attn_configs.use_mla

    def supports_rq_merge_o(self, width):
        op = self.fmha_impl
        return (
            isinstance(op, PyFlashinferDecodeAttnOp)
            and op.cascade_graph is not None and op.local_head_num % 8 == 0
            and op.local_head_num * op.head_dim_vo == width
        )

    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        layer_idx: int = 0,
        projection=None,
    ) -> torch.Tensor:
        # Apply RoPE and KV Cache processing
        if getattr(self, "separate_kv", False):
            qkv, key, value = self.decode_rotary.forward(qkv)
            self.decode_writer.forward(key, value, kv_cache)
        elif self.need_rope_kv_cache:
            qkv = self.rope_impl.forward(qkv, kv_cache, self.rope_params)

        # Apply write cache store if needed
        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )

        # Execute FMHA forward
        if projection is not None:
            return self.fmha_impl.forward(qkv, kv_cache, self.fmha_params, projection)
        return self.fmha_impl.forward(qkv, kv_cache, self.fmha_params)
