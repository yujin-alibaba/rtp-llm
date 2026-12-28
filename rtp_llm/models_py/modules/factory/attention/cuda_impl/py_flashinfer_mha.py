import logging
import os
from functools import lru_cache
from typing import Any, Optional

import torch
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
from rtp_llm.models_py.modules.factory.attention.cuda_impl.utils import is_sm_100
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashinfer_mla import (
    check_attention_inputs,
)
from rtp_llm.models_py.modules.factory.attention.fmha_impl_base import FMHAImplBase
from rtp_llm.ops import (
    AttentionConfigs,
    FMHAType,
    KvCacheDataType,
    ParallelismConfig,
    RopeStyle,
)
from rtp_llm.ops.compute_ops import (
    FusedRopeKVCacheDecodeOp,
    LayerKVCache,
    ParamsBase,
    PyAttentionInputs,
    fill_mla_params,
    get_scalar_type,
    rtp_llm_ops,
)

# Constants
DEFAULT_PY_FLASHINFER_WORKSPACE_SIZE_MB = 128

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
        self.datatype = attn_configs.dtype
        self.max_seq_len = attn_configs.max_seq_len
        self.fmha_params = rtp_llm_ops.FlashInferMlaAttnParams()
        self.enable_cuda_graph = attn_inputs.is_cuda_graph
        self.prefill_cuda_graph_copy_params = None
        # Pre-allocated buffers for CUDA graph copy path (avoid per-forward allocation)
        self._aligned_q_buf = None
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
        kv_cache_block_id_host = attn_inputs.kv_cache_kernel_block_id_host
        if kv_cache_block_id_host is None:
            kv_cache_block_id_host = torch.empty(0, dtype=torch.int32)
        self.fmha_params.fill_params(
            attn_inputs.prefix_lengths,
            attn_inputs.sequence_lengths,
            attn_inputs.input_lengths,
            kv_cache_block_id_host,
            self.page_size,
            forbid_realloc,
        )
        # Store CUDA graph copy parameters
        # Define qo_indptr early for CUDA graph initialization
        if attn_inputs.prefill_cuda_graph_copy_params is not None:
            # For CUDA graph mode, create a buffer that will be filled later
            self.input_lengths = attn_inputs.input_lengths
            self.cu_seq_lens = attn_inputs.cu_seqlens
            qo_indptr = attn_inputs.cu_seqlens.clone()
        else:
            qo_indptr = attn_inputs.cu_seqlens[: attn_inputs.input_lengths.size(0) + 1]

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
            self.prefill_wrapper._fixed_batch_size = len(attn_inputs.cu_seqlens) - 1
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
            self.cu_seq_lens[: attn_inputs.cu_seqlens.size(0)] = attn_inputs.cu_seqlens
            # Build qo_indptr matching the padded Q layout produced by small2large copy.
            # Each batch's Q tokens sit at [i*max_seq_len, i*max_seq_len + input_len_i)
            # in the padded buffer, so qo_indptr[i] = i*max_seq_len, but we set
            # qo_indptr[i+1] = i*max_seq_len + input_len_i to tell FlashInfer the
            # exact number of real tokens per batch (avoiding padding token processing
            # which causes numerical differences).
            batch_size = attn_inputs.input_lengths.size(0)
            max_sl = self.prefill_cuda_graph_copy_params.max_seq_len
            offsets = (
                torch.arange(
                    batch_size, device=self.qo_indptr.device, dtype=self.qo_indptr.dtype
                )
                * max_sl
            )
            self.qo_indptr[0] = 0
            self.qo_indptr[1 : batch_size + 1] = offsets + attn_inputs.input_lengths.to(
                self.qo_indptr.device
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
            causal=True,
            q_data_type=self.datatype,
            kv_data_type=self.datatype,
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
            result = self.prefill_wrapper.run(q, paged_kv_cache)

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
        self.direct_qkv = os.getenv("RQ_SM120_PREFILL_DIRECT_QKV") == "1"
        self.no_split = os.getenv("RQ_SM120_PREFILL_NO_SPLIT") == "1"
        if self.direct_qkv or self.no_split:
            enabled = (
                torch.cuda.get_device_capability() == (12, 0)
                and backend in ("auto", "fa2")
                and self.head_dim_qk == 128
            )
            self.direct_qkv &= enabled
            self.no_split &= enabled
        self.prefill_wrapper = BatchPrefillWithRaggedKVCacheWrapper(
            self.g_workspace_buffer,
            backend=backend,
        )
        self.datatype = attn_configs.dtype
        self.fmha_params = rtp_llm_ops.FlashInferMlaAttnParams()

    def __del__(self):
        release_py_flashinfer_workspace_buffer(self.g_workspace_buffer)

    def set_params(self, params: rtp_llm_ops.FlashInferMlaAttnParams):
        """Set the params object to be used by this op."""
        self.fmha_params = params

    def prepare(self, attn_inputs: PyAttentionInputs) -> ParamsBase:
        """
        Prepare the prefill wrapper

        Args:
            attn_inputs: Attention inputs containing sequence information
        """
        batch_size = attn_inputs.input_lengths.size(0)
        cu_seqlens = attn_inputs.cu_seqlens[: batch_size + 1]

        kv_cache_block_id_host = attn_inputs.kv_cache_kernel_block_id_host
        if kv_cache_block_id_host is None:
            kv_cache_block_id_host = torch.empty(0, dtype=torch.int32)
        self.fmha_params.fill_params(
            attn_inputs.prefix_lengths,
            attn_inputs.sequence_lengths,
            attn_inputs.input_lengths,
            kv_cache_block_id_host,
            self.page_size,
        )

        self.plan_ragged(cu_seqlens, attn_inputs.dtype)
        return self.fmha_params

    def plan_ragged(self, cu_seqlens, dtype):
        options = {}
        if self.no_split and get_scalar_type(dtype) == torch.bfloat16:
            options["disable_split_kv"] = True
        self.prefill_wrapper.plan(
            cu_seqlens,
            cu_seqlens,
            self.local_head_num,
            self.local_kv_head_num,
            self.head_dim_qk,
            self.head_dim_vo,
            causal=True,
            q_data_type=get_scalar_type(dtype),
            **options,
        )

    @staticmethod
    def support(attn_inputs: PyAttentionInputs) -> bool:
        return (
            attn_inputs.prefix_lengths.numel() <= 0
            or attn_inputs.prefix_lengths.sum().item() == 0
        )

    def supports_views(self, q, k, v) -> bool:
        # FA2 accepts independent NHD views. Retain the old repack for layouts
        # with dissimilar K/V strides, including non-contiguous head dimensions.
        return (
            self.direct_qkv
            and q.ndim == k.ndim == v.ndim == 3
            and q.shape[1:] == (self.local_head_num, self.head_dim_qk)
            and k.shape[1:] == (self.local_kv_head_num, self.head_dim_qk)
            and k.shape == v.shape
            and q.size(0) == k.size(0)
            and q.stride(-1) == k.stride(-1) == 1
            and k.stride() == v.stride()
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
        )

    ## 1. pure prefill attn: qkv contains q and k,v
    ## 2. paged attn: qkv is only q, and kv is in kv_cache
    def forward(
        self, qkv: torch.Tensor, kv_cache: Optional[LayerKVCache]
    ) -> torch.Tensor:
        qkv = qkv.reshape(qkv.shape[0], -1)
        q, k, v = torch.split(
            qkv,
            [
                self.head_dim_qk * self.local_head_num,
                self.head_dim_qk * self.local_kv_head_num,
                self.head_dim_vo * self.local_kv_head_num,
            ],
            dim=-1,
        )
        q = q.reshape(q.shape[0], self.local_head_num, self.head_dim_qk)
        k = k.reshape(k.shape[0], self.local_kv_head_num, self.head_dim_qk)
        v = v.reshape(v.shape[0], self.local_kv_head_num, self.head_dim_vo)
        return self.prefill_wrapper.run(q, k, v)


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
        views = None
        # Apply RoPE and KV Cache processing
        if self.need_rope_kv_cache:
            if self.rope_impl is not None:
                # Apply RoPE and get Q, K, V
                query, key, value = self.rope_impl.forward(qkv)
            else:
                # No RoPE, just split QKV
                query, key, value = self._split_qkv(qkv)

            # Write KV to cache
            self.kv_cache_write_op.forward(key, value, kv_cache)

            # Pass query to FMHA (for paged) or reconstruct qkv (for ragged)
            if isinstance(self.fmha_impl, PyFlashinferPrefillAttnOp) and (
                self.fmha_impl.supports_views(query, key, value)
            ):
                views = (query, key, value)
            else:
                qkv = self._prepare_fmha_input(query, key, value)

        # Apply write cache store if needed
        common.apply_write_cache_store(
            self.write_cache_store_impl, self.attn_inputs, kv_cache
        )

        # Ragged FA2 already consumes three tensors. Avoid cat + split.
        if views is not None:
            return self.fmha_impl.prefill_wrapper.run(*views)
        return self.fmha_impl.forward(qkv, kv_cache)

    def _prepare_fmha_input(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        """Prepare input for FMHA. To be overridden by subclasses if needed."""
        # Default: just return query (for paged layout)
        return query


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
    ) -> torch.Tensor:
        """For paged layout, only return query (KV is already in cache)."""
        return query

    @staticmethod
    def support(attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs) -> bool:
        """Check if paged prefill implementation is supported.

        Returns True if:
        1. Not running on SM 10.0 (Blackwell) architecture
        2. The underlying paged FMHA op supports the inputs
        3. MhaRotaryEmbeddingOp supports the inputs
        """
        return not is_sm_100() and PyFlashinferPrefillPagedAttnOp.support(attn_inputs)

    def support_cuda_graph(self) -> bool:
        return True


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
    ) -> torch.Tensor:
        """For ragged layout, reconstruct full qkv tensor from q, k, v."""
        # query: [total_tokens, num_heads, head_dim]
        # key: [total_tokens, num_kv_heads, head_dim]
        # value: [total_tokens, num_kv_heads, head_dim]

        # Flatten to 2D and concatenate
        q_flat = query.reshape(
            query.shape[0], -1
        )  # [total_tokens, num_heads * head_dim]
        k_flat = key.reshape(
            key.shape[0], -1
        )  # [total_tokens, num_kv_heads * head_dim]
        v_flat = value.reshape(
            value.shape[0], -1
        )  # [total_tokens, num_kv_heads * head_dim]

        # Concatenate along feature dimension
        qkv = torch.cat(
            [q_flat, k_flat, v_flat], dim=-1
        )  # [total_tokens, (num_heads + 2*num_kv_heads) * head_dim]

        return qkv

    @staticmethod
    def support(attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs) -> bool:
        """Check if ragged prefill implementation is supported.

        Returns True if:
        1. Not running on SM 10.0 (Blackwell) architecture
        2. The underlying ragged FMHA op supports the inputs
           (requires prefix_lengths to be empty or zero)
        3. MhaRotaryEmbeddingOp supports the inputs
        """
        return not is_sm_100() and PyFlashinferPrefillAttnOp.support(attn_inputs)


def determine_use_tensor_core_from_configs(attn_configs: AttentionConfigs) -> bool:
    """Determine whether to use tensor cores based on attention configs."""
    # Use tensor cores for larger head dimensions and when kv_head_num matches requirements
    return attn_configs.head_num // attn_configs.kv_head_num >= 4


@lru_cache(maxsize=1)
def _rq_cascade_merge():
    from flashinfer import cascade

    if os.getenv("RQ_CASCADE_SM120_JIT") != "1":
        return cascade.merge_state_in_place

    # Some bundled FlashInfer AOT modules have no SM120 image. Keep the
    # separately compiled upstream module private to this opt-in graph.
    spec = cascade.gen_cascade_module()
    spec.name = "sid_cascade_sm120"
    module = spec.load(spec.get_library_path()) if spec.get_library_path().is_file() else spec.build_and_load()
    logging.info("RQ Cascade loaded FlashInfer SM120 merge")
    return module.merge_state_in_place


def _rq_cascade_page_supported(size):
    # Page size is an engine setting, never change the cache layout here.
    return size == 64 or (
        size in (16, 32) and os.getenv("RQ_SM120_SMALL_PAGE_CASCADE") == "1"
    )


class RqCascadeDecodeGraph:
    """Run shared-prefix FA2 and Paged Decode tail in a fixed Decode Graph bucket."""

    # RQ's 100/200-beam Decode steps end on a group boundary before
    # graph bucket padding. Keeping the group size fixed preserves the
    # FA2 query layout and plan reuse across graph replays.
    group_size = 20
    min_prefix_pages = 4
    fast_layout = False

    def __init__(self, workspace, rows, max_pages):
        # Keep the policy fixed across capture, planning and graph replay.
        # Only split the full shared prefix, never the per-row tail.
        self.split_prefix = os.getenv("RQ_SM120_SPLIT_PREFIX") == "1"
        if self.split_prefix:
            self.group_size = int(os.getenv("RQ_SM120_PREFIX_GROUP", "20"))
            if not 1 <= self.group_size <= 128:
                raise ValueError("RQ_SM120_PREFIX_GROUP must be in [1, 128]")
        self.merge_state_in_place = _rq_cascade_merge()
        self.rows = rows
        self.groups = (rows + self.group_size - 1) // self.group_size
        self.q_offsets = torch.tensor(
            [*range(0, rows, self.group_size), rows], dtype=torch.int32
        )
        self.merge_mask = torch.empty(rows, dtype=torch.bool, device=workspace.device)
        self.logged_shared_prefix = False
        self.async_metadata = os.environ.get("RQ_CASCADE_ASYNC_METADATA") == "1"
        self.fast_layout = os.environ.get("RQ_SM120_CASCADE_FAST_LAYOUT") == "1"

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
        self.tail_indptr = buffer(rows + 1)
        self.single_cta_requested = os.getenv("RQ_SM120_TAIL_SINGLE_CTA") == "1"
        self.single_cta_active = False
        self._workspace = workspace
        self.tail = BatchDecodeWithPagedKVCacheWrapper(
            workspace,
            "HND",
            use_cuda_graph=True,
            paged_kv_indptr_buffer=self.tail_indptr,
            paged_kv_indices_buffer=self.tail_indices,
            paged_kv_last_page_len_buffer=self.tail_last_page_len,
        )

    def _try_single_cta_tail(self, shape, dtype):
        # 0.6.6 decode.cuh uses get_length(batch_idx) and ignores the planned
        # chunk size when partition_kv is false. One CTA per (row, KV head)
        # then works for any row length. Only the page metadata varies.
        import flashinfer

        if (
            getattr(flashinfer, "__version__", None) != "0.6.6"
            or torch.cuda.get_device_capability() != (12, 0)
            or torch.cuda.is_current_stream_capturing()
            or shape[2] != 128 or not _rq_cascade_page_supported(shape[3])
            or self.tail_indices.numel() < self.rows
        ):
            return
        tail = BatchDecodeWithPagedKVCacheWrapper(
            self._workspace, "HND", use_cuda_graph=False, use_tensor_cores=False
        )
        # Prime the planner with a single page per row to get the unsplit
        # schedule. Actual page IDs, offsets and valid lengths are uploaded
        # before ANY run, including the first capture. No KV data is reused.
        torch.arange(self.rows + 1, out=self.tail_indptr)
        self.tail_last_page_len.fill_(1)
        self.tail_indices.zero_()
        tail.plan(
            self.tail_indptr, self.tail_indices, self.tail_last_page_len,
            *shape, disable_split_kv=True, **dtype,
        )
        # Fail closed if the wrapper copies our buffers or the native plan
        # does not use identity row mapping (DecodePlanInfo, scheduler.cuh).
        plan = getattr(tail, "_plan_info", None)
        if (
            plan is None
            or len(plan) != 10
            or plan[0] != self.rows
            or plan[8] or plan[9]
            or tail._paged_kv_indptr_buf.data_ptr() != self.tail_indptr.data_ptr()
            or tail._paged_kv_indices_buf.data_ptr() != self.tail_indices.data_ptr()
            or tail._paged_kv_last_page_len_buf.data_ptr() != self.tail_last_page_len.data_ptr()
        ):
            return
        self.tail = tail
        self.single_cta_active = True
        logging.info("RQ_SINGLE_CTA_TAIL bucket=%d", self.rows)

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

    def _uniform_layout(self, offsets, pages, page_size):
        # Verify the actual physical prefix of every row in each group.
        # Never carry page IDs across steps or include the private last page.
        if not self.rows:
            return None
        width = offsets[1]
        count = width - 1
        if (count <= 0 or count * page_size < self.min_prefix_pages * 64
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

    def _build_layout(self, indptr, indices, page_size=64):
        offsets = indptr.tolist()
        if len(offsets) != self.rows + 1 or offsets[0] != 0 or offsets[-1] > indices.numel():
            raise ValueError("Inconsistent Cascade decode page metadata")
        page_ids = indices[: offsets[-1]].tolist()
        if self.fast_layout:
            layout = self._uniform_layout(offsets, page_ids, page_size)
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
            # Preserve the original 256-token sharing threshold.
            if count * page_size < self.min_prefix_pages * 64:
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
        layout = self._build_layout(indptr, indices, page_size)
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
                host([page_size] * self.groups), *shape,
                disable_split_kv=not self.split_prefix, **dtype,
            )
            self.prefix_offsets = prefix_offsets

        tail_ids = host(tail_pages)
        if self.single_cta_requested and self.tail_offsets is None:
            self._try_single_cta_tail(shape, dtype)
        if self.single_cta_active or self.tail_offsets == tail_offsets:
            if self.tail_offsets != tail_offsets:
                self.tail_indptr.copy_(host(tail_offsets))
                self.tail_offsets = tail_offsets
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
            logging.info("RQ_CASCADE_GRAPH_ACTIVE bucket=%d shared_rows=%d", self.rows, sum(merge_mask))

    def run(self, q, kv_cache, projection=None):
        output, lse = self.tail.run(q, kv_cache, return_lse=True)
        prefix, prefix_lse = self.prefix.run(q, kv_cache, return_lse=True)
        if projection is not None:
            from rtp_llm.models_py.model_desc.rq_fp8_ops import cascade_projection

            return cascade_projection(
                output, lse, prefix, prefix_lse, self.merge_mask, projection
            )
        self.merge_state_in_place(output, lse, prefix, prefix_lse, self.merge_mask)
        return output


def _rq_decode_workspace_bytes(version, info, heads, head_dim):
    """Return per-graph workspace capacities for FlashInfer DecodePlan (bytes)."""
    # FlashInfer returns a TVM FFI Array on some builds.
    try:
        info = tuple(info)
    except TypeError:
        return None
    if (version != "0.6.6"
            or len(info) != 10 or info[8] != 1 or info[9] not in (0, 1)
            or not all(isinstance(x, int) and x >= 0 for x in info)
            or not info[0] or heads <= 0 or head_dim != 128):
        return None
    # scheduler.cuh: graph-mode padded rows depend on kernel occupancy and
    # batch size, not live KV lengths. Offsets are bytes. Reserve 8 bytes per
    # index even for int32, and float32 for both partial V and LSE.
    rows, v, lse, request, tile, out, mask, chunk, _, split = info
    index_end = max(request + rows * 8, tile + rows * 8,
                    out + (rows + 1) * 8, chunk + 8, mask + rows if split else 0)
    float_end = max(v + rows * heads * head_dim * 4, lse + rows * heads * 4) if split else 0
    # Keep a non-null pointer even for a non-partitioned graph.
    return tuple(max(4096, (n + 4095) // 4096 * 4096) for n in (float_end, index_end))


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
        self.decode_wrapper = BatchDecodeWithPagedKVCacheWrapper(
            self.g_workspace_buffer,
            "HND",
            use_tensor_cores=self.use_tensor_core,
        )
        self.kv_cache_dtype = attn_configs.kv_cache_dtype
        self.enable_cuda_graph = attn_inputs.is_cuda_graph
        self.cascade_graph = None
        self.rq_refresh_decode_plan = (
            self.enable_cuda_graph
            and not self.use_tensor_core
            and os.getenv("RQ_SM120_FLASHINFER_DECODE_KV") == "1"
            and os.getenv("RQ_SM120_REFRESH_DECODE_PLAN") == "1"
            and self.kv_cache_dtype == KvCacheDataType.BASE
            and get_scalar_type(attn_inputs.dtype) == torch.bfloat16
            and torch.cuda.get_device_capability() == (12, 0)
        )
        if (os.getenv("RQ_ENABLE_CASCADE_GRAPH") == "1"
                and os.getenv("RQ_SM120_FLASHINFER_DECODE_KV") == "1"
                and self.enable_cuda_graph and not self.use_tensor_core
                and self.kv_cache_dtype == KvCacheDataType.BASE
                and get_scalar_type(attn_inputs.dtype) == torch.bfloat16
                and self.head_dim_qk == self.head_dim_vo == 128
                and _rq_cascade_page_supported(self.seq_size_per_block)
                and attn_configs.need_rope_kv_cache
                and torch.cuda.get_device_capability() == (12, 0)):
            rows = attn_inputs.input_lengths.size(0)
            if 20 <= rows <= 512 and attn_inputs.kv_cache_kernel_block_id_host is not None:
                self.cascade_graph = RqCascadeDecodeGraph(
                    self.g_workspace_buffer, rows, attn_inputs.kv_cache_kernel_block_id_host.size(1)
                )
        self.fmha_params = rtp_llm_ops.FlashInferMlaAttnParams()

    def __del__(self):
        if not self._rq_compact and getattr(self, "g_workspace_buffer", None) is not None:
            release_py_flashinfer_workspace_buffer(self.g_workspace_buffer)

    def set_params(self, params: rtp_llm_ops.FlashInferMlaAttnParams) -> None:
        """Set the params object to be used by this op."""
        self.fmha_params = params

    def prepare(
        self,
        attn_inputs: PyAttentionInputs,
        forbid_realloc: bool = False,
    ) -> ParamsBase:
        """
        Prepare the decode wrapper with paged KV cache parameters.

        forbid_realloc: True only when called from prepare_cuda_graph (replay); forbids buffer realloc.
        """
        # Convert kv_cache_dtype to torch dtype
        if self.kv_cache_dtype == KvCacheDataType.INT8:
            kv_datatype = torch.int8
        elif self.kv_cache_dtype == KvCacheDataType.FP8:
            kv_datatype = torch.float8_e4m3fn
        else:  # BASE
            kv_datatype = get_scalar_type(attn_inputs.dtype)

        kv_cache_block_id_host = attn_inputs.kv_cache_kernel_block_id_host
        if kv_cache_block_id_host is None:
            kv_cache_block_id_host = torch.empty(0, dtype=torch.int32)
        self.fmha_params.fill_params(
            attn_inputs.prefix_lengths,
            attn_inputs.sequence_lengths,
            attn_inputs.input_lengths,
            kv_cache_block_id_host,
            self.seq_size_per_block,
            forbid_realloc=forbid_realloc,
        )

        if self.cascade_graph is not None:
            self._plan_cascade_graph()
            return self.fmha_params

        first_graph_plan = self.enable_cuda_graph and self.decode_wrapper._fixed_batch_size == 0
        if first_graph_plan:
            batch_size = attn_inputs.input_lengths.size(0)
            self.decode_wrapper._use_cuda_graph = True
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

        self._plan_decode(attn_inputs, kv_datatype)
        if (first_graph_plan and self.rq_refresh_decode_plan and not forbid_realloc
                and os.getenv("RQ_SM120_COMPACT_DECODE_WORKSPACE") == "1"):
            self._compact_graph_workspace(attn_inputs, kv_datatype)
        return self.fmha_params

    def _compact_graph_workspace(self, attn_inputs, kv_datatype):
        import flashinfer

        wrapper = self.decode_wrapper
        info = getattr(wrapper, "_plan_info", None)
        sizes = _rq_decode_workspace_bytes(
            getattr(flashinfer, "__version__", None), info, self.local_head_num, self.head_dim_qk
        )
        if sizes is None:
            logging.warning("RQ compact decode skipped: FlashInfer=%s plan_type=%s head_dim=%s",
                            getattr(flashinfer, "__version__", None), type(info), self.head_dim_qk)
            return
        fp_bytes, idx_bytes = sizes
        old = self.g_workspace_buffer
        if fp_bytes > old.numel() or idx_bytes > wrapper._int_workspace_buffer.numel():
            return
        # Only during initialization, before capture. The first plan can
        # enqueue a copy from pinned host storage owned by the wrapper.
        torch.cuda.current_stream(old.device).synchronize()
        fp = torch.zeros(fp_bytes, dtype=torch.uint8, device=old.device)
        idx = torch.empty(idx_bytes, dtype=torch.uint8, device=old.device)
        wrapper.reset_workspace_buffer(fp, idx)
        self.g_workspace_buffer = fp
        self._rq_compact = True
        release_py_flashinfer_workspace_buffer(old)
        self._plan_decode(attn_inputs, kv_datatype)
        if tuple(wrapper._plan_info) != tuple(info):
            raise RuntimeError("FlashInfer graph layout changed while resizing workspace")
        logging.info("RQ_COMPACT_DECODE rows=%d padded=%d split=%d float=%d index=%d",
                     wrapper._fixed_batch_size, info[0], info[9], fp_bytes, idx_bytes)

    def _plan_decode(self, attn_inputs, kv_datatype):
        self.decode_wrapper.plan(
            self.fmha_params.decode_page_indptr_d,
            self.fmha_params.page_indice_d,
            self.fmha_params.paged_kv_last_page_len_d,
            self.local_head_num,
            self.local_kv_head_num,
            self.head_dim_qk,
            self.seq_size_per_block,
            q_data_type=get_scalar_type(attn_inputs.dtype),
            kv_data_type=kv_datatype,
        )

    def prepare_for_cuda_graph_replay(self, attn_inputs: PyAttentionInputs) -> None:
        """Refresh the captured buffers before replay on the caller stream.

        CudaGraphRunner waits for the last forward event before calling us.
        Static plans only need fill_params. SM120 partitioned decode must
        also refresh the KV tile schedule before launching the next graph.
        """
        kv_cache_block_id_host = attn_inputs.kv_cache_kernel_block_id_host
        if kv_cache_block_id_host is None:
            kv_cache_block_id_host = torch.empty(0, dtype=torch.int32)
        self.fmha_params.fill_params(
            attn_inputs.prefix_lengths,
            attn_inputs.sequence_lengths,
            attn_inputs.input_lengths,
            kv_cache_block_id_host,
            self.seq_size_per_block,
            forbid_realloc=True,
        )
        if self.cascade_graph is not None:
            self._plan_cascade_graph()
        elif self.rq_refresh_decode_plan:
            self._refresh_partitioned_decode()

    def _refresh_partitioned_decode(self) -> None:
        # FlashInfer 0.6.6 DecodePlanInfo ends in enable_cuda_graph, split_kv.
        # A non-partitioned graph has one tile per row regardless of KV length.
        # Unknown layouts conservatively take the public planning path.
        info = getattr(self.decode_wrapper, "_plan_info", None)
        if isinstance(info, (tuple, list)) and len(info) == 10 and info[8] == 1 and info[9] == 0:
            return
        # Only host indptr and last-page lengths are needed for planning.
        # fill_params already refreshed the captured page IDs on device.
        self.decode_wrapper.plan(
            self.fmha_params.decode_page_indptr_h,
            self.fmha_params.page_indice_d,
            self.fmha_params.paged_kv_last_page_len_h,
            self.local_head_num,
            self.local_kv_head_num,
            self.head_dim_qk,
            self.seq_size_per_block,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
            non_blocking=True,
        )

    def _plan_cascade_graph(self) -> None:
        self.cascade_graph.plan(
            self.fmha_params.decode_page_indptr_h,
            self.fmha_params.page_indice_h,
            self.fmha_params.paged_kv_last_page_len_h,
            self.local_head_num,
            self.local_kv_head_num,
            self.head_dim_qk,
            self.seq_size_per_block,
        )

    def support(self, attn_inputs: PyAttentionInputs) -> bool:
        return True

    def forward(
        self, q: torch.Tensor, kv_cache: Optional[LayerKVCache], params: ParamsBase,
        projection=None,
    ) -> torch.Tensor:
        assert kv_cache is not None, "kv_cache is required"
        q = q.reshape(q.shape[0], self.local_head_num, self.head_dim_qk)
        paged_kv_cache = kv_cache.kv_cache_base
        if paged_kv_cache is not None and paged_kv_cache.dim() == 2:
            paged_kv_cache = common.reshape_paged_kv_cache(
                paged_kv_cache,
                self.local_kv_head_num,
                self.seq_size_per_block,
                self.head_dim_qk,
            )
        if self.cascade_graph is not None:
            return self.cascade_graph.run(q, paged_kv_cache, projection)
        return self.decode_wrapper.run(q, paged_kv_cache)


class PyFlashinferDecodeImpl(FMHAImplBase):
    decode_op = PyFlashinferDecodeAttnOp

    def __init__(
        self,
        attn_configs: AttentionConfigs,
        attn_inputs: PyAttentionInputs,
        parallelism_config: Optional[ParallelismConfig] = None,
    ) -> None:
        # Create implementations
        self.need_rope_kv_cache = attn_configs.need_rope_kv_cache
        self.fmha_impl = self.decode_op(attn_configs, attn_inputs)
        self.attn_configs = attn_configs

        # Store input info
        self.attn_inputs = attn_inputs

        self.fmha_params = rtp_llm_ops.FlashInferMlaAttnParams()
        self.fmha_impl.set_params(self.fmha_params)
        self.fmha_impl.prepare(attn_inputs)
        # The legacy rtp-kernel wheel has no SM120 block-offset conversion.
        # Reuse the FlashInfer HND page table and RoPE path used in prefill.
        self.separate_kv = (
            os.getenv("RQ_SM120_FLASHINFER_DECODE_KV") == "1"
            and self.need_rope_kv_cache
            and torch.cuda.get_device_capability() == (12, 0)
        )
        if self.separate_kv:
            if (
                attn_configs.rope_config.style == RopeStyle.No
                or self.fmha_impl.kv_cache_dtype != KvCacheDataType.BASE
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
        """Prepare for CUDA graph replay; only updates buffer contents, no plan()."""
        self.fmha_impl.prepare_for_cuda_graph_replay(attn_inputs)
        if self.separate_kv:
            # fill_params also updates positions_d and batch_indice_d in place.
            return
        # Update rope params for correct position encoding during cuda graph replay
        new_rope_params = self.rope_impl.prepare(attn_inputs)
        common.copy_kv_cache_offset(
            self.rope_params.kv_cache_offset, new_rope_params.kv_cache_offset
        )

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
        if self.separate_kv:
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


@lru_cache(maxsize=1)
def _load_sm120_xqa():
    from flashinfer.jit.xqa import gen_xqa_module
    from flashinfer.xqa import get_xqa_module, xqa

    bf16 = torch.bfloat16
    args = (bf16, bf16, 64, 128, 2, False, bf16, 1)
    # Refuse to JIT during serving. The factory can fall back before KV writes.
    if not gen_xqa_module(*args).is_aot:
        raise RuntimeError("missing SM120 BF16 XQA cache")
    get_xqa_module(*args)
    return xqa


@lru_cache(maxsize=1)
def _log_xqa_call():
    if os.getenv("RQ_SM120_LOG_BACKEND") == "1":
        logging.warning("RQ SM120 XQA dispatched BF16 HND 16/8/128 page=64")


class _Sm120XQAOp:
    """Use the same HND pages and lengths as FlashInfer RoPE and KV append."""

    def __init__(self, cfg, inputs):
        self.xqa = _load_sm120_xqa()
        self.kv_cache_dtype = cfg.kv_cache_dtype
        self.table = inputs.kv_cache_kernel_block_id_device.contiguous()
        self.workspace = torch.empty(
            DEFAULT_PY_FLASHINFER_WORKSPACE_SIZE_MB * 1024**2,
            dtype=torch.uint8, device=self.table.device,
        )
        self.semaphores = torch.zeros(
            self.table.size(0) * cfg.kv_head_num, dtype=torch.uint32, device=self.table.device
        )

    def set_params(self, params):
        self.params = params

    def prepare(self, inputs):
        self.params.fill_params(
            inputs.prefix_lengths, inputs.sequence_lengths, inputs.input_lengths,
            inputs.kv_cache_kernel_block_id_host, 64, forbid_realloc=False,
        )
        # fill_params includes the just-appended token. Reinterpret nonnegative
        # int32 lengths as uint32 without a host sync or a second increment.
        self.lengths = self.params.kvlen_d.view(torch.uint32).view(-1, 1)
        if self.lengths.size(0) != self.table.size(0):
            raise ValueError("SM120 XQA requires one page row per decoded beam")
        return self.params

    def forward(self, q, kv_cache, params):
        # Beam search is already flattened by the scheduler. XQA sees beam_width=1.
        q = q.reshape(self.table.size(0), 1, 16, 128).contiguous()
        pages = common.reshape_paged_kv_cache(kv_cache.kv_cache_base, 8, 64, 128)
        if (q.dtype != torch.bfloat16 or pages.dtype != q.dtype
                or pages.shape[1:] != (2, 8, 64, 128)
                or pages.device != q.device or self.table.device != q.device):
            raise ValueError("SM120 XQA expected BF16 HND cache on the query device")
        out = torch.empty_like(q)
        self.xqa(
            q=q, k_cache=pages[:, 0], v_cache=pages[:, 1],
            k_sf_cache=None, v_sf_cache=None, page_table=self.table,
            seq_lens=self.lengths, output=out, workspace_buffer=self.workspace,
            semaphores=self.semaphores, num_kv_heads=8, page_size=64,
            kv_layout="HND", nb_sub_seq_per_seq=1, use_qgmma=False,
        )
        _log_xqa_call()
        return out.squeeze(1)


class Sm120XQADecodeImpl(PyFlashinferDecodeImpl):
    decode_op = _Sm120XQAOp

    def support_cuda_graph(self):
        return False

    @staticmethod
    def support(cfg, inputs):
        if (os.getenv("RQ_SM120_XQA") != "1"
                or os.getenv("RQ_SM120_FLASHINFER_DECODE_KV") != "1"
                or inputs.is_prefill or inputs.is_cuda_graph or inputs.is_s_padded
                or torch.cuda.get_device_capability() != (12, 0)
                or cfg.use_mla or not cfg.need_rope_kv_cache
                or cfg.rope_config.style == RopeStyle.No
                or cfg.kv_cache_dtype != KvCacheDataType.BASE
                or get_scalar_type(inputs.dtype) != torch.bfloat16
                or (cfg.head_num, cfg.kv_head_num, cfg.size_per_head,
                    cfg.kernel_tokens_per_block) != (16, 8, 128, 64)):
            return False
        table = inputs.kv_cache_kernel_block_id_device
        host = inputs.kv_cache_kernel_block_id_host
        return (
            table is not None and host is not None and table.is_cuda
            and table.dtype == host.dtype == torch.int32 and table.ndim == 2
            and table.shape == host.shape and table.size(1) > 0
            and 0 < table.size(0) == inputs.sequence_lengths.numel() <= 65535
        )
