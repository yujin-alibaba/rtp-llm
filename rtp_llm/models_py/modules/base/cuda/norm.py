import ctypes
import os
from pathlib import Path
import rtp_llm
_RQ_LEGACY = os.environ.get("RQ_LEGACY_NUMERICS") == "1"
if _RQ_LEGACY:
    _rq_lib = ctypes.CDLL(str(Path(rtp_llm.__file__).parent / "rq_compat/lib/legacy_norm_probe.so"))
    _rq_norm = _rq_lib.rq_legacy_norm
    _rq_norm.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
    _rq_norm.restype = ctypes.c_int
from typing import Optional, Tuple

import flashinfer
import torch
from torch import nn

from rtp_llm.models_py.modules.base.common.norm import (
    BaseAddBiasResLayerNorm,
    BaseNorm,
    BaseResNorm,
)
from rtp_llm.ops.compute_ops import rtp_llm_ops


class RMSNorm(BaseNorm):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__(weight, eps)

    def forward(
        self, hidden_states: torch.Tensor, output: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        stream_id = torch.cuda.current_stream().cuda_stream
        if output is None:
            output = torch.empty_like(hidden_states)
        if (_RQ_LEGACY and hidden_states.is_cuda and hidden_states.dtype == torch.float16
            and hidden_states.shape[-1] == 1024 and hidden_states.is_contiguous()
            and self.weight.dtype == torch.float16 and self.weight.is_contiguous()
            and self.weight.numel() == 1024 and self.weight.device == hidden_states.device
            and output.dtype == hidden_states.dtype and output.device == hidden_states.device
            and output.shape == hidden_states.shape and output.is_contiguous()):
            err = _rq_norm(output.data_ptr(), hidden_states.data_ptr(), self.weight.data.data_ptr(), hidden_states.numel() // 1024, 1024, self.variance_epsilon, stream_id)
            if err:
                raise RuntimeError(f"legacy norm diagnostic CUDA error {err}")
        else:
            rtp_llm_ops.rmsnorm(output, hidden_states, self.weight.data, self.variance_epsilon, stream_id)
        return output


class RMSResNorm(BaseResNorm):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__(weight, eps)

    def forward(
        self, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        stream_id = torch.cuda.current_stream().cuda_stream
        rtp_llm_ops.fused_add_rmsnorm(
            hidden_states, residual, self.weight.data, self.variance_epsilon, stream_id
        )
        return hidden_states, residual


class QKRMSNorm(nn.Module):
    def __init__(
        self,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        head_num: int,
        kv_head_num: int,
        size_per_head: int = 128,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.q_norm = RMSNorm(q_weight, eps)
        self.k_norm = RMSNorm(k_weight, eps)
        self.head_num = head_num
        self.kv_head_num = kv_head_num
        self.size_per_head = size_per_head
        self.q_size = self.head_num * self.size_per_head
        self.kv_size = self.kv_head_num * self.size_per_head
        self.variance_epsilon = eps

    def _apply_qk_norm(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_by_head = q.reshape(-1, self.size_per_head)
        q_by_head = self.q_norm(q_by_head)
        q = q_by_head.view(q.shape)
        k_by_head = k.reshape(-1, self.size_per_head)
        k_by_head = self.k_norm(k_by_head)
        k = k_by_head.view(k.shape)
        return q, k

    def forward(self, hidden_states):
        q, k, v = hidden_states.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self._apply_qk_norm(q, k)
        output = torch.cat([q, k, v], dim=-1)
        return output


class FusedQKRMSNorm(nn.Module):
    def __init__(
        self,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        head_num: int,
        kv_head_num: int,
        size_per_head: int = 128,
        eps: float = 1e-6,
        enable_pdl: bool = False,
    ):
        super().__init__()
        self.q_weight = q_weight
        self.k_weight = k_weight
        self.eps = eps
        self.head_num = head_num
        self.kv_head_num = kv_head_num
        self.size_per_head = size_per_head
        self.q_size = self.head_num * self.size_per_head
        self.kv_size = self.kv_head_num * self.size_per_head
        self.enable_pdl = enable_pdl

    def _use_fused_qk(self, hidden_states):
        if os.environ.get("RQ_SM120_FUSED_QK") != "1":
            return False
        if os.environ.get("RQ_SM120_SHARED_EXECUTION") != "1":
            return os.environ.get("RQ_PROFILE") == "rq"
        # The execution policy never selects a numerical variant implicitly.
        return (
            os.environ.get("RQ_SM120_MODE") == "auto"
            and self.size_per_head == 128
            and hidden_states.is_cuda and hidden_states.is_contiguous()
            and hidden_states.dtype == self.q_weight.dtype == self.k_weight.dtype == torch.bfloat16
            and torch.cuda.get_device_capability(hidden_states.device) == (12, 0)
        )

    def forward(self, hidden_states: torch.Tensor):
        if _RQ_LEGACY or self._use_fused_qk(hidden_states):
            assert hidden_states.dim() == 2
            m, n = hidden_states.shape
            rtp_llm_ops.fused_qk_rmsnorm(
                hidden_states, self.q_weight, self.k_weight, self.eps,
                self.head_num, self.kv_head_num, m, n, self.size_per_head
            )
            return hidden_states
        assert hidden_states.dim() == 2
        m, n = hidden_states.shape
        qkv = hidden_states.reshape(
            m, (self.head_num + self.kv_head_num * 2), self.size_per_head
        )
        q = qkv[:, : self.head_num, :]
        k = qkv[:, self.head_num : self.head_num + self.kv_head_num, :]
        flashinfer.norm.rmsnorm(
            q, self.q_weight, eps=self.eps, out=q, enable_pdl=self.enable_pdl
        )
        flashinfer.norm.rmsnorm(
            k, self.k_weight, eps=self.eps, out=k, enable_pdl=self.enable_pdl
        )
        return qkv.reshape(m, n)


class AddBiasResLayerNorm(BaseAddBiasResLayerNorm):
    def __init__(self, weight: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6):
        super().__init__(weight, beta, eps)

    def forward(
        self, hidden_states: torch.Tensor, residual: torch.Tensor, bias: torch.Tensor
    ):
        rtp_llm_ops.fused_add_layernorm(
            hidden_states,
            residual,
            bias,
            self.weight.data,
            self.beta,
            self.variance_epsilon,
        )
        return hidden_states
