import os
from typing import Any, Dict, Optional

import torch
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.model_desc.block_map import select_block_map_for_layer
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.modules import (
    CausalAttention,
    DenseMLP,
    Embedding,
    FMHAImplBase,
    RMSNorm,
)
from rtp_llm.ops import HWKernelConfig, ParallelismConfig
from rtp_llm.ops.compute_ops import LayerKVCache, PyModelInputs, PyModelOutputs
from rtp_llm.utils.model_weight import W


class Qwen3DecoderLayer(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        parallelism_config: ParallelismConfig,
        layer_idx: int,
        weights: Dict[str, torch.Tensor],
        quant_config: Optional[object] = None,
        hw_kernel_config: Optional["HWKernelConfig"] = None,
    ):
        super().__init__()
        attn_configs = config.getAttentionConfigs(parallelism_config.get_attn_tp_size())
        self.self_attn = CausalAttention(
            attn_configs,
            parallelism_config,
            weights,
            config.layernorm_eps,
            quant_config,
            hw_kernel_config,
            layer_idx,
        )
        self.mlp = DenseMLP(
            config.activation_type,
            parallelism_config,
            weights,
            quant_config,
            hw_kernel_config,
        )
        self.input_layernorm = RMSNorm(
            weights[W.pre_ln_gamma], eps=config.layernorm_eps
        )
        self.post_attention_layernorm = RMSNorm(
            weights[W.post_ln_gamma], eps=config.layernorm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        fmha_impl: FMHAImplBase,
        kv_cache: Optional[LayerKVCache] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        hidden_states = self.self_attn(
            hidden_states=hidden_states, fmha_impl=fmha_impl, kv_cache=kv_cache
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class Qwen3Model(GptModelBase):
    def __init__(
        self,
        config: ModelConfig,
        parallelism_config: ParallelismConfig,
        weights: ModelWeights,
        max_generate_batch_size: int,
        quant_config: Optional[object] = None,
        fmha_config=None,
        py_hw_kernel_config=None,
        device_resource_config=None,
    ):
        super().__init__(
            config,
            parallelism_config,
            weights,
            max_generate_batch_size=max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
            device_resource_config=device_resource_config,
        )

        self.embed_tokens = Embedding(
            config, parallelism_config, weights.get_global_weight(W.embedding)
        )
        self.layers = nn.ModuleList(
            [
                Qwen3DecoderLayer(
                    config,
                    parallelism_config,
                    idx,
                    weights.weights[idx],
                    quant_config,
                    py_hw_kernel_config,
                )
                for idx in range(self.layer_num)
            ]
        )
        self.norm = RMSNorm(
            weights.get_global_weight(W.final_ln_gamma), eps=config.layernorm_eps
        )

        self.rq_fp8_phase = None
        self.rq_phase_layers = None
        self.rq_prefill_graphs = None
        if os.getenv("RQ_SM120_PHASE_ENABLE") == "1":
            if (parallelism_config.tp_size != 1 or parallelism_config.pp_size != 1
                    or os.getenv("RQ_FP8_ENABLE") == "1"):
                raise ValueError("RQ phase plans require single GPU and RQ_FP8_ENABLE=0")
            from rtp_llm.models_py.model_desc.rq_precision import phase_plans

            self.rq_phase_layers = nn.ModuleList(phase_plans(self))
            if os.getenv("RQ_SM120_PREFILL_GRAPH") == "1":
                from rtp_llm.models_py.model_desc.rq_prefill_graph import PrefillGraphs

                self.rq_prefill_graphs = PrefillGraphs()
        elif os.getenv("RQ_FP8_ENABLE") == "1":
            if parallelism_config.tp_size != 1 or parallelism_config.pp_size != 1:
                raise ValueError("RQ FP8 plans require a single GPU")
            from rtp_llm.models_py.model_desc.rq_fp8 import build_plan

            self.rq_fp8_phase, plan = build_plan(self)
            if self.rq_fp8_phase == "all":
                self.layers = plan
            else:
                self.rq_fp8_layers = plan

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        input_ids: torch.Tensor = inputs.input_ids
        inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = inputs_embeds
        if fmha_impl is None:
            fmha_impl = self.prepare_fmha_impl(inputs)
        layers = self.layers
        if self.rq_phase_layers is not None:
            layers = self.rq_phase_layers[0 if inputs.attention_inputs.is_prefill else 1]
        elif self.rq_fp8_phase in ("prefill", "decode") and (
            bool(inputs.attention_inputs.is_prefill) == (self.rq_fp8_phase == "prefill")
        ):
            layers = self.rq_fp8_layers
        if self.rq_prefill_graphs is not None and inputs.attention_inputs.is_prefill:
            result = self.rq_prefill_graphs.run(
                inputs.attention_inputs, fmha_impl, self.kv_cache, hidden_states,
                lambda x: self._rq_layers(inputs, fmha_impl, layers, x),
            )
            if result is not None:
                return PyModelOutputs(result, fmha_impl.fmha_params)
        hidden_states = self._rq_layers(inputs, fmha_impl, layers, hidden_states)
        return PyModelOutputs(hidden_states, fmha_impl.fmha_params)

    def _rq_layers(self, inputs, fmha_impl, layers, hidden_states):
        for i, decoder_layer in enumerate(layers[: self.layer_num]):
            select_block_map_for_layer(inputs.attention_inputs, i)
            hidden_states = decoder_layer(
                hidden_states,
                fmha_impl,
                kv_cache=self.kv_cache.get_layer_cache(i) if self.kv_cache else None,
            )
        hidden_states = self.norm(hidden_states)
        return hidden_states


__all__ = [
    "Qwen3Model",
]
