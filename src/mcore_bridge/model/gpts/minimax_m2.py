# Copyright (c) ModelScope Contributors. All rights reserved.
import megatron.core
from megatron.core import mpu
from megatron.core.tensor_parallel.mappings import (gather_from_tensor_model_parallel_region,
                                                    scatter_to_tensor_model_parallel_region)
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.spec_utils import build_module
from packaging import version
from typing import Optional

from mcore_bridge.bridge import GPTBridge
from mcore_bridge.config import ModelConfig

from ..constant import ModelType
from ..register import ModelLoader, ModelMeta, register_model

mcore_013 = version.parse(megatron.core.__version__) >= version.parse('0.13.0rc0')


class MinimaxM2SelfAttention(SelfAttention):

    def __init__(
        self,
        config: ModelConfig,
        submodules: SelfAttentionSubmodules,
        *args,
        **kwargs,
    ):
        q_layernorm = submodules.q_layernorm
        k_layernorm = submodules.k_layernorm
        submodules.q_layernorm = IdentityOp
        submodules.k_layernorm = IdentityOp
        super().__init__(config, submodules, *args, **kwargs)
        submodules.q_layernorm = q_layernorm
        submodules.k_layernorm = k_layernorm
        self.q_norm = build_module(
            submodules.q_layernorm,
            hidden_size=self.hidden_size_per_attention_head * config.num_attention_heads,
            config=self.config,
            eps=self.config.layernorm_epsilon,
        )
        self.k_norm = build_module(
            submodules.k_layernorm,
            hidden_size=self.hidden_size_per_attention_head * config.num_query_groups,
            config=self.config,
            eps=self.config.layernorm_epsilon,
        )

    def get_query_key_value_tensors(self, *_args, **kwargs):
        pass


class MinimaxM2Bridge(GPTBridge):
    hf_mlp_prefix = 'block_sparse_moe'
    hf_expert_bias_key = 'e_score_correction_bias'

    def _set_qk_layernorm(self, mg_attn, hf_state_dict, to_mcore):
        pass

    def _set_moe_state(
        self,
        mg_mlp,
        hf_state_dict,
        hf_prefix: str,
        layer_idx: int,
        to_mcore: bool,
        is_mtp: bool = False,
    ):
        pass


class MinimaxM2Loader(ModelLoader):

    def get_transformer_layer_spec(self, vp_stage: Optional[int] = None):
        layer_spec = self._get_transformer_layer_spec()
        layer_spec.submodules.self_attention.module = MinimaxM2SelfAttention
        return layer_spec


register_model(ModelMeta(
    ModelType.minimax_m2,
    ['minimax_m2'],
    bridge_cls=MinimaxM2Bridge,
    loader=MinimaxM2Loader,
))
