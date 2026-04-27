import megatron.core
import torch
import torch.distributed as dist
from copy import deepcopy
from megatron.core.extensions.transformer_engine import SplitAlongDim, TENorm
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.transformer.attention import SelfAttention as SelfAttentionBase
from megatron.core.transformer.attention import SelfAttentionSubmodules
from megatron.core.transformer.spec_utils import build_module
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules, get_num_layers_to_build
from megatron.core.transformer.transformer_layer import get_transformer_layer_offset
from packaging import version
from typing import Optional

from mcore_bridge.bridge import GPTBridge
from mcore_bridge.config import ModelConfig
from mcore_bridge.tuners import LoraParallelLinear

from ..constant import ModelType
from ..register import ModelLoader, ModelMeta, register_model

mcore_013 = version.parse(megatron.core.__version__) >= version.parse('0.13.0rc0')


class OLMoESelfAttention(SelfAttentionBase):

    def __init__(self, config: ModelConfig, submodules: SelfAttentionSubmodules, *args, **kwargs):
        super().__init__(config, submodules, *args, **kwargs)
        self.q_layernorm = build_module(
            submodules.q_layernorm,
            hidden_size=self.hidden_size_per_attention_head * self.num_attention_heads_per_partition,
            config=self.config,
            eps=self.config.layernorm_epsilon,
        )
        self.k_layernorm = build_module(
            submodules.k_layernorm,
            hidden_size=self.hidden_size_per_attention_head * self.num_query_groups_per_partition,
            config=self.config,
            eps=self.config.layernorm_epsilon,
        )

    def get_query_key_value_tensors(self, hidden_states, key_value_states=None, *args, **kwargs):
        """
        Derives `query`, `key` and `value` tensors from `hidden_states`.
        """
        pass


def get_olmoe_decoder_block_spec(
    config: ModelConfig,
    vp_stage: Optional[int] = None,
) -> TransformerBlockSubmodules:
    """GPT block spec."""
    layer_norm_impl = TENorm
    kwargs = {'use_kitchen': config.use_kitchen} if mcore_013 else {}
    moe_layer_spec = get_gpt_layer_with_transformer_engine_spec(
        num_experts=config.num_moe_experts,
        moe_grouped_gemm=config.moe_grouped_gemm,
        qk_layernorm=True,
        multi_latent_attention=False,
        **kwargs,
    )
    layer_specs = []
    for _ in range(config.num_layers):
        layer_spec = deepcopy(moe_layer_spec)
        layer_spec.submodules.self_attention.module = OLMoESelfAttention
        layer_specs.append(layer_spec)

    num_layers_to_build = get_num_layers_to_build(config, vp_stage=vp_stage)

    if config.pipeline_model_parallel_layout is not None:
        from megatron.core.transformer.enums import LayerType
        local_layer_specs = [
            layer_specs[layer_id] for layer_id in config.pipeline_model_parallel_layout.get_layer_id_list(
                layer_type=LayerType.decoder, vp_stage=vp_stage)
        ]
    else:
        offset = get_transformer_layer_offset(config, vp_stage=vp_stage)
        local_layer_specs = layer_specs[offset:offset + num_layers_to_build]

    # Block spec.
    block_spec = TransformerBlockSubmodules(layer_specs=local_layer_specs, layer_norm=layer_norm_impl)

    return block_spec


class OLMoEBridge(GPTBridge):

    def _set_attn_state(self, mg_attn, hf_state_dict, hf_prefix: str, layer_idx: int, to_mcore: bool):
        pass


class OlMoELoader(ModelLoader):

    def get_transformer_layer_spec(self, vp_stage: Optional[int] = None):
        return get_olmoe_decoder_block_spec(self.config, vp_stage)


register_model(ModelMeta(
    ModelType.olmoe,
    ['olmoe'],
    bridge_cls=OLMoEBridge,
    loader=OlMoELoader,
))
