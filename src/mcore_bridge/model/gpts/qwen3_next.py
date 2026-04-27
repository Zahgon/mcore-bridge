# Copyright (c) ModelScope Contributors. All rights reserved.
import megatron.core
import torch
from copy import deepcopy
from megatron.core.extensions.transformer_engine import TEColumnParallelLinear, _get_extra_te_kwargs
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.models.common.embeddings.rope_utils import apply_rotary_pos_emb
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.huggingface import HuggingFaceModule as _HuggingFaceModule
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.parallel_state import get_tensor_model_parallel_rank
from megatron.core.tensor_parallel import (all_gather_last_dim_from_tensor_parallel_region,
                                           gather_from_sequence_parallel_region,
                                           reduce_scatter_to_sequence_parallel_region)
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.spec_utils import build_module
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from megatron.core.utils import deprecate_inference_params, is_fa_min_version
from packaging import version
from transformers.utils import is_torch_npu_available
from typing import Optional, Tuple, Union

from mcore_bridge.bridge import GPTBridge
from mcore_bridge.config import ModelConfig
from mcore_bridge.utils import get_local_layer_specs, get_logger

from ..constant import ModelType
from ..register import ModelLoader, ModelMeta, register_model

mcore_013 = version.parse(megatron.core.__version__) >= version.parse('0.13.0rc0')
mcore_015 = version.parse(megatron.core.__version__) >= version.parse('0.15.0rc0')
try:
    from flashattn_hopper.flash_attn_interface import _flash_attn_forward
    from flashattn_hopper.flash_attn_interface import flash_attn_with_kvcache as flash_attn3_with_kvcache

    HAVE_FA3 = True
except Exception:
    HAVE_FA3 = False

try:
    from einops import rearrange
except ImportError:
    rearrange = None

try:
    from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextGatedDeltaNet as _Qwen3NextGatedDeltaNet
except ImportError:
    _Qwen3NextGatedDeltaNet = object

try:
    import transformer_engine  # pylint: disable=unused-import

    HAVE_TE = True
    from megatron.core.extensions.transformer_engine import SplitAlongDim
except ImportError:
    HAVE_TE = False
    SplitAlongDim = None

logger = get_logger()


def resolve_gdn_attention_mask(kwargs) -> Optional[torch.Tensor]:
    if is_torch_npu_available():
        attention_mask = kwargs.get('attention_mask_2d')
        if attention_mask is not None:
            return attention_mask.to(torch.bool)
    attention_mask = kwargs.get('attention_mask')
    if attention_mask is None:
        return None
    return (~attention_mask).sum(dim=(1, 2)) > 0


class Qwen3NextRMSNorm(torch.nn.Module):
    """
    Zero-Centered RMSNorm for Qwen3-Next.
    Uses (1 + weight) scaling to match HuggingFace implementation exactly.
    This eliminates the need for +1/-1 offset during weight conversion.

    Interface matches TENorm for compatibility with Megatron-Core build_module.
    """

    def __init__(self, config: ModelConfig, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.config = config
        self.eps = eps
        # Initialize weight to zeros (Zero-Centered), matching HuggingFace Qwen3NextRMSNorm
        self.weight = torch.nn.Parameter(torch.zeros(hidden_size))

    def _norm(self, x):
        pass

    def forward(self, hidden_states):
        pass


class Qwen3NextSelfAttention(SelfAttention):

    def __init__(self, config: ModelConfig, submodules: SelfAttentionSubmodules, *args, **kwargs):
        super(SelfAttention, self).__init__(config, submodules, *args, attention_type='self', **kwargs)
        kwargs = {}
        if mcore_015:
            kwargs['tp_group'] = self.pg_collection.tp
        elif mcore_013:
            kwargs['tp_group'] = self.model_comm_pgs.tp
        self.linear_qkv = build_module(
            submodules.linear_qkv,
            self.config.hidden_size,
            2 * self.query_projection_size + 2 * self.kv_projection_size,
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=self.config.add_bias_linear or self.config.add_qkv_bias,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name='qkv',
            **kwargs,
        )

        if submodules.q_layernorm is not None:
            self.q_layernorm = build_module(
                submodules.q_layernorm,
                hidden_size=self.hidden_size_per_attention_head,
                config=self.config,
                eps=self.config.layernorm_epsilon,
            )
        else:
            self.q_layernorm = None

        if submodules.k_layernorm is not None:
            self.k_layernorm = build_module(
                submodules.k_layernorm,
                hidden_size=self.hidden_size_per_attention_head,
                config=self.config,
                eps=self.config.layernorm_epsilon,
            )
        else:
            self.k_layernorm = None

    # Code borrowed from NVIDIA/Megatron-LM
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        key_value_states: Optional[torch.Tensor] = None,
        inference_context: Optional[BaseInferenceContext] = None,
        rotary_pos_emb: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
        rotary_pos_cos: Optional[torch.Tensor] = None,
        rotary_pos_sin: Optional[torch.Tensor] = None,
        attention_bias: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        sequence_len_offset: Optional[int] = None,
        *,
        inference_params: Optional[BaseInferenceContext] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform a forward pass through the attention module.

        Args:
            hidden_states (Tensor): Hidden states.
            attention_mask (Tensor): Attention mask.
            key_value_states (Optional[Tensor]): Key/value states (for cross attention).
            inference_context (Optional[BaseInferenceContext]): Inference context that manages
                KV cache.
            rotary_pos_emb (Optional[Union[Tensor, Tuple[Tensor, Tensor]]]): Rotary
                embedding tensor(s).
            rotary_pos_cos (Optional[Tensor]): Rotary embedding cosine.
            rotary_pos_sin (Optional[Tensor]): Rotary embedding sine.
            attention_bias (Optional[Tensor]): Attention bias.
            packed_seq_params (Optional[PackedSeqparams]): Parameters used for THD format.
            sequence_len_offset (Optional[int]): Sequence length offset used for
                inference CUDA graphs.

        Return:
            (Tuple[Tensor, Tensor]) Attention output and bias.

        """
        pass

    def get_query_key_value_tensors(self, hidden_states, key_value_states=None):
        """
        Derives `query`, `key` and `value` tensors from `hidden_states`.
        """
        pass


class Qwen3NextGatedDeltaNet(_HuggingFaceModule, _Qwen3NextGatedDeltaNet):

    def __init__(self, config: ModelConfig, submodules: SelfAttentionSubmodules, layer_number: int, **kwargs):
        assert config.context_parallel_size == 1, 'Qwen3Next currently does not support context parallel.'
        assert _Qwen3NextGatedDeltaNet is not object, 'please update the `transformers` version.'
        _Qwen3NextGatedDeltaNet.__init__(self, config, layer_number)
        self.config = config
        extra_kwargs = _get_extra_te_kwargs(config)
        self.to(dtype=extra_kwargs['params_dtype'], device=extra_kwargs['device'])

    def forward(self, hidden_states: torch.Tensor, **kwargs):
        pass


class Qwen3NextBridge(GPTBridge):
    hf_mtp_prefix = 'mtp.layers'

    # NOTE: No offset needed for layernorm weights because we use Qwen3NextRMSNorm
    # which implements Zero-Centered RMSNorm (1 + weight) matching HuggingFace exactly.

    def _set_layer_attn(self, mg_layer, hf_state_dict, layer_idx: int, to_mcore: bool):
        pass

    def _set_layer_mlp(self, mg_layer, hf_state_dict, layer_idx: int, to_mcore: bool, is_mtp: bool = False):
        pass

    def _convert_mtp_extra(self, mtp_layer, hf_state_dict, to_mcore, origin_hf_state_dict):
        pass


class Qwen3NextLoader(ModelLoader):
    gated_delta_net = Qwen3NextGatedDeltaNet

    def get_transformer_layer_spec(self, vp_stage: Optional[int] = None):
        config = self.config
        config.hetereogenous_dist_checkpoint = True
        # compat Qwen3NextGatedDeltaNet
        config.hidden_act = 'silu'
        config.rms_norm_eps = config.layernorm_epsilon
        config.dtype = config.params_dtype

        # Use Zero-Centered RMSNorm to match HuggingFace exactly (no +1/-1 conversion needed)
        layer_norm_impl = Qwen3NextRMSNorm
        kwargs = {'use_kitchen': config.use_kitchen} if mcore_013 else {}
        moe_layer_spec = get_gpt_layer_with_transformer_engine_spec(
            num_experts=config.num_moe_experts,
            moe_grouped_gemm=config.moe_grouped_gemm,
            qk_layernorm=config.qk_layernorm,
            multi_latent_attention=config.multi_latent_attention,
            **kwargs,
        )
        layer_specs = []
        for is_linear_attention in self.config.linear_attention_freq:
            layer_spec = deepcopy(moe_layer_spec)
            if is_linear_attention:
                layer_spec.submodules.self_attention.module = self.gated_delta_net
            else:
                layer_spec.submodules.self_attention.submodules.linear_qkv = TEColumnParallelLinear
                layer_spec.submodules.self_attention.module = Qwen3NextSelfAttention
            # Replace ALL layernorms with Qwen3NextRMSNorm (Zero-Centered)
            layer_spec.submodules.input_layernorm = layer_norm_impl
            if hasattr(layer_spec.submodules, 'pre_mlp_layernorm'):
                layer_spec.submodules.pre_mlp_layernorm = layer_norm_impl
            # qwen3.5 dense
            if config.hf_model_type == 'qwen3_5':
                layer_spec.submodules.mlp.submodules.linear_fc1 = TEColumnParallelLinear
            # Replace qk_layernorm if present
            if hasattr(layer_spec.submodules.self_attention.submodules, 'q_layernorm'):
                layer_spec.submodules.self_attention.submodules.q_layernorm = layer_norm_impl
            if hasattr(layer_spec.submodules.self_attention.submodules, 'k_layernorm'):
                layer_spec.submodules.self_attention.submodules.k_layernorm = layer_norm_impl
            layer_specs.append(layer_spec)

        local_layer_specs = get_local_layer_specs(config, layer_specs, vp_stage=vp_stage)
        block_spec = TransformerBlockSubmodules(layer_specs=local_layer_specs, layer_norm=layer_norm_impl)

        return block_spec

    def get_mtp_block_spec(self, *args, **kwargs):
        mtp_block_spec = super().get_mtp_block_spec(*args, **kwargs)
        if mtp_block_spec is not None:
            for layer_spec in mtp_block_spec.layer_specs:
                layer_spec.submodules.enorm = Qwen3NextRMSNorm
                layer_spec.submodules.hnorm = Qwen3NextRMSNorm
                layer_spec.submodules.layer_norm = Qwen3NextRMSNorm
        return mtp_block_spec


register_model(ModelMeta(
    ModelType.qwen3_next,
    ['qwen3_next'],
    bridge_cls=Qwen3NextBridge,
    loader=Qwen3NextLoader,
))
