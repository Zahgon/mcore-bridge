# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
import torch
import torch.nn.functional as F
import transformer_engine
from contextlib import nullcontext
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.spec_utils import build_module
from megatron.core.transformer.utils import make_sharded_tensors_for_checkpoint, sharded_state_dict_default
from typing import List, Optional

from mcore_bridge.config import ModelConfig

try:
    from fla.modules.convolution import causal_conv1d
    from fla.modules.l2norm import l2norm
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
except ImportError:
    causal_conv1d = None
    l2norm = None
    chunk_gated_delta_rule = None

try:
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet as _GatedDeltaNet
    from megatron.core.ssm.gated_delta_net import GatedDeltaNetSubmodules, torch_chunk_gated_delta_rule
except ImportError:
    _GatedDeltaNet = object


# Code borrowed from NVIDIA/Megatron-LM
def _unpack_sequence(x, cu_seqlens, dim=1):
    pass


# Code borrowed from NVIDIA/Megatron-LM
# Avoid the warning caused by `param[slices]`
def get_parameter_local_cp(
    param: torch.Tensor,
    dim: int,
    cp_group: torch.distributed.ProcessGroup,
    split_sections: Optional[List[int]] = None,
) -> torch.Tensor:
    """Get the local parameter for the current context parallel rank.

    Args:
        param (torch.Tensor): The entire parameter to get the local parameter for.
        dim (int): The dimension to split the parameter along. Usually the dimension of head.
        cp_group (torch.distributed.ProcessGroup): The context parallel group.
        split_sections (Optional[List[int]]): If not None,
            first split the parameter along the dimension dim into sections,
            then get the local hidden parallel weights separately,
            finally concatenate the local hidden parallel weights along the dimension dim.

    Returns:
        torch.Tensor: The local parameter for the current context parallel rank.
    """
    pass


class GatedDeltaNet(_GatedDeltaNet):

    def __init__(self, config: ModelConfig, submodules: 'GatedDeltaNetSubmodules', *args, **kwargs):
        if config.linear_decoupled_in_proj:
            in_proj = submodules.in_proj
            submodules.in_proj = IdentityOp
        if 'cp_comm_type' not in inspect.signature(_GatedDeltaNet).parameters:
            kwargs.pop('cp_comm_type', None)
        super().__init__(config, submodules, *args, **kwargs)
        if not config.linear_decoupled_in_proj:
            return
        submodules.in_proj = in_proj
        self.in_proj_qkvz_dim = self.qk_dim * 2 + self.v_dim * 2
        self.in_proj_ba_dim = self.num_value_heads * 2
        del self.in_proj
        self.in_proj_qkvz = build_module(
            submodules.in_proj,
            self.hidden_size,
            self.in_proj_qkvz_dim,
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=self.bias,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name='fc1',
            tp_group=self.pg_collection.tp,
        )
        if config.fp8_param:
            fp8_context = transformer_engine.pytorch.fp8_model_init(enabled=False)
        else:
            fp8_context = nullcontext()
        with fp8_context:
            self.in_proj_ba = build_module(
                submodules.in_proj,
                self.hidden_size,
                self.in_proj_ba_dim,
                config=self.config,
                init_method=self.config.init_method,
                gather_output=False,
                bias=self.bias,
                skip_bias_add=False,
                is_expert=False,
                tp_comm_buffer_name='fc1_ba',
                tp_group=self.pg_collection.tp,
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        key_value_states: Optional[torch.Tensor] = None,
        inference_context: Optional[BaseInferenceContext] = None,
        attention_bias: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        sequence_len_offset: Optional[int] = None,
        *,
        inference_params: Optional[BaseInferenceContext] = None,
        **kwargs,
    ):
        """
        Perform a forward pass through the GDN module.

        Args:
            hidden_states (Tensor): Hidden states.
            attention_mask (Tensor): Attention mask.
            key_value_states (Optional[Tensor]): Key/value states (for cross attention).
            inference_context (Optional[BaseInferenceContext]): Inference context that manages
                KV cache.
            attention_bias (Optional[Tensor]): Attention bias.
            packed_seq_params (Optional[PackedSeqparams]): Parameters used for THD format.
            sequence_len_offset (Optional[int]): Sequence length offset used for
                inference CUDA graphs.

        Return:
            (Tuple[Tensor, Tensor]) GDN output and bias.

        """
        pass

    def sharded_state_dict(self, prefix='', sharded_offsets=(), metadata=None, tp_group=None):
        """Provide a sharded state dictionary for distributed checkpointing."""
        pass
