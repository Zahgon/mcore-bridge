import torch
import transformer_engine
from contextlib import nullcontext
from functools import partial
from megatron.core import InferenceParams
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.mappings import (gather_from_sequence_parallel_region,
                                                    gather_from_tensor_model_parallel_region,
                                                    scatter_to_sequence_parallel_region)
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.multi_token_prediction import MultiTokenPredictionLayer as _MultiTokenPredictionLayer
from megatron.core.transformer.spec_utils import build_module
from megatron.core.utils import make_viewless_tensor
from typing import Callable, Optional

try:
    from megatron.core.typed_torch import apply_module
except ImportError:
    apply_module = None

from mcore_bridge.config import ModelConfig


class MultiTokenPredictionLayer(_MultiTokenPredictionLayer):

    def __init__(self, config: ModelConfig, submodules, *args, **kwargs):
        if config.fp8_param:
            eh_proj = submodules.eh_proj
            submodules.eh_proj = IdentityOp
        super().__init__(config, submodules, *args, **kwargs)
        self.tp_group = getattr(self, 'tp_group', None)
        if not config.fp8_param:
            return
        submodules.eh_proj = eh_proj
        fp8_context = transformer_engine.pytorch.fp8_model_init(enabled=False)
        with fp8_context:
            self.eh_proj = build_module(
                self.submodules.eh_proj,
                self.config.hidden_size * 2,
                self.config.hidden_size,
                config=self.config,
                init_method=self.config.init_method,
                gather_output=False,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                tp_comm_buffer_name='mtp_eh_proj',
                tp_group=self.tp_group,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        context: torch.Tensor = None,
        context_mask: torch.Tensor = None,
        rotary_pos_emb: torch.Tensor = None,
        rotary_pos_cos: torch.Tensor = None,
        rotary_pos_sin: torch.Tensor = None,
        attention_bias: torch.Tensor = None,
        inference_params: InferenceParams = None,
        packed_seq_params: PackedSeqParams = None,
        sequence_len_offset: torch.Tensor = None,
        embedding=None,
        decoder_input=None,
        layer_number: Optional[int] = None,
    ):
        pass

    def _concat_embeddings(self, hidden_states: torch.Tensor, decoder_input: torch.Tensor):
        """
        Concatenate the tokens before sending to transformer layer.
        """
        pass

    def _get_embeddings(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        embedding: Callable,
        hidden_states: torch.Tensor,
        packed_seq_params: Optional[PackedSeqParams] = None,
        decoder_input=None,
    ):
        pass
