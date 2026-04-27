import megatron.core
import peft
import sys
import torch
import torch.nn.functional as F
from megatron.core import mpu, parallel_state, tensor_parallel
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.extensions.transformer_engine import TEGroupedLinear, TELinear
from megatron.core.models.common.embeddings import rope_utils
from megatron.core.models.common.embeddings.rope_utils import apply_rotary_pos_emb
from megatron.core.models.common.embeddings.rotary_pos_embedding import MultimodalRotaryEmbedding
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.mappings import (gather_from_sequence_parallel_region,
                                                    gather_from_tensor_model_parallel_region,
                                                    scatter_to_sequence_parallel_region)
from megatron.core.transformer import TransformerLayer
from megatron.core.transformer.multi_latent_attention import MLASelfAttention, MultiLatentAttention
from megatron.core.transformer.multi_token_prediction import MultiTokenPredictionBlock, get_mtp_layer_offset
from megatron.core.utils import deprecate_inference_params
from packaging import version
from peft.tuners.tuners_utils import BaseTuner
from torch import nn
from transformers.utils import is_torch_npu_available
from typing import List, Optional, Tuple

from mcore_bridge.utils import get_logger, is_flash_attn_3_available

mcore_013 = version.parse(megatron.core.__version__) >= version.parse('0.13.0rc0')
logger = get_logger()


def _patch_flash_attn():
    # flash_attention_3
    if is_flash_attn_3_available():
        import flash_attn_interface
        sys.modules['flash_attn_3.flash_attn_interface'] = flash_attn_interface


def _patch_transformer_engine():
    import transformer_engine
    try:
        from transformer_engine.pytorch.attention import apply_rotary_pos_emb
    except ImportError:
        try:
            transformer_engine.pytorch.attention.apply_rotary_pos_emb = (
                transformer_engine.pytorch.attention.rope.apply_rotary_pos_emb)
        except (ImportError, AttributeError):
            logger.warning('Failed to patch apply_rotary_pos_emb.')
    try:
        from transformer_engine.pytorch.attention import _SplitAlongDim
    except ImportError:
        try:
            transformer_engine.pytorch.attention._SplitAlongDim = (transformer_engine.pytorch.utils.SplitAlongDim)
        except (ImportError, AttributeError):
            logger.warning('Failed to patch _SplitAlongDim.')


def _patch_mla_attention():
    # support thd

    # Code borrowed from NVIDIA/Megatron-LM
    def forward(
        self,
        hidden_states,
        attention_mask,
        key_value_states=None,
        inference_context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        attention_bias=None,
        packed_seq_params=None,
        position_ids=None,
        sequence_len_offset=None,
        *,
        inference_params=None,
        **kwargs,
    ):
        """Forward pass for multi-latent attention"""
        pass

    MultiLatentAttention.forward = forward

    def get_query_key_value_tensors(
        self,
        hidden_states,
        key_value_states=None,
        position_ids=None,
        packed_seq_params=None,
        inference_context=None,
        rotary_pos_emb=None,
        *,
        inference_params=None,
    ):
        """
        Derives `query`, `key` and `value` tensors from `hidden_states`.
        """
        pass

    MLASelfAttention.get_query_key_value_tensors = get_query_key_value_tensors


def _patch_peft_BaseTuner():
    _origin_get_tied_target_modules = BaseTuner._get_tied_target_modules

    def _get_tied_target_modules(self, model: nn.Module) -> List[str]:
        pass

    BaseTuner._get_tied_target_modules = _get_tied_target_modules


def _patch_TEGroupedLinear():

    def sharded_state_dict(
            self,
            prefix: str = '',
            sharded_offsets: Tuple[Tuple[int, int, int]] = (),
            metadata: Optional[dict] = None,
    ):
        pass

    TEGroupedLinear.sharded_state_dict = sharded_state_dict


def _patch_peft_ModulesToSaveWrapper():
    if version.parse(peft.__version__) >= version.parse('0.16'):
        from peft.utils import other as peft_module
    else:
        from peft.tuners import tuners_utils as peft_module

    from mcore_bridge.tuners.utils import tuners_sharded_state_dict

    OriginModulesToSaveWrapper = peft_module.ModulesToSaveWrapper

    class ModulesToSaveWrapper(OriginModulesToSaveWrapper):

        def sharded_state_dict(
                self,
                prefix: str = '',
                sharded_offsets: Tuple[Tuple[int, int, int]] = (),
                metadata: Optional[dict] = None,
        ) -> ShardedStateDict:
            pass

    peft_module.ModulesToSaveWrapper = ModulesToSaveWrapper
    peft_module.OriginModulesToSaveWrapper = OriginModulesToSaveWrapper


def _patch_TransformerLayer():
    _origin_forward = TransformerLayer.forward

    def forward(self, *_args, **kwargs):
        """
        Perform a forward pass through the transformer layer.

        This method calls the core computation of a transformer layer, including
        self-attention, cross-attention (if applicable), and feed-forward operations.
        """
        pass

    TransformerLayer.forward = forward


def _patch_TELinear():

    def __repr__(self):
        if is_torch_npu_available():
            # MindSpeed 0.15.x changes some TE debug fields to
            # input_size/output_size. Keep this compatibility on the NPU path
            # only so GPU and older versions retain their original field
            # semantics.
            in_features = getattr(self, 'in_features', getattr(self, 'input_size', None))
            out_features = getattr(self, 'out_features', getattr(self, 'output_size', None))
            use_bias = getattr(self, 'use_bias', getattr(self, 'bias', None) is not None)
            tp_size = getattr(self, 'tp_size', None)
            if tp_size is None:
                parallel_mode = getattr(self, 'parallel_mode', None)
                tp_size = 1 if parallel_mode == 'duplicated' else 'unknown'
        else:
            in_features = self.in_features
            out_features = self.out_features
            use_bias = self.use_bias
            tp_size = self.tp_size
        return (f'{type(self).__name__}(in_features={in_features}, '
                f'out_features={out_features}, bias={use_bias}, TP={tp_size})')

    TELinear.__repr__ = __repr__


def _patch_mrope():
    # Code borrowed from huggingface/transformers
    def apply_interleaved_mrope(freqs, mrope_section):
        """Apply interleaved MRoPE to 3D rotary embeddings.
        Reorganizes frequency layout from chunked [TTT...HHH...WWW] to
        interleaved [THTHWHTHW...TT], preserving frequency continuity.
        args:
            x: (3, bs, seq_len, head_dim // 2)
            mrope_section: (3,)
        returns:
            x_t: (bs, seq_len, head_dim // 2)
        """
        pass

    # Code borrowed from NVIDIA/Megatron-LM
    def forward(self, position_ids, mrope_section: List[int], mrope_interleaved: bool = False) -> torch.Tensor:
        pass

    MultimodalRotaryEmbedding.forward = forward
    _origin_apply_rotary_pos_emb_thd = rope_utils._apply_rotary_pos_emb_thd

    def _apply_rotary_pos_emb_thd(
        t: torch.Tensor,
        cu_seqlens: torch.Tensor,
        freqs: torch.Tensor,
        rotary_interleaved: bool = False,
        multi_latent_attention: bool = False,
        mscale: float = 1.0,
        cp_group: torch.distributed.ProcessGroup = None,
        **kwargs,
    ) -> torch.Tensor:
        """A baseline implementation of applying RoPE for `thd` format.

        Args:
            t (Tensor): Input tensor T is of shape [t, h, d]
            cu_seqlens(Tensor):  Cumulative sum of sequence lengths in a batch for `t`,
            with shape [b + 1] and dtype torch.int32.
            freqs (Tensor): Rotary Positional embedding tensor freq is of shape [max_s, 1, 1, d]
            cp_group (torch.distributed.ProcessGroup): The context parallel group

        Returns:
            Tensor: Shape [t, h, d]. The input tensor after applying RoPE.
        """
        pass

    rope_utils._apply_rotary_pos_emb_thd = _apply_rotary_pos_emb_thd


def _patch_dsa():
    from megatron.core.models.gpt import experimental_attention_variant_module_specs
    from megatron.core.transformer.experimental_attention_variant.dsa import rotate_activation
    _DSAIndexer = experimental_attention_variant_module_specs.DSAIndexer

    class DSAIndexer(_DSAIndexer):

        def forward_before_topk(
            self,
            x: torch.Tensor,
            qr: torch.Tensor,
            packed_seq_params: Optional[PackedSeqParams] = None,
        ):
            """All computations before topk."""
            # =========================================
            # Gather inputs if sp is enabled
            # =========================================
            packed_seq_params, rotary_pos_emb = packed_seq_params  # patch
            assert packed_seq_params is None, 'Packed sequence is not supported for DSAttention'

            if self.config.sequence_parallel and self.pg_collection.tp.size() > 1:
                x = gather_from_sequence_parallel_region(x, group=self.pg_collection.tp)
                qr = gather_from_sequence_parallel_region(qr, group=self.pg_collection.tp)

            # =========================================
            # Get sequence length and batch size
            # =========================================
            seqlen, bsz, _ = x.size()

            # =========================================
            # q linear and apply rope to q
            # =========================================
            # [seqlen, batch, q_lora_rank] -> [seqlen, batch, index_n_heads * index_head_dim]
            q, _ = self.linear_wq_b(qr)
            # [seqlen, batch, index_n_heads * index_head_dim]
            #   -> [seqlen, batch, index_n_heads, index_head_dim]
            q = q.reshape(seqlen, bsz, self.index_n_heads, self.index_head_dim)
            q = self._apply_rope(q, rotary_pos_emb)  # mscale will be passed in by patch

            # =========================================
            # k linear and apply rope to k
            # =========================================
            # [seqlen, batch, hidden_size] -> [seqlen, batch, index_head_dim]
            k, _ = self.linear_wk(x)
            k = self.k_norm(k)
            # [seqlen, batch, index_head_dim] -> [seqlen, batch, 1, index_head_dim]
            k = k.reshape(seqlen, bsz, 1, self.index_head_dim)
            k = self._apply_rope(k, rotary_pos_emb)
            # [seqlen, batch, 1, index_head_dim] -> [seqlen, batch, index_head_dim]
            k = k.reshape(seqlen, bsz, self.index_head_dim)

            # =========================================
            # Rotate activation
            # =========================================
            q = rotate_activation(q)
            k = rotate_activation(k)

            # =========================================
            # Prepare weights for index scores
            # =========================================
            # [seqlen, batch, hidden_size] -> [seqlen, batch, index_n_heads]
            weights, _ = self.linear_weights_proj(x)
            weights = weights * (self.index_n_heads**-0.5) * self.softmax_scale

            return q, k, weights

        def _apply_rope(self, x: torch.Tensor, rotary_pos_emb: torch.Tensor):
            """Apply RoPE to the input tensor."""
            # x_nope [seqlen, batch, *, index_head_dim - qk_pos_emb_head_dim]
            # x_pe   [seqlen, batch, *, qk_pos_emb_head_dim]
            x_pe, x_nope = torch.split(
                x, [self.index_head_dim - self.qk_pos_emb_head_dim, self.qk_pos_emb_head_dim], dim=-1)
            origin_multi_latent_attention = self.config.multi_latent_attention
            try:
                self.config.multi_latent_attention = self.config.dsa_indexer_rotary_interleaved
                x_pe = apply_rotary_pos_emb(
                    x_pe,
                    rotary_pos_emb,
                    config=self.config,
                    cu_seqlens=None,
                    cp_group=self.pg_collection.cp,
                )
            finally:
                self.config.multi_latent_attention = origin_multi_latent_attention
            # [seqlen, batch, *, index_head_dim]
            x = torch.cat([x_pe, x_nope], dim=-1)
            return x

        def forward_with_scores(
            self,
            x: torch.Tensor,
            qr: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
            packed_seq_params: Optional[PackedSeqParams] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Forward pass for DSA Indexer that returns both index scores and top-k indices.

            This is used when KL loss is enabled to compare indexer scores with true attention scores.

            Args:
                x: hidden states [seqlen, batch, hidden_size].
                qr: Low-rank query tensor [seqlen, batch, q_lora_rank].
                mask: Attention mask [batch, seqlen, seqlen].
                packed_seq_params: Packed sequence parameters for variable length sequences.

            Returns:
                index_scores: Index scores [batch, seqlen, seqlen].
                topk_indices: Top-k indices [batch, seqlen, index_topk].
            """
            pass

        def forward(self,
                    x: torch.Tensor,
                    qr: torch.Tensor,
                    mask: Optional[torch.Tensor] = None,
                    packed_seq_params: Optional[PackedSeqParams] = None):
            """
            Forward pass for DSA Indexer.

            Args:
                x: hidden states [seqlen, batch, hidden_size].
                qr: Low-rank query tensor [seqlen, batch, q_lora_rank].
                mask: Attention mask [batch, seqlen, seqlen].
                packed_seq_params: Packed sequence parameters for variable length sequences.

            Returns:
                topk_indices: Top-k indices for sparse attention [batch, seqlen, index_topk].
            """
            pass

    experimental_attention_variant_module_specs.DSAIndexer = DSAIndexer


def _patch_mtp():

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor, hidden_states: torch.Tensor,
                attention_mask: torch.Tensor, **kwargs) -> torch.Tensor:
        # get hidden states from previous mtp stages
        pass

    MultiTokenPredictionBlock.forward = forward


def apply_patch():
    _patch_flash_attn()
    _patch_transformer_engine()
    # patch peft
    try:
        _patch_peft_BaseTuner()
        _patch_peft_ModulesToSaveWrapper()
    except Exception:
        logger.warning('Failed to patch peft.')
    # patch module
    _patch_mla_attention()
    _patch_TEGroupedLinear()
    _patch_TransformerLayer()
    _patch_TELinear()
    _patch_mrope()
    _patch_mtp()
    from mcore_bridge import tuners  # apply patch
    try:
        _patch_dsa()
    except ImportError:
        pass
