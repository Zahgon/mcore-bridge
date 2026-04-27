# Copyright (c) ModelScope Contributors. All rights reserved.
import math
import megatron.core
import re
import torch
import torch.distributed as dist
import torch.nn.functional as F
from contextlib import contextmanager
from megatron.core import mpu
from packaging import version
from peft import PeftModel
from peft.utils import ModulesToSaveWrapper
from tqdm import tqdm
from transformers import PreTrainedModel
from transformers.utils import ContextManagers
from typing import Callable, List, Optional, Union

from mcore_bridge.config import ModelConfig
from mcore_bridge.tuners import LoraParallelLinear
from mcore_bridge.utils import (MxFp4Dequantizer, SafetensorLazyLoader, StreamingSafetensorSaver, deep_getattr,
                                gc_collect, get_logger, is_master, unwrap_model)

logger = get_logger()

mcore_013 = version.parse(megatron.core.__version__) >= version.parse('0.13.0rc0')

EP_PP_SIZE = None
EP_PP_GROUP = None
EP_PP_RANK = None


class GPTBridge:
    fp8_block_size = 128
    hf_layers_prefix = 'model.layers'
    hf_mtp_prefix = 'model.layers'
    hf_embed_key = 'model.embed_tokens.weight'
    hf_final_layernorm_key = 'model.norm.weight'
    hf_lm_head_key = 'lm_head.weight'
    hf_score_key = 'score.weight'
    hf_state_dict_mapping = {}
    # HF Keys
    hf_q_norm_key = 'q_norm.weight'
    hf_k_norm_key = 'k_norm.weight'
    hf_mlp_prefix = 'mlp'
    hf_gate_key = 'gate.weight'
    hf_shared_expert_key = None
    hf_expert_bias_key = 'gate.e_score_correction_bias'

    def __init__(self, config: ModelConfig):
        self.config = config
        self._disable_tqdm = False
        self._target_device = None
        self._only_master_rank = False
        self._peft_target_modules = set()
        self._peft_modules_to_save = set()
        self._fp8_skip_modules = set()
        self._peft_format = False
        self._adapter_name = 'default'
        self._is_saving = False
        self.model_type = config.hf_model_type
        self.llm_model_type = config.llm_model_type
        self.is_multimodal = config.is_multimodal
        self.mcore_014 = version.parse(megatron.core.__version__) >= version.parse('0.14.0rc0')
        self.module_mapping = config.model_meta.visual_cls.module_mapping if self.is_multimodal else {}
        self.tp_size = self.config.tensor_model_parallel_size
        self.pp_size = self.config.pipeline_model_parallel_size
        self.etp_size = self.config.expert_tensor_parallel_size
        self.ep_size = self.config.expert_model_parallel_size

        self.tp_group = mpu.get_tensor_model_parallel_group()
        self.pp_group = mpu.get_pipeline_model_parallel_group()
        self.etp_group = mpu.get_expert_tensor_parallel_group()
        self.ep_group = mpu.get_expert_model_parallel_group()
        self.tp_rank = mpu.get_tensor_model_parallel_rank()
        self.pp_rank = mpu.get_pipeline_model_parallel_rank()
        self.etp_rank = mpu.get_expert_tensor_parallel_rank()
        self.ep_rank = mpu.get_expert_model_parallel_rank()

        self._fp8_quantizer = None
        self.mxfp4_quantizer = MxFp4Dequantizer()

        dp_size = dist.get_world_size() // self.etp_size // self.ep_size // self.pp_size
        expert_decoder_rank_generator = mpu.RankGenerator(
            tp=self.etp_size,
            ep=self.ep_size,
            dp=dp_size,
            pp=self.pp_size,
            cp=1,
            order='tp-cp-ep-dp-pp',
            rank_offset=0,
        )
        rank = dist.get_rank()
        global EP_PP_GROUP, EP_PP_RANK, EP_PP_SIZE
        if EP_PP_GROUP is None:
            for ranks in expert_decoder_rank_generator.get_ranks('ep-pp'):
                group = mpu.create_group(
                    ranks,
                    group_desc='EP-PP-GROUP',
                )
                if rank in ranks:
                    EP_PP_SIZE = self.ep_size * self.pp_size
                    EP_PP_GROUP = group
                    EP_PP_RANK = dist.get_rank(group)
        self.ep_pp_size = EP_PP_SIZE
        self.ep_pp_group = EP_PP_GROUP
        self.ep_pp_rank = EP_PP_RANK

    def _get_tp_split_dim(self, mg_key: Optional[str]) -> Optional[int]:
        pass

    def _split_tp(self, hf_weight, tp_dim, is_expert, is_embedding: bool):
        pass

    def _set_weight(
        self,
        mg_param: Union[torch.Tensor, List[torch.Tensor]],
        hf_weight: torch.Tensor,
        mg_key: str,
        offset: float = 0,
        is_expert: bool = False,
        *,
        hf_scale_inv: Optional[torch.Tensor] = None,
    ):
        # tp/etp
        pass

    @staticmethod
    def _copy_scale_inv(tensor, scale_inv):
        pass

    @property
    def fp8_quantizer(self):
        pass

    @staticmethod
    def _is_fp8_param(param):
        pass

    def _set_module(self, mg_module, hf_state_dict, hf_prefix: str, to_mcore: bool):
        pass

    def _all_gather_tp(self, tensor, tp_dim, is_expert):
        pass

    def _broadcast_ep_pp(self, tensor, is_expert):
        pass

    def _get_weight(
        self,
        mg_weight: Union[torch.Tensor, List[torch.Tensor]],
        mg_key: Optional[str],
        offset: float = 0,
        is_expert: bool = False,
    ):
        # tp/etp
        pass

    def _set_state_dict(self,
                        mg_module,
                        mg_key: str,
                        hf_state_dict,
                        hf_key: str,
                        to_mcore: bool,
                        *,
                        offset: float = 0,
                        is_expert: bool = False):
        pass

    @staticmethod
    def _remove_prefix(state_dict, prefix: str):
        pass

    @staticmethod
    def _add_prefix(state_dict, prefix: str):
        pass

    @staticmethod
    def _filter_prefix(state_dict, prefix: str):
        pass

    def _set_attn_state(self, mg_attn, hf_state_dict, hf_prefix: str, layer_idx: int, to_mcore: bool):
        pass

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

    def _get_hf_experts_attr(self, is_mtp: bool = False):
        # return hf_grouped, is_gate_up
        pass

    def _get_need_transpose(self):
        pass

    def _set_mlp_state(
        self,
        mg_mlp,
        hf_state_dict,
        hf_prefix: str,
        layer_idx: int,
        to_mcore: bool,
        ep_rank: Optional[int] = None,
        is_mtp: bool = False,
    ):
        pass

    def _set_indexer(self, mg_indexer, hf_state_dict, hf_prefix: str, to_mcore: bool):
        pass

    def _set_linear_decoupled_in_proj(self, mg_attn, hf_state_dict, to_mcore: bool):
        pass

    def _set_linear_in_proj(self, mg_attn, hf_state_dict, to_mcore: bool):
        pass

    def _set_linear_attn_state(self, mg_attn, hf_state_dict, hf_prefix: str, layer_idx: int, to_mcore: bool):
        pass

    def _set_mla_attn_state(
        self,
        mg_attn,
        hf_state_dict,
        hf_prefix: str,
        layer_idx: int,
        to_mcore: bool,
    ):
        pass

    def _set_layer_attn(self, mg_layer, hf_state_dict, layer_idx: int, to_mcore: bool):
        pass

    def _set_layer_mlp(self, mg_layer, hf_state_dict, layer_idx: int, to_mcore: bool, is_mtp: bool = False):
        pass

    def _set_layer_state(self, mg_layer, hf_state_dict, hf_prefix: str, layer_idx: int, to_mcore: bool):
        pass

    def _convert_pre_process(self, mg_model, hf_state_dict, hf_prefix: str, to_mcore):
        pass

    def _convert_post_process(self, mg_model, hf_state_dict, hf_prefix: str, to_mcore):
        pass

    def _convert_hf_state_dict(self, hf_state_dict, to_mcore):
        pass

    def _convert(self, mg_models, hf_state_dict, hf_prefix: str, to_mcore: bool, tqdm_desc: str = 'Converting: '):
        pass

    def _convert_mtp_extra(self, mtp_layer, hf_state_dict, to_mcore, origin_hf_state_dict):
        pass

    def _convert_mtp_layer(self, lm_model, hf_state_dict, hf_prefix: str, layer_idx: int, to_mcore: bool):
        pass

    def load_weights(
        self,
        mg_models,
        hf_model_dir: str,
        peft_format: bool = False,
        adapter_name: str = 'default',
        converter: Optional[Callable] = None,
    ):
        """Load weights from safetensors (HuggingFace) format into Megatron model.

        Args:
            mg_models: List of Megatron model instances to export.
            hf_model_dir: Path to the safetensors model directory.
            peft_format: Whether the weights are in PEFT (LoRA, etc.) format. Defaults to False.
                If True, loads LoRA delta weights. If False, loads the full model weights.
            adapter_name: Name of the adapter for PEFT models. Defaults to 'default'.
            converter: Used to perform key-value conversion on the newly loaded state_dict.
        """
        pass

    def export_weights(
        self,
        mg_models,
        target_device=None,
        only_master_rank: bool = False,
        peft_format: bool = False,
        adapter_name: str = 'default',
        converter: Optional[Callable] = None,
        tqdm_desc: str = 'Exporting: ',
        disable_tqdm: bool = True,
        _is_saving: bool = False,
    ):
        """Export Megatron model weights to safetensors (HuggingFace) format as a generator.

        This method yields weight tensors one by one for streaming save operations or RL weight synchronization,
        preventing all weights from being loaded into memory simultaneously.

        Args:
            mg_models: List of Megatron model instances to export.
            target_device: Target device for exported tensors (e.g., 'cpu'). Defaults to None (current device, cuda).
            only_master_rank: Whether to export only on the master rank in distributed settings. Defaults to False.
            peft_format: Whether to export in PEFT (LoRA, etc.) format. Defaults to False.
                - If True, exports only LoRA delta weights. If False, exports the complete model weights
                (e.g., after merge-lora or full-parameter fine-tuning).
            adapter_name: Name of the adapter for PEFT models. Defaults to 'default'.
            converter: Used to perform key-value conversion on the newly exported state_dict.
            tqdm_desc: Description text for the progress bar. Defaults to 'Exporting: '.
            disable_tqdm: Whether to disable the tqdm progress bar. Defaults to True.

        Yields:
            Tuple[str, torch.Tensor]: Key-value pairs of parameter names and tensors.
        """
        pass

    def save_weights(
        self,
        mg_models,
        output_dir: str,
        peft_format: bool = False,
        adapter_name: str = 'default',
        converter: Optional[Callable] = None,
        max_shard_size: str = '5GB',
    ) -> None:
        """Save Megatron model checkpoint in safetensors (HuggingFace) format.

        This method converts and saves Megatron model weights to safetensors format,
        supporting both full model and PEFT (LoRA, etc.) formats.
        Only the master rank performs the actual save operation in distributed settings.

        Args:
            mg_models: List of Megatron model instances to save.
            output_dir: Directory path to save the model weights.
            peft_format: Whether to save in PEFT (LoRA, etc.) format. Defaults to False.
                If True, saves LoRA delta weights. If False, saves the complete model weights
                (e.g., after merge-lora or full-parameter fine-tuning).
            adapter_name: Name of the adapter for PEFT models. Defaults to 'default'.
            converter: Used to perform key-value conversion on the newly exported state_dict.
            max_shard_size: Maximum size of a single storage file, default is '5GB'.
        """
        pass

    @contextmanager
    def _patch_hf_initialize_weight(self):

        pass

    @contextmanager
    def _patch_device_meta(self, model_cls):
        pass

    def _get_meta_model_context(self, ignore_init_model_cls=None):
        pass


class MultimodalGPTBridge(GPTBridge):
    hf_layers_prefix = 'model.language_model.layers'
    hf_embed_key = 'model.language_model.embed_tokens.weight'
    hf_final_layernorm_key = 'model.language_model.norm.weight'
