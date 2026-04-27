# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from abc import ABC, abstractmethod
from contextlib import contextmanager
from megatron.core.models.huggingface import HuggingFaceModule as _HuggingFaceModule
from transformers import PretrainedConfig, dynamic_module_utils

from mcore_bridge.config import ModelConfig
from mcore_bridge.utils import safe_ddp_context


@contextmanager
def patch_get_dynamic_module():
    pass


class HuggingFaceVit(_HuggingFaceModule, ABC):
    module_mapping = {}  # hf -> mcore
    support_multimodal = True

    @contextmanager
    def patch_hf_config(self):
        pass

    def __init__(self, config: ModelConfig, ignore_init_model_cls=None):
        super().__init__(config)
        hf_config = config.hf_config
        hf_config.torch_dtype = config.params_dtype
        self.hf_config = hf_config
        self.prepare_attn_impl()
        with patch_get_dynamic_module():
            self.prepare_model(hf_config)
        self.to(device='cuda')

    @abstractmethod
    def prepare_model(self, hf_config: PretrainedConfig):
        pass

    def prepare_attn_impl(self):
        pass

    @abstractmethod
    def get_inputs_embeds(self, inputs_embeds, **kwargs):
        pass

    @staticmethod
    def _get_vision_config(hf_config):
        pass

    @staticmethod
    def _hf_get_inputs_embeds(inputs_embeds, inputs, visual, hf_config):
        pass
