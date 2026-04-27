# Copyright (c) ModelScope Contributors. All rights reserved.
import importlib
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, PretrainedConfig
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from mcore_bridge.bridge import GPTBridge, MultimodalGPTBridge

from ..constant import ModelType
from ..register import ModelMeta, register_model
from .utils import HuggingFaceVit


class InternvlBridge(GPTBridge):
    hf_layers_prefix = 'language_model.model.layers'
    hf_embed_key = 'language_model.model.embed_tokens.weight'
    hf_final_layernorm_key = 'language_model.model.norm.weight'
    hf_lm_head_key = 'language_model.lm_head.weight'
    hf_score_key = 'language_model.score.weight'

    def get_hf_meta_model(self):
        pass


class InternvlVit(HuggingFaceVit):
    module_mapping = {'vision_model': 'vision_model', 'mlp1': 'mlp1'}
    _vision_tower = ['vision_model']
    _aligner = ['mlp1']

    def prepare_attn_impl(self):
        pass

    def prepare_model(self, hf_config: PretrainedConfig):
        pass

    def get_inputs_embeds(self, inputs_embeds, **kwargs):
        pass

    def extract_feature(self, pixel_values):
        pass

    def pixel_shuffle(self, x, scale_factor=0.5):
        pass


register_model(
    ModelMeta(
        ModelType.internvl_chat,
        ['internvl_chat'],
        bridge_cls=InternvlBridge,
        visual_cls=InternvlVit,
    ))


class InternvlHfBridge(MultimodalGPTBridge):
    hf_state_dict_mapping = {
        'language_model.lm_head': 'lm_head',
        'language_model.model': 'model.language_model',
        'vision_tower': 'model.vision_tower',
        'multi_modal_projector': 'model.multi_modal_projector',
    }


class InternvlHfVit(HuggingFaceVit):
    module_mapping = {'model.vision_tower': 'vision_tower', 'model.multi_modal_projector': 'multi_modal_projector'}
    _vision_tower = ['vision_tower']
    _aligner = ['multi_modal_projector']

    def prepare_model(self, hf_config: PretrainedConfig):
        pass

    def get_inputs_embeds(self, inputs_embeds, **kwargs):
        pass

    def get_image_features(self, *args, **kwargs):
        pass

    def pixel_shuffle(self, x, scale_factor=0.5):
        pass


register_model(ModelMeta(
    ModelType.internvl,
    ['internvl'],
    bridge_cls=InternvlHfBridge,
    visual_cls=InternvlHfVit,
))
