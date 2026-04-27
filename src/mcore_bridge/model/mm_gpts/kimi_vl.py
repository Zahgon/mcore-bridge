# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from transformers import PretrainedConfig
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from mcore_bridge.bridge import MultimodalGPTBridge

from ..constant import ModelType
from ..register import ModelMeta, register_model
from .utils import HuggingFaceVit


class KimiVLBridge(MultimodalGPTBridge):
    hf_layers_prefix = 'language_model.model.layers'
    hf_embed_key = 'language_model.model.embed_tokens.weight'
    hf_final_layernorm_key = 'language_model.model.norm.weight'
    hf_lm_head_key = 'language_model.lm_head.weight'
    hf_score_key = 'language_model.score.weight'


class KimiVLVit(HuggingFaceVit):
    module_mapping = {'vision_tower': 'vision_tower', 'multi_modal_projector': 'multi_modal_projector'}
    _vision_tower = ['vision_tower']
    _aligner = ['multi_modal_projector']

    def prepare_model(self, hf_config: PretrainedConfig):
        pass

    def get_inputs_embeds(self, inputs_embeds, **kwargs):
        pass

    def _extract_image_features(self, pixel_values, image_grid_hws):
        pass

    def _merge_with_image_features(self, inputs_embeds, input_ids, image_features):
        pass


register_model(ModelMeta(
    ModelType.kimi_vl,
    ['kimi_vl'],
    bridge_cls=KimiVLBridge,
    visual_cls=KimiVLVit,
))


class KimiK25Vit(HuggingFaceVit):
    module_mapping = {'vision_tower': 'vision_tower', 'mm_projector': 'mm_projector'}
    _vision_tower = ['vision_tower']
    _aligner = ['mm_projector']
    support_multimodal = False

    def prepare_model(self, hf_config: PretrainedConfig):
        pass

    def get_inputs_embeds(self, inputs_embeds, **kwargs):
        pass


register_model(ModelMeta(
    ModelType.kimi_k25,
    ['kimi_k25'],
    bridge_cls=KimiVLBridge,
    visual_cls=KimiK25Vit,
))
