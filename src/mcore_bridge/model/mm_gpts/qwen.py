# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from PIL import Image
from transformers import AutoModel, PretrainedConfig
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from mcore_bridge.bridge import GPTBridge, MultimodalGPTBridge
from mcore_bridge.utils import get_env_args

from ..constant import ModelType
from ..register import ModelMeta, register_model
from .utils import HuggingFaceVit


class Qwen2_5VL_Vit(HuggingFaceVit):
    module_mapping = {'model.visual': 'visual'}
    _vision_tower = ['visual']
    _aligner = ['visual.merger']
    version = 'v2_5'

    def prepare_model(self, hf_config: PretrainedConfig):
        pass

    def get_inputs_embeds(self, inputs_embeds, **kwargs):
        pass


class Qwen2_5VLBridge(MultimodalGPTBridge):
    # Compatible with older versions of transformers
    hf_state_dict_mapping = {
        'model.layers': 'model.language_model.layers',
        'model.embed_tokens': 'model.language_model.embed_tokens',
        'model.norm': 'model.language_model.norm',
        'visual': 'model.visual',
    }


register_model(ModelMeta(
    ModelType.qwen2_5_vl,
    ['qwen2_5_vl'],
    bridge_cls=Qwen2_5VLBridge,
    visual_cls=Qwen2_5VL_Vit,
))


class Qwen2VL_Vit(Qwen2_5VL_Vit):
    version = 'v2'


register_model(ModelMeta(
    ModelType.qwen2_vl,
    ['qwen2_vl'],
    bridge_cls=Qwen2_5VLBridge,
    visual_cls=Qwen2VL_Vit,
))


class Qwen2_5OmniBridge(GPTBridge):
    hf_layers_prefix = 'thinker.model.layers'
    hf_embed_key = 'thinker.model.embed_tokens.weight'
    hf_final_layernorm_key = 'thinker.model.norm.weight'
    hf_lm_head_key = 'thinker.lm_head.weight'
    hf_score_key = 'thinker.score.weight'


class Qwen2_5Omni_Vit(HuggingFaceVit):
    module_mapping = {'thinker.audio_tower': 'audio_tower', 'thinker.visual': 'visual'}
    _vision_tower = ['audio_tower', 'visual']
    _aligner = ['audio_tower.proj', 'visual.merger']
    _generator = ['talker', 'token2wav']

    def prepare_model(self, hf_config: PretrainedConfig):
        pass

    def get_inputs_embeds(self, inputs_embeds, **kwargs):
        pass

    def get_audio_features(self, *args, **kwargs):
        pass


register_model(
    ModelMeta(
        ModelType.qwen2_5_omni,
        ['qwen2_5_omni'],
        bridge_cls=Qwen2_5OmniBridge,
        visual_cls=Qwen2_5Omni_Vit,
    ))


class Ovis2_5Bridge(GPTBridge):
    hf_layers_prefix = 'llm.model.layers'
    hf_embed_key = 'llm.model.embed_tokens.weight'
    hf_final_layernorm_key = 'llm.model.norm.weight'
    hf_lm_head_key = 'llm.lm_head.weight'
    hf_score_key = 'llm.score.weight'


class Ovis2_5Vit(HuggingFaceVit):
    module_mapping = {'visual_tokenizer': 'visual_tokenizer', 'vte': 'vte'}
    _vision_tower = ['visual_tokenizer.vit', 'vte']
    _aligner = ['visual_tokenizer.head']

    def prepare_model(self, hf_config):
        pass

    def get_inputs_embeds(self, inputs_embeds, **kwargs):
        pass


register_model(ModelMeta(
    ModelType.ovis2_5,
    ['ovis2_5'],
    bridge_cls=Ovis2_5Bridge,
    visual_cls=Ovis2_5Vit,
))
