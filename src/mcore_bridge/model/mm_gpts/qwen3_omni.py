# Copyright (c) ModelScope Contributors. All rights reserved.
import torch

from mcore_bridge.bridge import GPTBridge

from ..constant import ModelType
from ..register import ModelMeta, register_model
from .qwen3_vl import Qwen3VL_Vit, Qwen3VLLoader
from .utils import HuggingFaceVit


class Qwen3OmniBridge(GPTBridge):
    hf_layers_prefix = 'thinker.model.layers'
    hf_embed_key = 'thinker.model.embed_tokens.weight'
    hf_final_layernorm_key = 'thinker.model.norm.weight'
    hf_lm_head_key = 'thinker.lm_head.weight'
    hf_score_key = 'thinker.score.weight'


class Qwen3Omni_Vit(HuggingFaceVit):
    module_mapping = {'thinker.audio_tower': 'audio_tower', 'thinker.visual': 'visual'}
    _vision_tower = ['audio_tower', 'visual']
    _aligner = ['audio_tower.proj1', 'audio_tower.proj2', 'visual.merger', 'visual.merger_list']
    _generator = ['talker', 'code2wav']

    def prepare_model(self, hf_config):
        pass

    def get_inputs_embeds(self, inputs_embeds, **kwargs):
        pass

    def get_audio_features(self, *args, **kwargs):
        pass


register_model(
    ModelMeta(
        ModelType.qwen3_omni,
        ['qwen3_omni_moe'],
        bridge_cls=Qwen3OmniBridge,
        visual_cls=Qwen3Omni_Vit,
        loader=Qwen3VLLoader,
    ))
