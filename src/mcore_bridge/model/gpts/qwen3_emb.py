# Copyright (c) ModelScope Contributors. All rights reserved.
from mcore_bridge.bridge import GPTBridge

from ..constant import ModelType
from ..register import ModelMeta, register_model


class Qwen3EmbBridge(GPTBridge):

    def _convert_hf_state_dict(self, hf_state_dict, to_mcore):
        pass


register_model(ModelMeta(
    ModelType.qwen3_emb,
    [],
    bridge_cls=Qwen3EmbBridge,
))
