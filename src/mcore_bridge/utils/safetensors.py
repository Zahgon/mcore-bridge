# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import os
from functools import partial
from safetensors.torch import safe_open, save_file
from typing import Literal

from .env import is_last_rank, is_master


class LazyTensor:

    def __init__(self, tensor=None, loader=None):
        """You need to provide a tensor or loader"""
        self.tensor = tensor
        self.loader = loader

    def load(self):
        if self.tensor is None:
            return self.loader()
        return self.tensor


class SafetensorLazyLoader:

    def __init__(self, hf_model_dir: str, peft_format: bool = False):
        self.hf_model_dir = hf_model_dir
        self.peft_format = peft_format
        self._weight_map = {}
        self._file_handles = {}
        self._load_index()

    def _open_file(self, filename: str):
        """Open a safetensors file if not already open."""
        pass

    def _load_index(self):
        """Load the model index file to get weight map."""
        pass

    def get_state_dict(self):
        pass

    def _load_tensor(self, key):
        pass

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class StreamingSafetensorSaver:

    def __init__(
        self,
        save_dir,
        max_shard_size: str = '5GB',
        save_rank: Literal['master', 'last'] = 'master',
        peft_format: bool = False,
    ) -> None:
        self.save_dir = save_dir
        if isinstance(max_shard_size, str):
            if max_shard_size.endswith('GB'):
                max_shard_size = int(max_shard_size[:-2])
            else:
                raise ValueError(f'Invalid max_shard_size: {max_shard_size}')
        self.max_shard_size = max_shard_size * 1000**3
        self.current_shard = {}
        self.current_shard_size = 0
        self.total_size = 0
        self.shard_index = 1
        self.weight_map = {}
        self.is_save_rank = is_master() if save_rank == 'master' else is_last_rank()
        self.peft_format = peft_format
        if self.is_save_rank:
            os.makedirs(save_dir, exist_ok=True)

    def add_tensor(self, name, tensor):
        pass

    def _save_current_shard(self, shard_filename: str = None):
        pass

    def finalize(self):
        pass

    def _save_index(self, weight_map):
        pass
