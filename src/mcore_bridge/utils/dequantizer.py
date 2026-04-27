# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from typing import Tuple


class Fp8Dequantizer:

    def __init__(self, block_size: Tuple[int, int] = (128, 128)):
        self.block_size = block_size

    def convert(
        self,
        quantized: torch.Tensor,
        scales: torch.Tensor,
    ) -> torch.Tensor:
        pass


class MxFp4Dequantizer:

    def convert(
        self,
        blocks: torch.Tensor,
        scales: torch.Tensor,
    ) -> torch.Tensor:
        pass
