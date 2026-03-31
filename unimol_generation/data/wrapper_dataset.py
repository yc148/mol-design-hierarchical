# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
import numpy as np
from unicore.data import BaseWrapperDataset
import logging

logger = logging.getLogger(__name__)

class PrependAndAppendCoordsDataset(BaseWrapperDataset):
    def __init__(self, dataset, token=0.0):
        super().__init__(dataset)
        self.token = token

    def __getitem__(self, idx):
        item = self.dataset[idx]
        # item is [N, 3]
        if item is None:
            return None
        h, w = item.shape
        # Create [N+2, 3]
        new_item = torch.full((h + 2, w), self.token, dtype=item.dtype)
        new_item[1:-1, :] = item
        return new_item

class ShiftDataset(BaseWrapperDataset):
    def __init__(self, dataset, shift):
        super().__init__(dataset)
        self.shift = shift

    def __getitem__(self, index):
        item = self.dataset[index]
        if item is None:
            return None
        return item + self.shift

class Ensure1DDataset(BaseWrapperDataset):
    def __init__(self, dataset):
        super().__init__(dataset)

    def __getitem__(self, index):
        item = self.dataset[index]
        if item is None:
            return None
        if item.dim() == 0:
            return item.unsqueeze(0)
        return item

class TokenListToMaskDataset(BaseWrapperDataset):
    def __init__(self, dataset, vocab_size, valid_val=0.0, invalid_val=-float('inf')):
        super().__init__(dataset)
        self.vocab_size = vocab_size
        self.valid_val = valid_val
        self.invalid_val = invalid_val

    def __getitem__(self, index):
        item = self.dataset[index]
        # item is list of valid indices
        mask = torch.full((self.vocab_size,), self.invalid_val, dtype=torch.float32)
        if item is not None:
            indices = torch.as_tensor(item, dtype=torch.long).view(-1)
            # Ensure indices are within bounds
            indices = indices[(indices < self.vocab_size) & (indices >= 0)]
            if len(indices) > 0:
                mask[indices] = self.valid_val
            else:
                # Fallback: unmask all if no valid candidates to avoid NaN
                mask.fill_(self.valid_val)
        else:
             mask.fill_(self.valid_val)
        return mask
