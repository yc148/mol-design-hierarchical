# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from unicore.data import BaseWrapperDataset
from functools import lru_cache
import torch

def copy_tensor(src, dst):
    assert dst.numel() == src.numel()
    dst.copy_(src)

def collate_tokens(
    values,
    pad_idx,
    left_pad=False,
    pad_to_length=None,
    pad_to_multiple=1,
):
    """Convert a list of 1d tensors into a padded 2d tensor."""
    size = max(v.size(0) for v in values)
    size = size if pad_to_length is None else max(size, pad_to_length)
    if pad_to_multiple != 1 and size % pad_to_multiple != 0:
        size = int(((size - 0.1) // pad_to_multiple + 1) * pad_to_multiple)
    res = values[0].new(len(values), size).fill_(pad_idx)

    for i, v in enumerate(values):
        copy_tensor(v, res[i][size - len(v) :] if left_pad else res[i][: len(v)])
    return res

def collate_tokens_2d(
    values,
    pad_idx,
    left_pad=False,
    pad_to_length=None,
    pad_to_multiple=1,
):
    """
    Convert a list of 2d tensors into a padded 3d tensor [B, MaxDim0, MaxDim1].
    Pads dimensions 0 and 1 independently.
    """
    h_max = max(v.size(0) for v in values)
    w_max = max(v.size(1) for v in values)
    
    if pad_to_length is not None:
        h_max = max(h_max, pad_to_length)
        w_max = max(w_max, pad_to_length)
        
    if pad_to_multiple != 1:
        if h_max % pad_to_multiple != 0:
            h_max = int(((h_max - 0.1) // pad_to_multiple + 1) * pad_to_multiple)
        if w_max % pad_to_multiple != 0:
            w_max = int(((w_max - 0.1) // pad_to_multiple + 1) * pad_to_multiple)
            
    res = values[0].new(len(values), h_max, w_max).fill_(pad_idx)

    for i, v in enumerate(values):
        h, w = v.size(0), v.size(1)
        res[i, :h, :w] = v
    return res

def collate_tokens_nm(
    values,
    pad_idx,
    left_pad=False,
    pad_to_length=None,
    pad_to_multiple=1,
):
    """Convert a list of (batchsize, n, m) tensors into a padded (batchsize, size=max(n), m) tensor."""
    size = max(v.size(0) for v in values)
    m = values[0].size(1)
    size = size if pad_to_length is None else max(size, pad_to_length)
    if pad_to_multiple != 1 and size % pad_to_multiple != 0:
        size = int(((size - 0.1) // pad_to_multiple + 1) * pad_to_multiple)
    res = values[0].new(len(values), size, m).fill_(pad_idx)
    
    for i, v in enumerate(values):
        copy_tensor(v, res[i][size - len(v) :,:] if left_pad else res[i][: len(v),:])
    return res

class PadDataset(BaseWrapperDataset):
    def __init__(self, dataset, pad_idx, left_pad):
        super().__init__(dataset)
        self.pad_idx = pad_idx
        self.left_pad = left_pad

    def collater(self, samples):
        return collate_tokens(samples, self.pad_idx, left_pad=self.left_pad, pad_to_multiple=8)


class LeftPadDataset(PadDataset):
    def __init__(self, dataset, pad_idx):
        super().__init__(dataset, pad_idx, left_pad=True)


class RightPadDataset(PadDataset):
    def __init__(self, dataset, pad_idx):
        super().__init__(dataset, pad_idx, left_pad=False)


class RightPadDataset2D(BaseWrapperDataset):
    def __init__(self, dataset, pad_idx,left_pad=False):
        super().__init__(dataset)
        self.pad_idx = pad_idx
        self.left_pad = left_pad
    def collater(self, samples):
        return collate_tokens_2d(samples, self.pad_idx, left_pad=self.left_pad, pad_to_multiple=8)
    
class RightPadDataset2D0(BaseWrapperDataset):
    def __init__(self, dataset, pad_idx,left_pad=False):
        super().__init__(dataset)
        self.pad_idx = pad_idx
        self.left_pad = left_pad
    def collater(self, samples):
        return collate_tokens_nm(samples, self.pad_idx, left_pad=self.left_pad, pad_to_multiple=8)

class PrependAndAppend2DDataset(BaseWrapperDataset):
    def __init__(self, dataset, token=None):
        super().__init__(dataset)
        self.token = token

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        item = self.dataset[idx]
        if self.token is not None:
            h, w = item.size(-2), item.size(-1)
            new_item = torch.full((h+2, w+2), self.token).type_as(item)
            new_item[1:-1,1:-1] = item
            return new_item
        return item

class PrependAndAppend3DDataset(BaseWrapperDataset):
    def __init__(self, dataset, token=None):
        super().__init__(dataset)
        self.token = token

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        item = self.dataset[idx]
        if self.token is not None:
            h, w, d = item.size(-3), item.size(-2), item.size(-1)
            new_item = torch.full((h+2, w+2, d), self.token).type_as(item)
            new_item[1:-1,1:-1,:] = item
            return new_item
        return item
    
def collate_tokens_3d(
    values,
    pad_idx,
    left_pad=False,
    pad_to_length=None,
    pad_to_multiple=1,
):
    """
    Convert a list of 3d tensors into a padded 4d tensor [B, MaxDim0, MaxDim1, MaxDim2].
    Pads dimensions 0, 1, and 2 independently.
    """
    d0_max = max(v.size(0) for v in values)
    d1_max = max(v.size(1) for v in values)
    d2_max = max(v.size(2) for v in values)

    if pad_to_length is not None:
        d0_max = max(d0_max, pad_to_length)
    
    if pad_to_multiple != 1:
        if d0_max % pad_to_multiple != 0:
             d0_max = int(((d0_max - 0.1) // pad_to_multiple + 1) * pad_to_multiple)
        if d1_max % pad_to_multiple != 0:
             d1_max = int(((d1_max - 0.1) // pad_to_multiple + 1) * pad_to_multiple)
        if d2_max % pad_to_multiple != 0:
             d2_max = int(((d2_max - 0.1) // pad_to_multiple + 1) * pad_to_multiple)

    res = values[0].new(len(values), d0_max, d1_max, d2_max).fill_(pad_idx)

    for i, v in enumerate(values):
        d0, d1, d2 = v.size()
        res[i, :d0, :d1, :d2] = v
    return res

def collate_tokens_3d0(
    values,
    pad_idx,
    left_pad=False,
    pad_to_length=None,
    pad_to_multiple=1,
):
    """
    Convert a list of 3d tensors [D0, D1, D2] into a padded 4d tensor [B, MaxD0, MaxD1, D2].
    Pads dimensions 0 and 1 independently. Dimension 2 is fixed.
    """
    d0_max = max(v.size(0) for v in values)
    d1_max = max(v.size(1) for v in values)
    d2 = values[0].size(2)

    if pad_to_length is not None:
        d0_max = max(d0_max, pad_to_length)
        d1_max = max(d1_max, pad_to_length)

    if pad_to_multiple != 1:
        if d0_max % pad_to_multiple != 0:
             d0_max = int(((d0_max - 0.1) // pad_to_multiple + 1) * pad_to_multiple)
        if d1_max % pad_to_multiple != 0:
             d1_max = int(((d1_max - 0.1) // pad_to_multiple + 1) * pad_to_multiple)

    res = values[0].new(len(values), d0_max, d1_max, d2).fill_(pad_idx)

    for i, v in enumerate(values):
        d0, d1, _ = v.size()
        res[i, :d0, :d1, :] = v
    return res

class RightPadDataset3D(BaseWrapperDataset):
    def __init__(self, dataset, pad_idx, left_pad=False):
        super().__init__(dataset)
        self.pad_idx = pad_idx
        self.left_pad = left_pad
    def collater(self, samples):
        return collate_tokens_3d(samples, self.pad_idx, left_pad=self.left_pad, pad_to_multiple=8)

class RightPadDataset3D0(BaseWrapperDataset):
    def __init__(self, dataset, pad_idx, left_pad=False):
        super().__init__(dataset)
        self.pad_idx = pad_idx
        self.left_pad = left_pad
    def collater(self, samples):
        return collate_tokens_3d0(samples, self.pad_idx, left_pad=self.left_pad, pad_to_multiple=8)