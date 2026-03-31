import torch
from unicore.data import BaseWrapperDataset
from functools import lru_cache
import numpy as np

class SafeExplicitEdgeTypeDataset(BaseWrapperDataset):
    def __init__(self, dataset, tokens_dataset, num_types, pad_idx=0):
        super().__init__(dataset)
        self.dataset = dataset
        self.tokens_dataset = tokens_dataset
        self.num_types = num_types
        self.pad_idx = pad_idx

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        item = self.dataset[idx].long()
        
        # 1. Value Clamping
        item = item.clamp(0, self.num_types - 1).long()
        
        # 2. Shape Validation
        # tokens_dataset[idx] returns the token sequence (without BOS/EOS if it's the raw one)
        # We need to be careful about what tokens_dataset is passed here.
        # Assuming tokens_dataset is the one BEFORE PrependAndAppend.
        token_len = len(self.tokens_dataset[idx])
        h, w = item.shape
        
        if h != token_len or w != token_len:
            # If shape mismatch, return a safe zero matrix of correct size
            return torch.full((token_len, token_len), 0, dtype=torch.long)
            
        return item

class PrependAndAppend2DDataset(BaseWrapperDataset):
    def __init__(self, dataset, val=0):
        super().__init__(dataset)
        self.dataset = dataset
        self.val = val

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        item = self.dataset[idx]
        h, w = item.shape
        # Create [N+2, N+2]
        new_item = torch.full((h + 2, w + 2), self.val, dtype=item.dtype)
        new_item[1:-1, 1:-1] = item
        return new_item
