# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from unicore.data import BaseWrapperDataset
import numpy as np

class SymmetrizeEdgeDataset(BaseWrapperDataset):
    def __init__(self, dataset):
        super().__init__(dataset)

    def __getitem__(self, index):
        item = self.dataset[index]
        # item is expected to be (rows, cols, vals)
        if item is None:
            return None
        
        rows, cols, vals = item
        
        # 如果已经是空的，直接返回
        if len(rows) == 0:
            return item
            
        # 对称化：拼接 (rows, cols) 和 (cols, rows)
        # 注意：这里假设原始数据没有自环，或者不介意自环被重复（通常键连接没有自环）
        # 如果原始数据只有单向边，这样做就完美补全了双向
        
        new_rows = np.concatenate([rows, cols])
        new_cols = np.concatenate([cols, rows])
        new_vals = np.concatenate([vals, vals])
        
        return new_rows, new_cols, new_vals
