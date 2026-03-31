import logging
import os
import torch
import numpy as np
from unicore.data import (
    Dictionary,
    NestedDictionaryDataset,
    AppendTokenDataset,
    PrependTokenDataset,
    EpochShuffleDataset,
    TokenizeDataset,
    LMDBDataset,
    FromNumpyDataset,
    BaseWrapperDataset,
)

from unicore.tasks import UnicoreTask, register_task
from unimol_generation.data import (
    KeyDataset,
    DistanceDataset,
    EdgeTypeDataset,
    MaskPointsDataset,
    RightPadDatasetCoord,
    ToTorchDataset,
    RightPadDataset,
    RightPadDataset2D, 
    RightPadDataset2D0, 
    SymmetrizeEdgeDataset

)

from unimol_generation.data import ToTorchDataset,RightPadDataset, RightPadDataset2D, RightPadDataset2D0, SymmetrizeEdgeDataset
from unimol_generation.data.safe_edge_dataset import SafeExplicitEdgeTypeDataset, PrependAndAppend2DDataset

logger = logging.getLogger(__name__)

class SparseToDenseMatrixDataset(BaseWrapperDataset):
    def __init__(self, dataset, size_dataset, pad_val=0):
        super().__init__(dataset)
        self.size_dataset = size_dataset
        self.pad_val = pad_val

    def __getitem__(self, index):
        item = self.dataset[index]
        # item is expected to be (rows, cols, vals)
        # size_dataset[index] should return the tokens/coords to determine N
        # We assume size_dataset returns a tensor of shape [N, ...] or list of length N
        
        ref_item = self.size_dataset[index]
        size = len(ref_item)
        
        matrix = torch.full((size, size), self.pad_val, dtype=torch.long)
        
        if item is not None:
            # Handle case where item might be empty or None
            try:
                if isinstance(item, (tuple, list)) and len(item) == 3:
                    rows, cols, vals = item
                    rows = torch.as_tensor(rows, dtype=torch.long)
                    cols = torch.as_tensor(cols, dtype=torch.long)
                    vals = torch.as_tensor(vals, dtype=torch.long)
                    matrix[rows, cols] = vals
                elif isinstance(item, np.ndarray) and item.ndim == 2:
                     # Already dense?
                     matrix = torch.from_numpy(item).long()
            except Exception as e:
                logger.warning(f"Error converting sparse matrix at index {index}: {e}")
                
        return matrix

@register_task("cg_pretraining")
class CGPretrainingTask(UnicoreTask):
    """
    Task for Functional Group (CG) Level Pretraining.
    Objective: Pretrain the CG encoder using Masked Token Modeling and Coordinate Denoising.
    """

    @staticmethod
    def add_args(parser):
        parser.add_argument("data", help="data path") # Already added by unicore
        parser.add_argument("--dict-name", default="dict.txt", help="dictionary file")
        parser.add_argument("--max-seq-len", type=int, default=64, help="max number of CG tokens")
        parser.add_argument("--mask-prob", type=float, default=0.15, help="probability of replacing a token with mask")
        parser.add_argument("--leave-unmasked-prob", type=float, default=0.05, help="probability that a masked token is unmasked")
        parser.add_argument("--random-token-prob", type=float, default=0.05, help="probability of replacing a token with a random token")
        parser.add_argument("--noise-type", default="uniform", choices=["trunc_normal", "uniform", "normal", "none"], help="noise type in coordinate noise")
        parser.add_argument("--noise", default=1.0, type=float, help="coordinate noise for masked atoms")
        # parser.add_argument("--seed", type=int, default=42) # Already added by unicore
        # parser.add_argument("--num-edge-types", type=int, default=32, help="number of edge types")

    def __init__(self, args, dictionary):
        super().__init__(args)
        self.dictionary = dictionary
        self.seed = args.seed
        self.mask_idx = dictionary.add_symbol("[MASK]", is_special=True)

    @classmethod
    def setup_task(cls, args, **kwargs):
        dictionary = Dictionary.load(os.path.join(args.data, args.dict_name))
        logger.info("Dictionary: {} types".format(len(dictionary)))
        return cls(args, dictionary)

    def load_dataset(self, split, **kwargs):
        data_path = os.path.join(self.args.data, split + ".lmdb")
        
        # Support for multiple LMDB files (split_0.lmdb, split_1.lmdb, ...)
        if not os.path.exists(data_path):
            shards = []
            i = 0
            while True:
                shard_path = os.path.join(self.args.data, f"{split}_{i}.lmdb")
                if os.path.exists(shard_path):
                    shards.append(shard_path)
                    i += 1
                else:
                    break
            
            if len(shards) > 0:
                logger.info(f"Loading {len(shards)} LMDB shards for split {split}")
                datasets = [LMDBDataset(p) for p in shards]
                raw_dataset = torch.utils.data.ConcatDataset(datasets)
            else:
                # Fallback to original behavior (will likely fail inside LMDBDataset if not found)
                raw_dataset = LMDBDataset(data_path)
        else:
            raw_dataset = LMDBDataset(data_path)

        # 1. CG Tokens & Coordinates
        # Note: We use 'cg_tokens' and 'cg_coordinates' from the LMDB
        cg_token_dataset = KeyDataset(raw_dataset, "cg_tokens")
        cg_token_dataset = TokenizeDataset(cg_token_dataset, self.dictionary, max_seq_len=self.args.max_seq_len)
        
        cg_coord_dataset = KeyDataset(raw_dataset, "cg_coordinates")
        cg_coord_dataset = ToTorchDataset(cg_coord_dataset, 'float32')

        # Apply Masking and Noise
        # This handles token masking and coordinate noise injection
        expand_dataset = MaskPointsDataset(
            cg_token_dataset,
            cg_coord_dataset,
            self.dictionary,
            pad_idx=self.dictionary.pad(),
            mask_idx=self.mask_idx,
            noise_type=self.args.noise_type,
            noise=self.args.noise,
            seed=self.seed,
            mask_prob=self.args.mask_prob,
            leave_unmasked_prob=self.args.leave_unmasked_prob,
            random_token_prob=self.args.random_token_prob,
        )

        def PrependAndAppend(dataset, pre_token, app_token):
            dataset = PrependTokenDataset(dataset, pre_token)
            return AppendTokenDataset(dataset, app_token)

        # Prepare Inputs
        src_tokens = KeyDataset(expand_dataset, "atoms")
        src_tokens = PrependAndAppend(src_tokens, self.dictionary.bos(), self.dictionary.eos())
        
        src_coord = KeyDataset(expand_dataset, "coordinates")
        src_coord = PrependAndAppend(src_coord, 0.0, 0.0)
        
        src_distance = DistanceDataset(src_coord)
        
        # 2. Edge Types (Explicit Bond Types)
        # We load 'cg_edge_type' which is [N, N] matrix of bond types.
        if len(raw_dataset) > 0 and "cd_edge_type" in raw_dataset[0]:
             cg_edge_type_dataset = KeyDataset(raw_dataset, "cd_edge_type")
             cg_edge_type_dataset = SymmetrizeEdgeDataset(cg_edge_type_dataset)
             cg_edge_type_dataset = SparseToDenseMatrixDataset(cg_edge_type_dataset, cg_token_dataset)
        else:
             cg_edge_type_dataset = KeyDataset(raw_dataset, "cg_edge_type")
             cg_edge_type_dataset = ToTorchDataset(cg_edge_type_dataset, 'long')
        
        # Wrap with SafeExplicitEdgeTypeDataset for safety
        # Note: cg_token_dataset is the raw token dataset (before masking/padding)
        # We use it to verify the shape of edge_type matrix.
        # Assuming num_edge_types is available in args, default to 32 if not.
        num_edge_types = getattr(self.args, "num_edge_types", 32)
        cg_edge_type_dataset = SafeExplicitEdgeTypeDataset(
            cg_edge_type_dataset, 
            cg_token_dataset, 
            num_types=num_edge_types
        )

        src_edge_type = PrependAndAppend2DDataset(cg_edge_type_dataset, val=0)

        # 3. Targets
        target_tokens = KeyDataset(expand_dataset, "targets")
        target_tokens = PrependAndAppend(target_tokens, self.dictionary.pad(), self.dictionary.pad())
        
        target_coord = KeyDataset(expand_dataset, "coordinates_target") # Original coords
        target_coord = PrependAndAppend(target_coord, 0.0, 0.0)
        target_distance = DistanceDataset(target_coord)

        nest_dataset = NestedDictionaryDataset(
            {
                "net_input": {
                    "src_tokens": RightPadDataset(src_tokens, pad_idx=self.dictionary.pad()),
                    "src_coord": RightPadDatasetCoord(src_coord, pad_idx=0),
                    "src_distance": RightPadDataset2D(src_distance, pad_idx=0),
                    "src_edge_type": RightPadDataset2D(src_edge_type, pad_idx=0),
                },
                "target": {
                    "tokens_target": RightPadDataset(target_tokens, pad_idx=self.dictionary.pad()),
                    "distance_target": RightPadDataset2D(target_distance, pad_idx=0),
                    "coord_target": RightPadDatasetCoord(target_coord, pad_idx=0),
                }
            },
        )
        
        if split in ["train", "train.small"]:
            nest_dataset = EpochShuffleDataset(nest_dataset, len(nest_dataset), self.seed)

        self.datasets[split] = nest_dataset

    def build_model(self, args):
        from unicore import models
        model = models.build_model(args, self)
        return model

    def train_step(self, sample, model, loss, optimizer, update_num, ignore_grad=False):
        model.train()
        model.set_num_updates(update_num)
        with torch.autograd.profiler.record_function("forward"):
            loss, sample_size, logging_output = loss(model, sample)
        if ignore_grad:
            loss *= 0
        with torch.autograd.profiler.record_function("backward"):
            optimizer.backward(loss)
        return loss, sample_size, logging_output

    def valid_step(self, sample, model, loss, test=False):
        model.eval()
        with torch.no_grad():
            loss, sample_size, logging_output = loss(model, sample)
        return loss, sample_size, logging_output
