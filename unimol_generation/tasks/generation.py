import logging
import os
import torch
import numpy as np
from unicore.data import (
    Dictionary,
    NestedDictionaryDataset,
    AppendTokenDataset,
    PrependTokenDataset,
    RightPadDataset,
    EpochShuffleDataset,
    TokenizeDataset,
    LMDBDataset,
    RawLabelDataset,
    FromNumpyDataset,
    BaseWrapperDataset,
)
from unicore.tasks import UnicoreTask, register_task
from unimol_generation.data import (
    KeyDataset,
    EdgeTypeDataset,
    DistanceDataset,
    ToTorchDataset,
    RightPadDataset, 
    RightPadDataset2D, 
    RightPadDataset2D0, 
    SymmetrizeEdgeDataset,

    # PrependAndAppend2DDataset, # This one is for square matrices (H+2, W+2), not for coordinates (N+2, 3)
    # NormalizeDataset,
)
from unimol_generation.data import ToTorchDataset,RightPadDataset, RightPadDataset2D, RightPadDataset2D0, SymmetrizeEdgeDataset

logger = logging.getLogger(__name__)

class PrependAndAppendCoordsDataset(BaseWrapperDataset):
    def __init__(self, dataset, token=0.0):
        super().__init__(dataset)
        self.token = token

    def __getitem__(self, idx):
        item = self.dataset[idx]
        # item is [N, 3]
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
        return self.dataset[index] + self.shift

class Ensure1DDataset(BaseWrapperDataset):
    def __init__(self, dataset):
        super().__init__(dataset)

    def __getitem__(self, index):
        item = self.dataset[index]
        if item.dim() == 0:
            return item.unsqueeze(0)
        return item

class PrependAndAppendSquareMatrix(BaseWrapperDataset):
    def __init__(self, dataset, val=0):
        super().__init__(dataset)
        self.val = val
        
    def __getitem__(self, index):
        item = self.dataset[index]
        # item is [N, N]
        h, w = item.shape
        # Create [N+2, N+2]
        new_item = torch.full((h + 2, w + 2), self.val, dtype=item.dtype)
        new_item[1:-1, 1:-1] = item
        return new_item

class SparseToDenseMatrixDataset(BaseWrapperDataset):
    def __init__(self, dataset, size_dataset, pad_val=0):
        super().__init__(dataset)
        self.size_dataset = size_dataset
        self.pad_val = pad_val

    def __getitem__(self, index):
        item = self.dataset[index]
        # item is expected to be (rows, cols, vals)
        # size_dataset[index] should return the tokens/coords to determine N
        # We assume size_dataset returns a tensor of shape [N, ...]
        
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

class StackDataset(BaseWrapperDataset):
    def __init__(self, dataset):
        super().__init__(dataset)
        
    def collater(self, samples):
        return torch.stack(samples, dim=0)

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
                # Fallback: if no valid candidates, assume all are valid (or risk NaN).
                # For safety in training, we can unmask all or specific strategy.
                # Here we unmask all to prevent NaN loss.
                mask.fill_(self.valid_val)
        else:
             mask.fill_(self.valid_val)
        return mask

@register_task("hierarchical_generation")
class HierarchicalGenerationTask(UnicoreTask):
    """Task for Hierarchical Molecular Generation."""

    @staticmethod
    def add_args(parser):
        """Add task-specific arguments to the parser."""
        parser.add_argument("data", help="data path") # Already added by unicore
        parser.add_argument("--dict-name", default="dict.txt", help="atom dictionary file")
        parser.add_argument("--cg-dict-name", default="cg_dict.txt", help="cg dictionary file")
        parser.add_argument("--max-atoms", type=int, default=512, help="max number of atoms")
        parser.add_argument("--max-cg-tokens", type=int, default=64, help="max number of cg tokens")
        # parser.add_argument("--next-token-vocab-size", type=int, default=2560, help="vocab size for next token prediction")
        # parser.add_argument("--spectral-dim", type=int, default=0, help="Dimension of spectral condition input")
        # parser.add_argument("--seed", type=int, default=42) # Already added by unicore

    def __init__(self, args, dictionary, cg_dictionary):
        super().__init__(args)
        self.dictionary = dictionary
        self.cg_dictionary = cg_dictionary
        self.seed = args.seed
        
        # Ensure special tokens exist
        self.mask_idx = dictionary.add_symbol("[MASK]", is_special=True)
        self.cg_mask_idx = cg_dictionary.add_symbol("[MASK]", is_special=True)
        self.next_token_vocab_size = getattr(args, "next_token_vocab_size", 2560)

    @classmethod
    def setup_task(cls, args, **kwargs):
        dictionary = Dictionary.load(os.path.join(args.data, args.dict_name))
        cg_dictionary = Dictionary.load(os.path.join(args.data, args.cg_dict_name))
        logger.info("Atom dictionary: {} types".format(len(dictionary)))
        logger.info("CG dictionary: {} types".format(len(cg_dictionary)))
        return cls(args, dictionary, cg_dictionary)

    def load_dataset(self, split, **kwargs):
        """Load a given dataset split."""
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
                dataset = torch.utils.data.ConcatDataset(datasets)
            else:
                dataset = LMDBDataset(data_path)
        else:
            dataset = LMDBDataset(data_path)

        # --- Atom Stream ---
        # Atoms
        src_tokens_raw = KeyDataset(dataset, "atoms")
        src_tokens_raw = TokenizeDataset(src_tokens_raw, self.dictionary, max_seq_len=self.args.max_atoms)
        src_tokens = PrependTokenDataset(src_tokens_raw, self.dictionary.bos())
        src_tokens = AppendTokenDataset(src_tokens, self.dictionary.eos())

        # Coordinates
        src_coord = KeyDataset(dataset, "coordinates")
        src_coord = ToTorchDataset(src_coord, 'float32')
        # src_coord is [N, 3]
        # Use custom wrapper to pad [N+2, 3]
        src_coord = PrependAndAppendCoordsDataset(src_coord, 0.0) 

        # Distance & Edge Type (Standard Uni-Mol)
        src_distance = DistanceDataset(src_coord)
        src_distance = RightPadDataset2D(src_distance, pad_idx=0)
        
        if len(dataset) > 0 and "bonds" in dataset[0]:
            src_edge_type = KeyDataset(dataset, "bonds")
            src_edge_type = SparseToDenseMatrixDataset(src_edge_type, src_tokens_raw)
            src_edge_type = PrependAndAppendSquareMatrix(src_edge_type, val=0)
            src_edge_type = RightPadDataset2D(src_edge_type, pad_idx=0)
        else:
            src_edge_type = EdgeTypeDataset(src_tokens, len(self.dictionary))
            src_edge_type = RightPadDataset2D(src_edge_type, pad_idx=0)

        # Explicit Bond Type (Optional) - Keeping for backward compatibility if needed, but "bonds" takes precedence
        src_bond_type = None
        if len(dataset) > 0 and "edge_type" in dataset[0] and "bonds" not in dataset[0]:
            src_bond_type = KeyDataset(dataset, "edge_type")
            src_bond_type = ToTorchDataset(src_bond_type, 'long')
            src_bond_type = PrependAndAppendSquareMatrix(src_bond_type, val=0)
            src_bond_type = RightPadDataset2D(src_bond_type, pad_idx=0)

        # Atom Feature (Anchor Type)
        atom_feature = KeyDataset(dataset, "atom_feature")
        atom_feature = ToTorchDataset(atom_feature, 'long')
        atom_feature = PrependTokenDataset(atom_feature, 0)
        atom_feature = AppendTokenDataset(atom_feature, 0)
        atom_feature = RightPadDataset(atom_feature, pad_idx=0)

        # --- CG Stream ---
        # CG Tokens
        cg_tokens_raw = KeyDataset(dataset, "cg_tokens")
        cg_tokens_raw = TokenizeDataset(cg_tokens_raw, self.cg_dictionary, max_seq_len=self.args.max_cg_tokens)
        cg_tokens = PrependTokenDataset(cg_tokens_raw, self.cg_dictionary.bos())
        cg_tokens = AppendTokenDataset(cg_tokens, self.cg_dictionary.eos())

        # CG Coordinates
        cg_coord = KeyDataset(dataset, "cg_coordinates")
        cg_coord = ToTorchDataset(cg_coord, 'float32')
        cg_coord = PrependAndAppendCoordsDataset(cg_coord, 0.0)

        # CG Distance
        cg_distance = DistanceDataset(cg_coord)
        cg_distance = RightPadDataset2D(cg_distance, pad_idx=0)

        # CG Edge Type
        if len(dataset) > 0 and "cd_edge_type" in dataset[0]:
            cg_edge_type = KeyDataset(dataset, "cd_edge_type")
            cg_edge_type = SymmetrizeEdgeDataset(cg_edge_type)
            cg_edge_type = SparseToDenseMatrixDataset(cg_edge_type, cg_tokens_raw)
            cg_edge_type = PrependAndAppendSquareMatrix(cg_edge_type, val=0)
            cg_edge_type = RightPadDataset2D(cg_edge_type, pad_idx=0)
        else:
            cg_edge_type = KeyDataset(dataset, "cg_edge_type")
            cg_edge_type = ToTorchDataset(cg_edge_type, 'long')
            cg_edge_type = PrependAndAppendSquareMatrix(cg_edge_type, val=0)
            cg_edge_type = RightPadDataset2D(cg_edge_type, pad_idx=0)

        # Functional Group Features
        funcgroup_feature = KeyDataset(dataset, "funcgroup_feature")
        funcgroup_feature = ToTorchDataset(funcgroup_feature, 'long')
        # funcgroup_feature is [N, FeatureDim], similar to coords
        funcgroup_feature = PrependAndAppendCoordsDataset(funcgroup_feature, 0)
        funcgroup_feature = RightPadDataset2D0(funcgroup_feature, pad_idx=0)

        # --- Candidates ---
        # Removed as per user instruction: "No anchor prediction problem"
        candidate_atom_indices = None
        candidate_fg_indices = None
        candidate_mask = None

        # --- Targets ---
        target_token = KeyDataset(dataset, "target_token")
        # target_token = ToTorchDataset(target_token, 'long')
        # target_token = Ensure1DDataset(target_token)
        
        # Anchor Indices (Shifted by 1 for BOS, Pad with 0)
        anchor_atom_index = KeyDataset(dataset, "anchor_atom_index")
        anchor_atom_index = ToTorchDataset(anchor_atom_index, 'long')
        anchor_atom_index = ShiftDataset(anchor_atom_index, 1)
        anchor_atom_index = Ensure1DDataset(anchor_atom_index)
        anchor_atom_index = RightPadDataset(anchor_atom_index, pad_idx=0)

        anchor_fg_index = KeyDataset(dataset, "anchor_fg_index")
        anchor_fg_index = ToTorchDataset(anchor_fg_index, 'long')
        anchor_fg_index = ShiftDataset(anchor_fg_index, 1)
        anchor_fg_index = Ensure1DDataset(anchor_fg_index)
        anchor_fg_index = RightPadDataset(anchor_fg_index, pad_idx=0)

        # Next Donor Candidate Mask (List of valid token IDs)
        # We convert to mask.
        candidate_mask = KeyDataset(dataset, "next_donor_candidate_token_id")
        candidate_mask = TokenListToMaskDataset(candidate_mask, self.next_token_vocab_size, valid_val=0.0, invalid_val=-float('inf'))
        candidate_mask = RightPadDataset(candidate_mask, pad_idx=0)

        # Spectrum (Optional)
        if self.args.spectral_dim > 0:
            target_spectrum = KeyDataset(dataset, "target_spectrum")
            target_spectrum = ToTorchDataset(target_spectrum, 'float32')
        else:
            target_spectrum = None

        net_input = {
            "src_tokens": RightPadDataset(src_tokens, pad_idx=self.dictionary.pad()),
            "src_coord": RightPadDataset2D0(src_coord, pad_idx=0),
            "src_distance": src_distance,
            "src_edge_type": src_edge_type,
            "atom_feature": atom_feature,
            # "atom_to_cg_idx": atom_to_cg_idx,
            
            "cg_tokens": RightPadDataset(cg_tokens, pad_idx=self.cg_dictionary.pad()),
            "cg_coord": RightPadDataset2D0(cg_coord, pad_idx=0),
            "cg_distance": cg_distance,
            "cg_edge_type": cg_edge_type,
            "funcgroup_feature": funcgroup_feature,

            # "candidate_atom_indices": candidate_atom_indices,
            # "candidate_fg_indices": candidate_fg_indices,
            # "candidate_mask": candidate_mask,
            
            "anchor_atom_index": anchor_atom_index,
            "anchor_fg_index": anchor_fg_index,
            "candidate_mask": candidate_mask,
        }

        if src_bond_type is not None:
            net_input["src_bond_type"] = src_bond_type
            
        if target_spectrum is not None:
            # target_spectrum is 1D [D], use StackDataset to produce [B, D] without padding
            net_input["target_spectrum"] = StackDataset(target_spectrum)

        nest_dataset = NestedDictionaryDataset(
            {
                "net_input": net_input,
                "target": {
                    "target_token": RawLabelDataset(target_token),
                    #"target_anchor": RightPadDataset(anchor_atom_index, pad_idx=0), # Placeholder for anchor loss
                },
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
