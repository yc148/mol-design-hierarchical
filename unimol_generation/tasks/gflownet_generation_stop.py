# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os
import gc
import logging
import torch
import time
import pickle
import lmdb
import numpy as np
import traceback

from unicore.tasks import UnicoreTask, register_task

from unicore.data import (
    LMDBDataset,
    NestedDictionaryDataset,
    RightPadDataset,
    BaseWrapperDataset,
    UnicoreDataset,
)

from unimol_generation.data import (
    RightPadDataset2D,
    RightPadDataset3D,
    RightPadDataset2D0,
    RightPadDataset3D0,
)
from unimol_generation.data.trajectory_dataset_stop import TrajectoryDataset as TrajectoryDatasetStop
from unimol_generation.data import (
    KeyDataset,
    RightPadDatasetCoord,
)
from unimol_generation.utils.online_inference_stop import IntegratedMolGrower
from unimol_generation.utils.reward_functions import get_available_reward_modes

logger = logging.getLogger(__name__)


def _summarize_reward_values(reward_values):
    if not reward_values:
        return None

    rewards = np.asarray(reward_values, dtype=np.float32)
    top_k = min(10, rewards.size)
    top_rewards = np.sort(rewards)[-top_k:][::-1]
    return {
        "count": int(rewards.size),
        "mean": float(np.mean(rewards)),
        "median": float(np.median(rewards)),
        "top1": float(top_rewards[0]),
        "top10_mean": float(np.mean(top_rewards)),
    }


class _ConcatRawDataset(torch.utils.data.Dataset):
    """Simple concatenation wrapper with predictable length and indexing."""

    def __init__(self, datasets):
        self.datasets = list(datasets)
        self.cumulative_sizes = []
        running = 0
        for dataset in self.datasets:
            running += len(dataset)
            self.cumulative_sizes.append(running)

    def __len__(self):
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError("index out of range")

        dataset_idx = 0
        while index >= self.cumulative_sizes[dataset_idx]:
            dataset_idx += 1

        prev_cum_size = self.cumulative_sizes[dataset_idx - 1] if dataset_idx > 0 else 0
        sample_idx = index - prev_cum_size
        return self.datasets[dataset_idx][sample_idx]


class _EmptyDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 0

    def __getitem__(self, index):
        raise IndexError("Empty dataset")


class _EmptyUnicoreDataset(UnicoreDataset):
    def __len__(self):
        return 0

    def __getitem__(self, index):
        raise IndexError("Empty dataset")

    def collater(self, samples):
        return {}

def filesystem_barrier(unique_id: str, timeout: int = 86400):
    """
    A filesystem-based barrier that ignores NCCL timeouts.
    Safe for long-running operations where some ranks might be much slower than others.
    
    Args:
        unique_id: A unique identifier for this synchronization point (e.g. "epoch_1_step_5")
        timeout: Maximum seconds to wait (default 24h). This is a 'soft' timeout for the loop.
    """
    if not torch.distributed.is_initialized():
        return

    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()

    # Use a shared directory visible to all ranks
    # Assuming current working directory is shared (which is true for this workspace)
    # or use a specific temp dir.
    barrier_dir = os.path.join(os.getcwd(), "barrier_locks", unique_id)
    
    # 1. Create barrier directory
    if rank == 0:
        os.makedirs(barrier_dir, exist_ok=True)
    
    # Simple wait for dir creation (in case rank 0 is slow)
    # But usually all ranks need to wait for rank 0 to creating it?
    # Better: Everyone tries to makedirs with exist_ok=True, but race conditions might occur on some FS.
    # Safest: Just let everyone try.
    try:
        os.makedirs(barrier_dir, exist_ok=True)
    except Exception:
        pass # Ignore race condition errors
        
    my_lock_file = os.path.join(barrier_dir, f"rank_{rank}.done")
    
    # 2. Touch my lock file
    with open(my_lock_file, "w") as f:
        f.write(str(time.time()))
    
    # 3. Wait for all files
    start_time = time.time()
    while True:
        # Check if all files exist
        files = os.listdir(barrier_dir)
        # Filter for rank files only to avoid noise
        rank_files = [f for f in files if f.startswith("rank_") and f.endswith(".done")]
        
        if len(rank_files) >= world_size:
            break
            
        if time.time() - start_time > timeout:
            logger.error(f"[FS Barrier] Timeout waiting for {unique_id}. Found {len(rank_files)}/{world_size} ranks.")
            raise TimeoutError(f"Filesystem barrier timeout: {unique_id}")
            
        time.sleep(1.0) # Check every second
        
    # 4. Synchronization complete.
    # Rank 0 cleans up *after* everyone has seen the files? 
    # NO: If Rank 0 cleans up immediately, slow Rank 1 might query an empty directory just after seeing it full?
    # NO: The 'while' loop condition is monotonic (files only added).
    # But if Rank 0 deletes files, specific ranks might crash if they check exact file counts.
    # Better strategy: Do NOT delete in this function. 
    # Delete previous barrier's files at the START of a new barrier call? Or simply leave them.
    # Given disk space is cheap, we can clean up at the end of the epoch or training.
    
    # For safety, we can add a NCCL barrier AFTER this loop if we are sure everyone is here.
    # But the user specifically wants to avoid NCCL watchdog during the WAIT.
    # Once everyone is out of the 'while', it means everyone has written their file.
    # So everyone is "awake" and ready. Now it is SAFE to call a real barrier to sync precise timing if needed.
    
    # logger.info(f"[FS Barrier] Rank {rank} passed {unique_id}")
    return
    
def filesystem_barrier_cleanup(unique_id: str):
    """
    Optional cleanup helper. Only Rank 0 should call this, and only when safe.
    """
    if not torch.distributed.is_initialized():
        return
    if torch.distributed.get_rank() == 0:
        barrier_dir = os.path.join(os.getcwd(), "barrier_locks", unique_id)
        if os.path.exists(barrier_dir):
            import shutil
            try:
                shutil.rmtree(barrier_dir)
            except:
                pass


class SafeRightPadDataset2D(RightPadDataset2D):
    def collater(self, samples):
        res = super().collater(samples)
        # Check for rows that are all -inf (which means they are completely padded rows)
        is_all_inf = torch.isneginf(res).all(dim=-1) # [B, T]
        if is_all_inf.any():
            res[is_all_inf] = 0.0
        return res

class RightPadDataset2DWithBOS(RightPadDataset2D):
    """
    Pads 2D tensors [T, N], filling T-padding rows with pad_idx, 
    EXCEPT the first column (index 0) which is filled with bos_idx.
    This ensures that padded time steps are not "All-Padding" sequences, 
    preventing Transformer Attention NaNs (Softmax(-inf)).
    """
    def __init__(self, dataset, pad_idx, bos_idx):
        super().__init__(dataset, pad_idx)
        self.bos_idx = bos_idx

    def collater(self, samples):
        # Re-implement collation to access original shapes
        h_max = max(v.size(0) for v in samples)
        w_max = max(v.size(1) for v in samples)
        
        # [MODIFICATION] Pad to Multiple of 8 to align with 3D Features
        pad_to_multiple = 8
        if h_max % pad_to_multiple != 0:
            h_max = int(((h_max - 0.1) // pad_to_multiple + 1) * pad_to_multiple)
        if w_max % pad_to_multiple != 0:
            w_max = int(((w_max - 0.1) // pad_to_multiple + 1) * pad_to_multiple)

        res = samples[0].new(len(samples), h_max, w_max).fill_(self.pad_idx)

        for i, v in enumerate(samples):
            h, w = v.size(0), v.size(1)
            res[i, :h, :w] = v
            # Inject BOS at the start of padded steps to keep them "alive" in attention
            if h < h_max:
                res[i, h:h_max, 0] = self.bos_idx
                
        return res

class RightPadDataset3DWithMultiple(RightPadDataset3D):
    """
    Pads 3D tensors [T, N, D] or [T, N, N] so that T and N
    are multiples of a given value (default 8).
    """
    def __init__(self, dataset, pad_idx, pad_to_multiple=8):
        super().__init__(dataset, pad_idx)
        self.pad_to_multiple = pad_to_multiple

    def collater(self, samples):
        t_max = max(v.size(0) for v in samples)
        n_max = max(v.size(1) for v in samples)

        if t_max % self.pad_to_multiple != 0:
            t_max = int(((t_max - 0.1) // self.pad_to_multiple + 1) * self.pad_to_multiple)
        if n_max % self.pad_to_multiple != 0:
            n_max = int(((n_max - 0.1) // self.pad_to_multiple + 1) * self.pad_to_multiple)

        # Determine if tensors are square [T, N, N]
        is_square = all(v.size(1) == v.size(2) for v in samples)

        if is_square:
            res = samples[0].new(len(samples), t_max, n_max, n_max).fill_(self.pad_idx)
            for i, v in enumerate(samples):
                t, n = v.size(0), v.size(1)
                res[i, :t, :n, :n] = v
            return res

        # Non-square case: [T, N, D]
        last_dim = max(v.size(2) for v in samples)
        res = samples[0].new(len(samples), t_max, n_max, last_dim).fill_(self.pad_idx)
        for i, v in enumerate(samples):
            t, n, d = v.size(0), v.size(1), v.size(2)
            res[i, :t, :n, :d] = v
        return res

class RightPadDataset3D0WithMultiple(RightPadDataset3D0):
    """
    Pads 3D0 tensors [T, N, D] with pad value 0, aligning T and N
    to multiples of a given value (default 8).
    """
    def __init__(self, dataset, pad_idx=0, pad_to_multiple=8):
        super().__init__(dataset, pad_idx)
        self.pad_to_multiple = pad_to_multiple

    def collater(self, samples):
        t_max = max(v.size(0) for v in samples)
        n_max = max(v.size(1) for v in samples)

        if t_max % self.pad_to_multiple != 0:
            t_max = int(((t_max - 0.1) // self.pad_to_multiple + 1) * self.pad_to_multiple)
        if n_max % self.pad_to_multiple != 0:
            n_max = int(((n_max - 0.1) // self.pad_to_multiple + 1) * self.pad_to_multiple)

        last_dim = samples[0].size(2)
        res = samples[0].new(len(samples), t_max, n_max, last_dim).fill_(self.pad_idx)
        for i, v in enumerate(samples):
            t, n = v.size(0), v.size(1)
            res[i, :t, :n, :] = v
        return res

@register_task("gflownet_generation_stop")
class GFlowNetGenerationStopTask(UnicoreTask):
    """
    Task for GFlowNet Generation (Trajectory-wise).
    Loads full trajectories as samples, padded locally to max dimensions, 
    then padded in batch to global max dimensions.
    """

    @staticmethod
    def add_args(parser):
        parser.add_argument("data", help="data path")
        parser.add_argument("--dict-name", default="dict.txt", help="atom dictionary file")
        parser.add_argument("--cg-dict-name", default="cg_dict.txt", help="cg dictionary file")
        parser.add_argument("--max-atoms", type=int, default=512, help="max number of atoms")
        parser.add_argument("--max-cg-tokens", type=int, default=64, help="max number of cg tokens")
        parser.add_argument(
            "--dynamic-pool-size",
            default=5,
            type=int,
            help="Number of latest dynamic lmdb files per rank to include in training (<=0 means include all)",
        )
        parser.add_argument("--samples-per-epoch", default=10, type=int, help="Number of samples to generate per valid step")
        parser.add_argument("--num-sample-chunks", type=int, default=1, help="Number of chunks to split the generation into")
        parser.add_argument("--sample-chunk-size", type=int, default=0, help="Number of samples per chunk. If > 0, overrides samples-per-epoch together with num-sample-chunks.")
        parser.add_argument("--enable-active-learning", action="store_true", help="Enable active learning (train -> sample -> retrain loop)")
        parser.add_argument("--bootstrap-sampling", action="store_true", help="Generate initial dynamic samples before the first training epoch")
        parser.add_argument("--allow-missing-train-lmdb", action="store_true", help="Allow training without train.lmdb when bootstrap sampling is enabled")
        parser.add_argument("--active-learning-run-id", type=str, default=None, help="Optional run id used to isolate dynamic sample directories")
        parser.add_argument(
            "--sampling-start-epoch",
            type=int,
            default=0,
            help="First epoch that is allowed to use online sampling. 0 means sampling can start before epoch 1 when bootstrap is enabled.",
        )
        parser.add_argument(
            "--sampling-interval-epochs",
            type=int,
            default=1,
            help="Run online sampling every K epochs after sampling-start-epoch (K>=1)",
        )
        # parser.add_argument("--next-token-vocab-size", type=int, default=2560)
        
        # Generator arguments
        parser.add_argument("--token-path", type=str, default=None, help="Path to downstream output token pkl used for next-step attachment")
        parser.add_argument("--gen-num-workers", type=int, default=4, help="Number of workers for parallel molecule growth")
        parser.add_argument("--max-steps", type=int, default=10, help="Max steps for generation")
        parser.add_argument("--gen-batch-size", type=int, default=32, help="Batch size for generator sampling")
        parser.add_argument("--min-steps-save", type=int, default=1, help="Minimum steps for saving terminated trajectories")
        parser.add_argument("--property-model-path", type=str, default=None, help="Checkpoint path for external spectrum/property predictor")
        parser.add_argument("--property-dict-path", type=str, default=None, help="Explicit atom dictionary path used by the external spectrum/property predictor")
        parser.add_argument("--property-pretrain-model-path", type=str, default=None, help="Explicit backbone/pretrain checkpoint path for the external spectrum/property predictor; if omitted, ignore the stale checkpoint-internal finetune_mol_model path")
        parser.add_argument("--property-batch-size", type=int, default=16, help="Batch size for property prediction")
        parser.add_argument("--property-use-fp16", action="store_true", help="Use fp16 for property prediction")
        parser.add_argument("--property-spectrum-min", type=float, default=1.5, help="Spectrum min for property predictor x-axis")
        parser.add_argument("--property-spectrum-max", type=float, default=10.0, help="Spectrum max for property predictor x-axis")
        parser.add_argument("--property-spectrum-points", type=int, default=181, help="Spectrum point count for property predictor output")

        # Reward design arguments
        parser.add_argument(
            "--reward-mode",
            type=str,
            default="absorption_weighted",
            choices=get_available_reward_modes(),
            help="Reward mode name",
        )
        parser.add_argument("--reward-temp", type=float, default=0.1, help="Temperature for softmax-approx max")
        parser.add_argument("--reward-peak-target", type=float, default=None, help="Target peak position value")
        parser.add_argument(
            "--reward-fwhm-target",
            type=float,
            default=0.1,
            help="Target first-peak FWHM (d0) for first_peak_fwhm reward mode",
        )
        parser.add_argument("--reward-centroid-window", type=float, default=0.5, help="Window around target for centroid")
        parser.add_argument(
            "--reward-peak-kernel",
            type=str,
            default="gaussian",
            choices=["gaussian", "lorentzian"],
            help="Kernel type for peak-position reward weighting",
        )
        parser.add_argument(
            "--reward-peak-sigma",
            type=float,
            default=0.2,
            help="Kernel width (sigma or gamma) for peak-position reward",
        )
        parser.add_argument("--reward-weights", type=str, default="1.0,1.0", help="Weights for max/position rewards")
        parser.add_argument("--reward-spectrum-min", type=float, default=1.5, help="Spectrum min for reward x-axis")
        parser.add_argument("--reward-spectrum-max", type=float, default=10.0, help="Spectrum max for reward x-axis")
        parser.add_argument("--enable-stop-action", action="store_true", help="Enable explicit stopping action")
        parser.add_argument("--min-stop-steps", type=int, default=3, help="Minimum generation steps before learned stop is allowed")
        parser.add_argument("--stop-greedy", action="store_true", help="Use greedy stop decision instead of Bernoulli sampling")

    def __init__(self, args, dictionary, cg_dictionary):
        super().__init__(args)
        self.dictionary = dictionary
        self.cg_dictionary = cg_dictionary
        # Ensure special tokens exist to match pretrain dict (adds [MASK])
        self.mask_idx = self.dictionary.add_symbol("[MASK]", is_special=True)
        self.cg_mask_idx = self.cg_dictionary.add_symbol("[MASK]", is_special=True)
        self._static_datasets = {}
        self._has_new_dynamic_data = False
        self._last_sampled_epoch = 0
        self._bootstrap_done = False
        self._prepared_train_epoch = 0
        self._current_epoch = 1
        self._run_id = self._resolve_active_learning_run_id()

    @classmethod
    def setup_task(cls, args, **kwargs):
        from unicore.data import Dictionary
        dictionary = Dictionary.load(os.path.join(args.data, args.dict_name))
        cg_dictionary = Dictionary.load(os.path.join(args.data, args.cg_dict_name))
        return cls(args, dictionary, cg_dictionary)

    def build_model(self, args):
        model = super().build_model(args)
        self.model = model
        return model

    def _max_epoch(self):
        value = getattr(self.args, "max_epoch", None)
        return int(value) if value is not None else None

    def _resolve_active_learning_run_id(self):
        configured = getattr(self.args, "active_learning_run_id", None)
        if configured:
            return str(configured)

        save_dir = getattr(self.args, "save_dir", None)
        if save_dir:
            candidate = os.path.basename(os.path.abspath(save_dir))
            if candidate:
                return candidate

        return "default_run"

    def _sampling_epoch_allowed(self, epoch):
        if epoch is None or epoch < 1:
            return False
        max_epoch = self._max_epoch()
        sampling_start_epoch = int(getattr(self.args, "sampling_start_epoch", 0))
        effective_start_epoch = 1 if sampling_start_epoch <= 1 else sampling_start_epoch
        interval = max(int(getattr(self.args, "sampling_interval_epochs", 1)), 1)
        if not ((max_epoch is None or epoch <= max_epoch) and epoch >= effective_start_epoch):
            return False
        return ((epoch - effective_start_epoch) % interval) == 0

    def _dynamic_dir(self):
        return os.path.join(self.args.data, "dynamic_samples", self._run_id)

    def _dataset_len(self, dataset):
        try:
            return len(dataset)
        except Exception as exc:
            logger.warning(f"[Dataset] Failed to get dataset length: {exc}")
            return 0

    def _load_lmdb_if_nonempty(self, path, source_label):
        try:
            dataset = LMDBDataset(path)
        except Exception as exc:
            logger.warning(f"[Dataset] Skip unreadable {source_label}: {path} ({exc})")
            return None

        dataset_len = self._dataset_len(dataset)
        if dataset_len <= 0:
            logger.warning(f"[Dataset] Skip empty {source_label}: {path}")
            return None
        return dataset

    def _build_raw_dataset_from_sources(self, split):
        active_learning_enabled = getattr(self.args, "enable_active_learning", False)
        bootstrap_enabled = getattr(self.args, "bootstrap_sampling", False)
        allow_missing_train = getattr(self.args, "allow_missing_train_lmdb", False)
        datasets = []

        if split not in self._static_datasets:
            static_path = os.path.join(self.args.data, split + ".lmdb")
            if os.path.exists(static_path):
                self._static_datasets[split] = self._load_lmdb_if_nonempty(static_path, f"static {split}.lmdb")
            else:
                self._static_datasets[split] = None

        if self._static_datasets[split] is not None:
            datasets.append(self._static_datasets[split])

        if split == "train" and active_learning_enabled:
            dynamic_files = self._list_dynamic_sample_files()
            dynamic_pairs = []
            for path in dynamic_files:
                dataset = self._load_lmdb_if_nonempty(path, "dynamic sample lmdb")
                if dataset is not None:
                    dynamic_pairs.append((path, dataset))
            if dynamic_pairs:
                logger.info(
                    f"Loading {len(dynamic_pairs)} dynamic datasets from {self._dynamic_dir()}: "
                    f"{[os.path.basename(path) for path, _ in dynamic_pairs]}"
                )
                datasets.extend(dataset for _, dataset in dynamic_pairs)

        if (
            not datasets
            and split in {"valid", "test"}
            and active_learning_enabled
            and bootstrap_enabled
            and allow_missing_train
        ):
            fallback_train_path = os.path.join(self.args.data, "train.lmdb")
            fallback_train = None
            if os.path.exists(fallback_train_path):
                fallback_train = self._load_lmdb_if_nonempty(fallback_train_path, "fallback train.lmdb")

            if fallback_train is not None:
                logger.warning(
                    f"[Active Learning] {split}.lmdb is missing. Falling back to train.lmdb for {split}."
                )
                datasets.append(fallback_train)
            else:
                fallback_pairs = []
                for path in self._list_dynamic_sample_files():
                    dataset = self._load_lmdb_if_nonempty(path, f"fallback dynamic sample for {split}")
                    if dataset is not None:
                        fallback_pairs.append((path, dataset))
                if fallback_pairs:
                    logger.warning(
                        f"[Active Learning] {split}.lmdb is missing. Falling back to dynamic samples for {split}."
                    )
                    datasets.extend(dataset for _, dataset in fallback_pairs)

        if not datasets:
            static_path = os.path.join(self.args.data, split + ".lmdb")
            allow_empty_train = (
                split == "train"
                and active_learning_enabled
                and bootstrap_enabled
                and allow_missing_train
                and int(getattr(self.args, "sampling_start_epoch", 0)) <= 1
            )
            if allow_empty_train:
                logger.warning(
                    " [Active Learning] train.lmdb is missing. Using an empty placeholder until bootstrap sampling runs."
                )
                return _EmptyDataset()
            if split == "train" and active_learning_enabled and allow_missing_train:
                raise FileNotFoundError(
                    f"Data not found: {static_path}. train.lmdb is missing and sampling-start-epoch={getattr(self.args, 'sampling_start_epoch', 0)} delays online sampling, so there is no training source for warmup."
                )
            raise FileNotFoundError(f"Data not found: {static_path} (and no non-empty dynamic data found)")

        total_examples = sum(self._dataset_len(dataset) for dataset in datasets)
        if total_examples <= 0:
            raise RuntimeError(f"[Dataset] Split '{split}' resolved to zero valid examples after filtering empty sources")

        if len(datasets) == 1:
            return datasets[0]
        return _ConcatRawDataset(datasets)

    def _wrap_raw_dataset(self, raw_dataset, split):
        raw_len = self._dataset_len(raw_dataset)
        if raw_len <= 0:
            raise RuntimeError(f"[Dataset] Split '{split}' has zero raw examples before wrapping")

        dataset = TrajectoryDatasetStop(
            raw_dataset,
            self.dictionary,
            self.cg_dictionary,
            max_atoms=self.args.max_atoms,
            max_cg_tokens=self.args.max_cg_tokens,
            next_token_vocab_size=getattr(self.args, "next_token_vocab_size", 2560)
        )

        if self._dataset_len(dataset) <= 0:
            raise RuntimeError(f"[Dataset] Split '{split}' has zero trajectory examples after wrapping")

        src_tokens = KeyDataset(dataset, "src_tokens")
        src_tokens = RightPadDataset2DWithBOS(src_tokens, pad_idx=self.dictionary.pad(), bos_idx=self.dictionary.bos())

        src_coord = KeyDataset(dataset, "src_coord")
        src_coord = RightPadDataset3D0WithMultiple(src_coord, pad_idx=0)

        src_distance = KeyDataset(dataset, "src_distance")
        src_distance = RightPadDataset3DWithMultiple(src_distance, pad_idx=0)

        src_edge_type = KeyDataset(dataset, "src_edge_type")
        src_edge_type = RightPadDataset3DWithMultiple(src_edge_type, pad_idx=0)

        atom_feature = KeyDataset(dataset, "atom_feature")
        atom_feature = RightPadDataset2D(atom_feature, pad_idx=0)

        cg_tokens = KeyDataset(dataset, "cg_tokens")
        cg_tokens = RightPadDataset2DWithBOS(cg_tokens, pad_idx=self.cg_dictionary.pad(), bos_idx=self.cg_dictionary.bos())

        cg_coord = KeyDataset(dataset, "cg_coord")
        cg_coord = RightPadDataset3D0WithMultiple(cg_coord, pad_idx=0)

        cg_distance = KeyDataset(dataset, "cg_distance")
        cg_distance = RightPadDataset3DWithMultiple(cg_distance, pad_idx=0)

        cg_edge_type = KeyDataset(dataset, "cg_edge_type")
        cg_edge_type = RightPadDataset3DWithMultiple(cg_edge_type, pad_idx=0)

        funcgroup_feature = KeyDataset(dataset, "funcgroup_feature")
        funcgroup_feature = RightPadDataset3D0WithMultiple(funcgroup_feature, pad_idx=0)

        anchor_atom_index = KeyDataset(dataset, "anchor_atom_index")
        anchor_atom_index = RightPadDataset2D(anchor_atom_index, pad_idx=0)

        anchor_fg_index = KeyDataset(dataset, "anchor_fg_index")
        anchor_fg_index = RightPadDataset2D(anchor_fg_index, pad_idx=0)

        candidate_mask = KeyDataset(dataset, "candidate_mask")
        candidate_mask = SafeRightPadDataset2D(candidate_mask, pad_idx=-float('inf'))

        target_token_id = KeyDataset(dataset, "target_token_id")
        target_token_id = RightPadDataset(target_token_id, pad_idx=-100)

        action_type = KeyDataset(dataset, "action_type")
        action_type = RightPadDataset(action_type, pad_idx=-1)

        stop_bce_mask = KeyDataset(dataset, "stop_bce_mask")
        stop_bce_mask = RightPadDataset(stop_bce_mask, pad_idx=0.0)

        stop_value_mask = KeyDataset(dataset, "stop_value_mask")
        stop_value_mask = RightPadDataset(stop_value_mask, pad_idx=0.0)

        pb = KeyDataset(dataset, "pb")
        pb = RightPadDataset(pb, pad_idx=1.0)

        pf = KeyDataset(dataset, "pf")
        pf = RightPadDataset(pf, pad_idx=1.0)

        step_rewards = KeyDataset(dataset, "step_rewards")
        step_rewards = RightPadDataset(step_rewards, pad_idx=0.0)

        nest_dataset = NestedDictionaryDataset({
            'net_input': NestedDictionaryDataset({
                'src_tokens': src_tokens,
                'src_coord': src_coord,
                'src_distance': src_distance,
                'src_edge_type': src_edge_type,
                'atom_feature': atom_feature,
                'cg_tokens': cg_tokens,
                'cg_coord': cg_coord,
                'cg_distance': cg_distance,
                'cg_edge_type': cg_edge_type,
                'funcgroup_feature': funcgroup_feature,
                'anchor_atom_index': anchor_atom_index,
                'anchor_fg_index': anchor_fg_index,
                'candidate_mask': candidate_mask
            }),
            'target': NestedDictionaryDataset({
                'target_token_id': target_token_id,
                'action_type': action_type,
                'stop_bce_mask': stop_bce_mask,
                'stop_value_mask': stop_value_mask,
                'pb': pb,
                'pf': pf,
                'step_rewards': step_rewards
            })
        })

        from unicore.data import EpochShuffleDataset
        if split in ["train", "train.small"]:
             nest_dataset = EpochShuffleDataset(nest_dataset, len(nest_dataset), self.args.seed)

        if self._dataset_len(nest_dataset) <= 0:
            raise RuntimeError(f"[Dataset] Split '{split}' has zero examples after nested wrapping")

        return nest_dataset

    def _build_and_store_dataset(self, split):
        raw_dataset = self._build_raw_dataset_from_sources(split)
        if isinstance(raw_dataset, _EmptyDataset):
            wrapped_dataset = _EmptyUnicoreDataset()
            self.datasets[split] = wrapped_dataset
            return wrapped_dataset

        wrapped_dataset = self._wrap_raw_dataset(raw_dataset, split)
        self.datasets[split] = wrapped_dataset
        return wrapped_dataset

    def _list_dynamic_sample_files(self):
        dynamic_dir = self._dynamic_dir()
        if not os.path.exists(dynamic_dir):
            return []

        files_by_rank = {}
        for f in os.listdir(dynamic_dir):
            if f.endswith('.lmdb') and f.startswith('dynamic_'):
                parts = f.replace('.lmdb', '').split('_')
                rank = None
                for part in parts:
                    if part.startswith('r') and part[1:].isdigit():
                        rank = int(part[1:])
                        break
                if rank is None:
                    rank = -1
                try:
                    ts_str = parts[-1]
                    ts = int(ts_str)
                except ValueError:
                    ts = 0
                files_by_rank.setdefault(rank, []).append((ts, f))

        selected = []
        for rank_files in files_by_rank.values():
            rank_files.sort(key=lambda x: x[0], reverse=True)
            limit = int(getattr(self.args, "dynamic_pool_size", 0))
            if limit <= 0:
                selected.extend(rank_files)
            else:
                selected.extend(rank_files[:limit])

        selected.sort(key=lambda x: x[0], reverse=True)
        return [os.path.join(dynamic_dir, f) for _, f in selected]

    def _cleanup_sampling_state(self):
        if hasattr(self, 'generator'):
            del self.generator
            self.generator = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _run_sampling_if_needed(self, epoch, reason):
        if not self._sampling_epoch_allowed(epoch):
            logger.info(f" [Active Learning] Skip sampling for epoch {epoch}: outside training range.")
            return False

        if epoch <= self._last_sampled_epoch:
            return False

        if not hasattr(self, 'model') or self.model is None:
            logger.warning(f" [Active Learning] Skip sampling for epoch {epoch}: model is not ready.")
            return False

        logger.info(f" [Active Learning] {reason}. Running generation for epoch {epoch}...")
        local_generated = self.run_sampling_and_save(self.model, epoch)

        global_generated = int(local_generated)
        if torch.distributed.is_initialized():
            count_tensor = torch.tensor(
                [local_generated],
                dtype=torch.long,
                device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            )
            torch.distributed.all_reduce(count_tensor, op=torch.distributed.ReduceOp.SUM)
            global_generated = int(count_tensor.item())

        if global_generated > 0:
            self._last_sampled_epoch = epoch
            if epoch == 1:
                self._bootstrap_done = True
            self._has_new_dynamic_data = True
        else:
            logger.warning(f" [Active Learning] Sampling for epoch {epoch} produced zero valid trajectories across all ranks.")

        if torch.distributed.is_initialized():
            torch.distributed.barrier()

        self._cleanup_sampling_state()
        return global_generated > 0

    def _ensure_train_dataset_prepared(self, epoch):
        if not getattr(self.args, "enable_active_learning", False):
            return self.datasets.get("train")

        if "train" in self.datasets and self._prepared_train_epoch == epoch:
            return self.datasets["train"]

        should_bootstrap = (
            getattr(self.args, "bootstrap_sampling", False)
            and not self._bootstrap_done
            and epoch == 1
            and int(getattr(self.args, "sampling_start_epoch", 0)) <= 1
        )
        should_refresh = epoch > 1 and self._sampling_epoch_allowed(epoch)

        if should_bootstrap:
            self._run_sampling_if_needed(epoch=1, reason="Bootstrap sampling before first epoch")
        elif should_refresh:
            self._run_sampling_if_needed(epoch=epoch, reason=f"Preparing data for epoch {epoch}")

        dataset = self._build_and_store_dataset("train")
        self._prepared_train_epoch = epoch
        logger.info(f" [Active Learning] Prepared dataset for Epoch {epoch} with {len(dataset)} samples")
        return dataset

    def _reload_train_dataset(self):
        """
        Internal helper to reload the training dataset (static + dynamic).
        Should be called when new dynamic data is available.
        """
        logger.info(" [Dataset Reload] Refreshing 'train' dataset with latest dynamic samples...")
        
        # Explicitly cleanup old dataset wrappers to help GC
        if "train" in self.datasets:
            del self.datasets["train"]
        self._prepared_train_epoch = 0
        gc.collect()

        self._build_and_store_dataset("train")
        
    def get_batch_iterator(
        self,
        dataset,
        batch_size=None,
        ignore_invalid_inputs=False,
        required_batch_size_multiple=1,
        seed=1,
        num_shards=1,
        shard_id=0,
        num_workers=0,
        epoch=1,
        data_buffer_size=0,
        disable_iterator_cache=False,
        **kwargs,
    ):
        self._current_epoch = max(int(epoch or 1), 1)
        is_train_dataset = "train" in self.datasets and dataset is self.datasets["train"]

        if is_train_dataset and getattr(self.args, "enable_active_learning", False):
            dataset = self._ensure_train_dataset_prepared(epoch)

        return super().get_batch_iterator(
            dataset,
            batch_size=batch_size,
            ignore_invalid_inputs=ignore_invalid_inputs,
            required_batch_size_multiple=required_batch_size_multiple,
            seed=seed,
            num_shards=num_shards,
            shard_id=shard_id,
            num_workers=num_workers,
            epoch=epoch,
            data_buffer_size=data_buffer_size,
            disable_iterator_cache=disable_iterator_cache,
            **kwargs,
        )

    def load_dataset(self, split, **kwargs):
        if split in {"valid", "test"}:
            active_learning_enabled = getattr(self.args, "enable_active_learning", False)
            bootstrap_enabled = getattr(self.args, "bootstrap_sampling", False)
            allow_missing_train = getattr(self.args, "allow_missing_train_lmdb", False)
            if (
                active_learning_enabled
                and bootstrap_enabled
                and allow_missing_train
                and not self._bootstrap_done
                and hasattr(self, 'model')
                and self.model is not None
            ):
                try:
                    self._build_and_store_dataset(split)
                    return
                except FileNotFoundError:
                    epoch = max(int(kwargs.get("epoch", 1) or 1), 1)
                    self._run_sampling_if_needed(epoch=epoch, reason=f"Bootstrap fallback for missing {split}.lmdb")

        self._build_and_store_dataset(split)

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

    def begin_epoch(self, epoch, model):
        """
        Hook at the start of an epoch. 
        """
        # Logic moved to get_batch_iterator to ensure causal consistency (Sample -> Reload -> Train)
        self._current_epoch = max(int(epoch or 1), 1)

    def run_sampling_and_save(self, model, epoch):
        if not getattr(self.args, "token_path", None):
            raise ValueError("--token-path is required for sampling and must point to the downstream output token pkl")
        
        dynamic_dir = self._dynamic_dir()
        os.makedirs(dynamic_dir, exist_ok=True)
        
        # Reset to standard one-shot sampling (user requested rollback of chunking)
        # But we keep parameters in args for compatibility, just ignore them or set defaults.
        timestamp = int(time.time())
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        steps_tag = getattr(self.args, "max_steps", None)
        steps_tag = steps_tag if steps_tag is not None else "na"
        save_path = os.path.join(
            dynamic_dir,
            f"dynamic_ep{epoch}_r{rank}_steps{steps_tag}_n{self.args.samples_per_epoch}_{timestamp}.lmdb"
        )
        logger.info(f"[Sampling][rank {rank}] Generating samples for Epoch {epoch} -> {save_path} ...")

        # Initialize Generator
        if not hasattr(self, 'generator') or self.generator is None:
            spectrum_x = np.linspace(
                float(getattr(self.args, "property_spectrum_min", 1.5)),
                float(getattr(self.args, "property_spectrum_max", 10.0)),
                int(getattr(self.args, "property_spectrum_points", 181)),
            )
            spectrum_y = np.exp(-0.5 * ((spectrum_x - 3.0) / 0.5) ** 2).astype(np.float32)
            properties = [0.1, 0.3]
            #try:
            self.generator = IntegratedMolGrower(
                ar_model=model,
                task_dict=self.dictionary,
                task_cg_dict=self.cg_dictionary,
                args=self.args,
                token_pth=self.args.token_path,
                spectrum_y=spectrum_y,
                properties=properties,
                n_samples=self.args.samples_per_epoch,
                num_workers=self.args.gen_num_workers
            )
            '''
            except Exception as e:
                logger.warning(f"Failed to init Generator: {e}")
                self.generator = None
'''
        generated_trajectories = []
        if self.generator is not None:
             self.generator.ar_model.model = model
             self.generator.n_samples = self.args.samples_per_epoch
             
             try:
                # Use FS Barrier instead of NCCL barrier to avoid watchdog timeout
                if torch.distributed.is_initialized():
                    barrier_id = f"ep{epoch}_start"
                    filesystem_barrier(barrier_id)
                    # Safe to run checking cleanup async or let it pile up? 
                    # Let's clean PREVIOUS epoch's barriers if rank 0 to save space, but keeping logic simple is better.
                    
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.time()

                generated_trajectories = self.generator.generate_batch(
                    max_steps=self.args.max_steps,
                    batch_size=self.args.gen_batch_size,
                    top_k=-1,
                    min_steps_to_save=self.args.min_steps_save,
                    epoch=epoch # Pass epoch for unique barrier IDs
                )

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                t1 = time.time()
                duration = t1 - t0
                
                logger.info(
                    f"[Sampling][rank {rank}] generated {len(generated_trajectories)} trajectories in {duration:.2f}s"
                )

                
                local_reward_values = list(getattr(self.generator, "last_reward_values", []) or [])
                '''
                if torch.distributed.is_initialized():
                    gathered_reward_values = [None for _ in range(torch.distributed.get_world_size())]
                    torch.distributed.all_gather_object(gathered_reward_values, local_reward_values)
                    global_reward_values = []
                    for reward_list in gathered_reward_values:
                        if reward_list:
                            global_reward_values.extend(float(value) for value in reward_list)
                else:
                    global_reward_values = [float(value) for value in local_reward_values]
                
                reward_summary = _summarize_reward_values(global_reward_values)
                
                if reward_summary is not None and (not torch.distributed.is_initialized() or rank == 0):
                    logger.info(
                        "[Sampling][reward] "
                        f"count={reward_summary['count']}, "
                        f"mean={reward_summary['mean']:.4f}, "
                        f"median={reward_summary['median']:.4f}, "
                        f"top1={reward_summary['top1']:.4f}, "
                        f"top10_mean={reward_summary['top10_mean']:.4f}"
                    )
                elif not global_reward_values and (not torch.distributed.is_initialized() or rank == 0):
                    logger.info("[Sampling][reward] skipped: no reward values were produced in this round")
                '''
             except Exception as e:
                logger.error(f"Generation runtime error: {e}")
                logger.error(f"Full traceback:\n{traceback.format_exc()}")
        
        num_trajectories = len(generated_trajectories)
        if num_trajectories > 0:
            lengths = [len(traj.get("steps", [])) for traj in generated_trajectories]
            ge_5 = sum(1 for l in lengths if l >= 5)
            ge_10 = sum(1 for l in lengths if l >= 10)
            ge_15 = sum(1 for l in lengths if l >= 15)
            max_len = max(lengths) if lengths else 0
            logger.info(
                f"[Sampling][rank {rank}] valid trajectories to write: {num_trajectories}; "
                f"len>=5: {ge_5}, len>=10: {ge_10}, len>=15: {ge_15}, max_len: {max_len}"
            )
        else:
            logger.info(f"[Sampling][rank {rank}] valid trajectories to write: {num_trajectories}")

        if num_trajectories == 0:
            logger.warning("[Sampling] No trajectories generated. Skip publishing dynamic LMDB for this epoch.")
        else:
            tmp_save_path = save_path + ".tmp"
            env = lmdb.open(tmp_save_path, map_size=104857600, subdir=False, readonly=False, lock=False)
            txn = env.begin(write=True)
            for i, traj in enumerate(generated_trajectories):
                traj.setdefault("terminated_reason", traj.get("final_state_reason", "unknown"))
                txn.put(str(i).encode("ascii"), pickle.dumps(traj))
            txn.commit()
            env.close()
            os.replace(tmp_save_path, save_path)
            logger.info(f"[Sampling][rank {rank}] Saved {num_trajectories} trajectories to {save_path}")

        # Keep all historical dynamic sample files on disk.
        # Training-side sample selection is controlled by _list_dynamic_sample_files.

        # Critical: Use FS Barrier instead of NCCL barrier at the end (AFTER WRITING LMDB)
        # This ensures all ranks have finished writing their LMDB files before any rank proceeds to dataset reloading.
        if torch.distributed.is_initialized():
            barrier_id = f"ep{epoch}_end"
            filesystem_barrier(barrier_id)
            
            # Optional: Now that everyone is here, we can do a quick NCCL barrier 
            torch.distributed.barrier()
            
            # Cleanup barriers for this epoch (Rank 0 only)
            if rank == 0:
                filesystem_barrier_cleanup(f"ep{epoch}_start")
                # Clean previous epoch's end to avoid clutter
                if epoch > 1:
                        filesystem_barrier_cleanup(f"ep{epoch-1}_end")

        return num_trajectories


    # Removed collate/get_batch_iterator override, using default Unicore flow

