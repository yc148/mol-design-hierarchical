# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
import numpy as np
import random
from typing import List, Tuple, Dict, Any, Optional
from collections import defaultdict
import os
from unicore import utils
from unicore.data import (
    Dictionary, 
    NestedDictionaryDataset, 
    RightPadDataset, 
    BaseWrapperDataset,
    TokenizeDataset,
    PrependTokenDataset,
    AppendTokenDataset,
)
from unimol.data import (
    KeyDataset, 
    RightPadDatasetCoord,
    DistanceDataset,
    PrependAndAppend2DDataset,
)
from unimol_generation.data import (
    RightPadDataset2D,
    RightPadDataset3D,
    RightPadDataset2D0,
    RightPadDataset3D0,
    SymmetrizeEdgeDataset,
    ToTorchDataset,
)
from unimol_generation.tasks.generation import (
    PrependAndAppendCoordsDataset,
    PrependAndAppendSquareMatrix,
    SparseToDenseMatrixDataset,
    ShiftDataset,
    Ensure1DDataset,
    TokenListToMaskDataset,
)
from unimol_generation.utils.reward_functions import (
    build_reward_config,
    compute_first_peak_hwhm_reward_from_value,
    compute_main_peak_hwhm_ev,
    compute_reward,
)

_import_error = None
Init_traj = None
Mol_Grower = None
try:
    # Prefer MolTraj definitions to avoid MolInfer heavy dependencies during import
    from unimol_generation.moiety_language.MolTraj import Init_traj, Mol_Grower
except Exception as e1:
    _import_error = e1
    print(e1)

BaseMolGrower = Mol_Grower if Mol_Grower is not None else object

import multiprocessing as mp
from functools import partial
import inspect

# ==========================================
# Decoupling & Parallelism Infrastructure
# ==========================================

# Global instance for worker process
_worker_grower_instance = None


def _call_init_traj_compat(instance, token_pth: str, spectrum_y, properties, n_samples: int, defer_init_sample: bool):
    if Init_traj is None:
        raise RuntimeError("Init_traj is not available")

    init_signature = inspect.signature(Init_traj.__init__)
    supports_defer = "defer_init_sample" in init_signature.parameters
    effective_n_samples = n_samples if (supports_defer or not defer_init_sample) else 0
    kwargs = {
        "token_library_pth": token_pth,
        "n_samples": effective_n_samples,
        "spectrum_y": spectrum_y,
        "properties": properties,
    }
    if supports_defer:
        kwargs["defer_init_sample"] = defer_init_sample

    Init_traj.__init__(instance, **kwargs)

    if defer_init_sample and not supports_defer:
        instance.n_samples = n_samples
        instance.init_trajectories = []

def _init_worker_process(token_pth, spectrum_y, properties):
    """
    Initializer for worker processes.
    Sets up a LightweightMolGrower that holds the token library and chemical rules.
    """
    global _worker_grower_instance
    # We use n_samples=0 because we don't need to generate initial trajectories in the worker,
    # we only process existing ones.
    _worker_grower_instance = LightweightMolGrower(
        token_pth=token_pth,
        spectrum_y=spectrum_y,
        properties=properties,
        n_samples=0
    )

def _run_growth_on_chunk(trajectory_chunk: List[List[Dict]]) -> List[List[Dict]]:
    """
    Worker function to run RDKit growth on a chunk of trajectories.
    trajectory_chunk: List of Trajectories (each trajectory is a List[Dict])
    """
    global _worker_grower_instance
    if _worker_grower_instance is None:
        raise RuntimeError("Worker grower not initialized!")
    
    # Iterate over each trajectory in the chunk and grow it
    results = []
    for traj in trajectory_chunk:
        # grow one step
        # Note: _Grow_trajectory_with_token modifies the list in-place and returns it
        res = _worker_grower_instance._Grow_trajectory_with_token(traj)
        results.append(res)
        
    return results


def _normalize_terminated_reason(traj: List[Dict]) -> str:
    if not traj:
        return "unknown"

    last = traj[-1]
    reason = last.get("terminated_reason", None)
    if reason is None:
        if last.get("terminated", False):
            return "no_anchor"
        return "unknown"
    return str(reason)


def _format_reason_counts(reason_counts: Dict[Any, int]) -> str:
    if not reason_counts:
        return "none"

    normalized_items = sorted(
        ((str(key), value) for key, value in reason_counts.items()),
        key=lambda item: item[0],
    )
    return ", ".join(f"{key}={value}" for key, value in normalized_items)


def _summarize_reward_values(reward_values: List[float]) -> Optional[Dict[str, float]]:
    if not reward_values:
        return None

    rewards = np.asarray(reward_values, dtype=np.float32)
    top_k = min(10, rewards.size)
    top_rewards = np.sort(rewards)[-top_k:][::-1]
    return {
        'count': float(rewards.size),
        'mean': float(np.mean(rewards)),
        'median': float(np.median(rewards)),
        'top1': float(top_rewards[0]),
        'top10_mean': float(np.mean(top_rewards)),
    }


def _final_state_reason(traj: List[Dict]) -> str:
    if not traj:
        return "unknown"
    if traj[-1].get('terminated', False):
        return _normalize_terminated_reason(traj)
    return "max_steps"


def _rank_prefix(tag: str) -> str:
    if torch.distributed.is_initialized():
        return f"[{tag}][rank {torch.distributed.get_rank()}]"
    return f"[{tag}]"

class LightweightMolGrower(BaseMolGrower):
    """
    A lightweight version of Mol_Grower that ONLY loads the chemical engines (Init_traj),
    skipping the heavy GPU model initialization.
    Used in worker processes.
    """
    def __init__(self, token_pth: str, spectrum_y: List, properties: List, n_samples: int = 0):
        if Init_traj is None or Mol_Grower is None:
            raise RuntimeError(
                "MolTraj/MolInfer import failed. Please ensure RDKit and required dependencies "
                "are installed, and that unimol_generation.moiety_language is importable. "
                f"Original error: {_import_error}"
            )
        # Initialize only the Trajectory/Token logic (Grandparent)
        # We skip Mol_Grower.__init__ entirely to avoid loading models.
        # But we need to make sure we call Init_traj init.
        
        _call_init_traj_compat(
            self,
            token_pth=token_pth,
            spectrum_y=spectrum_y,
            properties=properties,
            n_samples=n_samples,
            defer_init_sample=True,
        )

class NumpyDataset_for_ARG_Batch:
    """
    Local definition of NumpyDataset_for_ARG_Batch to ensure strict alignment with MolInfer.py
    """
    def __init__(self, data_list: List[Dict[str, Any]]):
        self.data_list = data_list

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        data = self.data_list[idx]

        # Convert list bonds to sparse tuple (rows, cols, vals)
        bonds = data['bonds']
        if bonds and len(bonds) > 0:
            bonds_sparse = (
                np.array([b[0] for b in bonds]),
                np.array([b[1] for b in bonds]),
                np.array([b[2] for b in bonds])
            )
        else:
            bonds_sparse = None

        # Convert list cg_edges to sparse tuple
        cg_edge = data['cg_edge_type']
        if cg_edge and len(cg_edge) > 0:
            cg_edge_sparse = (
                np.array([e[0] for e in cg_edge]),
                np.array([e[1] for e in cg_edge]),
                np.array([e[2] for e in cg_edge])
            )
        else:
            cg_edge_sparse = None

        return {
            'atoms': np.array(data['atoms']),
            'coordinates': data['coordinates'],
            'atom_feature': data['atom_feature'],
            'bonds': bonds_sparse,
            'cg_tokens': data['cg_tokens'],
            'cg_coordinates': data['cg_coordinates'],
            'cg_edge_type': cg_edge_sparse,
            'funcgroup_feature': data['funcgroup_feature'],
            'anchor_atom_index': data['anchor_atom_index'],
            'anchor_fg_index': data['anchor_fg_index'],
            'next_donor_candidate_token_id': data.get('next_donor_candidate_token_id', []),
        }


class DependencyInjectedTokenPredictor:
    """
    Revised Token Predictor that accepts an IN-MEMORY model instance 
    instead of loading from checkpoint.
    """
    def __init__(self, 
                 model: nn.Module, 
                 task_dict: Dictionary, 
                 task_cg_dict: Dictionary,
                 args: Any = None):
        """
        Args:
            model: The trained GFlowNetModel (already on device)
            task_dict: Atom dictionary (task.dictionary)
            task_cg_dict: CG dictionary (task.cg_dictionary)
            args: Model arguments (needed for dimensions/max lengths)
        """
        self.model = model
        self.atom_dict = task_dict
        self.fung_dict = task_cg_dict
        self.args = args
        
        # Extract critical params from args or defaults
        self.max_atoms = getattr(args, 'max_atoms', 512)
        self.max_cg_tokens = getattr(args, 'max_cg_tokens', 64)
        self.next_token_vocab_size = getattr(args, 'next_token_vocab_size', 2560)
        
        # Ensure model is in eval mode
        self.model.eval()

    def _load_dataset_batch(self, data_list: List[Dict[str, Any]]) -> NestedDictionaryDataset:
        """
        Converts a list of raw molecular dicts (from Mol_Grower logic) into 
        Unicore NestedDictionaryDataset compatible with GFlowNetModel.forward()
        
        Strictly aligned with MolInfer.py _load_dataset_batch logic.
        """
        
        dataset = NumpyDataset_for_ARG_Batch(data_list)
        
        # === Atom Stream Processing ===
        src_tokens_raw = KeyDataset(dataset, "atoms")
        src_tokens_raw = TokenizeDataset(src_tokens_raw, self.atom_dict, max_seq_len=self.max_atoms)
        src_tokens = PrependTokenDataset(src_tokens_raw, self.atom_dict.bos())
        src_tokens = AppendTokenDataset(src_tokens, self.atom_dict.eos())
        
        src_coord = KeyDataset(dataset, "coordinates")
        src_coord = ToTorchDataset(src_coord, 'float32')
        src_coord = PrependAndAppendCoordsDataset(src_coord, 0.0)
        
        src_distance = DistanceDataset(src_coord)
        src_distance = RightPadDataset2D(src_distance, pad_idx=0)
        
        src_edge_type = KeyDataset(dataset, "bonds")
        src_edge_type = SparseToDenseMatrixDataset(src_edge_type, src_tokens_raw)
        src_edge_type = PrependAndAppendSquareMatrix(src_edge_type, val=0)
        src_edge_type = RightPadDataset2D(src_edge_type, pad_idx=0)
        
        atom_feature = KeyDataset(dataset, "atom_feature")
        atom_feature = ToTorchDataset(atom_feature, 'long')
        atom_feature = PrependTokenDataset(atom_feature, 0)
        atom_feature = AppendTokenDataset(atom_feature, 0)
        atom_feature = RightPadDataset(atom_feature, pad_idx=0)
        
        # === CG Stream Processing ===
        cg_tokens_raw = KeyDataset(dataset, "cg_tokens")
        cg_tokens_raw = TokenizeDataset(cg_tokens_raw, self.fung_dict, max_seq_len=self.max_cg_tokens)
        cg_tokens_ds = PrependTokenDataset(cg_tokens_raw, self.fung_dict.bos())
        cg_tokens_ds = AppendTokenDataset(cg_tokens_ds, self.fung_dict.eos())
        
        cg_coord = KeyDataset(dataset, "cg_coordinates")
        cg_coord = ToTorchDataset(cg_coord, 'float32')
        cg_coord = PrependAndAppendCoordsDataset(cg_coord, 0.0)
        
        cg_distance = DistanceDataset(cg_coord)
        cg_distance = RightPadDataset2D(cg_distance, pad_idx=0)
        
        cg_edge_type_ds = KeyDataset(dataset, "cg_edge_type")
        cg_edge_type_ds = SymmetrizeEdgeDataset(cg_edge_type_ds)
        cg_edge_type_ds = SparseToDenseMatrixDataset(cg_edge_type_ds, cg_tokens_raw)
        cg_edge_type_ds = PrependAndAppendSquareMatrix(cg_edge_type_ds, val=0)
        cg_edge_type_ds = RightPadDataset2D(cg_edge_type_ds, pad_idx=0)
        
        funcgroup_feature_ds = KeyDataset(dataset, "funcgroup_feature")
        funcgroup_feature_ds = ToTorchDataset(funcgroup_feature_ds, 'long')
        funcgroup_feature_ds = PrependAndAppendCoordsDataset(funcgroup_feature_ds, 0)
        funcgroup_feature_ds = RightPadDataset2D0(funcgroup_feature_ds, pad_idx=0)
        
        # === Anchor Conditioning ===
        anchor_atom_idx = KeyDataset(dataset, "anchor_atom_index")
        anchor_atom_idx = ToTorchDataset(anchor_atom_idx, 'long')
        anchor_atom_idx = ShiftDataset(anchor_atom_idx, 1) # Shift +1 to account for BOS
        anchor_atom_idx = Ensure1DDataset(anchor_atom_idx)
        anchor_atom_idx = RightPadDataset(anchor_atom_idx, pad_idx=0)
        
        anchor_fg_idx = KeyDataset(dataset, "anchor_fg_index")
        anchor_fg_idx = ToTorchDataset(anchor_fg_idx, 'long')
        anchor_fg_idx = ShiftDataset(anchor_fg_idx, 1) # Shift +1 to account for BOS
        anchor_fg_idx = Ensure1DDataset(anchor_fg_idx)
        anchor_fg_idx = RightPadDataset(anchor_fg_idx, pad_idx=0)
        
        # Candidate Mask
        candidate_mask = KeyDataset(dataset, "next_donor_candidate_token_id")
        candidate_mask = TokenListToMaskDataset(
            candidate_mask, self.next_token_vocab_size,
            valid_val=0.0, invalid_val=-float('inf')
        )
        candidate_mask = RightPadDataset(candidate_mask, pad_idx=0)
        
        # NOTE: target_spectrum is present in data but EXCLUDED from net_input in MolInfer.py _load_dataset_batch
        # We strictly follow the reference implementation here.
                
        net_input = {
            'src_tokens': RightPadDataset(src_tokens, pad_idx=self.atom_dict.pad()),
            'src_coord': RightPadDataset2D0(src_coord, pad_idx=0),
            'src_distance': src_distance, 
            'src_edge_type': src_edge_type,
            'atom_feature': atom_feature, 
            
            'cg_tokens': RightPadDataset(cg_tokens_ds, pad_idx=self.fung_dict.pad()),
            'cg_coord': RightPadDataset2D0(cg_coord, pad_idx=0),
            'cg_distance': cg_distance,
            'cg_edge_type': cg_edge_type_ds,
            'funcgroup_feature': funcgroup_feature_ds,
            
            'anchor_atom_index': anchor_atom_idx,
            'anchor_fg_index': anchor_fg_idx,
            'candidate_mask': candidate_mask,
        }
        
        return NestedDictionaryDataset({"net_input": net_input})

    def predict_batch(self, data_list: List[Dict[str, Any]], batch_size: int = 8, top_k: int = 10) -> List[Dict]:
        """
        Runs inference on a batch of raw data using the injected model.
        """
        if not data_list:
            return []
            
        dataset = self._load_dataset_batch(data_list)
        
        all_probs = []
        num_samples = len(dataset)
        indexes = list(range(num_samples))
        
        # Device handling
        try:
            device = next(self.model.parameters()).device
        except StopIteration:
            device = torch.device('cpu')

        with torch.no_grad():
            for i in range(0, num_samples, batch_size):
                batch_indexes = indexes[i : min(i + batch_size, num_samples)]
                
                # Collate
                samples = [dataset[idx] for idx in batch_indexes]
                if not samples:
                    continue
                batch = dataset.collater(samples)
                
                # Move to GPU
                batch = utils.move_to_cuda(batch) if device.type == 'cuda' else batch
                
                # Forward Pass
                # Standard Unimol/Unicore models often return (logits, other_info)
                # We expect the model to handle 'net_input' structure
                output = self.model(**batch['net_input'])
                
                stop_logits = None
                if isinstance(output, tuple):
                    logits = output[0]
                    if len(output) >= 2:
                        stop_logits = output[1]
                else:
                    logits = output
                
                
                probs = torch.softmax(logits, dim=-1)
                if stop_logits is not None:
                    stop_probs = torch.sigmoid(stop_logits)
                else:
                    stop_probs = None

                # Always return full distribution for downstream logic
                probs_np = probs.cpu().numpy()

                # Optional Top-K (only if top_k > 0)
                do_topk = top_k is not None and top_k > 0
                if do_topk:
                    k = min(top_k, probs.size(-1))
                    topk_probs, topk_indices = torch.topk(probs, k=k, dim=-1)
                    topk_probs = topk_probs.cpu().numpy()
                    topk_indices = topk_indices.cpu().numpy()

                # Convert to List of Dicts
                for b_i in range(len(batch_indexes)):
                    res = {
                        "token_probs": probs_np[b_i]
                    }
                    if stop_probs is not None:
                        res["stop_prob"] = float(stop_probs[b_i].item())
                        res["stop_logit"] = float(stop_logits[b_i].item())
                    if do_topk:
                        res.update({
                            "top_k_tokens": topk_indices[b_i].astype(int),
                            "top_k_probs": topk_probs[b_i].astype(float),
                        })
                    all_probs.append(res)
                    
        return all_probs



class DummyPropertyPredictor:
    """
    Dummy predictor to allow the pipeline to complete without a real property model.
    Returns random/placeholder values for spectrum and properties.
    """
    def __init__(self, use_cuda=False, interpolate_points: Optional[int] = 181, spectrum_min: Optional[float] = None, spectrum_max: Optional[float] = None):
        self.use_cuda = use_cuda
        self.interpolate_points = 181 if interpolate_points is None else int(interpolate_points)
        self.spectrum_min = None if spectrum_min is None else float(spectrum_min)
        self.spectrum_max = None if spectrum_max is None else float(spectrum_max)

    def predict(self, coords: List[np.ndarray], species: List[List[str]], batch_size: int = 8) -> List[Dict]:
        """
        Mimics MolInfer.Property_Predictor.predict output format.
        """
        results = []
        # Simulate an x-axis for spectrum.
        
        for c, s in zip(coords, species):
            # Random gaussian-like or just random noise for now
            dummy_spectrum = np.random.rand(self.interpolate_points).astype(np.float32)
            
            # Dummy scalar properties (e.g. gap, homo, lumo...)
            # Assuming the workflow expects a list/array of properties.
            dummy_props = np.random.rand(5).astype(np.float32)
            
            results.append({
                'predictions': dummy_spectrum,
                'coords': c,
                'species': s,
                'properties': dummy_props,
            })
        return results


class IntegratedMolGrower(BaseMolGrower):
    """
    Subclass of Mol_Grower to inject in-memory models and support parallel growth.
    """
    def __init__(self, 
                 ar_model: nn.Module, 
                 task_dict: Dictionary, 
                 task_cg_dict: Dictionary, 
                 args: Any,
                 token_pth: str,
                 spectrum_y: List[float],
                 properties: List[float],
                 n_samples: int = 256,
                 num_workers: int = 4,
                 **kwargs):
        if Init_traj is None or Mol_Grower is None:
            raise RuntimeError(
                "MolTraj/MolInfer import failed. Please ensure RDKit and required dependencies "
                "are installed, and that unimol_generation.moiety_language is importable. "
                f"Original error: {_import_error}"
            )
        
        # Explicitly initialize Init_traj (Grandparent) to load token library and init trajectories
        # Copied from Mol_Grower.__init__ logic relative to Init_traj
        _call_init_traj_compat(
            self,
            token_pth=token_pth,
            spectrum_y=spectrum_y,
            properties=properties,
            n_samples=n_samples,
            defer_init_sample=True,
        )

        # Keep task args for runtime policy switches (stop-action related flags).
        self.args = args
        if int(getattr(self.args, "spectral_dim", 0)) != 0:
            raise ValueError(
                "Strict stop-flow requires --spectral-dim 0. "
                "Current run enables spectrum conditioning injection, which is disabled by design."
            )

        # Setup Predictors using injected models
        self.ar_model = DependencyInjectedTokenPredictor(
            model=ar_model,
            task_dict=task_dict,
            task_cg_dict=task_cg_dict,
            args=args
        )
        
        # Property Predictor (external single-stream spectrum/property)
        property_model_path = getattr(args, "property_model_path", None)
        property_dict_path = getattr(args, "property_dict_path", None)
        property_use_fp16 = getattr(args, "property_use_fp16", False)
        property_spectrum_min = getattr(args, "property_spectrum_min", None)
        property_spectrum_max = getattr(args, "property_spectrum_max", None)
        property_spectrum_points = getattr(args, "property_spectrum_points", None)
        property_spectrum_min = None if property_spectrum_min is None else float(property_spectrum_min)
        property_spectrum_max = None if property_spectrum_max is None else float(property_spectrum_max)
        property_spectrum_points = None if property_spectrum_points is None else int(property_spectrum_points)
        if property_model_path and os.path.exists(property_model_path):
            try:
                from unimol_generation.moiety_language import MolInfer as MI
                property_dictionary = None
                if property_dict_path:
                    property_dictionary = Dictionary.load(property_dict_path)

                self.property_predictor = MI.Property_Predictor(
                    model_pth=property_model_path,
                    use_cuda=torch.cuda.is_available(),
                    use_fp16=property_use_fp16,
                    dictionary=property_dictionary,
                    dict_path=property_dict_path,
                    spectrum_min=property_spectrum_min,
                    spectrum_max=property_spectrum_max,
                    interpolate_points=property_spectrum_points,
                )
                print(f"[PropertyPredictor] external single-stream loaded: {property_model_path}")
            except Exception as e:
                print(f"Warning: Failed to init property predictor: {e}. Using dummy predictor.")
                self.property_predictor = DummyPropertyPredictor(
                    spectrum_min=property_spectrum_min,
                    spectrum_max=property_spectrum_max,
                    interpolate_points=property_spectrum_points,
                )
        else:
            self.property_predictor = DummyPropertyPredictor(
                spectrum_min=property_spectrum_min,
                spectrum_max=property_spectrum_max,
                interpolate_points=property_spectrum_points,
            )
            print("[PropertyPredictor] using DummyPropertyPredictor (no valid model path)")

        self.property_batch_size = getattr(args, "property_batch_size", 16)

        # Reward configuration
        reward_spectrum_min = getattr(args, "reward_spectrum_min", None)
        reward_spectrum_max = getattr(args, "reward_spectrum_max", None)
        if reward_spectrum_min is None:
            reward_spectrum_min = getattr(self.property_predictor, "spectrum_min", None)
        if reward_spectrum_max is None:
            reward_spectrum_max = getattr(self.property_predictor, "spectrum_max", None)

        self.reward_config = build_reward_config(
            mode=getattr(args, "reward_mode", "absorption_weighted"),
            temp=float(getattr(args, "reward_temp", 0.1)),
            peak_target=getattr(args, "reward_peak_target", None),
            fwhm_target=getattr(args, "reward_fwhm_target", 0.1),
            target_intensity=getattr(args, "reward_target_intensity", 2.2e5),
            centroid_window=float(getattr(args, "reward_centroid_window", 0.5)),
            peak_kernel=getattr(args, "reward_peak_kernel", "gaussian"),
            peak_sigma=float(getattr(args, "reward_peak_sigma", 0.2)),
            weights=getattr(args, "reward_weights", "0.35,0.65"),
            spectrum_min=None if reward_spectrum_min is None else float(reward_spectrum_min),
            spectrum_max=None if reward_spectrum_max is None else float(reward_spectrum_max),
        )
        reward_mode = str(getattr(self.reward_config, "mode", ""))
        reward_temp = float(getattr(self.reward_config, "temp", 0.1))
        print(f"{_rank_prefix('RewardCfg')} mode={reward_mode}, temp={reward_temp}")
        if reward_mode == "first_peak_fwhm":
            fwhm_target = float(getattr(self.reward_config, "fwhm_target", 0.0))
            spectrum_min_cfg = float(getattr(self.reward_config, "spectrum_min", 0.0))
            spectrum_max_cfg = float(getattr(self.reward_config, "spectrum_max", 0.0))
            print(
                f"{_rank_prefix('RewardCfg')} first_peak_fwhm target_hwhm_ev={fwhm_target}, "
                f"spectrum_range_ev=[{spectrum_min_cfg}, {spectrum_max_cfg}]"
            )
            if fwhm_target < 1.0:
                print(
                    f"{_rank_prefix('RewardCfg')} WARNING: target_hwhm_ev={fwhm_target} is very small."
                )
        
        # Parallelism Setup
        self.num_workers = num_workers
        self.token_pth = token_pth
        self.spectrum_y = spectrum_y
        self.properties = properties
        self.pool = None
        self.last_reward_values: List[float] = []
        self.last_reward_summary: Optional[Dict[str, float]] = None
        
        # Initialize pool
        try:
            ctx = mp.get_context('spawn')
            self.pool = ctx.Pool(
                processes=self.num_workers,
                initializer=_init_worker_process,
                initargs=(self.token_pth, self.spectrum_y, self.properties)
            )
        except Exception as e:
            print(f"Warning: Failed to initialize multiprocessing pool: {e}. Falling back to serial execution.")
            self.pool = None

    def __del__(self):
        if hasattr(self, 'pool') and self.pool:
            self.pool.close()
            self.pool.join()

    def _Grow_trajectory_with_token(self, traj: List[Dict]) -> List[Dict]:
        """
        Parallelized version of the growth step.
        """
        if not traj:
            return []
        
        if self.pool is None:
            # Fallback to parent serial implementation
            return super()._Grow_trajectory_with_token(traj)
            
        # Split trajectory list into chunks
        chunk_size = max(1, (len(traj) + self.num_workers - 1) // self.num_workers)
        chunks = [traj[i:i + chunk_size] for i in range(0, len(traj), chunk_size)]
        
        # Map to workers
        # Note: We must ensure chunks are picklable. List of dicts should be fine.
        results = self.pool.map(_run_growth_on_chunk, chunks)
        
        # Flatten results
        new_traj = []
        for res in results:
            new_traj.extend(res)
            
        return new_traj

    def _convert_to_light_state_step(self, step: Dict) -> Dict:
        """
        Override to keep pf/pb as float as requested.
        """
        next_token_id = step.get('next_token_id', None)
        # Use ignore index for terminated or missing target
        if step.get('terminated', False) or next_token_id is None:
            target_token_id = -100
        else:
            target_token_id = int(next_token_id)

        raw_action_type = step.get('action_type', None)
        if raw_action_type is None:
            action_type = 1 if step.get('terminated', False) else 0
        elif isinstance(raw_action_type, str):
            action_type = 1 if raw_action_type.lower() == 'stop' else 0
        else:
            action_type = int(raw_action_type)

        light_step = {
            'num_atoms': len(step['atoms']),
            'num_cg': len(step['cg_tokens']),

            'coordinates': step['coordinates'],
            'atom_feature': step['atom_feature'],
            'cg_coordinates': step['cg_coordinates'],
            'funcgroup_feature': step['funcgroup_feature'],

            'anchor_atom_index': step['anchor_atom_index'],
            'anchor_fg_index': step['anchor_fg_index'],
            
            'target_token_id': target_token_id,
            'action_type': action_type,
            'next_donor_candidate_token_id': step.get('next_donor_candidate_token_ids', []) if not step.get('terminated', False) else [],

            'pf': step.get('pf', 1.0),
            'pf_group': step.get('pf_group', step.get('pf', 1.0)),
            'pb': step.get('pb', 1.0),

            'step_rewards': step.get('reward', 0.0)
        }
        if 'terminated_reason' in step:
            light_step['terminated_reason'] = str(step.get('terminated_reason'))
        if 'curr_smiles' in step:
            light_step['curr_smiles'] = step['curr_smiles']
        return light_step

    def _sample_continue_action(self, state: Dict, anchor_preds: List[Dict], stop_prob: float):
        valid_groups = []

        ring_required = state.get('docking_type_k_plus_1') in (1, 4)
        candidates_all = state.get('next_donor_candidate_token_ids', [])

        for anchor_idx, anchor_pred in enumerate(anchor_preds):
            token_probs = np.asarray(anchor_pred.get('token_probs', []), dtype=np.float64)
            if token_probs.size == 0:
                continue
            if anchor_idx >= len(candidates_all):
                continue
            candidates = [int(t) for t in candidates_all[anchor_idx] if 0 <= int(t) < token_probs.size]
            if not candidates:
                continue

            if ring_required:
                ring_candidates = [t for t in candidates if self.full_token_library[t]['is_ring']]
                if ring_candidates:
                    candidates = ring_candidates

            cond_probs = np.asarray([float(token_probs[token_id]) for token_id in candidates], dtype=np.float64)
            cond_probs = np.clip(cond_probs, a_min=0.0, a_max=None)
            cond_sum = float(np.sum(cond_probs))
            if cond_sum <= 0.0:
                continue
            cond_probs = cond_probs / cond_sum
            valid_groups.append((anchor_idx, candidates, cond_probs))

        if not valid_groups:
            return None

        group_count = len(valid_groups)
        group_choice_idx = int(np.random.choice(group_count))
        anchor_id, group_candidates, group_cond_probs = valid_groups[group_choice_idx]
        token_choice_idx = int(np.random.choice(len(group_candidates), p=group_cond_probs))
        token_id = int(group_candidates[token_choice_idx])
        p_group = 1.0 / float(group_count)
        p_token_cond = float(group_cond_probs[token_choice_idx])
        p_continue_action = p_group * p_token_cond
        p_forward = max((1.0 - float(stop_prob)) * p_continue_action, 1e-12)
        return anchor_id, token_id, p_forward, p_group

    def _apply_continue_choice(self, traj: List[Dict], anchor_id: int, token_id: int, pf_group: float, pb: float) -> List[Dict]:
        state = traj[-1]
        state.update({
            # Keep pf semantics as inverse number of valid anchor groups.
            'pf': float(pf_group),
            'pf_group': float(pf_group),
            'pb': float(pb),
            'anchor_atom_index': state['anchor_atom_index'][anchor_id],
            'anchor_fg_index': state['anchor_fg_index'][anchor_id],
            'acceptor_anchor_fp': state['acceptor_anchor_fp'][anchor_id],
            'acceptor_cg_anchors': state['acceptor_cg_anchors'][anchor_id],
            'next_donor_candidate_token_ids': state['next_donor_candidate_token_ids'][anchor_id],
            'next_token_id': int(token_id),
            'action_type': 'continue',
            'terminated': False,
        })
        return traj

    def _compute_reward(
        self,
        pred_spectrum: np.ndarray,
        predicted_properties=None,
    ) -> float:
        return compute_reward(
            pred_spectrum=pred_spectrum,
            target_spectrum=None,
            predicted_properties=predicted_properties,
            config=self.reward_config,
        )

    def _convert_to_light_state(self, traj: List[Dict]) -> Dict:
        """
        Convert full trajectory to light state.
        Override to ensure usage of our custom _convert_to_light_state_step
        """
        light = {
            'atoms': traj[-1]['atoms'],
            'cg_tokens': traj[-1]['cg_tokens'],
            'cg_edge': traj[-1]['cg_edge_type'], 
            # 'target_properties': traj[0]['target_properties'], # properties might be missing in some paths
            'steps': [self._convert_to_light_state_step(step) for step in traj[1:]],
            'final_smiles': traj[-1].get('curr_smiles'),
            'final_state_reason': _final_state_reason(traj),
            'terminated_reason': _final_state_reason(traj),
            'final_terminated': bool(traj[-1].get('terminated', False)),
        }
        if 'final_predicted_spectrum' in traj[0]:
            light['final_predicted_spectrum'] = traj[0]['final_predicted_spectrum']
        if 'predicted_spectrum' in traj[0]:
            light['predicted_spectrum'] = traj[0]['predicted_spectrum']
        if 'predicted_properties' in traj[0]:
            light['predicted_properties'] = traj[0]['predicted_properties']
        if 'reward' in traj[-1]:
            light['final_reward'] = float(traj[-1]['reward'])
        if 'computed_hwhm_ev' in traj[0]:
            light['computed_hwhm_ev'] = traj[0]['computed_hwhm_ev']
        if 'computed_hwhm_nm' in traj[0]:
            light['computed_hwhm_nm'] = traj[0]['computed_hwhm_nm']
        if 'computed_reward' in traj[0]:
            light['computed_reward'] = traj[0]['computed_reward']
        return light

    def _set_sampling_seed(self, epoch: int = 0):
        """
        Use rank-offset seeds to prevent identical sampling trajectories across GPUs.
        """
        base_seed = int(getattr(self.args, "seed", 1))
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        # Include epoch so each epoch has a distinct random stream per rank.
        mixed_seed = int(base_seed + rank * 100003 + int(epoch) * 1000003)

        np.random.seed(mixed_seed)
        random.seed(mixed_seed)
        torch.manual_seed(mixed_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(mixed_seed)

    def generate_batch(self, max_steps: int = 10, batch_size: int = 8, top_k: int = 10, min_steps_to_save: int = 1, epoch: int = 0):
        """
        Runs the generation loop (mimicking Traj_Growth_Flow) but returns the data 
        instead of saving to disk.
        """
        self._set_sampling_seed(epoch=epoch)

        # Resample initial trajectories
        # self.intermediate_trajs is List[List[Dict]] (List of Trajectories)
        self.last_reward_values = []
        self.last_reward_summary = None
        self.intermediate_trajs = self._Sample_initial_traj(self.spectrum_y, self.properties)
        # noisy per-trajectory/step prints removed for large-scale runs

        # Keep terminated trajectories instead of dropping them
        finished_trajs = []
        
        # 0. Filter invalid anchors from initial trajectories (Ensure consistency before loop)
        # Diagnostic: count empty candidate lists at step 0 (before filtering)
        empty_cands = 0
        for traj in self.intermediate_trajs:
            if not traj:
                continue
            last = traj[-1]
            cands = last.get('next_donor_candidate_token_ids', [])
            if isinstance(cands, list) and len(cands) > 0:
                if all(isinstance(x, list) and len(x) == 0 for x in cands):
                    empty_cands += 1
            elif cands == []:
                empty_cands += 1
        # no per-trajectory logs

        self.intermediate_trajs = [self._Filt_invalid_anchor_candidates(traj) for traj in self.intermediate_trajs]
        terminated_after_filter = [traj for traj in self.intermediate_trajs if traj and traj[-1].get('terminated', False)]
        # no per-trajectory logs
        if terminated_after_filter:
            finished_trajs.extend(terminated_after_filter)
        self.intermediate_trajs = [traj for traj in self.intermediate_trajs if traj and not traj[-1].get('terminated', False)]

        for i in range(max_steps):
            step_reason_counts = defaultdict(int)
            if not self.intermediate_trajs:
                # No trajectories to continue, but still sync per-step across ranks.
                reason_str = "none"
                if torch.distributed.is_initialized():
                    rank = torch.distributed.get_rank()
                    print(f"[Sampling][rank {rank}] step {i+1}: remaining trajectories = 0; terminated reasons = {reason_str}")
                    # REMOVED: torch.distributed.barrier()
                else:
                    print(f"[Sampling] step {i+1}: remaining trajectories = 0; terminated reasons = {reason_str}")
                continue

            # 1. Filter invalid anchors (optional but aligns with MolTraj flow)
            self.intermediate_trajs = [self._Filt_invalid_anchor_candidates(traj) for traj in self.intermediate_trajs]

            # 2. Separate terminated vs continuing
            terminated_trajs = [traj for traj in self.intermediate_trajs if traj and traj[-1].get('terminated', False)]
            continuing_trajs = [traj for traj in self.intermediate_trajs if traj and not traj[-1].get('terminated', False)]
            for traj in terminated_trajs:
                reason = _normalize_terminated_reason(traj)
                step_reason_counts[reason] += 1
            # no per-step logs
            if terminated_trajs:
                finished_trajs.extend(terminated_trajs)

            if not continuing_trajs:
                self.intermediate_trajs = []
                reason_str = _format_reason_counts(step_reason_counts)
                if torch.distributed.is_initialized():
                    rank = torch.distributed.get_rank()
                    print(f"[Sampling][rank {rank}] step {i+1}: remaining trajectories = 0; terminated reasons = {reason_str}")
                    # REMOVED: torch.distributed.barrier()
                else:
                    print(f"[Sampling] step {i+1}: remaining trajectories = 0; terminated reasons = {reason_str}")
                continue

            self.intermediate_trajs = continuing_trajs

            # 3. Current states
            current_states = [traj[-1] for traj in self.intermediate_trajs]
            intermediate_trajs_expanded, _ = self._expand_multi_anchor_to_single(current_states)

            # 4. Predict (GPU)
            if not intermediate_trajs_expanded:
                self.intermediate_trajs = []
                reason_str = _format_reason_counts(step_reason_counts)
                if torch.distributed.is_initialized():
                    rank = torch.distributed.get_rank()
                    print(f"[Sampling][rank {rank}] step {i+1}: remaining trajectories = 0; terminated reasons = {reason_str}")
                    # REMOVED: torch.distributed.barrier()
                else:
                    print(f"[Sampling] step {i+1}: remaining trajectories = 0; terminated reasons = {reason_str}")
                continue

            token_probs = self._Compute_token_prob(current_states, batch_size, top_k)

            # 5. Stop/continue decision then action sampling for continue
            args_obj = getattr(self, 'args', None)
            enable_stop_action = bool(getattr(args_obj, 'enable_stop_action', False))
            min_stop_steps = int(getattr(args_obj, 'min_stop_steps', min_steps_to_save))
            stop_greedy = bool(getattr(args_obj, 'stop_greedy', False))

            grow_queue = []
            for traj, state, anchor_preds in zip(self.intermediate_trajs, current_states, token_probs):
                step_count = max(0, len(traj) - 1)
                force_stop = (i + 1) >= max_steps
                allow_stop = enable_stop_action and step_count >= min_stop_steps
                stop_prob = float(anchor_preds[0].get('stop_prob', 0.0)) if anchor_preds else 0.0

                if force_stop:
                    do_stop = True
                    stop_pf = 1.0
                    stop_reason = 'forced_max_steps'
                elif allow_stop:
                    do_stop = (stop_prob >= 0.5) if stop_greedy else (np.random.rand() < stop_prob)
                    stop_pf = max(stop_prob, 1e-12)
                    stop_reason = 'learned_stop'
                else:
                    do_stop = False
                    stop_pf = 0.0
                    stop_reason = 'learned_stop'

                if do_stop:
                    state.update({
                        'terminated': True,
                        'terminated_reason': stop_reason,
                        'action_type': 'stop',
                        'next_token_id': None,
                        'pf': 1.0,
                        'pf_group': 1.0,
                        'pb': 1.0,
                    })
                    finished_trajs.append(traj)
                    step_reason_counts[stop_reason] += 1
                    continue

                action = self._sample_continue_action(state, anchor_preds, stop_prob if allow_stop else 0.0)
                if action is None:
                    state.update({'terminated': True, 'terminated_reason': 'no_candidate', 'action_type': 'stop', 'pf': 1.0, 'pf_group': 1.0, 'pb': 1.0})
                    finished_trajs.append(traj)
                    step_reason_counts['no_candidate'] += 1
                    continue

                anchor_id, token_id, _, pf_group = action
                pb = float(self._Compute_pb(state))
                self._apply_continue_choice(traj, anchor_id, token_id, pf_group, pb)
                grow_queue.append(traj)

            self.intermediate_trajs = grow_queue

            # 6. Grow (Parallel CPU)
            self.intermediate_trajs = self._Grow_trajectory_with_token(self.intermediate_trajs)

            # Count newly terminated trajectories in this step (e.g., invalid_3d)
            newly_terminated = [traj for traj in self.intermediate_trajs if traj[-1].get('terminated', False)]
            if newly_terminated:
                finished_trajs.extend(newly_terminated)
                for traj in newly_terminated:
                    reason = _normalize_terminated_reason(traj)
                    step_reason_counts[reason] += 1
                self.intermediate_trajs = [traj for traj in self.intermediate_trajs if not traj[-1].get('terminated', False)]

            # Step-level synchronization (after growth + next-token inference)
            if torch.distributed.is_initialized():
                rank = torch.distributed.get_rank()
                reason_str = _format_reason_counts(step_reason_counts)
                print(f"[Sampling][rank {rank}] step {i+1}: remaining trajectories = {len(self.intermediate_trajs)}; terminated reasons = {reason_str}")
                # REMOVED: torch.distributed.barrier()
            else:
                reason_str = _format_reason_counts(step_reason_counts)
                print(f"[Sampling] step {i+1}: remaining trajectories = {len(self.intermediate_trajs)}; terminated reasons = {reason_str}")

        
        # Finalize
        # Note: _Compute_final_properties usually expects List[List[Dict]]?
        # MolTraj.py doesn't show _Compute_final_properties in the snippet I read.
        # But assuming it works on self.intermediate_trajs
        # self._Compute_final_properties() 
        
        # Convert to Light State (save only acceptable terminated trajectories)
        saved_trajs = []
        dropped_short = 0
        dropped_reason = defaultdict(int)

        all_trajs = finished_trajs + self.intermediate_trajs
        for traj in all_trajs:
            if not traj:
                continue
            steps = max(0, len(traj) - 1)
            terminated = traj[-1].get('terminated', False)
            reason = _normalize_terminated_reason(traj)
            if terminated:
                if reason in ('no_candidate', 'no_anchor', 'learned_stop', 'forced_max_steps'):
                    if steps < min_steps_to_save:
                        dropped_short += 1
                        continue
                else:
                    dropped_reason[reason] += 1
                    continue
            saved_trajs.append(traj)

        # Report termination reasons (helps diagnose no-anchor vs invalid-3d, etc.)
        if dropped_reason:
            print(_rank_prefix("Sampling") + " terminated reasons summary: " + _format_reason_counts(dropped_reason))

        # Property prediction on final states (batch)
        if saved_trajs and not isinstance(self.property_predictor, DummyPropertyPredictor):
            final_states = [traj[-1] for traj in saved_trajs]
            data_list = []
            reward_values = []
            for state in final_states:
                data_list.append({
                    'atoms': state['atoms'],
                    'coordinates': state['coordinates'],
                    'atom_feature': state.get('atom_feature', None),
                    'bonds': state.get('bonds', []),
                    'cg_tokens': state['cg_tokens'],
                    'cg_coordinates': state['cg_coordinates'],
                    'cg_edge_type': state.get('cg_edge_type', []),
                    'funcgroup_feature': state['funcgroup_feature'],
                })
            try:
                preds = self.property_predictor.predict_batch(
                    data_list, batch_size=self.property_batch_size
                )
                print(f"{_rank_prefix('Reward')} computing rewards for {len(preds)} final states")
                for traj, pred in zip(saved_trajs, preds):
                    predicted_spectrum = pred.get('predictions')
                    computed_hwhm_ev = None
                    if predicted_spectrum is not None:
                        predicted_spectrum = np.asarray(predicted_spectrum, dtype=np.float32)
                        traj[0]['final_predicted_spectrum'] = predicted_spectrum
                        traj[0]['predicted_spectrum'] = predicted_spectrum
                        computed_hwhm_ev = compute_main_peak_hwhm_ev(
                            predicted_spectrum,
                            spectrum_min=float(getattr(self.reward_config, 'spectrum_min', 1.5)),
                            spectrum_max=float(getattr(self.reward_config, 'spectrum_max', 10.0)),
                        )
                    traj[0]['predicted_properties'] = pred.get('properties')
                    traj[0]['computed_hwhm_ev'] = computed_hwhm_ev
                    traj[0]['computed_hwhm_nm'] = computed_hwhm_ev
                    if str(getattr(self.reward_config, 'mode', '')) == 'first_peak_fwhm':
                        reward = compute_first_peak_hwhm_reward_from_value(
                            hwhm_ev=computed_hwhm_ev,
                            target_hwhm_ev=float(getattr(self.reward_config, 'fwhm_target', 0.1)),
                            temp=float(getattr(self.reward_config, 'temp', 0.6)),
                        )
                    else:
                        reward = self._compute_reward(
                            predicted_spectrum,
                            predicted_properties=pred.get('properties'),
                        )
                    traj[-1]['reward'] = reward
                    traj[0]['computed_reward'] = float(reward)
                    reward_values.append(float(reward))
                self.last_reward_values = reward_values
                self.last_reward_summary = _summarize_reward_values(reward_values)
                if self.last_reward_summary is not None:
                    summary = self.last_reward_summary
                    print(
                        f"{_rank_prefix('Reward')} local summary: "
                        f"count={int(summary['count'])}, "
                        f"mean={summary['mean']:.4f}, "
                        f"median={summary['median']:.4f}, "
                        f"top1={summary['top1']:.4f}, "
                        f"top10_mean={summary['top10_mean']:.4f}"
                    )
            except Exception as e:
                print(f"{_rank_prefix('Reward')} property prediction failed: {e}")
        elif saved_trajs:
            print(f"{_rank_prefix('Reward')} skipped: DummyPropertyPredictor in use")

        final_batch = []
        for traj in saved_trajs:
            light = self._convert_to_light_state(traj)
            final_batch.append(light)

        return final_batch

 


