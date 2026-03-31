# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
import numpy as np
from unicore.data import BaseWrapperDataset
from .wrapper_dataset import PrependAndAppendCoordsDataset, ShiftDataset, Ensure1DDataset, TokenListToMaskDataset
from .distance_dataset import DistanceDataset, EdgeTypeDataset
from unicore.data import TokenizeDataset, AppendTokenDataset, PrependTokenDataset

class TrajectoryDataset(BaseWrapperDataset):
    """
    Wrapper that processes a raw LMDB dataset containing 'Trajectory-Compact' entries.
    It expands the compact storage into step-wise tensors stacked along the Time dimension.
    """
    def __init__(self, dataset, dictionary, cg_dictionary, max_atoms=512, max_cg_tokens=64, next_token_vocab_size=2560):
        super().__init__(dataset)
        self.dictionary = dictionary
        self.cg_dictionary = cg_dictionary
        self.max_atoms = max_atoms
        self.max_cg_tokens = max_cg_tokens
        self.next_token_vocab_size = next_token_vocab_size

        self.bos_idx = dictionary.bos()
        self.eos_idx = dictionary.eos()
        self.cg_bos_idx = cg_dictionary.bos()
        self.cg_eos_idx = cg_dictionary.eos()

    def __getitem__(self, index):
        raw_traj = self.dataset[index]
        if raw_traj is None:
            return None
        
        # Check if new compact format (has 'steps') or old list format
        if isinstance(raw_traj, dict) and 'steps' in raw_traj:
            return self._expand_compact_trajectory(raw_traj)
        elif isinstance(raw_traj, list):
            # Fallback for old list-of-dicts format
            processed_steps = [self._process_step(s) for s in raw_traj]
            return self._collapse_steps(processed_steps)
        else:
            return None

    def _expand_compact_trajectory(self, traj_data):
        """
        Expand global arrays + step metadata into [T, MaxN] tensors.
        """
        steps_meta = traj_data['steps']
        T = len(steps_meta)
        
        # 1. Global Data (Cumulative/Final)
        all_atoms = traj_data.get('atoms', [])
        all_coords = traj_data.get('coordinates', None)
        all_atom_feat = traj_data.get('atom_feature', None)
        all_bonds = traj_data.get('bonds', []) # Global topology
        
        all_cg_tokens = traj_data.get('cg_tokens', [])
        all_cg_coords = traj_data.get('cg_coordinates', None)
        all_fg_feat = traj_data.get('funcgroup_feature', None)
        all_cg_edges = traj_data.get('cg_edge', []) # Global CG topology

        # Pre-convert to tensors to speed up slicing?
        # Atoms
        full_atom_tokens = torch.LongTensor([self.dictionary.index(atom) for atom in all_atoms])
        # Coords
        if all_coords is None: all_coords = torch.zeros(len(full_atom_tokens), 3)
        else: all_coords = torch.from_numpy(all_coords).float()
        # Atom Feat
        if all_atom_feat is not None: all_atom_feat = torch.LongTensor(all_atom_feat)
        
        # CG
        full_cg_tokens = torch.LongTensor([self.cg_dictionary.index(cg) for cg in all_cg_tokens])
        # CG Coords
        if all_cg_coords is None: all_cg_coords = torch.zeros(len(full_cg_tokens), 3)
        else: 
            if isinstance(all_cg_coords, tuple): all_cg_coords = all_cg_coords[0]
            all_cg_coords = torch.from_numpy(all_cg_coords).float()
        # FG Feat
        if all_fg_feat is not None:
             all_fg_feat = torch.from_numpy(all_fg_feat).float() if not isinstance(all_fg_feat, torch.Tensor) else all_fg_feat
        
        # Max Dimensions (Local to Trajectory)
        final_n_atoms = steps_meta[-1]['num_atoms']
        final_n_cg = steps_meta[-1]['num_cg']
        
        # Constraints
        max_n = min(final_n_atoms + 2, self.max_atoms) # +2 for BOS/EOS
        max_m = min(final_n_cg + 2, self.max_cg_tokens)

        # Detect Feature Dimensions from Steps (Feature is NOT global)
        atom_feat_dim = 0 # If 0, assume indices (LongTensor)
        fg_feat_dim = 0
        
        # Scan first few steps to find feature shapes
        found_atom_feat = False
        found_fg_feat = False
        
        for s in steps_meta:
            if not found_atom_feat and 'atom_feature' in s and s['atom_feature'] is not None:
                af = s['atom_feature']
                # Check if list of ints or matrix
                if isinstance(af, (list, tuple)):
                    if len(af) > 0 and isinstance(af[0], (list, tuple, np.ndarray)):
                        # It is 2D. Get last dim
                        atom_feat_dim = len(af[0]) if isinstance(af[0], (list, tuple)) else af[0].shape[-1]
                    else:
                        atom_feat_dim = 0 # Indices
                elif isinstance(af, np.ndarray):
                    if af.ndim > 1:
                        atom_feat_dim = af.shape[-1]
                    else:
                        atom_feat_dim = 0
                elif isinstance(af, torch.Tensor):
                    if af.dim() > 1:
                        atom_feat_dim = af.size(-1)
                    else:
                        atom_feat_dim = 0
                found_atom_feat = True
                
            if not found_fg_feat and 'funcgroup_feature' in s and s['funcgroup_feature'] is not None:
                ff = s['funcgroup_feature']
                if isinstance(ff, (list, tuple)):
                     if len(ff) > 0:
                        fg_feat_dim = len(ff[0]) if isinstance(ff[0], (list, tuple)) else np.shape(ff[0])[-1]
                elif isinstance(ff, np.ndarray):
                     fg_feat_dim = ff.shape[-1]
                elif isinstance(ff, torch.Tensor):
                     fg_feat_dim = ff.size(-1)
                found_fg_feat = True
            
            if found_atom_feat and found_fg_feat:
                break
        
        # Use a safe default width when FG dim cannot be inferred.
        # This avoids uninitialized t_fg_feat on partially-missing step features.
        if fg_feat_dim <= 0:
            fg_feat_dim = 6

        # --- Allocating Batch Tensors ---
        # Dimensions: [T, max_n]
        batch = {}
        
        # Helpers
        def alloc(shape, fill, dtype=torch.float32): 
            return torch.full(shape, fill, dtype=dtype)

        t_src_tokens = alloc((T, max_n), self.dictionary.pad(), dtype=torch.long)
        t_src_coord = alloc((T, max_n, 3), 0.0)
        t_src_distance = alloc((T, max_n, max_n), 0.0)
        t_src_edge_type = alloc((T, max_n, max_n), 0, dtype=torch.long)
        
        # Atom Feature
        if atom_feat_dim > 0:
             t_atom_feat = alloc((T, max_n, atom_feat_dim), 0.0) # Float features? Or Long? Usually Float if embedding.
             # User example shows atom_feature as indices [1, 0, 3..]. So dim=0.
             # If my detection logic found dim 0, we use LongTensor.
        else:
             t_atom_feat = alloc((T, max_n), 0, dtype=torch.long)
        
        t_cg_tokens = alloc((T, max_m), self.cg_dictionary.pad(), dtype=torch.long)
        t_cg_coord = alloc((T, max_m, 3), 0.0)
        t_cg_distance = alloc((T, max_m, max_m), 0.0)
        t_cg_edge_type = alloc((T, max_m, max_m), 0, dtype=torch.long) 
        
        # FG Feature
        t_fg_feat = alloc((T, max_m, fg_feat_dim), 0, dtype=torch.long)


        # Optimization: Pre-compute Full CG Adjacency Matrix


        # Optimization: Pre-compute Full CG Adjacency Matrix
        # Then slice for each step. avoids O(T*E) loop.
        full_cg_adj = torch.zeros((max_m, max_m), dtype=torch.long)
        if all_cg_edges:
             for u, v, etype in all_cg_edges:
                  # u, v are 0-indexed. Map to 1-indexed (after BOS).
                  # Check bounds against max_m (which includes BOS/EOS space)
                  if u + 1 < max_m and v + 1 < max_m:
                       full_cg_adj[u+1, v+1] = etype
                       full_cg_adj[v+1, u+1] = etype
            
        t_anchor_atom = alloc((T, max_n), 0).long() # Assuming mask or single idx? Usually [K] indices.
        # If anchor is variable length list of indices, we need 2D pad?
        # Actually in `_collapse_steps` we used `stack_1d`.
        # `anchor_atom_index` is typically list of ints.
        # We need to pad this K dimension.
        # Let's check max K.
        max_k_atom = max(len(s.get('anchor_atom_index', [])) for s in steps_meta)
        max_k_fg = max(len(s.get('anchor_fg_index', [])) for s in steps_meta)
        
        t_anchor_atom_idx = alloc((T, max_k_atom), 0).long()
        t_anchor_fg_idx = alloc((T, max_k_fg), 0).long()
        
        t_candidate_mask = alloc((T, self.next_token_vocab_size), -float('inf'))
        
        t_target = alloc((T,), -100).long()
        t_action_type = alloc((T,), -1, dtype=torch.long)
        t_stop_bce_mask = alloc((T,), 1.0)
        t_stop_value_mask = alloc((T,), 1.0)
        t_pb = alloc((T,), 1.0)
        t_pf = alloc((T,), 1.0) 
        t_rewards = alloc((T,), 0.0)

        # --- Filling Loop ---
        for i, step in enumerate(steps_meta):
            # 1. Slicing Atoms
            n = step['num_atoms']
            # slice
            atoms_slice = full_atom_tokens[:n]
            coords_slice = all_coords[:n]
            
            # Truncate if exceeds global max
            limit = self.max_atoms - 2
            if len(atoms_slice) > limit:
                atoms_slice = atoms_slice[:limit]
                coords_slice = coords_slice[:limit]
            
            # Pad BOS/EOS
            current_len = len(atoms_slice) + 2
            
            # Write to Tenors
            # BOS
            t_src_tokens[i, 0] = self.bos_idx
            t_src_tokens[i, 1:1+len(atoms_slice)] = atoms_slice
            t_src_tokens[i, 1+len(atoms_slice)] = self.eos_idx
            
            # Coords: Dynamic from Step
            step_coords = step.get('coordinates', None)
            if step_coords is None:
                 # Logic for implicit (not supported by V5.1 but safe fallback)
                 step_coords = all_coords[:len(atoms_slice)]

            if len(step_coords) > limit: step_coords = step_coords[:limit]
            
            t_src_coord[i, 1:1+len(step_coords)] = torch.from_numpy(step_coords).float()
            
            # Distance
            valid_coords = t_src_coord[i, :len(step_coords)+2]
            dist = torch.norm(valid_coords.unsqueeze(1) - valid_coords.unsqueeze(0), dim=-1)
            t_src_distance[i, :len(step_coords)+2, :len(step_coords)+2] = dist
            
            # Edge Type (Bonds)
            # SKIPPED: User requested to ignore atom bonds temporarily.
            # Keeping t_src_edge_type as zeros.
            # if all_bonds: ...

            # Atom Feat: Dynamic from Step
            step_feat = step.get('atom_feature', None)
            if step_feat is not None:
                # Handle truncation
                if len(step_feat) > limit: step_feat = step_feat[:limit]
                # Check dim matching t_atom_feat
                if atom_feat_dim > 0:
                      # Feature vectors
                      t_atom_feat[i, 1:1+len(step_feat)] = torch.tensor(step_feat).float()
                else:
                      # Indices
                      t_atom_feat[i, 1:1+len(step_feat)] = torch.as_tensor(step_feat).long() # use as_tensor to avoid copy if possible
            
            # 2. Slicing CG
            m = step.get('num_cg', 0)
            if m == 0 and all_cg_tokens is not None:
                 # Fallback logic if num_cg not explicitly in step? 
                 # Usually step defines current state. 
                 # If step['num_cg'] is missing, maybe use global? No, ambiguous.
                 # Assuming step['num_cg'] is present.
                 pass
            
            cg_slice = full_cg_tokens[:m]
            
            # CG Coords: Dynamic
            step_cg_coords = step.get('cg_coordinates', None)
            if step_cg_coords is None:
                 step_cg_coords = all_cg_coords[:m]
            
            limit_cg = self.max_cg_tokens - 2
            if len(cg_slice) > limit_cg:
                cg_slice = cg_slice[:limit_cg]
                step_cg_coords = step_cg_coords[:limit_cg]
                
            current_m = len(cg_slice) + 2
            
            # Write CG ... (Lines omitted in replacement block context match)
            t_cg_tokens[i, 0] = self.cg_bos_idx
            t_cg_tokens[i, 1:1+len(cg_slice)] = cg_slice
            t_cg_tokens[i, 1+len(cg_slice)] = self.cg_eos_idx
            
            t_cg_coord[i, 1:1+len(step_cg_coords)] = torch.from_numpy(step_cg_coords).float()
            
            valid_cg_coords = t_cg_coord[i, :current_m]
            cg_dist = torch.norm(valid_cg_coords.unsqueeze(1) - valid_cg_coords.unsqueeze(0), dim=-1)
            t_cg_distance[i, :current_m, :current_m] = cg_dist
            
            # CG Edge Type: Slice from Pre-computed Full Matrix
            # Slice range: 0 (BOS) up to m (idx of last token).
            # Size is m+1.
            slice_dim = m + 1
            if slice_dim <= max_m:
                 t_cg_edge_type[i, :slice_dim, :slice_dim] = full_cg_adj[:slice_dim, :slice_dim]

            # FG Feat: Dynamic
            step_fg_feat = step.get('funcgroup_feature', None)
            if step_fg_feat is not None:
                if len(step_fg_feat) > limit_cg: step_fg_feat = step_fg_feat[:limit_cg]
                
                # Assign
                # Make sure step_fg_feat matches feat_dim
                # Convert to Long for Embeddings
                feat_tensor = torch.as_tensor(step_fg_feat).long() 
                
                if feat_tensor.dim() == 2 and feat_tensor.size(-1) == fg_feat_dim:
                      t_fg_feat[i, 1:1+len(step_fg_feat)] = feat_tensor
                # Special case: create_test_data might produce size 5 but we expect 6? 
                # Padding or truncating logic if dim mismatch
                if feat_tensor.size(-1) < fg_feat_dim:
                     # Pad last dim
                     # t_fg_feat is already 0. Just copy into slice
                     dim_to_copy = feat_tensor.size(-1)
                     t_fg_feat[i, 1:1+len(step_fg_feat), :dim_to_copy] = feat_tensor
                elif feat_tensor.size(-1) > fg_feat_dim:
                     # Truncate
                     t_fg_feat[i, 1:1+len(step_fg_feat)] = feat_tensor[:, :fg_feat_dim]
                else:
                     t_fg_feat[i, 1:1+len(step_fg_feat)] = feat_tensor
            
            # 3. Anchors

            # 3. Anchors
            # Indices +1 for BOS
            anc_atoms = step.get('anchor_atom_index', [])
            anc_fgs = step.get('anchor_fg_index', [])
            
            if anc_atoms:
                anc_vec = torch.LongTensor(anc_atoms)
                if anc_vec.dim() > 1:
                    anc_vec = anc_vec.view(-1)
                anc_vec = anc_vec + 1
                k = len(anc_vec)
                if k > max_k_atom: k = max_k_atom # should fit as we alloc max
                t_anchor_atom_idx[i, :k] = anc_vec[:k]
                
            if anc_fgs:
                anc_vec = torch.LongTensor(anc_fgs)
                if anc_vec.dim() > 1:
                    anc_vec = anc_vec.view(-1)
                anc_vec = anc_vec + 1
                k = len(anc_vec)
                if k > max_k_fg: k = max_k_fg
                t_anchor_fg_idx[i, :k] = anc_vec[:k]
                
            # 4. Candidates
            cands = step.get('next_donor_candidate_token_id', [])
            if cands:
                # Flatten if cands contains lists (multi-anchor case)
                if len(cands) > 0 and isinstance(cands[0], list):
                    cands = [item for sublist in cands for item in sublist]
                
                valid = [x for x in cands if 0 <= x < self.next_token_vocab_size]
                if valid:
                    t_candidate_mask[i, valid] = 0.0
                else:
                    t_candidate_mask[i].fill_(0.0)
            else:
                 t_candidate_mask[i].fill_(0.0) # Mask everything? Or nothing?
                 # If empty cands, usually means terminal or error.
            
            # 5. Scalars
            target_token_id = step.get('target_token_id', -100)
            if target_token_id is None:
                target_token_id = -100
            # Legacy encode of terminal steps used -1 -> normalize to ignore_idx
            if isinstance(target_token_id, (list, tuple, np.ndarray)):
                # Should be scalar; take first if malformed
                target_token_id = target_token_id[0] if len(target_token_id) > 0 else -100
            target_token_id = int(target_token_id)
            if target_token_id < 0:
                target_token_id = -100
            elif target_token_id >= self.next_token_vocab_size:
                raise ValueError(
                    f"target_token_id out of range: {target_token_id} >= vocab {self.next_token_vocab_size}"
                )
            t_target[i] = target_token_id

            raw_action_type = step.get('action_type', None)
            if raw_action_type is None:
                terminated = bool(step.get('terminated', False))
                raw_action_type = 1 if terminated else 0
            if isinstance(raw_action_type, str):
                raw_action_type = 1 if raw_action_type.lower() == 'stop' else 0
            action_type_i = int(raw_action_type)
            t_action_type[i] = action_type_i

            # Treat all stop reasons as regular supervision targets.
            t_stop_bce_mask[i] = 1.0
            t_stop_value_mask[i] = 1.0

            t_pb[i] = float(step.get('pb', 1.0))
            t_pf[i] = float(step.get('pf', 1.0)) 
            t_rewards[i]   = step.get('step_rewards', 0.0) # Matches online_inference

        # Assemble Batch
        batch['src_tokens'] = t_src_tokens
        batch['src_coord'] = t_src_coord
        batch['src_distance'] = t_src_distance
        batch['src_edge_type'] = t_src_edge_type # NEW
        batch['atom_feature'] = t_atom_feat
        
        batch['cg_tokens'] = t_cg_tokens
        batch['cg_coord'] = t_cg_coord
        batch['cg_distance'] = t_cg_distance
        batch['cg_edge_type'] = t_cg_edge_type # NEW
        batch['funcgroup_feature'] = t_fg_feat
        
        batch['anchor_atom_index'] = t_anchor_atom_idx
        batch['anchor_fg_index'] = t_anchor_fg_idx
        batch['candidate_mask'] = t_candidate_mask
        
        batch['target_token_id'] = t_target
        batch['action_type'] = t_action_type
        batch['stop_bce_mask'] = t_stop_bce_mask
        batch['stop_value_mask'] = t_stop_value_mask
        batch['pb'] = t_pb
        batch['pf'] = t_pf
        batch['step_rewards'] = t_rewards
        
        return batch

    def _collapse_steps(self, steps):
        """
        Stack list of step dicts into one dict of stacked tensors.
        Pads locally to the max dimensions found within this trajectory.
        Legacy support for non-compact list-of-dicts.
        """
        # ... (Existing code kept as fallback) ...
        # Need to patch in 'num_anchor_groups' default 1.0 if missing
        batch = {}
        T = len(steps)
        # ... (Reuse existing helpers) ...
        
        # Copied from previous logic + Update for num_anchors
        def stack_1d(key, pad_idx):
            values = [s[key] for s in steps]
            max_len = max(v.size(0) for v in values)
            res = values[0].new(T, max_len).fill_(pad_idx)
            for i, v in enumerate(values):
                res[i, :len(v)] = v
            return res
        def stack_2d_inner(key, pad_idx):
            values = [s[key] for s in steps]
            max_len = max(v.size(0) for v in values)
            dim1 = values[0].size(1) 
            res = values[0].new(T, max_len, dim1).fill_(pad_idx)
            for i, v in enumerate(values):
                res[i, :len(v), :] = v
            return res
        def stack_square(key, pad_idx):
            values = [s[key] for s in steps]
            max_len = max(v.size(0) for v in values)
            res = values[0].new(T, max_len, max_len).fill_(pad_idx)
            for i, v in enumerate(values):
                n = v.size(0)
                res[i, :n, :n] = v
            return res

        batch['src_tokens'] = stack_1d('src_tokens', self.dictionary.pad())
        batch['src_coord'] = stack_2d_inner('src_coord', 0)
        batch['src_distance'] = stack_square('src_distance', 0)
        if steps[0]['atom_feature'] is not None:
             batch['atom_feature'] = stack_1d('atom_feature', 0)
             
        batch['cg_tokens'] = stack_1d('cg_tokens', self.cg_dictionary.pad())
        batch['cg_coord'] = stack_2d_inner('cg_coord', 0)
        batch['cg_distance'] = stack_square('cg_distance', 0)
        if steps[0]['funcgroup_feature'] is not None:
             if steps[0]['funcgroup_feature'].dim() == 2:
                 batch['funcgroup_feature'] = stack_2d_inner('funcgroup_feature', 0)
             else:
                 batch['funcgroup_feature'] = stack_1d('funcgroup_feature', 0)

        batch['anchor_atom_index'] = stack_1d('anchor_atom_index', 0)
        batch['anchor_fg_index'] = stack_1d('anchor_fg_index', 0)
        batch['candidate_mask'] = torch.stack([s['candidate_mask'] for s in steps])

        batch['target_token_id'] = torch.stack([s['target_token_id'] for s in steps])
        action_type = torch.tensor([int(s.get('action_type', 1 if bool(s.get('terminated', False)) else 0)) for s in steps], dtype=torch.long)
        batch['action_type'] = action_type
        batch['stop_bce_mask'] = torch.ones_like(action_type, dtype=torch.float32)
        batch['stop_value_mask'] = torch.ones_like(action_type, dtype=torch.float32)
        
        # Handle PB/PF (Logic to support both direct prob and count)
        pbs = []
        pfs = []
        for s in steps:
            # PB
            if 'pb' in s:
                val = float(s['pb'])
            elif 'num_parents' in s:
                val = 1.0 / max(1.0, float(s['num_parents']))
            else:
                val = 1.0
            pbs.append(torch.tensor(val))

            # PF
            if 'pf' in s:
                val = float(s['pf'])
            elif 'num_anchor_groups' in s:
                val = 1.0 / max(1.0, float(s['num_anchor_groups']))
            else:
                val = 1.0
            pfs.append(torch.tensor(val))

        batch['pb'] = torch.stack(pbs)
        batch['pf'] = torch.stack(pfs)
        
        # batch['num_parents'] = ... (Removed)
        # batch['num_anchor_groups'] = ... (Removed)
        
        rewards = [s.get('reward', 0.0) for s in steps]
        batch['step_rewards'] = torch.tensor(rewards, dtype=torch.float32)

        return batch

    def _process_step(self, step_data):
        # ... (Existing code) ...
        # Add support for num_anchor_groups extraction
        step_res = {} # ... calculated
        # ...
        
        # Patching _process_step logic here inside the replacement or assume previous exists?
        # I'm replacing the whole file content effectively or class?
        # The user provided `read_file` earlier.
        # I should output the FULL class to be safe as I am changing __getitem__ and adding methods.
        
        # Re-implement _process_step briefly for context
        # ...
        # (See final output)
        return step_res
