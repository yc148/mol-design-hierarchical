# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from unicore.models import register_model, register_model_architecture
from .hierarchical_late_fusion_model import HierarchicalLateFusionModel, hierarchical_late_fusion_base_architecture

@register_model("gflownet_model_v2_stop")
class GFlowNetModelV2Stop(HierarchicalLateFusionModel):
    """
    GFlowNet Model V2 with Memory Optimization (Time-Slicing & Dynamic Cropping).
    Standardized for GFlowNet Generation Task.
    """
    @staticmethod
    def add_args(parser):
        HierarchicalLateFusionModel.add_args(parser)
        # Add GFlowNet specific args if any
        parser.add_argument("--gfn-mode", type=str, default="tb", choices=["tb", "subtb"], help="GFN training mode")
        parser.add_argument(
            "--stop-init-prob",
            type=float,
            default=0.02,
            help="Initial prior stop probability used to bias the stop head before training",
        )

    def __init__(self, args, task):
        super().__init__(args, task)
        # Add State Flow Head (logZ or Flow F(s))
        # Input: Fusion of Atom+CG (+ Spectrum) -> [Embed Dim]
        # Output: Scalar [1]
        
        # Reuse fusion gate or define new one? 
        # For flow, we represent the state.
        head_input_dim = args.encoder_embed_dim + (self.condition_embed_dim if args.spectral_dim > 0 else 0)
        
        self.state_flow_head = nn.Sequential(
            nn.Linear(head_input_dim, args.encoder_embed_dim),
            nn.GELU(),
            nn.Linear(args.encoder_embed_dim, 1)
        )
        self.stop_head = nn.Sequential(
            nn.Linear(head_input_dim, args.encoder_embed_dim),
            nn.GELU(),
            nn.Linear(args.encoder_embed_dim, 1)
        )
        self._init_stop_head(args)

    def _init_stop_head(self, args):
        """
        Encourage early exploration by default:
        initialize stop head close to a small constant probability.
        """
        # Clamp to avoid inf logits and invalid settings.
        p0 = float(getattr(args, "stop_init_prob", 0.02))
        p0 = min(max(p0, 1e-4), 1.0 - 1e-4)
        stop_bias = math.log(p0 / (1.0 - p0))

        final_linear = self.stop_head[-1]
        nn.init.zeros_(final_linear.weight)
        nn.init.constant_(final_linear.bias, stop_bias)

    def forward(self, 
                src_tokens, 
                src_coord, 
                src_distance, 
                src_edge_type, 
                atom_feature=None, 
                cg_tokens=None, 
                cg_coord=None, 
                cg_distance=None, 
                cg_edge_type=None, 
                funcgroup_feature=None,
                candidate_mask=None, 
                anchor_atom_index=None, 
                anchor_fg_index=None, 
                target_spectrum=None, 
                src_bond_type=None,
                **kwargs):
        
        # Check Time Dimension
        # The task provides [B, T, ...] tensors.
        is_input_2d = src_tokens.dim() != 3
        if is_input_2d:
             # If no time dimension, treat as T=1
             src_tokens = src_tokens.unsqueeze(1)
             src_coord = src_coord.unsqueeze(1)
             src_distance = src_distance.unsqueeze(1)
             src_edge_type = src_edge_type.unsqueeze(1)
             if atom_feature is not None: atom_feature = atom_feature.unsqueeze(1)
             if cg_tokens is not None: cg_tokens = cg_tokens.unsqueeze(1)
             if cg_coord is not None: cg_coord = cg_coord.unsqueeze(1)
             if cg_distance is not None: cg_distance = cg_distance.unsqueeze(1)
             if cg_edge_type is not None: cg_edge_type = cg_edge_type.unsqueeze(1)
             if funcgroup_feature is not None: funcgroup_feature = funcgroup_feature.unsqueeze(1)
             if candidate_mask is not None: candidate_mask = candidate_mask.unsqueeze(1)
             if anchor_atom_index is not None: anchor_atom_index = anchor_atom_index.unsqueeze(1)
             if anchor_fg_index is not None: anchor_fg_index = anchor_fg_index.unsqueeze(1)
             if src_bond_type is not None: src_bond_type = src_bond_type.unsqueeze(1)

        bsz, t_len, max_atoms = src_tokens.size()
        
        # Prepare Storage for outputs
        anchor_logits_list = []
        params_flow_list = []
        stop_logits_list = []

        # Iterate over Time
        for t in range(t_len):
            # --- 1. Slicing & Cropping (Atom) ---
            tokens_t = src_tokens[:, t, :] # [B, N]
            # Calculate Effective N (max non-padding index + 1)
            pad_mask_t = tokens_t.ne(self.padding_idx)
            # Find the max length in this batch for this step
            valid_len_atom = pad_mask_t.sum(dim=1).max().item()
            valid_len_atom = max(1, int(valid_len_atom))
            
            # Crop
            tokens_t = tokens_t[:, :valid_len_atom]
            mask_t = pad_mask_t[:, :valid_len_atom]
            coord_t = src_coord[:, t, :valid_len_atom, :]
            dist_t = src_distance[:, t, :valid_len_atom, :valid_len_atom]
            et_t = src_edge_type[:, t, :valid_len_atom, :valid_len_atom]
            
            af_t = None
            if atom_feature is not None:
                af_t = atom_feature[:, t, :valid_len_atom]
            
            bond_t = None
            if src_bond_type is not None:
                bond_t = src_bond_type[:, t, :valid_len_atom, :valid_len_atom]

            # --- 2. Slicing & Cropping (CG) ---
            cg_tokens_t = cg_tokens[:, t, :] # [B, M]
            cg_pad_mask_t = cg_tokens_t.ne(self.cg_padding_idx)
            valid_len_cg = cg_pad_mask_t.sum(dim=1).max().item()
            valid_len_cg = max(1, int(valid_len_cg))
            
            cg_tokens_slice = cg_tokens_t[:, :valid_len_cg]
            cg_mask_slice = cg_pad_mask_t[:, :valid_len_cg]
            cg_coord_t = cg_coord[:, t, :valid_len_cg, :]
            cg_dist_t = cg_distance[:, t, :valid_len_cg, :valid_len_cg]
            cg_et_t = cg_edge_type[:, t, :valid_len_cg, :valid_len_cg]
            
            fg_t_slice = None
            if funcgroup_feature is not None:
                # [B, T, M, D]
                fg_t = funcgroup_feature[:, t, :, :]
                fg_t_slice = fg_t[:, :valid_len_cg, :]

            # --- 3. Forward Pass Logic (Step t) ---
            
            # >>>> CG Stream Encode <<<<
            cg_padding_mask = cg_tokens_slice.eq(self.cg_padding_idx)
            x_cg = self.cg_embed_tokens(cg_tokens_slice)
            
            if fg_t_slice is not None:
                fg = fg_t_slice.long()
                max_fg_type = self.fg_feature_embed.embeddings[0].num_embeddings - 1
                fg = fg.clamp(min=0, max=max_fg_type)
                num_types = fg.size(-1)
                expected_types = self.fg_feature_embed.num_embeddings
                if num_types != expected_types:
                    if num_types < expected_types:
                        pad = torch.zeros(*fg.shape[:-1], expected_types - num_types, device=fg.device, dtype=fg.dtype)
                        fg = torch.cat([fg, pad], dim=-1)
                    else:
                        fg = fg[..., :expected_types]

                btm, m_len, _ = fg.size()
                fg_emb = self.fg_feature_embed(fg.view(-1, expected_types))
                fg_emb = fg_emb.view(btm, m_len, -1)
                x_cg = x_cg + fg_emb

            graph_attn_bias_cg = self._get_dist_features(
                cg_dist_t, cg_et_t, self.cg_gbf, self.cg_gbf_proj,
                edge_feature_layer=self.cg_edge_feature, explicit_edge_type=cg_et_t
            )
            cg_rep, _, _, _, _ = self.cg_encoder(x_cg, padding_mask=cg_padding_mask, attn_mask=graph_attn_bias_cg)

            # >>>> Atom Stream Encode <<<<
            atom_padding_mask = tokens_t.eq(self.padding_idx)
            x_atom = self.embed_tokens(tokens_t)
            
            if af_t is not None:
                af_t = af_t.long()
                max_atom_type = self.atom_feature_embed.num_embeddings - 1
                af_t = af_t.clamp(min=0, max=max_atom_type)
                x_atom = x_atom + self.atom_feature_embed(af_t)
                
            graph_attn_bias_atom = self._get_dist_features(
                dist_t, et_t, self.gbf, self.gbf_proj,
                edge_feature_layer=getattr(self, 'atom_edge_feature', None), explicit_edge_type=bond_t
            )
            atom_rep, _, _, _, _ = self.encoder(x_atom, padding_mask=atom_padding_mask, attn_mask=graph_attn_bias_atom)

            # >>>> Pooling & Heads <<<<
            
            # A. Global Pooling (CLS)
            cls_atom = atom_rep[:, 0, :]
            cls_atom = self.atom_pool_ln(cls_atom)
            
            cls_cg = cg_rep[:, 0, :]
            cls_cg = self.cg_pool_ln(cls_cg)
            
            # Spectrum handling per step
            spec_feat = None
            if self.args.spectral_dim > 0:
                if target_spectrum is not None:
                    # target_spectrum is [B, D] typically? 
                    # If it was [B, T, D], we slice. 
                    if target_spectrum.dim() == 3:
                         spec_curr = target_spectrum[:, t, :]
                    else:
                         spec_curr = target_spectrum
                    
                    spec_feat = self.late_spectral_proj(spec_curr.type_as(cls_atom))
                else:
                    spec_feat = torch.zeros(cls_atom.size(0), self.condition_embed_dim, device=cls_atom.device, dtype=cls_atom.dtype)

            # Flow F(s_t)
            gate_input_global = torch.cat([cls_atom, cls_cg], dim=-1)
            gate_logits_global = self.fusion_gate(gate_input_global)
            if spec_feat is not None:
                gate_logits_global = gate_logits_global + self.fusion_gate_spec(spec_feat)
            z_global = torch.sigmoid(gate_logits_global)
            fused_state_global = z_global * cls_atom + (1 - z_global) * cls_cg
            
            if spec_feat is not None:
                head_input_flow = torch.cat([fused_state_global, spec_feat], dim=-1)
            else:
                head_input_flow = fused_state_global
                
            flow_t = self.state_flow_head(head_input_flow).squeeze(-1) # [B]
            params_flow_list.append(flow_t)
            stop_logits_t = self.stop_head(head_input_flow).squeeze(-1)  # [B]
            stop_logits_list.append(stop_logits_t)
            
            # B. Anchor Logic (Policy)
            anchor_logits_t = None
            
            # anchor_atom_index is [B, T, ...]
            if anchor_atom_index is not None and anchor_fg_index is not None:
                anchor_a_idx_t = anchor_atom_index[:, t] if anchor_atom_index.dim() == 2 else anchor_atom_index[:, t, :]
                anchor_fg_idx_t = anchor_fg_index[:, t] if anchor_fg_index.dim() == 2 else anchor_fg_index[:, t, :]
                
                # Check dimensionality to handle different shapes [B] vs [B, K]
                if anchor_a_idx_t.dim() == 1: anchor_a_idx_t = anchor_a_idx_t.unsqueeze(1)
                if anchor_fg_idx_t.dim() == 1: anchor_fg_idx_t = anchor_fg_idx_t.unsqueeze(1)
                
                # ... Copied Anchor Pooling Logic ...
                atom_mask = anchor_a_idx_t.ne(0)
                atom_gather_idx = anchor_a_idx_t.unsqueeze(-1).expand(-1, -1, atom_rep.size(-1))
                anchor_atom_feat = torch.gather(atom_rep, 1, atom_gather_idx)
                anchor_atom_feat = anchor_atom_feat * atom_mask.unsqueeze(-1).type_as(anchor_atom_feat)
                atom_count = atom_mask.sum(dim=1, keepdim=True).clamp(min=1.0).type_as(anchor_atom_feat)
                atom_pool_anchor = anchor_atom_feat.sum(dim=1) / atom_count
                
                fg_mask = anchor_fg_idx_t.ne(0)
                fg_gather_idx = anchor_fg_idx_t.unsqueeze(-1).expand(-1, -1, cg_rep.size(-1))
                anchor_fg_feat = torch.gather(cg_rep, 1, fg_gather_idx)
                anchor_fg_feat = anchor_fg_feat * fg_mask.unsqueeze(-1).type_as(anchor_fg_feat)
                fg_count = fg_mask.sum(dim=1, keepdim=True).clamp(min=1.0).type_as(anchor_fg_feat)
                cg_pool_anchor = anchor_fg_feat.sum(dim=1) / fg_count
                
                atom_pool_anchor = self.atom_pool_ln(atom_pool_anchor)
                cg_pool_anchor = self.cg_pool_ln(cg_pool_anchor)
                
                gate_input_anchor = torch.cat([atom_pool_anchor, cg_pool_anchor], dim=-1)
                gate_logits_anchor = self.fusion_gate(gate_input_anchor)
                if spec_feat is not None:
                    gate_logits_anchor = gate_logits_anchor + self.fusion_gate_spec(spec_feat)
                z_anchor = torch.sigmoid(gate_logits_anchor)
                
                fused_state_anchor = z_anchor * atom_pool_anchor + (1 - z_anchor) * cg_pool_anchor
                
                head_logits = self.next_token_proj(fused_state_anchor)
                if spec_feat is not None:
                    head_logits = head_logits + self.next_token_spec_proj(spec_feat)
                anchor_logits_t = self.next_token_out(F.gelu(head_logits))
                
                # Masking
                if candidate_mask is not None:
                    # candidate_mask: [B, T, V]
                    cand_mask_t = candidate_mask[:, t, :]
                    anchor_logits_t = anchor_logits_t + cand_mask_t.type_as(anchor_logits_t)
            
            # Store
            anchor_logits_list.append(anchor_logits_t) # [B, V]
        
        # Stack results
        # anchor_logits: [B, T, V]
        params_flow = torch.stack(params_flow_list, dim=1)
        stop_logits = torch.stack(stop_logits_list, dim=1)
        
        if len(anchor_logits_list) > 0 and anchor_logits_list[0] is not None:
            anchor_logits = torch.stack(anchor_logits_list, dim=1)
        else:
            anchor_logits = None
            
        if is_input_2d:
             if anchor_logits is not None:
                 anchor_logits = anchor_logits.squeeze(1)
             params_flow = params_flow.squeeze(1)
             stop_logits = stop_logits.squeeze(1)

        return anchor_logits, stop_logits, params_flow

@register_model_architecture("gflownet_model_v2_stop", "gflownet_model_v2_stop_base")
def gflownet_model_v2_base_architecture(args):
    hierarchical_late_fusion_base_architecture(args)
    args.stop_init_prob = getattr(args, "stop_init_prob", 0.02)
