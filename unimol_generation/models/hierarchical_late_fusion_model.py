# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import logging
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from unicore import utils
from unicore.models import BaseUnicoreModel, register_model, register_model_architecture
from unicore.modules import LayerNorm, init_bert_params
from .transformer_encoder_with_pair import TransformerEncoderWithPair

logger = logging.getLogger(__name__)


@torch.jit.script
def gaussian(x, mean, std):
    pi = 3.14159
    a = (2 * pi) ** 0.5
    z = (x - mean) / std
    z = z.clamp(min=-100.0, max=100.0)
    return torch.exp(-0.5 * (z ** 2)) / (a * std)


class GaussianLayer(nn.Module):
    def __init__(self, K=128, edge_types=1024):
        super().__init__()
        self.K = K
        self.means = nn.Embedding(1, K)
        self.stds = nn.Embedding(1, K)
        self.mul = nn.Embedding(edge_types, 1)
        self.bias = nn.Embedding(edge_types, 1)
        nn.init.uniform_(self.means.weight, 0, 3)
        nn.init.uniform_(self.stds.weight, 0, 3)
        nn.init.constant_(self.bias.weight, 0)
        nn.init.constant_(self.mul.weight, 1)

    def forward(self, x, edge_type):
        mul = self.mul(edge_type).type_as(x)
        bias = self.bias(edge_type).type_as(x)
        x = mul * x.unsqueeze(-1) + bias
        x = x.expand(-1, -1, -1, self.K)
        mean = self.means.weight.float().view(-1)
        std = self.stds.weight.float().view(-1).abs() + 1e-5
        return gaussian(x.float(), mean, std).type_as(self.means.weight)


class EdgeFeature(nn.Module):
    def __init__(self, num_edge_types, num_heads):
        super().__init__()
        self.edge_embed = nn.Embedding(num_edge_types, num_heads, padding_idx=0)

    def forward(self, edge_type):
        x = self.edge_embed(edge_type)
        return x.permute(0, 3, 1, 2).contiguous()


class ClassificationHead(nn.Module):
    def __init__(self, input_dim, inner_dim, num_classes, activation_fn, pooler_dropout):
        super().__init__()
        self.dense = nn.Linear(input_dim, inner_dim)
        self.activation_fn = utils.get_activation_fn(activation_fn)
        self.dropout = nn.Dropout(p=pooler_dropout)
        self.out_proj = nn.Linear(inner_dim, num_classes)

    def forward(self, features, **kwargs):
        x = features[:, 0, :]
        x = self.dropout(x)
        x = self.dense(x)
        x = self.activation_fn(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x


class NonLinearHead(nn.Module):
    def __init__(self, input_dim, out_dim, activation_fn, hidden=None):
        super().__init__()
        hidden = input_dim if not hidden else hidden
        self.linear1 = nn.Linear(input_dim, hidden)
        self.linear2 = nn.Linear(hidden, out_dim)
        self.activation_fn = utils.get_activation_fn(activation_fn)

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation_fn(x)
        x = self.linear2(x)
        return x


class MultipleEmbeddings(nn.Module):
    def __init__(self, num_embeddings=5, vocab_list=5, embedding_dim=8, padding_idx=None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embeddings = nn.ModuleList([
            nn.Embedding(vocab_list, embedding_dim, padding_idx=padding_idx)
            for _ in range(num_embeddings)
        ])

    def forward(self, x):
        embedded = []
        for i in range(self.num_embeddings):
            embedded.append(self.embeddings[i](x[:, i]))
        embedded = torch.stack(embedded, dim=1)
        return embedded.mean(dim=1)

@register_model("hierarchical_dual_encoder_late_fusion")
class HierarchicalLateFusionModel(BaseUnicoreModel):
    @staticmethod
    def add_args(parser):
        """Add model-specific arguments to the parser."""
        parser.add_argument("--encoder-layers", type=int, default=15, help="num encoder layers for atom")
        parser.add_argument("--encoder-embed-dim", type=int, default=512, help="encoder embedding dim for atom")
        parser.add_argument("--encoder-ffn-embed-dim", type=int, default=2048, help="ffn dim for atom")
        parser.add_argument("--encoder-attention-heads", type=int, default=64, help="num attention heads for atom")
        
        parser.add_argument("--cg-encoder-layers", type=int, default=15)
        parser.add_argument("--cg-encoder-embed-dim", type=int, default=512)
        parser.add_argument("--cg-encoder-ffn-embed-dim", type=int, default=2048)
        parser.add_argument("--cg-encoder-attention-heads", type=int, default=64)
        
        parser.add_argument("--spectral-dim", type=int, default=100, help="Dimension of spectral condition input")
        parser.add_argument("--num-anchor-types", type=int, default=6, help="Number of anchor types for atom embedding")
        parser.add_argument("--num-edge-types", type=int, default=8, help="Number of explicit edge types for CG")
        parser.add_argument("--num-atom-edge-types", type=int, default=0, help="Number of explicit edge types for Atom (Optional)")
        
        parser.add_argument("--dropout", type=float, default=0.1)
        parser.add_argument("--emb-dropout", type=float, default=0.1)
        parser.add_argument("--attention-dropout", type=float, default=0.1)
        parser.add_argument("--activation-dropout", type=float, default=0.0)
        parser.add_argument("--pooler-dropout", type=float, default=0.0)
        parser.add_argument("--max-seq-len", type=int, default=512)
        parser.add_argument("--next-token-vocab-size", type=int, default=2560)
        parser.add_argument("--activation-fn", default="gelu")
        parser.add_argument("--post-ln", action="store_true")
        parser.add_argument("--delta-pair-repr-norm-loss", type=float, default=-1.0)
        parser.add_argument("--x-norm-loss", type=float, default=0.01)

    def __init__(self, args, task):
        super().__init__()
        self.args = args
        
        # --- Atom Stream Components ---
        self.padding_idx = task.dictionary.pad()
        self.embed_tokens = nn.Embedding(len(task.dictionary), args.encoder_embed_dim, self.padding_idx)
        
        self.atom_feature_embed = nn.Embedding(args.num_anchor_types, args.encoder_embed_dim)
        self.atom_to_cg_embed = nn.Embedding(len(task.cg_dictionary), args.encoder_embed_dim, padding_idx=task.cg_dictionary.pad())
        
        self.encoder = TransformerEncoderWithPair(
            encoder_layers=args.encoder_layers,
            embed_dim=args.encoder_embed_dim,
            ffn_embed_dim=args.encoder_ffn_embed_dim,
            attention_heads=args.encoder_attention_heads,
            emb_dropout=args.emb_dropout,
            dropout=args.dropout,
            attention_dropout=args.attention_dropout,
            activation_dropout=args.activation_dropout,
            max_seq_len=args.max_seq_len,
            activation_fn=args.activation_fn,
            no_final_head_layer_norm=args.delta_pair_repr_norm_loss < 0,
        )
        
        K = 128
        n_edge_type = len(task.dictionary) * len(task.dictionary)
        self.gbf = GaussianLayer(K, n_edge_type)
        self.gbf_proj = NonLinearHead(K, args.encoder_attention_heads, args.activation_fn)
        
        if hasattr(args, 'num_atom_edge_types') and args.num_atom_edge_types > 0:
            self.atom_edge_feature = EdgeFeature(args.num_atom_edge_types, args.encoder_attention_heads)
        else:
            self.atom_edge_feature = None

        # --- CG Stream Components ---
        self.cg_dictionary = task.cg_dictionary
        self.cg_padding_idx = task.cg_dictionary.pad()
        self.cg_embed_tokens = nn.Embedding(len(task.cg_dictionary), args.cg_encoder_embed_dim, self.cg_padding_idx)
        
        # [MODIFICATION] No Input Spectral Projection here. We removed self.spectral_proj and atom_spectral_proj
        
        self.cg_encoder = TransformerEncoderWithPair(
            encoder_layers=args.cg_encoder_layers,
            embed_dim=args.cg_encoder_embed_dim,
            ffn_embed_dim=args.cg_encoder_ffn_embed_dim,
            attention_heads=args.cg_encoder_attention_heads,
            emb_dropout=args.emb_dropout,
            dropout=args.dropout,
            attention_dropout=args.attention_dropout,
            activation_dropout=args.activation_dropout,
            max_seq_len=args.max_cg_tokens,
            activation_fn=args.activation_fn,
            no_final_head_layer_norm=args.delta_pair_repr_norm_loss < 0,
        )
        
        n_cg_edge_type = args.num_edge_types
        self.cg_gbf = GaussianLayer(K, n_cg_edge_type)
        self.cg_gbf_proj = NonLinearHead(K, args.cg_encoder_attention_heads, args.activation_fn)
        
        self.cg_edge_feature = EdgeFeature(args.num_edge_types, args.cg_encoder_attention_heads)

        # Functional Group Feature Embedding 
        fg_vocab_size = 16
        self.fg_feature_embed = MultipleEmbeddings(
            num_embeddings=args.num_anchor_types, 
            vocab_list=fg_vocab_size, 
            embedding_dim=args.cg_encoder_embed_dim
        )
        # [MODIFICATION] No FG LayerNorm, trusting embedding init

        # --- Heads & Fusion ---
        self.next_token_vocab_size = getattr(args, "next_token_vocab_size", 2560)
        
        # [MODIFICATION] Late Spectral Projection (Condition Encoder)
        # Assuming we want to map spectrum to the same dimension as features for concatenation or gating
        self.condition_embed_dim = args.cg_encoder_embed_dim 
        if args.spectral_dim > 0:
            self.late_spectral_proj = nn.Sequential(
                nn.Linear(args.spectral_dim, self.condition_embed_dim),
                nn.GELU(),
                nn.Linear(self.condition_embed_dim, self.condition_embed_dim)
            )
            # No LayerNorm here to preserve absolute magnitude (intensity)
        
        # [MODIFICATION] Contextual Gated Fusion
        # Gate Input: Atom(D) + CG(D) -> Gate(D)
        # We split the linear layer to allow reusing weights between spectral_dim=0 and >0
        gate_input_dim = args.encoder_embed_dim + args.cg_encoder_embed_dim
        self.fusion_gate = nn.Linear(gate_input_dim, args.encoder_embed_dim)
        
        if args.spectral_dim > 0:
            self.fusion_gate_spec = nn.Linear(self.condition_embed_dim, args.encoder_embed_dim, bias=False)
        
        # [MODIFICATION] Conditioned Projection Head
        # Head Input: Fused_State(D) + Spectrum(D) -> Next Token
        # Split for compatibility
        
        self.next_token_proj = nn.Linear(args.encoder_embed_dim, args.encoder_embed_dim)
        
        if args.spectral_dim > 0:
            self.next_token_spec_proj = nn.Linear(self.condition_embed_dim, args.encoder_embed_dim, bias=False)

        self.next_token_out = nn.Linear(args.encoder_embed_dim, self.next_token_vocab_size)
        
        # LayerNorms for Backbone outputs (Necessary because Deep Nets output unscaled values)
        self.atom_pool_ln = LayerNorm(args.encoder_embed_dim)
        self.cg_pool_ln = LayerNorm(args.cg_encoder_embed_dim)
        
        self.classification_heads = nn.ModuleDict()
        self.apply(init_bert_params)
        
        #nn.init.constant_(self.next_token_out.bias, -4.0)

    @classmethod
    def build_model(cls, args, task):
        return cls(args, task)

    def _get_dist_features(self, dist, et, gbf, gbf_proj, edge_feature_layer=None, explicit_edge_type=None):
        n_node = dist.size(-1)
        gbf_feature = gbf(dist, et)
        gbf_result = gbf_proj(gbf_feature)
        graph_attn_bias = gbf_result.permute(0, 3, 1, 2).contiguous()
        graph_attn_bias = graph_attn_bias.view(-1, n_node, n_node)
        
        if edge_feature_layer is not None and explicit_edge_type is not None:
            edge_bias = edge_feature_layer(explicit_edge_type)
            edge_bias = edge_bias.contiguous().view(-1, n_node, n_node) 
            graph_attn_bias = graph_attn_bias + edge_bias
            
        return graph_attn_bias

    def forward(self, 
                src_tokens, 
                src_coord, 
                src_distance, 
                src_edge_type, 
                atom_feature, 
                cg_tokens, 
                cg_coord, 
                cg_distance=None, 
                cg_edge_type=None, 
                funcgroup_feature=None, 
                candidate_atom_indices=None, 
                candidate_fg_indices=None, 
                candidate_mask=None, 
                anchor_atom_index=None, 
                anchor_fg_index=None, 
                target_spectrum=None, 
                src_bond_type=None,
                **kwargs):
        
        # --- 1. CG Stream Processing ---
        cg_padding_mask = cg_tokens.eq(self.cg_padding_idx)
        if not cg_padding_mask.any():
            cg_padding_mask = None
            
        x_cg = self.cg_embed_tokens(cg_tokens)
        
        if funcgroup_feature is not None:
             bsz, seq_len, num_types = funcgroup_feature.size()
             features_long = funcgroup_feature.view(-1, num_types)
             fg_emb = self.fg_feature_embed(features_long)
             fg_emb = fg_emb.view(bsz, seq_len, -1)
             x_cg = x_cg + fg_emb
        
        # [MODIFICATION] REMOVED Early Spectrum Injection into x_cg

        if cg_distance is None:
             pass 
        if cg_edge_type is None:
            cg_edge_type = torch.zeros_like(cg_distance, dtype=torch.long)

        graph_attn_bias_cg = self._get_dist_features(
            cg_distance, 
            cg_edge_type, 
            self.cg_gbf, 
            self.cg_gbf_proj,
            edge_feature_layer=self.cg_edge_feature,
            explicit_edge_type=cg_edge_type
        )
        
        cg_rep, cg_pair_rep, _, _, _ = self.cg_encoder(x_cg, padding_mask=cg_padding_mask, attn_mask=graph_attn_bias_cg)

        # --- 2. Atom Stream Processing ---
        padding_mask = src_tokens.eq(self.padding_idx)
        if not padding_mask.any():
            padding_mask = None
            
        x_atom = self.embed_tokens(src_tokens)
        
        # [MODIFICATION] REMOVED Early Spectrum Injection into x_atom

        if atom_feature is not None:
            atom_feature_embed = self.atom_feature_embed(atom_feature)
            x_atom = x_atom + atom_feature_embed
        
        graph_attn_bias_atom = self._get_dist_features(
            src_distance, 
            src_edge_type, 
            self.gbf, 
            self.gbf_proj,
            edge_feature_layer=getattr(self, 'atom_edge_feature', None),
            explicit_edge_type=src_bond_type
        )
        
        encoder_rep, atom_pair_rep, _, _, _ = self.encoder(x_atom, padding_mask=padding_mask, attn_mask=graph_attn_bias_atom)
        atom_rep = encoder_rep 

        # --- 3. Conditioned Pooling & Fusion ---
        
        anchor_conditioned_logits = None
        if anchor_atom_index is not None and anchor_fg_index is not None:
            if anchor_atom_index.dim() == 1:
                anchor_atom_index = anchor_atom_index.unsqueeze(1)
            if anchor_fg_index.dim() == 1:
                anchor_fg_index = anchor_fg_index.unsqueeze(1)

            # --- A. Pooling ---
            atom_mask = anchor_atom_index.ne(0) 
            safe_atom_indices = anchor_atom_index
            atom_gather_idx = safe_atom_indices.unsqueeze(-1).expand(-1, -1, atom_rep.size(-1))
            anchor_atom_feat = torch.gather(atom_rep, 1, atom_gather_idx)
            anchor_atom_feat = anchor_atom_feat * atom_mask.unsqueeze(-1).type_as(anchor_atom_feat)
            atom_count = atom_mask.sum(dim=1, keepdim=True).clamp(min=1.0).type_as(anchor_atom_feat)
            atom_pool = anchor_atom_feat.sum(dim=1) / atom_count 

            fg_mask = anchor_fg_index.ne(0)
            safe_fg_indices = anchor_fg_index
            fg_gather_idx = safe_fg_indices.unsqueeze(-1).expand(-1, -1, cg_rep.size(-1))
            anchor_fg_feat = torch.gather(cg_rep, 1, fg_gather_idx)
            anchor_fg_feat = anchor_fg_feat * fg_mask.unsqueeze(-1).type_as(anchor_fg_feat)
            fg_count = fg_mask.sum(dim=1, keepdim=True).clamp(min=1.0).type_as(anchor_fg_feat)
            cg_pool = anchor_fg_feat.sum(dim=1) / fg_count
            
            # --- B. Late Fusion ---
            # 1. Normalize backbone features (Standardize State)
            atom_pool = self.atom_pool_ln(atom_pool)
            cg_pool = self.cg_pool_ln(cg_pool)
            
            # 2. Process Goal (Spectrum) - NO LN to preserve intensity
            if target_spectrum is not None and self.args.spectral_dim > 0:
                spec_feat = self.late_spectral_proj(target_spectrum.type_as(atom_pool)) # [B, D]
            else:
                spec_feat = None

            # 3. Contextual Gating
            # Gate determines mix of Atom/CG based on (Atom, CG) + Optional(Goal)
            gate_input = torch.cat([atom_pool, cg_pool], dim=-1)
            gate_logits = self.fusion_gate(gate_input)
            
            if spec_feat is not None:
                gate_logits = gate_logits + self.fusion_gate_spec(spec_feat)
            
            z = torch.sigmoid(gate_logits) # [B, D]
            
            fused_state = z * atom_pool + (1 - z) * cg_pool # [B, D] (The "Current Structure" representation)
            
            # 4. Conditioned Prediction
            # Input: "Here is the structure I have" (fused_state) + Optional "Here is what I want" (spec_feat)
            head_logits = self.next_token_proj(fused_state)
            
            if spec_feat is not None:
                head_logits = head_logits + self.next_token_spec_proj(spec_feat)
            
            anchor_conditioned_logits = self.next_token_out(F.gelu(head_logits)) 
            
            # --- 5. Masking ---
            if candidate_mask is not None:
                anchor_conditioned_logits = anchor_conditioned_logits + candidate_mask.type_as(anchor_conditioned_logits)
                
        return anchor_conditioned_logits

    def register_classification_head(
        self, name, num_classes=None, inner_dim=None, extra_dim=0, **kwargs
    ):
        if name in self.classification_heads:
            prev_num_classes = self.classification_heads[name].out_proj.out_features
            prev_inner_dim = self.classification_heads[name].dense.out_features
            if num_classes != prev_num_classes or inner_dim != prev_inner_dim:
                logger.warning(
                    're-registering head "{}" with num_classes {} (prev: {}) and inner_dim {} (prev: {})'.format(
                        name, num_classes, prev_num_classes, inner_dim, prev_inner_dim
                    )
                )
        input_dim = self.args.encoder_embed_dim + extra_dim
        self.classification_heads[name] = ClassificationHead(
            input_dim=input_dim,
            inner_dim=inner_dim or input_dim,
            num_classes=num_classes,
            activation_fn=self.args.pooler_activation_fn,
            pooler_dropout=self.args.pooler_dropout,
        )

@register_model_architecture("hierarchical_dual_encoder_late_fusion", "hierarchical_dual_encoder_late_fusion_base")
def hierarchical_late_fusion_base_architecture(args):
    args.encoder_layers = getattr(args, "encoder_layers", 15)
    args.encoder_embed_dim = getattr(args, "encoder_embed_dim", 512)
    args.encoder_ffn_embed_dim = getattr(args, "encoder_ffn_embed_dim", 2048)
    args.encoder_attention_heads = getattr(args, "encoder_attention_heads", 64)
    args.dropout = getattr(args, "dropout", 0.1)
    args.emb_dropout = getattr(args, "emb_dropout", 0.1)
    args.attention_dropout = getattr(args, "attention_dropout", 0.1)
    args.activation_dropout = getattr(args, "activation_dropout", 0.0)
    args.pooler_dropout = getattr(args, "pooler_dropout", 0.0)
    args.pooler_activation_fn = getattr(args, "pooler_activation_fn", "tanh")
    args.max_seq_len = getattr(args, "max_seq_len", 1024)
    args.max_cg_tokens = getattr(args, "max_cg_tokens", 64)
    args.activation_fn = getattr(args, "activation_fn", "gelu")
    args.post_ln = getattr(args, "post_ln", False)
    args.delta_pair_repr_norm_loss = getattr(args, "delta_pair_repr_norm_loss", -1.0)
    args.x_norm_loss = getattr(args, "x_norm_loss", 0.01)
    args.spectral_dim = getattr(args, "spectral_dim", 100)
    args.num_anchor_types = getattr(args, "num_anchor_types", 6)
    args.num_edge_types = getattr(args, "num_edge_types", 8)
    args.num_atom_edge_types = getattr(args, "num_atom_edge_types", 0)
    args.next_token_vocab_size = getattr(args, "next_token_vocab_size", 2560)
    
    args.cg_encoder_layers = getattr(args, "cg_encoder_layers", 15)
    args.cg_encoder_embed_dim = getattr(args, "cg_encoder_embed_dim", 512)
    args.cg_encoder_ffn_embed_dim = getattr(args, "cg_encoder_ffn_embed_dim", 2048)
    args.cg_encoder_attention_heads = getattr(args, "cg_encoder_attention_heads", 16)
