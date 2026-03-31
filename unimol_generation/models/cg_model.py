import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import math
from unicore import utils
from unicore.models import BaseUnicoreModel, register_model, register_model_architecture
from unicore.modules import TransformerEncoderLayer, LayerNorm, init_bert_params
from .hierarchical_late_fusion_model import TransformerEncoderWithPair
logger = logging.getLogger(__name__)

@torch.jit.script
def gaussian(x, mean, std):
    pi = 3.14159
    a = (2 * pi) ** 0.5
    return torch.exp(-0.5 * (((x - mean) / std) ** 2)) / (a * std)

class NonLinearHead(nn.Module):
    """Head for simple classification tasks."""

    def __init__(
        self,
        input_dim,
        out_dim,
        activation_fn,
        hidden=None,
    ):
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

@register_model("cg_unimol")
class CGUniMolModel(BaseUnicoreModel):
    @staticmethod
    def add_args(parser):
        """Add model-specific arguments to the parser."""
        parser.add_argument("--encoder-layers", type=int, default=15, help="num encoder layers")
        parser.add_argument("--encoder-embed-dim", type=int, default=512, help="encoder embedding dim")
        parser.add_argument("--encoder-ffn-embed-dim", type=int, default=2048, help="ffn dim")
        parser.add_argument("--encoder-attention-heads", type=int, default=64, help="num attention heads")
        parser.add_argument("--num-edge-types", type=int, default=8, help="Number of explicit edge types")
        parser.add_argument("--dropout", type=float, default=0.1)
        parser.add_argument("--emb-dropout", type=float, default=0.1)
        parser.add_argument("--attention-dropout", type=float, default=0.1)
        parser.add_argument("--activation-dropout", type=float, default=0.0)
        parser.add_argument("--pooler-dropout", type=float, default=0.0)
        # parser.add_argument("--max-seq-len", type=int, default=512)
        parser.add_argument("--activation-fn", default="gelu")
        parser.add_argument("--post-ln", action="store_true")
        parser.add_argument("--delta-pair-repr-norm-loss", type=float, default=-1.0)
        parser.add_argument("--masked-token-loss", type=float, default=1.0)
        parser.add_argument("--masked-coord-loss", type=float, default=1.0)
        parser.add_argument("--masked-dist-loss", type=float, default=1.0)
        parser.add_argument("--x-norm-loss", type=float, default=0.01)

    def __init__(self, args, dictionary):
        super().__init__()
        self.args = args
        self.padding_idx = dictionary.pad()
        self.mask_idx = dictionary.index("[MASK]")
        
        # --- Components (Naming consistent with HierarchicalDualEncoder) ---
        # 1. Token Embedding
        self.cg_embed_tokens = nn.Embedding(len(dictionary), args.encoder_embed_dim, self.padding_idx)
        
        # 2. Encoder
        self.cg_encoder = TransformerEncoderWithPair(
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
        
        # 3. Graph Bias (Gaussian Layer)
        K = 128
        # Use explicit number of edge types (e.g., 32) instead of implicit atom pair types
        n_edge_type = args.num_edge_types 
        self.cg_gbf = GaussianLayer(K, n_edge_type)
        self.cg_gbf_proj = NonLinearHead(K, args.encoder_attention_heads, args.activation_fn)

        # --- Pretraining Heads ---
        self.lm_head = MaskLMHead(
            embed_dim=args.encoder_embed_dim,
            output_dim=len(dictionary),
            activation_fn=args.activation_fn,
            weight=self.cg_embed_tokens.weight
        )
        
        self.dist_head = DistanceHead(
            heads=args.encoder_attention_heads,
            activation_fn=args.activation_fn,
        )

        self.apply(init_bert_params)

    @classmethod
    def build_model(cls, args, task):
        return cls(args, task.dictionary)

    def _get_dist_features(self, dist, et, gbf, gbf_proj):
        n_node = dist.size(-1)
        gbf_feature = gbf(dist, et)
        gbf_result = gbf_proj(gbf_feature)
        graph_attn_bias = gbf_result.permute(0, 3, 1, 2).contiguous()
        graph_attn_bias = graph_attn_bias.view(-1, n_node, n_node)
        return graph_attn_bias

    def forward(self, 
                src_tokens, 
                src_coord, 
                src_distance, 
                src_edge_type, 
                encoder_masked_tokens=None,
                **kwargs):
        
        padding_mask = src_tokens.eq(self.padding_idx)
        if not padding_mask.any():
            padding_mask = None
            
        # 1. Embed Tokens
        x = self.cg_embed_tokens(src_tokens)
        
        # 2. Graph Bias
        # Note: src_distance here is Centroid Distance. 
        # GaussianLayer will learn to adapt to this scale.
        
        # Safety: Handle potential NaNs in input distance
        if src_distance is not None:
            src_distance = torch.nan_to_num(src_distance)

        # Safety: Clamp edge types to avoid embedding index out of bounds
        if src_edge_type is not None:
            src_edge_type = src_edge_type.clamp(0, self.args.num_edge_types - 1)
            
        graph_attn_bias = self._get_dist_features(src_distance, src_edge_type, self.cg_gbf, self.cg_gbf_proj)
        
        # 3. Encoder
        # Corrected: Use the 2nd output (accumulated attn_mask) as pair_rep for distance prediction
        # The 3rd output is delta_pair_repr (update only), which is used for regularization but not typically for distance prediction.
        encoder_rep, pair_rep, delta_pair_rep, _, _ = self.cg_encoder(x, padding_mask=padding_mask, attn_mask=graph_attn_bias)
        
        # Safety: Replace -inf in pair_rep with 0 before passing to head (standard Uni-Mol practice)
        pair_rep[pair_rep == float("-inf")] = 0
        
        # 4. Heads & Loss Calculation
        logits = self.lm_head(encoder_rep, encoder_masked_tokens)
        
        dist_pred = self.dist_head(pair_rep)
        
        # Return tuple matching CGUniMolLoss expectation:
        # (logits, dist_pred, coord_pred, x_norm, delta_pair_repr_norm)
        return logits, dist_pred, None, None, None

class MaskLMHead(nn.Module):
    def __init__(self, embed_dim, output_dim, activation_fn, weight=None):
        super().__init__()
        self.dense = nn.Linear(embed_dim, embed_dim)
        self.activation_fn = utils.get_activation_fn(activation_fn)
        self.layer_norm = LayerNorm(embed_dim)
        if weight is None:
            weight = nn.Linear(embed_dim, output_dim, bias=False).weight
        self.weight = weight
        self.bias = nn.Parameter(torch.zeros(output_dim))

    def forward(self, features, masked_tokens=None, **kwargs):
        if masked_tokens is not None:
            features = features[masked_tokens, :]
            
        if features.size(0) == 0:
            # Handle empty batch to avoid CUDA errors
            output_dim = self.bias.size(0)
            return torch.zeros((0, output_dim), device=features.device, dtype=features.dtype)

        x = self.dense(features)
        x = self.activation_fn(x)
        x = self.layer_norm(x)
        x = F.linear(x, self.weight) + self.bias
        return x

class DistanceHead(nn.Module):
    def __init__(self, heads, activation_fn):
        super().__init__()
        self.dense = nn.Linear(heads, heads)
        self.layer_norm = nn.LayerNorm(heads)
        self.out_proj = nn.Linear(heads, 1)
        self.activation_fn = utils.get_activation_fn(activation_fn)

    def forward(self, x):
        bsz, seq_len, seq_len, _ = x.size()
        x = self.dense(x)
        x = self.activation_fn(x)
        x = self.layer_norm(x)
        x = self.out_proj(x).view(bsz, seq_len, seq_len)
        x = (x + x.transpose(-1, -2)) * 0.5
        return x

@register_model_architecture("cg_unimol", "cg_unimol_base")
def cg_unimol_base(args):
    args.encoder_layers = getattr(args, "encoder_layers", 15)
    args.encoder_embed_dim = getattr(args, "encoder_embed_dim", 512)
    args.encoder_ffn_embed_dim = getattr(args, "encoder_ffn_embed_dim", 2048)
    args.encoder_attention_heads = getattr(args, "encoder_attention_heads", 64)
