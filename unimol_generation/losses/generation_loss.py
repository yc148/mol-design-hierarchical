import torch
import torch.nn as nn
import torch.nn.functional as F
from unicore import metrics
from unicore.losses import UnicoreLoss, register_loss

@register_loss("hierarchical_generation_loss")
class HierarchicalGenerationLoss(UnicoreLoss):
    @staticmethod
    def add_args(parser):
        """Add criterion-specific arguments to the parser."""
        parser.add_argument(
            "--token-loss-weight",
            default=1.0,
            type=float,
            help="weight for token loss",
        )
        parser.add_argument(
            "--anchor-loss-weight",
            default=1.0,
            type=float,
            help="weight for anchor loss",
        )

    def __init__(self, args, task):
        super().__init__(task)
        # Prediction task output space is independent of CG dictionary padding
        # self.padding_idx = task.cg_dictionary.pad() 
        self.padding_idx = -100 # Standard ignore index for unrelated classification tasks
        self.token_loss_weight = args.token_loss_weight
        #self.anchor_loss_weight = args.anchor_loss_weight
        
        # Anchor Loss (BCEWithLogitsLoss for multi-label/multi-atom prediction)
        #self.anchor_loss_fn = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, model, sample, reduce=True):
        """
        sample:
            net_input: dict
            target: dict containing:
                - target_token: [B] (Next Token ID)
                - target_anchor: [B, MaxTargetLen] (Indices of valid anchors)
        """
        anchor_conditioned_logits = model(**sample["net_input"])
        
        target_token = sample["target"]["target_token"]
        # target_anchor_indices = sample["target"]["target_anchor"] # Unused for now
        
        # 1. Token Loss (Anchor Conditioned)
        loss_token_conditioned = torch.tensor(0.0, device=target_token.device)
        if anchor_conditioned_logits is not None:
            lprobs_cond = F.log_softmax(anchor_conditioned_logits, dim=-1)
            lprobs_cond = lprobs_cond.view(-1, lprobs_cond.size(-1))
            target_token_view = target_token.view(-1)
            
            loss_token_conditioned = F.nll_loss(
                lprobs_cond,
                target_token_view,
                ignore_index=self.padding_idx,
                reduction="sum" if reduce else "none"
            )

        # Compute Top-1 Accuracy
        correct = 0
        total_valid = 0
        if anchor_conditioned_logits is not None:
            # logits: [B, Vocab]
            preds = anchor_conditioned_logits.argmax(dim=-1) # [B]
            mask = target_token.ne(self.padding_idx)
            
            # Count correct predictions on valid tokens
            correct = (preds[mask] == target_token[mask]).sum().item()
            total_valid = mask.sum().item()

        # Combine losses
        # We can weight them. For now, equal weight or just sum.
        loss = self.token_loss_weight * loss_token_conditioned
        
        # Ensure loss is on the same device as inputs
        if hasattr(loss, 'device') and loss.device != target_token.device:
            loss = loss.to(target_token.device)
        
        sample_size = sample["target"]["target_token"].ne(self.padding_idx).sum()
        
        logging_output = {
            "loss": loss.data,
            "loss_token_conditioned": loss_token_conditioned.data,
            "ntokens": sample_size.item() if hasattr(sample_size, 'item') else sample_size,
            "nsentences": sample["target"]["target_token"].size(0),
            "sample_size": sample_size,
            "correct": correct,
            "total_valid": total_valid,
        }
        return loss, 1, logging_output

    @staticmethod
    def reduce_metrics(logging_outputs, split="valid") -> None:
        """Aggregate logging outputs from data parallel training."""
        loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
        loss_token_conditioned_sum = sum(log.get("loss_token_conditioned", 0) for log in logging_outputs)
        ntokens = sum(log.get("ntokens", 0) for log in logging_outputs)
        
        # Accuracy aggregation
        correct_sum = sum(log.get("correct", 0) for log in logging_outputs)
        total_valid_sum = sum(log.get("total_valid", 0) for log in logging_outputs)

        # Use ntokens as sample_size
        sample_size = ntokens

        metrics.log_scalar("loss", loss_sum / sample_size, sample_size, round=3)
        metrics.log_scalar("loss_token_conditioned", loss_token_conditioned_sum / sample_size, sample_size, round=3)
        
        if total_valid_sum > 0:
            metrics.log_scalar("accuracy", correct_sum / total_valid_sum, total_valid_sum, round=4)

        if "valid" in split or "test" in split:
            metrics.log_scalar(f"{split}_loss", loss_sum / sample_size, sample_size, round=3)
            metrics.log_scalar(f"{split}_loss_token_conditioned", loss_token_conditioned_sum / sample_size, sample_size, round=3)
            if total_valid_sum > 0:
                metrics.log_scalar(f"{split}_accuracy", correct_sum / total_valid_sum, total_valid_sum, round=4)
