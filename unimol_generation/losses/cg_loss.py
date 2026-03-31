# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn.functional as F
from unicore import metrics
from unicore.losses import UnicoreLoss, register_loss


@register_loss("cg_unimol")
class CGUniMolLoss(UnicoreLoss):
    def __init__(self, task):
        super().__init__(task)
        self.padding_idx = task.dictionary.pad()
        self.seed = task.seed
        # Using standard Uni-Mol stats for now, should be updated for CG later
        #self.dist_mean = 6.312581655060595
        #self.dist_std = 3.3899264663911888
        self.dist_mean = 7.633620008637098
        self.dist_std = 4.643829737589503

    def forward(self, model, sample, reduce=True):
        input_key = "net_input"
        target_key = "target"
        masked_tokens = sample[target_key]["tokens_target"].ne(self.padding_idx)
        sample_size = masked_tokens.long().sum()
        (
            logits_encoder,
            encoder_distance,
            encoder_coord,
            x_norm,
            delta_encoder_pair_rep_norm,
        ) = model(**sample[input_key], encoder_masked_tokens=masked_tokens)
        target = sample[target_key]["tokens_target"]
        if masked_tokens is not None:
            target = target[masked_tokens]
        
        if sample_size > 0:
            masked_token_loss = F.nll_loss(
                F.log_softmax(logits_encoder, dim=-1, dtype=torch.float32),
                target,
                ignore_index=self.padding_idx,
                reduction="mean",
            )
            masked_pred = logits_encoder.argmax(dim=-1)
            masked_hit = (masked_pred == target).long().sum()
        else:
            masked_token_loss = torch.tensor(0.0, device=logits_encoder.device, requires_grad=True)
            masked_hit = torch.tensor(0, device=logits_encoder.device)
            
        masked_cnt = sample_size
        loss = masked_token_loss * self.args.masked_token_loss
        logging_output = {
            "sample_size": 1,
            "bsz": sample[target_key]["tokens_target"].size(0),
            "seq_len": sample[target_key]["tokens_target"].size(1)
            * sample[target_key]["tokens_target"].size(0),
            "masked_token_loss": masked_token_loss.data,
            "masked_token_hit": masked_hit.data,
            "masked_token_cnt": masked_cnt,
        }

        if encoder_coord is not None:
            # real = mask + delta
            coord_target = sample[target_key]["coord_target"]
            if sample_size > 0:
                masked_coord_loss = F.smooth_l1_loss(
                    encoder_coord[masked_tokens].view(-1, 3).float(),
                    coord_target[masked_tokens].view(-1, 3),
                    reduction="mean",
                    beta=1.0,
                )
            else:
                masked_coord_loss = torch.tensor(0.0, device=encoder_coord.device, requires_grad=True)
                
            loss = loss + masked_coord_loss * self.args.masked_coord_loss
            # restore the scale of loss for displaying
            logging_output["masked_coord_loss"] = masked_coord_loss.data

        if encoder_distance is not None:
            dist_masked_tokens = masked_tokens
            if sample_size > 0:
                masked_dist_loss = self.cal_dist_loss(
                    sample, encoder_distance, dist_masked_tokens, target_key, normalize=True
                )
            else:
                masked_dist_loss = torch.tensor(0.0, device=encoder_distance.device, requires_grad=True)
                
            loss = loss + masked_dist_loss * self.args.masked_dist_loss
            logging_output["masked_dist_loss"] = masked_dist_loss.data

        if self.args.x_norm_loss > 0 and x_norm is not None:
            loss = loss + self.args.x_norm_loss * x_norm
            logging_output["x_norm_loss"] = x_norm.data

        if (
            self.args.delta_pair_repr_norm_loss > 0
            and delta_encoder_pair_rep_norm is not None
        ):
            loss = (
                loss + self.args.delta_pair_repr_norm_loss * delta_encoder_pair_rep_norm
            )
            logging_output[
                "delta_pair_repr_norm_loss"
            ] = delta_encoder_pair_rep_norm.data

        logging_output["loss"] = loss.data
        return loss, 1, logging_output

    def cal_dist_loss(self, sample, dist, masked_tokens, target_key, normalize=False):
        dist_masked_tokens = masked_tokens
        masked_distance = dist[dist_masked_tokens, :]
        masked_distance_target = sample[target_key]["distance_target"][
            dist_masked_tokens
        ]
        # padding distance
        nb_masked_tokens = dist_masked_tokens.sum(dim=-1)
        masked_src_tokens = sample["net_input"]["src_tokens"].ne(self.padding_idx)
        masked_src_tokens_expanded = torch.repeat_interleave(masked_src_tokens, nb_masked_tokens, dim=0)
        
        # Safety: Ensure shapes match before indexing
        if masked_distance.shape[0] != masked_src_tokens_expanded.shape[0]:
             # This should not happen if logic is correct, but good for debugging
             return torch.tensor(0.0, device=dist.device, requires_grad=True)

        #
        if normalize:
            masked_distance_target = (
                masked_distance_target.float() - self.dist_mean
            ) / self.dist_std
            
        # Safety: Handle NaNs in target or prediction
        masked_distance = torch.nan_to_num(masked_distance, nan=0.0)
        masked_distance_target = torch.nan_to_num(masked_distance_target, nan=0.0)

        masked_dist_loss = F.smooth_l1_loss(
            masked_distance[masked_src_tokens_expanded].view(-1).float(),
            masked_distance_target[masked_src_tokens_expanded].view(-1),
            reduction="mean",
            beta=1.0,
        )
        return masked_dist_loss

    @staticmethod
    def reduce_metrics(logging_outputs, split="valid") -> None:
        """Aggregate logging outputs from data parallel training."""
        loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
        masked_token_loss_sum = sum(log.get("masked_token_loss", 0) for log in logging_outputs)
        masked_coord_loss_sum = sum(log.get("masked_coord_loss", 0) for log in logging_outputs)
        masked_dist_loss_sum = sum(log.get("masked_dist_loss", 0) for log in logging_outputs)
        
        bsz = sum(log.get("bsz", 0) for log in logging_outputs)
        sample_size = sum(log.get("sample_size", 0) for log in logging_outputs)
        seq_len = sum(log.get("seq_len", 0) for log in logging_outputs)
        
        metrics.log_scalar("loss", loss_sum / sample_size, sample_size, round=3)
        metrics.log_scalar("masked_token_loss", masked_token_loss_sum / sample_size, sample_size, round=3)
        metrics.log_scalar("masked_coord_loss", masked_coord_loss_sum / sample_size, sample_size, round=3)
        metrics.log_scalar("masked_dist_loss", masked_dist_loss_sum / sample_size, sample_size, round=3)
        
        if "valid" in split or "test" in split:
             metrics.log_scalar(f"{split}_loss", loss_sum / sample_size, sample_size, round=3)
             metrics.log_scalar(f"{split}_masked_token_loss", masked_token_loss_sum / sample_size, sample_size, round=3)
             metrics.log_scalar(f"{split}_masked_coord_loss", masked_coord_loss_sum / sample_size, sample_size, round=3)
             metrics.log_scalar(f"{split}_masked_dist_loss", masked_dist_loss_sum / sample_size, sample_size, round=3)
        
        metrics.log_scalar("bsz", bsz, round=3)
        metrics.log_scalar("seq_len", seq_len, round=3)
