# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn.functional as F
from unicore import metrics
from unicore.losses import UnicoreLoss, register_loss

@register_loss("subtb_loss_stop")
class SubTBLossStop(UnicoreLoss):
    """
    Sub-Trajectory Balance Loss for GFlowNet.
    Vectorized implementation for [Batch, Time] inputs.
    """
    @staticmethod
    def add_args(parser):
        parser.add_argument("--subtb-lambda", type=float, default=1.0, help="Weight for SubTB loss")
        parser.add_argument("--subtb-max-len", type=int, default=20, help="Max length K for SubTB sub-trajectories")
        parser.add_argument(
            "--stop-bce-weight",
            type=float,
            default=0.0,
            help="Auxiliary BCE weight for stop head supervision (0 disables)",
        )
        parser.add_argument(
            "--stop-bce-pos-weight",
            type=float,
            default=1.0,
            help="Positive class weight for stop BCE (applied to stop steps)",
        )
        parser.add_argument(
            "--stop-bce-start-epoch",
            type=int,
            default=1,
            help="First epoch where stop-BCE auxiliary becomes active",
        )
        parser.add_argument(
            "--stop-bce-warmup-epochs",
            type=int,
            default=0,
            help="Number of epochs for linear warmup after stop-bce-start-epoch",
        )
        parser.add_argument(
            "--stop-bce-decay-start-epoch",
            type=int,
            default=0,
            help="First epoch where stop-BCE linear decay starts (0 disables decay)",
        )
        parser.add_argument(
            "--stop-bce-decay-epochs",
            type=int,
            default=0,
            help="Number of epochs for linear decay of stop-BCE scale to 0 after decay start",
        )
        parser.add_argument(
            "--stop-reward-weight-power",
            type=float,
            default=0.0,
            help="Power applied to final reward for stop auxiliaries; 0 disables weighting",
        )
        parser.add_argument(
            "--stop-value-weight",
            type=float,
            default=0.0,
            help="Auxiliary one-step value consistency weight for stop head (0 disables)",
        )
        parser.add_argument(
            "--stop-value-clamp-min",
            type=float,
            default=-20.0,
            help="Lower clamp for one-step log-prob targets",
        )
        parser.add_argument(
            "--stop-value-clamp-max",
            type=float,
            default=0.0,
            help="Upper clamp for one-step log-prob targets",
        )
        parser.add_argument(
            "--stop-value-start-epoch",
            type=int,
            default=1,
            help="First epoch where stop-value auxiliary becomes active",
        )
        parser.add_argument(
            "--stop-value-warmup-epochs",
            type=int,
            default=0,
            help="Number of epochs for linear warmup after stop-value-start-epoch",
        )

    def __init__(self, args, task):
        super().__init__(task)
        self.ignore_idx = -100 
        self.subtb_lambda = args.subtb_lambda
        self.max_len = args.subtb_max_len
        self.stop_bce_weight = float(getattr(args, "stop_bce_weight", 0.0))
        self.stop_bce_pos_weight = float(getattr(args, "stop_bce_pos_weight", 1.0))
        self.stop_bce_start_epoch = max(int(getattr(args, "stop_bce_start_epoch", 1)), 1)
        self.stop_bce_warmup_epochs = max(int(getattr(args, "stop_bce_warmup_epochs", 0)), 0)
        self.stop_bce_decay_start_epoch = int(getattr(args, "stop_bce_decay_start_epoch", 0))
        self.stop_bce_decay_epochs = max(int(getattr(args, "stop_bce_decay_epochs", 0)), 0)
        self.stop_reward_weight_power = float(getattr(args, "stop_reward_weight_power", 0.0))
        self.stop_value_weight = float(getattr(args, "stop_value_weight", 0.0))
        self.stop_value_clamp_min = float(getattr(args, "stop_value_clamp_min", -20.0))
        self.stop_value_clamp_max = float(getattr(args, "stop_value_clamp_max", 0.0))
        self.stop_value_start_epoch = max(int(getattr(args, "stop_value_start_epoch", 1)), 1)
        self.stop_value_warmup_epochs = max(int(getattr(args, "stop_value_warmup_epochs", 0)), 0)

    def _get_current_epoch(self):
        current_epoch = getattr(self.task, "_current_epoch", 1)
        try:
            return max(int(current_epoch), 1)
        except (TypeError, ValueError):
            return 1

    def _get_stop_value_scale(self, current_epoch):
        if self.stop_value_weight <= 0.0:
            return 0.0
        if current_epoch < self.stop_value_start_epoch:
            return 0.0
        if self.stop_value_warmup_epochs <= 0:
            return 1.0
        progress = (current_epoch - self.stop_value_start_epoch + 1) / float(self.stop_value_warmup_epochs)
        return max(0.0, min(progress, 1.0))

    def _get_stop_bce_scale(self, current_epoch):
        if self.stop_bce_weight <= 0.0:
            return 0.0
        if current_epoch < self.stop_bce_start_epoch:
            return 0.0
        if self.stop_bce_warmup_epochs <= 0:
            scale = 1.0
        else:
            progress = (current_epoch - self.stop_bce_start_epoch + 1) / float(self.stop_bce_warmup_epochs)
            scale = max(0.0, min(progress, 1.0))

        # Optional linear decay after warmup: scale decreases to 0 over decay_epochs.
        if self.stop_bce_decay_start_epoch > 0 and self.stop_bce_decay_epochs > 0 and current_epoch >= self.stop_bce_decay_start_epoch:
            decay_progress = (current_epoch - self.stop_bce_decay_start_epoch + 1) / float(self.stop_bce_decay_epochs)
            decay_scale = 1.0 - max(0.0, min(decay_progress, 1.0))
            scale = scale * decay_scale

        return scale

    def forward(self, model, sample, reduce=True):
        """
        sample keys:
        - net_input: keys with [B, T, ...]
        - target: {
            'target_token_id': [B, T],
            'step_rewards': [B, T],
            'num_parents': [B, T],
            ...
        }
        """
        net_input = sample["net_input"]
        target = sample["target"]
        current_epoch = self._get_current_epoch()
        stop_bce_scale = self._get_stop_bce_scale(current_epoch)
        effective_stop_bce_weight = self.stop_bce_weight * stop_bce_scale
        stop_value_scale = self._get_stop_value_scale(current_epoch)
        effective_stop_value_weight = self.stop_value_weight * stop_value_scale
        
        # 1. Forward Pass
        # logits: [B, T, V]
        # flows: [B, T] (State Flow F(s))
        logits, stop_logits, flows = model(**net_input)
        
        # 2. Extract Target Info
        target_token = target["target_token_id"] # [B, T]
        action_type = target["action_type"]
        stop_bce_mask = target.get("stop_bce_mask", None)
        stop_value_mask = target.get("stop_value_mask", None)
        step_rewards = target.get("step_rewards", None)
        pf = target.get("pf", None)
        pb = target["pb"]
        
        # Masks
        # Check matching shapes (in case of subtle padding differences)
        bsz, seq_len = target_token.size()
        logits = logits[:, :seq_len, :]
        stop_logits = stop_logits[:, :seq_len]
        flows = flows[:, :seq_len]
        if pf is None:
            pf = torch.ones_like(stop_logits)
        else:
            pf = pf[:, :seq_len].type_as(stop_logits)
        if stop_bce_mask is not None:
            stop_bce_mask = stop_bce_mask[:, :seq_len].float()
        if stop_value_mask is not None:
            stop_value_mask = stop_value_mask[:, :seq_len].float()
        
        pad_mask = action_type.ge(0) # [B, T]
        lengths = pad_mask.sum(dim=1).long() # [B]

        reward_step_weight = torch.ones_like(stop_logits)
        if self.stop_reward_weight_power > 0.0 and step_rewards is not None:
            valid_lengths = lengths.clamp(min=1)
            row_idx = torch.arange(bsz, device=step_rewards.device)
            final_rewards_for_weight = step_rewards[row_idx, valid_lengths - 1].type_as(stop_logits)
            traj_reward_weight = final_rewards_for_weight.clamp(min=1e-12).pow(self.stop_reward_weight_power)
            traj_reward_weight = traj_reward_weight / traj_reward_weight.mean().clamp(min=1e-12)
            reward_step_weight = traj_reward_weight.unsqueeze(1).expand(-1, seq_len)
        reward_step_weight = reward_step_weight * pad_mask.float()
        
        # 3. Compute Log Probabilities
        # P_F(s'|s)
        safe_target = target_token.masked_fill(target_token.lt(0), 0)
        candidate_mask = net_input.get("candidate_mask", None)
        if candidate_mask is not None:
            candidate_mask = candidate_mask[:, :seq_len, :].type_as(logits)
            # Token probability should be conditioned on the chosen anchor-group candidate set.
            valid_token_mask = torch.isfinite(candidate_mask) & candidate_mask.eq(0)
            masked_logits = logits.masked_fill(~valid_token_mask, float("-inf"))
            log_denom = torch.logsumexp(masked_logits, dim=-1)
            target_logit = logits.gather(-1, safe_target.unsqueeze(-1)).squeeze(-1)
            log_pf_token = target_logit - log_denom
            log_pf_token = torch.where(torch.isfinite(log_pf_token), log_pf_token, torch.zeros_like(log_pf_token))
        else:
            log_prob = F.log_softmax(logits, dim=-1)
            log_pf_token = log_prob.gather(-1, safe_target.unsqueeze(-1)).squeeze(-1) # [B, T]

        is_stop = action_type.eq(1)
        is_continue = action_type.eq(0)
        log_p_stop = F.logsigmoid(stop_logits)
        log_p_continue = F.logsigmoid(-stop_logits)
        stop_prob = torch.sigmoid(stop_logits)

        log_pf_group = torch.log(pf.clamp(min=1e-9))

        log_pf = torch.zeros_like(log_p_stop)
        log_pf = torch.where(is_stop, log_p_stop, log_pf)
        # Continue forward probability follows:
        #   P_F = P(continue) * (1 / num_valid_groups) * P(token | chosen_group)
        log_pf = torch.where(is_continue, log_p_continue + log_pf_group + log_pf_token, log_pf)
        log_pf = log_pf * pad_mask.float()

        stop_mask = is_stop & pad_mask
        continue_mask = is_continue & pad_mask
        stop_count = stop_mask.sum().float()
        continue_count = continue_mask.sum().float()
        valid_count = pad_mask.sum().float()
        mean_stop_prob = (stop_prob * pad_mask.float()).sum() / valid_count.clamp(min=1.0)
        mean_stop_prob_on_stop = (stop_prob * stop_mask.float()).sum() / stop_count.clamp(min=1.0)
        mean_stop_prob_on_continue = (stop_prob * continue_mask.float()).sum() / continue_count.clamp(min=1.0)
        
        # P_B(s|s')
        # Direct PB logic
        log_pb = torch.log(pb.clamp(min=1e-9))
        log_pb = log_pb * pad_mask.float()
        
        # 4. Compute Invariant V(k) = F(s_k) - CumSum(logPf - logPb)
        diff = log_pf - log_pb # [B, T]
        
        # Cumulative Sum (Prepend 0)
        # cum_diff[k] is sum of diffs for transitions 0..k-1
        cum_diff = torch.zeros(bsz, seq_len + 1, device=diff.device)
        cum_diff[:, 1:] = torch.cumsum(diff, dim=1)
        
        # Construct Extended Flows Array F_ext [B, T+1]
        # F_ext[k] = F(s_k).
        # We have predictions for s_0 ... s_{L-1}.
        # We need to set F(s_L) = Reward.
        F_ext = torch.zeros(bsz, seq_len + 1, device=diff.device)
        F_ext[:, :seq_len] = flows * pad_mask.float()
        
        # Place Reward at index L
        # Reward should be grabbed from step_rewards at the last valid step (index L-1)
        # Note: step_rewards is [B, T].
        if step_rewards is not None:
            # Gather reward from the last valid step of each trajectory
            # valid indices are lengths-1.
            # Handle 0-length trajectories if any? (Shouldn't happen in training)
            valid_lengths = lengths.clamp(min=1)
            row_idx = torch.arange(bsz, device=step_rewards.device)
            final_rewards = step_rewards[row_idx, valid_lengths - 1]
            final_log_rewards = torch.log(final_rewards.clamp(min=1e-12))
            
            # Assign to F_ext at index L (which is length)
            F_ext[row_idx, lengths] = final_log_rewards
        
        # Compute Invariant
        # I[k] = F[k] - CumDiff[k].
        I = F_ext - cum_diff
        
        # 5. Calculate SubTB Loss (All Pairs Variance / Pairwise)
        # Loss = Sum_{u<v} (I[u] - I[v])^2
        # Vectorized batch loop for efficiency (avoid huge [B, T, T] if possible, or use it if T is small)
        
        # Since T is usually small (<64), [B, T, T] is fine.
        loss = torch.tensor(0.0, device=logits.device)
        n_samples = torch.tensor(0.0, device=logits.device)
        
        # Use simple Variance estimate: Var(I) * Count?
        # Exact SubTB uses the pairwise sum.
        # Sum_{u<v} (I_u - I_v)^2 = N * Var(I) * N?
        # let's iterate batch to be precise on lengths.
        
        for i in range(bsz):
            L = lengths[i]
            if L < 1: continue
            
            # Extract valid invariants for this trajectory: indices 0 to L
            valid_I = I[i, :L+1] 
            
            # All pairs loss
            # Matrix: [L+1, L+1]
            # Only upper triangle j > i
            # And limit j - i <= max_len
            
            diff_mat = valid_I.unsqueeze(0) - valid_I.unsqueeze(1) # [j, i]? No broadcast -> [L+1, L+1]
            sq_diff = diff_mat.pow(2)
            
            # Mask
            indices = torch.arange(L+1, device=valid_I.device)
            j = indices.unsqueeze(0) # row
            i_idx = indices.unsqueeze(1) # col
            
            # We want sum over i < j <= i + K
            delta = j - i_idx
            mask = (delta > 0) & (delta <= self.max_len)
            
            if mask.any():
                loss += sq_diff[mask].sum()
                n_samples += mask.sum()

        if n_samples == 0:
            # Match other losses: keep loss on device and connected to graph
            subtb_loss = logits.sum() * 0.0
        elif reduce:
            subtb_loss = loss / n_samples * self.subtb_lambda
        else:
            subtb_loss = loss

        stop_targets = is_stop.float()
        stop_bce_elem = F.binary_cross_entropy_with_logits(stop_logits, stop_targets, reduction="none")
        if self.stop_bce_pos_weight != 1.0:
            pos_scale = 1.0 + (self.stop_bce_pos_weight - 1.0) * stop_targets
            stop_bce_elem = stop_bce_elem * pos_scale
        stop_bce_elem = stop_bce_elem * reward_step_weight
        bce_valid_mask = pad_mask.float() if stop_bce_mask is None else (pad_mask.float() * stop_bce_mask)
        bce_valid = bce_valid_mask.gt(0.0)
        bce_pos_valid = bce_valid & is_stop
        bce_neg_valid = bce_valid & is_continue

        bce_pos_count = bce_pos_valid.sum().float()
        bce_neg_count = bce_neg_valid.sum().float()
        bce_valid_count = bce_pos_count + bce_neg_count

        if bce_pos_count.item() > 0 and bce_neg_count.item() > 0:
            pos_loss = stop_bce_elem[bce_pos_valid].sum() / reward_step_weight[bce_pos_valid].sum().clamp(min=1e-12)
            neg_loss = stop_bce_elem[bce_neg_valid].sum() / reward_step_weight[bce_neg_valid].sum().clamp(min=1e-12)
            stop_bce = 0.5 * (pos_loss + neg_loss)
        elif bce_pos_count.item() > 0:
            stop_bce = stop_bce_elem[bce_pos_valid].sum() / reward_step_weight[bce_pos_valid].sum().clamp(min=1e-12)
        elif bce_neg_count.item() > 0:
            stop_bce = stop_bce_elem[bce_neg_valid].sum() / reward_step_weight[bce_neg_valid].sum().clamp(min=1e-12)
        else:
            stop_bce = stop_logits.sum() * 0.0

        # One-step value-style auxiliary (log domain only).
        # We keep local-balance targets in log-space, then convert to soft labels
        # for stop head BCE so the optimization direction is explicit on stop_logits:
        #   stop_logits > 0 => prefer stop, stop_logits < 0 => prefer continue.
        # Continue edge:
        #   F(s_t) + log p_continue + log p_token = F(s_{t+1}) + log p_B
        #   => log p_continue* = F(s_{t+1}) - F(s_t) + log p_B - log p_token
        #   => p_stop* = 1 - exp(log p_continue*)
        # Stop edge:
        #   F(s_t) + log p_stop = log R_terminal + log p_B
        #   => log p_stop* = log R_terminal - F(s_t) + log p_B
        #   => p_stop* = exp(log p_stop*)
        stop_value_loss = torch.zeros((), device=logits.device, dtype=flows.dtype)
        stop_value_count = torch.tensor(0.0, device=logits.device)
        stop_value_norm = torch.tensor(0.0, device=logits.device)
        if step_rewards is not None:
            flow_curr_detached = flows.detach()
            flow_next_detached = torch.zeros_like(flow_curr_detached)
            flow_next_detached[:, :-1] = flow_curr_detached[:, 1:]

            log_pb_detached = log_pb.detach()
            log_pf_group_detached = log_pf_group.detach()
            log_pf_token_detached = log_pf_token.detach()

            continue_next_valid = is_continue & pad_mask
            continue_next_valid[:, -1] = False
            continue_next_valid[:, :-1] &= pad_mask[:, 1:]

            target_log_p_continue = (
                flow_next_detached
                - flow_curr_detached
                + log_pb_detached
                - log_pf_group_detached
                - log_pf_token_detached
            ).clamp(min=self.stop_value_clamp_min, max=self.stop_value_clamp_max)
            continue_value_valid = continue_next_valid & torch.isfinite(target_log_p_continue) & torch.isfinite(stop_logits)

            if continue_value_valid.any():
                target_stop_prob_continue = (1.0 - torch.exp(target_log_p_continue)).clamp(min=1e-4, max=1.0 - 1e-4)
                continue_loss_elem = F.binary_cross_entropy_with_logits(
                    stop_logits[continue_value_valid],
                    target_stop_prob_continue[continue_value_valid],
                    reduction="none",
                )
                continue_weights = reward_step_weight[continue_value_valid]
                continue_loss = (continue_loss_elem * continue_weights).sum()
                stop_value_loss = stop_value_loss + continue_loss
                stop_value_norm = stop_value_norm + continue_weights.sum().float()
                stop_value_count = stop_value_count + continue_value_valid.sum().float()

            stop_valid = is_stop & pad_mask
            if stop_value_mask is not None:
                stop_valid = stop_valid & stop_value_mask.gt(0.0)
            if stop_valid.any():
                log_step_rewards = torch.log(step_rewards.clamp(min=1e-12))
                target_log_p_stop = (
                    log_step_rewards.detach()
                    - flow_curr_detached
                    + log_pb_detached
                ).clamp(min=self.stop_value_clamp_min, max=self.stop_value_clamp_max)
                stop_value_valid = stop_valid & torch.isfinite(target_log_p_stop) & torch.isfinite(stop_logits)
            else:
                stop_value_valid = stop_valid

            if stop_value_valid.any():
                target_stop_prob_stop = torch.exp(target_log_p_stop).clamp(min=1e-4, max=1.0 - 1e-4)
                stop_loss_elem = F.binary_cross_entropy_with_logits(
                    stop_logits[stop_value_valid],
                    target_stop_prob_stop[stop_value_valid],
                    reduction="none",
                )
                stop_weights = reward_step_weight[stop_value_valid]
                stop_loss = (stop_loss_elem * stop_weights).sum()
                stop_value_loss = stop_value_loss + stop_loss
                stop_value_norm = stop_value_norm + stop_weights.sum().float()
                stop_value_count = stop_value_count + stop_value_valid.sum().float()

            stop_value_loss = stop_value_loss / stop_value_norm.clamp(min=1.0)

        total_loss = subtb_loss + effective_stop_bce_weight * stop_bce + effective_stop_value_weight * stop_value_loss
            
        logging_output = {
            "loss": total_loss.detach(),
            "loss_sum": (total_loss.detach() * n_samples.detach()),
            "subtb_loss": subtb_loss.detach(),
            "subtb_loss_sum": (subtb_loss.detach() * n_samples.detach()),
            "stop_bce_loss": stop_bce.detach(),
            "stop_bce_loss_sum": (stop_bce.detach() * bce_valid_count.detach()),
            "stop_bce_valid_count": bce_valid_count.detach(),
            "stop_bce_pos_count": bce_pos_count.detach(),
            "stop_bce_neg_count": bce_neg_count.detach(),
            "stop_bce_scale_sum": bce_valid_count.detach() * stop_bce_scale,
            "stop_bce_effective_weight_sum": bce_valid_count.detach() * effective_stop_bce_weight,
            "stop_value_loss": stop_value_loss.detach(),
            "stop_value_loss_sum": (stop_value_loss.detach() * stop_value_norm.detach()),
            "stop_value_count": stop_value_count.detach(),
            "stop_value_norm": stop_value_norm.detach(),
            "stop_value_scale_sum": stop_value_norm.detach() * stop_value_scale,
            "stop_value_effective_weight_sum": stop_value_norm.detach() * effective_stop_value_weight,
            "sample_size": n_samples.detach(),
            "stop_count": stop_count.detach(),
            "continue_count": continue_count.detach(),
            "valid_count": valid_count.detach(),
            "mean_stop_prob_sum": (mean_stop_prob.detach() * valid_count.detach()),
            "mean_stop_prob_on_stop_sum": (mean_stop_prob_on_stop.detach() * stop_count.detach()),
            "mean_stop_prob_on_continue_sum": (mean_stop_prob_on_continue.detach() * continue_count.detach()),
        }
        # Return 1 as sample_size to avoid double normalization (since we already divided by n_samples)
        # and to avoid DDP device mismatch issues (since 1 is an int, not a tensor)
        return total_loss, 1, logging_output

    @staticmethod
    def reduce_metrics(logging_outputs, split="valid") -> None:
        """Aggregate logging outputs from data parallel training."""
        loss_sum = sum(log.get("loss_sum", 0) for log in logging_outputs)
        subtb_loss_sum = sum(log.get("subtb_loss_sum", 0) for log in logging_outputs)
        stop_bce_loss_sum = sum(log.get("stop_bce_loss_sum", 0) for log in logging_outputs)
        stop_bce_valid_count = sum(log.get("stop_bce_valid_count", 0) for log in logging_outputs)
        stop_bce_pos_count = sum(log.get("stop_bce_pos_count", 0) for log in logging_outputs)
        stop_bce_neg_count = sum(log.get("stop_bce_neg_count", 0) for log in logging_outputs)
        stop_bce_scale_sum = sum(log.get("stop_bce_scale_sum", 0) for log in logging_outputs)
        stop_bce_effective_weight_sum = sum(log.get("stop_bce_effective_weight_sum", 0) for log in logging_outputs)
        stop_value_loss_sum = sum(log.get("stop_value_loss_sum", 0) for log in logging_outputs)
        stop_value_count = sum(log.get("stop_value_count", 0) for log in logging_outputs)
        stop_value_norm = sum(log.get("stop_value_norm", 0) for log in logging_outputs)
        stop_value_scale_sum = sum(log.get("stop_value_scale_sum", 0) for log in logging_outputs)
        stop_value_effective_weight_sum = sum(log.get("stop_value_effective_weight_sum", 0) for log in logging_outputs)
        sample_size = sum(log.get("sample_size", 0) for log in logging_outputs)
        stop_count = sum(log.get("stop_count", 0) for log in logging_outputs)
        continue_count = sum(log.get("continue_count", 0) for log in logging_outputs)
        valid_count = sum(log.get("valid_count", 0) for log in logging_outputs)
        mean_stop_prob_sum = sum(log.get("mean_stop_prob_sum", 0) for log in logging_outputs)
        mean_stop_prob_on_stop_sum = sum(log.get("mean_stop_prob_on_stop_sum", 0) for log in logging_outputs)
        mean_stop_prob_on_continue_sum = sum(log.get("mean_stop_prob_on_continue_sum", 0) for log in logging_outputs)
        if sample_size > 0:
            loss_avg = loss_sum / sample_size
            subtb_loss_avg = subtb_loss_sum / sample_size
            metrics.log_scalar("subtb_loss", loss_avg, sample_size, round=3)
            metrics.log_scalar("loss", loss_avg, sample_size, round=3)
            metrics.log_scalar("subtb_core_loss", subtb_loss_avg, sample_size, round=3)
            if "valid" in split or "test" in split:
                metrics.log_scalar(f"{split}_loss", loss_avg, sample_size, round=3)
                if split == "valid":
                    metrics.log_scalar("valid_loss", loss_avg, sample_size, round=3)
        if stop_bce_valid_count > 0:
            metrics.log_scalar("stop_bce_loss", stop_bce_loss_sum / stop_bce_valid_count, stop_bce_valid_count, round=4)
            metrics.log_scalar("stop_bce_scale", stop_bce_scale_sum / stop_bce_valid_count, stop_bce_valid_count, round=4)
            metrics.log_scalar("stop_bce_effective_weight", stop_bce_effective_weight_sum / stop_bce_valid_count, stop_bce_valid_count, round=4)
        if stop_bce_pos_count > 0:
            metrics.log_scalar("stop_bce_pos_count", stop_bce_pos_count, 1, round=0)
        if stop_bce_neg_count > 0:
            metrics.log_scalar("stop_bce_neg_count", stop_bce_neg_count, 1, round=0)
        if stop_value_norm > 0:
            metrics.log_scalar("stop_value_loss", stop_value_loss_sum / stop_value_norm, stop_value_norm, round=4)
            metrics.log_scalar("stop_value_scale", stop_value_scale_sum / stop_value_norm, stop_value_norm, round=4)
            metrics.log_scalar("stop_value_effective_weight", stop_value_effective_weight_sum / stop_value_norm, stop_value_norm, round=4)
        if stop_value_count > 0:
            metrics.log_scalar("stop_value_count", stop_value_count, 1, round=0)
        if valid_count > 0:
            metrics.log_scalar("stop_ratio", stop_count / valid_count, valid_count, round=4)
            metrics.log_scalar("continue_ratio", continue_count / valid_count, valid_count, round=4)
            metrics.log_scalar("mean_stop_prob", mean_stop_prob_sum / valid_count, valid_count, round=4)
        if stop_count > 0:
            metrics.log_scalar("mean_stop_prob_on_stop", mean_stop_prob_on_stop_sum / stop_count, stop_count, round=4)
        if continue_count > 0:
            metrics.log_scalar("mean_stop_prob_on_continue", mean_stop_prob_on_continue_sum / continue_count, continue_count, round=4)
