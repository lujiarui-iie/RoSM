"""PyTorch and sequence utilities for pi-Distill.

Kept free of top-level Ray / TensorDict / FSDP imports (matching ``role_opsd_utils.py``)
so unit tests run cleanly in any Python environment while training modules reuse
the exact same functions.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Optional, Tuple

import numpy as np
import torch


VALID_LOSS_VARIANTS = {"alg1", "eq3"}
VALID_EQ3_KL_MODES = {"full_vocab_topk", "renorm_topk"}
VALID_REWARD_KL_AGG_MODES = {"traj_token_mean", "turn_token_mean", "turn_token_sum"}
VALID_POP_ZERO_MODES = {"env_variance", "env_score_variance", "post_kl_advantage"}


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.float().sum()
    if float(denom.item()) == 0.0:
        return values.sum() * 0.0
    return (values * mask.float()).sum() / denom


def _agg_loss(loss_mat: torch.Tensor, loss_mask: torch.Tensor, loss_agg_mode: str) -> torch.Tensor:
    mask_f = loss_mask.float()
    if loss_agg_mode == "token-mean":
        return _masked_mean(loss_mat, mask_f)
    if loss_agg_mode == "seq-mean-token-sum":
        return torch.mean(torch.sum(loss_mat * mask_f, dim=-1))
    if loss_agg_mode == "seq-mean-token-mean":
        seq_losses = torch.sum(loss_mat * mask_f, dim=-1) / torch.sum(mask_f, dim=-1).clamp_min(1.0)
        return torch.mean(seq_losses)
    if loss_agg_mode == "seq-mean-token-sum-norm":
        seq_losses = torch.sum(loss_mat * mask_f, dim=-1)
        return torch.sum(seq_losses) / loss_mask.shape[-1]
    raise ValueError(f"Invalid loss_agg_mode: {loss_agg_mode}")


def _compute_position_id_with_mask(mask: torch.Tensor) -> torch.Tensor:
    return torch.clip(torch.cumsum(mask, dim=-1) - 1, min=0, max=None)


def compute_pi_distill_alpha(
    step: int,
    *,
    alpha: float = 0.5,
    alpha_start: Optional[float] = None,
    warmup_steps: int = 0,
) -> float:
    """Compute step-wise interpolation weight alpha in [0, 1] for J_pi-Distill."""
    alpha_end = float(alpha)
    if not (math.isfinite(alpha_end) and 0.0 <= alpha_end <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha!r}")
    if alpha_start is None or int(warmup_steps) <= 0:
        return alpha_end
    start_val = float(alpha_start)
    if not (math.isfinite(start_val) and 0.0 <= start_val <= 1.0):
        raise ValueError(f"alpha_start must be in [0, 1], got {alpha_start!r}")
    if start_val == alpha_end:
        return alpha_end
    progress = min(1.0, max(0.0, (max(int(step), 1) - 1) / float(warmup_steps)))
    return start_val + (alpha_end - start_val) * progress


def compute_pi_distill_clipped_pg_loss(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    cliprange: float = 0.2,
    cliprange_low: Optional[float] = None,
    cliprange_high: Optional[float] = None,
    clip_ratio_c: float = 3.0,
    loss_agg_mode: str = "token-mean",
    log_ratio_clamp: float = 20.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Numerically safe clipped policy loss for both on-policy and off-policy IS ratios."""
    if clip_ratio_c <= 1.0:
        raise ValueError(f"clip_ratio_c must be > 1.0, got {clip_ratio_c}")
    if cliprange_low is None:
        cliprange_low = cliprange
    if cliprange_high is None:
        cliprange_high = cliprange

    valid_mask = response_mask.bool()
    raw_log_ratio = torch.where(valid_mask, log_prob - old_log_prob.detach(), torch.zeros_like(log_prob))
    safe_log_ratio = raw_log_ratio.clamp(min=-log_ratio_clamp, max=log_ratio_clamp)
    ratio = torch.exp(safe_log_ratio)
    ppo_kl = _masked_mean(-raw_log_ratio.detach(), response_mask)

    pg_losses1 = -advantages * ratio
    pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - cliprange_low, 1.0 + cliprange_high)
    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)
    pg_clipfrac = _masked_mean(torch.gt(pg_losses2, pg_losses1).float(), response_mask)

    pg_losses3 = -advantages * clip_ratio_c
    clip_pg_losses2 = torch.min(pg_losses3, clip_pg_losses1)
    pg_clipfrac_lower = _masked_mean(
        torch.gt(clip_pg_losses1, pg_losses3) * (advantages < 0).float(),
        response_mask,
    )

    pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)
    pg_loss = _agg_loss(loss_mat=pg_losses, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
    return pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower


def compute_chunked_rb_reverse_kl_and_stats(
    teacher_resp_logits: torch.Tensor,
    student_resp_logits: torch.Tensor,
    valid_labels: torch.Tensor,
    *,
    chunk_size: int = 256,
    topk: Optional[int] = None,
) -> dict[str, torch.Tensor]:
    """Compute exact Rao-Blackwellized categorical reverse KL D_KL(p_T || p_S) in chunks."""
    if teacher_resp_logits.shape != student_resp_logits.shape:
        raise ValueError(
            f"Teacher/Student response logits shape mismatch: "
            f"{teacher_resp_logits.shape} vs {student_resp_logits.shape}"
        )
    n_valid, vocab_size = teacher_resp_logits.shape
    device = teacher_resp_logits.device
    if valid_labels.shape != (n_valid,):
        raise ValueError(f"valid_labels shape {valid_labels.shape} != ({n_valid},)")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    rb_kl = torch.zeros(n_valid, dtype=torch.float32, device=device)
    teacher_lp = torch.zeros(n_valid, dtype=torch.float32, device=device)
    student_lp = torch.zeros(n_valid, dtype=torch.float32, device=device)
    teacher_ent = torch.zeros(n_valid, dtype=torch.float32, device=device)
    student_ent = torch.zeros(n_valid, dtype=torch.float32, device=device)

    k = min(int(topk), vocab_size) if topk is not None else None
    topk_ids = torch.zeros((n_valid, k), dtype=torch.int32, device=device) if k is not None else None
    topk_logits = (
        torch.zeros((n_valid, k), dtype=teacher_resp_logits.dtype, device=device) if k is not None else None
    )

    for start in range(0, n_valid, chunk_size):
        stop = min(start + chunk_size, n_valid)
        t_chunk = teacher_resp_logits[start:stop].float()
        s_chunk = student_resp_logits[start:stop].float()
        lbl_chunk = valid_labels[start:stop].long()

        log_pt = torch.log_softmax(t_chunk, dim=-1)
        log_ps = torch.log_softmax(s_chunk, dim=-1)
        pt = log_pt.exp()
        ps = log_ps.exp()

        rb_kl[start:stop] = (pt * (log_pt - log_ps)).sum(dim=-1).clamp_min(0.0)
        teacher_lp[start:stop] = log_pt.gather(-1, lbl_chunk.unsqueeze(-1)).squeeze(-1)
        student_lp[start:stop] = log_ps.gather(-1, lbl_chunk.unsqueeze(-1)).squeeze(-1)
        teacher_ent[start:stop] = -(pt * log_pt).sum(dim=-1)
        student_ent[start:stop] = -(ps * log_ps).sum(dim=-1)

        if k is not None:
            vals, ids = torch.topk(teacher_resp_logits[start:stop], k=k, dim=-1)
            topk_ids[start:stop] = ids.to(torch.int32)
            topk_logits[start:stop] = vals

    out = {
        "rb_reverse_kl": rb_kl,
        "teacher_log_probs": teacher_lp,
        "student_log_probs": student_lp,
        "teacher_entropy": teacher_ent,
        "student_entropy": student_ent,
    }
    if k is not None:
        out["teacher_topk_ids"] = topk_ids
        out["teacher_topk_logits"] = topk_logits
    return out


def compute_eq3_forward_kl_loss(
    student_log_probs: torch.Tensor,
    student_sampled_logits: Optional[torch.Tensor],
    student_topk_logits: torch.Tensor,
    teacher_topk_logits: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    loss_agg_mode: str = "token-mean",
    eq3_kl_mode: str = "full_vocab_topk",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable forward KL D_KL(sg(p_old^T) || p_theta^S) for Eq. (3)."""
    if eq3_kl_mode not in VALID_EQ3_KL_MODES:
        raise ValueError(f"eq3_kl_mode must be in {VALID_EQ3_KL_MODES}, got {eq3_kl_mode!r}")

    valid = response_mask.bool()
    if not valid.any():
        zero = student_log_probs.sum() * 0.0
        return zero, zero.detach()

    t_cand = teacher_topk_logits[valid].detach().float()
    log_pt = torch.log_softmax(t_cand, dim=-1)
    pt = log_pt.exp()
    s_cand = student_topk_logits[valid].float()

    if eq3_kl_mode == "full_vocab_topk":
        if student_sampled_logits is None:
            raise ValueError("student_sampled_logits is required for eq3_kl_mode='full_vocab_topk'")
        log_z_s = student_sampled_logits[valid].float() - student_log_probs[valid].float()
        log_ps = s_cand - log_z_s.unsqueeze(-1)
    else:
        log_ps = torch.log_softmax(s_cand, dim=-1)

    pos_kl = (pt * (log_pt - log_ps)).sum(dim=-1)
    kl_mat = torch.zeros_like(student_log_probs, dtype=torch.float32)
    kl_mat[valid] = pos_kl
    loss = _agg_loss(loss_mat=kl_mat, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
    mean_kl = pos_kl.detach().mean()
    return loss, mean_kl


def lookup_privileged_skill_text(
    obs_text: str,
    skill_provider,
    *,
    gamefile: Optional[str] = None,
    data_source: Optional[str] = None,
) -> str:
    """Resolve task skill text matching ``build_teacher_batch`` lookup priority."""
    if gamefile is not None:
        return skill_provider.get_privileged_info(str(gamefile))
    if data_source is not None:
        return skill_provider.get_privileged_info_from_data_source(str(data_source), obs_text)
    return skill_provider.get_privileged_info_from_prompt(obs_text)


def inject_pi_distill_skill_into_obs_text(
    obs_text: str,
    skill_provider,
    *,
    gamefile: Optional[str] = None,
    data_source: Optional[str] = None,
) -> str:
    """Prepend privileged skill text inside ``obs['text']`` matching ``SkillTrajectoryCollector``."""
    skill_text = lookup_privileged_skill_text(
        obs_text,
        skill_provider,
        gamefile=gamefile,
        data_source=data_source,
    )
    if not skill_text:
        return obs_text
    return f"[Privileged Skill Information]\n{skill_text}\n\n{obs_text}"


def attach_student_sequences(batch):
    """Construct full paired Student sequences from cached Student prompts + Teacher responses."""
    responses = batch.batch["responses"]
    resp_len = responses.size(1)
    resp_attn_mask = batch.batch["attention_mask"][:, -resp_len:]

    student_prompt_ids = batch.batch.pop("student_prompt_ids")
    student_prompt_mask = batch.batch.pop("student_prompt_mask")

    student_input_ids = torch.cat([student_prompt_ids, responses], dim=1)
    student_attention_mask = torch.cat([student_prompt_mask, resp_attn_mask], dim=1)
    student_position_ids = _compute_position_id_with_mask(student_attention_mask)

    batch.batch["student_input_ids"] = student_input_ids
    batch.batch["student_attention_mask"] = student_attention_mask
    batch.batch["student_position_ids"] = student_position_ids
    return batch


def apply_pi_distill_reward_kl(
    *,
    token_level_scores: torch.Tensor,
    rb_reverse_kl: torch.Tensor,
    response_mask: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_length: int,
    traj_uids: np.ndarray,
    turn_steps: Optional[np.ndarray],
    beta: float,
    reward_kl_agg: str = "traj_token_mean",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Subtract beta * D_KL(pi_old^T || pi_old^S) from sequence rewards."""
    if reward_kl_agg not in VALID_REWARD_KL_AGG_MODES:
        raise ValueError(
            f"reward_kl_agg must be one of {VALID_REWARD_KL_AGG_MODES}, got {reward_kl_agg!r}"
        )

    mask_f = response_mask.float()
    masked_kl = rb_reverse_kl.float() * mask_f
    token_mean_kl = _masked_mean(masked_kl, mask_f).item() if bool(response_mask.any()) else 0.0

    if beta == 0.0:
        return token_level_scores.clone(), {
            "pi_distill/rb_reverse_kl_token_mean": token_mean_kl,
            "pi_distill/reward_kl_penalty_mean": 0.0,
            "pi_distill/beta": float(beta),
        }

    if reward_kl_agg == "turn_token_sum":
        penalized = token_level_scores - float(beta) * masked_kl
        turn_penalties = float(beta) * masked_kl.sum(dim=-1)
        return penalized, {
            "pi_distill/rb_reverse_kl_token_mean": token_mean_kl,
            "pi_distill/reward_kl_penalty_mean": turn_penalties.mean().item(),
            "pi_distill/beta": float(beta),
        }

    bsz = token_level_scores.size(0)
    penalized = token_level_scores.clone()
    row_kl_sums = masked_kl.sum(dim=-1)
    row_tok_cnts = mask_f.sum(dim=-1)

    if reward_kl_agg == "traj_token_mean":
        seen_turn_keys = set()
        traj_kl_sum: dict[str, float] = defaultdict(float)
        traj_tok_cnt: dict[str, float] = defaultdict(float)
        for i in range(bsz):
            t_uid = str(traj_uids[i])
            t_step = int(turn_steps[i]) if turn_steps is not None else i
            dedup_key = (t_uid, t_step)
            if dedup_key in seen_turn_keys:
                continue
            seen_turn_keys.add(dedup_key)
            traj_kl_sum[t_uid] += float(row_kl_sums[i].item())
            traj_tok_cnt[t_uid] += float(row_tok_cnts[i].item())

        traj_kl_mean = {
            t_uid: traj_kl_sum[t_uid] / max(traj_tok_cnt[t_uid], 1.0) for t_uid in traj_kl_sum
        }
        applied_penalties = []
        for i in range(bsz):
            valid_resp_len = int(attention_mask[i, prompt_length:].sum().item())
            penalty = float(beta) * traj_kl_mean[str(traj_uids[i])]
            applied_penalties.append(penalty)
            if valid_resp_len > 0:
                penalized[i, valid_resp_len - 1] -= penalty
        mean_pen = float(np.mean(applied_penalties)) if applied_penalties else 0.0
    else:
        turn_kl_means = row_kl_sums / row_tok_cnts.clamp_min(1.0)
        applied_penalties = []
        for i in range(bsz):
            valid_resp_len = int(attention_mask[i, prompt_length:].sum().item())
            penalty = float(beta) * float(turn_kl_means[i].item())
            applied_penalties.append(penalty)
            if valid_resp_len > 0:
                penalized[i, valid_resp_len - 1] -= penalty
        mean_pen = float(np.mean(applied_penalties)) if applied_penalties else 0.0

    return penalized, {
        "pi_distill/rb_reverse_kl_token_mean": token_mean_kl,
        "pi_distill/reward_kl_penalty_mean": mean_pen,
        "pi_distill/beta": float(beta),
    }


def compute_env_variance_keep_mask(
    uids: np.ndarray,
    traj_uids: np.ndarray,
    episode_rewards: np.ndarray,
    response_mask: Optional[torch.Tensor] = None,
    tol: float = 1e-8,
) -> tuple[torch.Tensor, float, float]:
    """Build row-level mask keeping only groups whose raw episode_rewards have non-zero variance.

    Implements Paper Table 2 ``pop zero-advantage (always)`` prior to absorbing continuous
    ``-beta * D_KL`` so all-fail (or all-succeed) groups are popped instead of rewarding
    low-KL no-op loops.
    """
    n_rows = len(uids)
    device = response_mask.device if response_mask is not None else torch.device("cpu")
    if n_rows == 0:
        return torch.zeros(0, dtype=torch.bool, device=device), 0.0, 0.0

    seen = set()
    group_rewards: dict[str, list[float]] = defaultdict(list)
    for i in range(n_rows):
        pair = (str(uids[i]), str(traj_uids[i]))
        if pair in seen:
            continue
        seen.add(pair)
        group_rewards[str(uids[i])].append(float(episode_rewards[i]))

    active_groups = {
        gid for gid, vals in group_rewards.items() if len(vals) > 1 and (max(vals) - min(vals)) > tol
    }
    zero_group_ratio = (
        (len(group_rewards) - len(active_groups)) / float(len(group_rewards)) if group_rewards else 0.0
    )

    row_in_active_group = torch.tensor(
        [str(uids[i]) in active_groups for i in range(n_rows)],
        dtype=torch.bool,
        device=device,
    )
    if response_mask is not None:
        has_valid_tok = response_mask.float().sum(dim=-1) > 0
        keep_mask = row_in_active_group & has_valid_tok
    else:
        keep_mask = row_in_active_group

    popped_row_ratio = float((~keep_mask).float().mean().item())
    return keep_mask, zero_group_ratio, popped_row_ratio


def compute_env_score_variance_keep_mask(
    uids: np.ndarray,
    token_level_scores: torch.Tensor,
    response_mask: Optional[torch.Tensor] = None,
    tol: float = 1e-8,
) -> tuple[torch.Tensor, float, float]:
    """Identify rows in task groups with non-zero pre-KL score variance (env reward + invalid-action penalty)."""
    n_rows = len(uids)
    device = token_level_scores.device if isinstance(token_level_scores, torch.Tensor) else torch.device("cpu")
    if n_rows == 0:
        return torch.zeros((0,), dtype=torch.bool, device=device), 0.0, 0.0

    row_scores = token_level_scores.detach().float().sum(dim=-1).cpu().tolist()
    group_scores: dict[str, list[float]] = defaultdict(list)
    for i in range(n_rows):
        group_scores[str(uids[i])].append(float(row_scores[i]))

    active_groups = {
        gid for gid, vals in group_scores.items() if len(vals) > 1 and (max(vals) - min(vals)) > tol
    }
    zero_group_ratio = (
        (len(group_scores) - len(active_groups)) / float(len(group_scores)) if group_scores else 0.0
    )

    row_in_active_group = torch.tensor(
        [str(uids[i]) in active_groups for i in range(n_rows)],
        dtype=torch.bool,
        device=device,
    )
    if response_mask is not None:
        has_valid_tok = response_mask.float().sum(dim=-1) > 0
        keep_mask = row_in_active_group & has_valid_tok
    else:
        keep_mask = row_in_active_group

    popped_row_ratio = float((~keep_mask).float().mean().item())
    return keep_mask, zero_group_ratio, popped_row_ratio


def compute_zero_env_variance_ratio(
    uids: np.ndarray,
    traj_uids: np.ndarray,
    episode_rewards: np.ndarray,
    tol: float = 1e-8,
) -> float:
    """Read-only diagnostic: fraction of task groups whose raw episode rewards have zero variance."""
    _, zero_group_ratio, _ = compute_env_variance_keep_mask(
        uids=uids,
        traj_uids=traj_uids,
        episode_rewards=episode_rewards,
        response_mask=None,
        tol=tol,
    )
    return zero_group_ratio


def compute_nonzero_advantage_mask(
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    student_advantages: Optional[torch.Tensor] = None,
    tol: float = 1e-8,
) -> tuple[torch.Tensor, float]:
    """Identify rows with non-zero post-KL/post-penalty advantage (Paper Table 2 pop zero-advantage)."""
    mask_f = response_mask.float()
    row_max_adv = (advantages.detach().float().abs() * mask_f).amax(dim=-1)
    if student_advantages is not None:
        s_max_adv = (student_advantages.detach().float().abs() * mask_f).amax(dim=-1)
        row_max_adv = torch.maximum(row_max_adv, s_max_adv)
    has_valid_tok = mask_f.sum(dim=-1) > 0
    keep_mask = has_valid_tok & (row_max_adv > tol)
    zero_ratio = float((~keep_mask).float().mean().item()) if keep_mask.numel() > 0 else 0.0
    return keep_mask, zero_ratio


def validate_and_forward_pi_distill_config(config) -> None:
    """Validate algorithm.pi_distill settings and forward actor-side parameters."""
    from omegaconf import open_dict

    pi_cfg = config.algorithm.get("pi_distill", {})
    loss_variant = str(pi_cfg.get("loss_variant", "alg1"))
    if loss_variant not in VALID_LOSS_VARIANTS:
        raise ValueError(
            f"algorithm.pi_distill.loss_variant must be in {VALID_LOSS_VARIANTS}, got {loss_variant!r}"
        )

    alpha = float(pi_cfg.get("alpha", 0.5))
    if not (math.isfinite(alpha) and 0.0 <= alpha <= 1.0):
        raise ValueError(f"algorithm.pi_distill.alpha must be in [0, 1], got {alpha!r}")

    alpha_start = pi_cfg.get("alpha_start", 0.0)
    if alpha_start is not None:
        alpha_start_f = float(alpha_start)
        if not (math.isfinite(alpha_start_f) and 0.0 <= alpha_start_f <= 1.0):
            raise ValueError(
                f"algorithm.pi_distill.alpha_start must be in [0, 1] or null, got {alpha_start!r}"
            )

    beta = float(pi_cfg.get("beta", 0.25))
    if not math.isfinite(beta) or beta < 0.0:
        raise ValueError(f"algorithm.pi_distill.beta must be finite and >= 0, got {beta!r}")

    beta_fwd = float(pi_cfg.get("beta_fwd", 0.01))
    if not math.isfinite(beta_fwd) or beta_fwd < 0.0:
        raise ValueError(f"algorithm.pi_distill.beta_fwd must be finite and >= 0, got {beta_fwd!r}")

    env_reward_scale = float(pi_cfg.get("env_reward_scale", 1.0))
    if not math.isfinite(env_reward_scale) or env_reward_scale <= 0.0:
        raise ValueError(
            f"algorithm.pi_distill.env_reward_scale must be finite and > 0, got {env_reward_scale!r}"
        )

    reward_kl_agg = str(pi_cfg.get("reward_kl_agg", "traj_token_mean"))
    if reward_kl_agg not in VALID_REWARD_KL_AGG_MODES:
        raise ValueError(
            f"algorithm.pi_distill.reward_kl_agg must be in {VALID_REWARD_KL_AGG_MODES}, "
            f"got {reward_kl_agg!r}"
        )

    eq3_kl_mode = str(pi_cfg.get("eq3_kl_mode", "full_vocab_topk"))
    if eq3_kl_mode not in VALID_EQ3_KL_MODES:
        raise ValueError(
            f"algorithm.pi_distill.eq3_kl_mode must be in {VALID_EQ3_KL_MODES}, got {eq3_kl_mode!r}"
        )

    pop_zero_mode = str(pi_cfg.get("pop_zero_mode", "env_variance"))
    if pop_zero_mode not in VALID_POP_ZERO_MODES:
        raise ValueError(
            f"algorithm.pi_distill.pop_zero_mode must be in {VALID_POP_ZERO_MODES}, got {pop_zero_mode!r}"
        )

    topk = int(pi_cfg.get("topk", 64))
    kl_chunk_size = int(pi_cfg.get("kl_chunk_size", 256))
    if topk < 1 or kl_chunk_size < 1:
        raise ValueError("algorithm.pi_distill.topk and kl_chunk_size must be positive")

    if config.actor_rollout_ref.actor.strategy not in ["fsdp", "fsdp2"]:
        raise NotImplementedError("pi-Distill currently supports FSDP/FSDP2 actors only")
    if config.actor_rollout_ref.actor.ulysses_sequence_parallel_size != 1:
        raise ValueError("pi-Distill requires actor_rollout_ref.actor.ulysses_sequence_parallel_size=1")
    if config.actor_rollout_ref.model.get("use_fused_kernels", False):
        raise ValueError("pi-Distill requires actor_rollout_ref.model.use_fused_kernels=False")

    with open_dict(config):
        config.actor_rollout_ref.actor.pi_distill_alpha = alpha
        config.actor_rollout_ref.actor.pi_distill_beta = beta
        config.actor_rollout_ref.actor.pi_distill_beta_fwd = beta_fwd
        config.actor_rollout_ref.actor.pi_distill_loss_variant = loss_variant
        config.actor_rollout_ref.actor.pi_distill_eq3_kl_mode = eq3_kl_mode
        if "dual_stats_micro_batch_size_per_gpu" in pi_cfg:
            config.actor_rollout_ref.actor.pi_distill_dual_stats_micro_batch_size_per_gpu = int(
                pi_cfg["dual_stats_micro_batch_size_per_gpu"]
            )
