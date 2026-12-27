"""
Role-Sensitivity Subspace Modulation (RoSM) utilities.

Implements candidate renormalization, relative Fisher eigendecomposition,
per-token z-score soft scaling, and complementary subspace gradient modulation.
"""

from __future__ import annotations

import torch

from verl.trainer.ppo.core_algos import agg_loss


def compute_rosm_topk(
    logits: torch.Tensor,
    response_mask: torch.Tensor,
    topk: int = 64,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select Top-K candidate token IDs and temperature-scaled logits on valid response positions."""
    valid = response_mask.bool()
    response_logits = logits[valid]
    response_logits.div_(temperature)
    k = min(topk, logits.size(-1))
    output_ids = torch.zeros((*logits.shape[:2], k), dtype=torch.long, device=logits.device)
    output_logits = logits.new_zeros((*logits.shape[:2], k))
    if response_logits.size(0) > 0:
        values, ids = torch.topk(response_logits, k=k, dim=-1)
        output_ids[valid] = ids
        output_logits[valid] = values
    return output_ids, output_logits


def compute_zscore_soft_weights(eigenvalues: torch.Tensor) -> torch.Tensor:
    """Compute per-token bounded soft scaling weights h_i in [0, 1] on positive eigendirections."""
    mu = eigenvalues.mean(dim=-1, keepdim=True)
    variance = (eigenvalues - mu).square().mean(dim=-1, keepdim=True)
    std = variance.sqrt()
    valid = (eigenvalues > 0.0) & (std > 0.0)
    safe_std = torch.where(std > 0.0, std, torch.ones_like(std))
    standardized = ((eigenvalues - mu) / safe_std).clamp(0.0, 1.0)
    return torch.where(valid, standardized, torch.zeros_like(standardized))


def _prepare_rosm_gradients(
    student_log_probs: torch.Tensor,
    student_sampled_logits: torch.Tensor,
    student_candidate_logits: torch.Tensor,
    candidate_ids: torch.Tensor,
    response_ids: torch.Tensor,
    teacher_candidate_logits: torch.Tensor,
    response_mask: torch.Tensor,
    eigh_chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare candidate forward KL and stop-gradient subspace-modulated directions."""
    device = student_candidate_logits.device
    topk = student_candidate_logits.size(-1)
    shape = student_log_probs.shape

    positions = torch.nonzero(response_mask.bool().reshape(-1), as_tuple=False).flatten()
    s = student_candidate_logits.reshape(-1, topk).index_select(0, positions).float()
    t = teacher_candidate_logits.reshape(-1, topk).index_select(0, positions).float()
    ids = candidate_ids.reshape(-1, topk).index_select(0, positions).long()
    labels = response_ids.reshape(-1).index_select(0, positions).long()

    token_kl = torch.zeros(shape.numel(), dtype=torch.float32, device=device)
    policy_correction = torch.zeros_like(s)
    projected_kl = torch.zeros_like(s)
    if positions.numel() == 0:
        return token_kl.reshape(shape), positions, policy_correction, projected_kl

    # Candidate renormalization and forward KL: D_KL(p_bar_T || p_bar_S).
    log_s = torch.log_softmax(s, dim=-1)
    log_t = torch.log_softmax(t, dim=-1)
    p_s, p_t = log_s.exp(), log_t.exp()
    pos_kl = (p_t * (log_t - log_s)).sum(dim=-1)
    token_kl.index_copy_(0, positions, pos_kl)

    # Full-vocabulary log-prob gradient restricted to candidate support I, and candidate OPSD KL gradient.
    full_normalizer = (
        student_sampled_logits.reshape(-1).index_select(0, positions).float()
        - student_log_probs.reshape(-1).index_select(0, positions).float()
    )
    raw_policy = (ids == labels[:, None]).float() - torch.exp(s - full_normalizer[:, None])
    raw_kl = p_s - p_t

    if topk > 1:
        for start in range(0, positions.numel(), eigh_chunk_size):
            stop = min(start + eigh_chunk_size, positions.numel())
            ps, pt = p_s[start:stop], p_t[start:stop]

            # Relative sensitivity matrix F_rel = F_T - F_S.
            f_rel = torch.diag_embed(pt - ps)
            f_rel.add_(ps.unsqueeze(-1) * ps.unsqueeze(-2))
            f_rel.sub_(pt.unsqueeze(-1) * pt.unsqueeze(-2))
            f_rel = 0.5 * (f_rel + f_rel.transpose(-1, -2))

            eigenvalues, eigenvectors = torch.linalg.eigh(f_rel)
            h = compute_zscore_soft_weights(eigenvalues)

            # Complementary subspace modulation: +M_H on GRPO branch and (I - M_H) on OPSD branch.
            directions = torch.stack((raw_policy[start:stop], raw_kl[start:stop]), dim=-1)
            components = eigenvectors.transpose(-1, -2) @ directions
            components[..., 0].mul_(h)
            components[..., 1].mul_(1.0 - h)
            modulated = eigenvectors @ components

            policy_correction[start:stop] = modulated[..., 0]
            projected_kl[start:stop] = modulated[..., 1]
    else:
        projected_kl.copy_(raw_kl)

    return token_kl.reshape(shape), positions, policy_correction, projected_kl


class _RoSMObjective(torch.autograd.Function):
    """Preserve forward log-probs and candidate KL while applying modulated gradients in backward."""

    @staticmethod
    def forward(ctx, student_log_probs, student_candidate_logits, token_kl, positions, policy_correction, projected_kl):
        ctx.candidate_shape = student_candidate_logits.shape
        ctx.candidate_dtype = student_candidate_logits.dtype
        ctx.save_for_backward(positions, policy_correction, projected_kl)
        ctx.set_materialize_grads(False)
        return student_log_probs, token_kl

    @staticmethod
    def backward(ctx, grad_log_probs, grad_kl):
        positions, policy_correction, projected_kl = ctx.saved_tensors
        compact_grad = torch.zeros_like(policy_correction)
        if grad_log_probs is not None:
            compact_grad.add_(
                policy_correction * grad_log_probs.reshape(-1).index_select(0, positions).float()[:, None]
            )
        if grad_kl is not None:
            compact_grad.add_(
                projected_kl * grad_kl.reshape(-1).index_select(0, positions).float()[:, None]
            )
        candidate_grad = torch.zeros(
            ctx.candidate_shape, dtype=ctx.candidate_dtype, device=policy_correction.device
        )
        candidate_grad.reshape(-1, ctx.candidate_shape[-1]).index_copy_(
            0, positions, compact_grad.to(ctx.candidate_dtype)
        )
        return grad_log_probs, candidate_grad, None, None, None, None


def build_rosm_log_probs_and_opsd(
    student_log_probs: torch.Tensor,
    student_sampled_logits: torch.Tensor,
    student_candidate_logits: torch.Tensor,
    candidate_ids: torch.Tensor,
    response_ids: torch.Tensor,
    teacher_candidate_logits: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    eigh_chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare stop-gradient subspace-modulated student log-probabilities and candidate OPSD KL."""
    if eigh_chunk_size < 1:
        raise ValueError(f"eigh_chunk_size must be positive, got {eigh_chunk_size}")
    if student_candidate_logits.ndim != 3 or student_candidate_logits.size(-1) < 1:
        raise ValueError("candidate logits must have shape [batch, response, K] with K >= 1")
    if teacher_candidate_logits.shape != student_candidate_logits.shape or candidate_ids.shape != student_candidate_logits.shape:
        raise ValueError("student/teacher candidate logits and shared IDs must have identical shapes")
    if student_candidate_logits.shape[:2] != student_log_probs.shape:
        raise ValueError("candidates must align with response log probabilities")
    if student_sampled_logits.shape != student_log_probs.shape:
        raise ValueError("sampled-token logits must align with response log probabilities")
    if response_ids.shape != student_log_probs.shape or response_mask.shape != student_log_probs.shape:
        raise ValueError("response IDs and mask must align with response log probabilities")

    with torch.no_grad(), torch.autocast(device_type=student_candidate_logits.device.type, enabled=False):
        token_kl, positions, policy_correction, projected_kl = _prepare_rosm_gradients(
            student_log_probs=student_log_probs,
            student_sampled_logits=student_sampled_logits,
            student_candidate_logits=student_candidate_logits,
            candidate_ids=candidate_ids,
            response_ids=response_ids,
            teacher_candidate_logits=teacher_candidate_logits,
            response_mask=response_mask,
            eigh_chunk_size=int(eigh_chunk_size),
        )

    return _RoSMObjective.apply(
        student_log_probs,
        student_candidate_logits,
        token_kl,
        positions,
        policy_correction,
        projected_kl,
    )


def compute_rosm_opsd_loss(
    opsd_kl: torch.Tensor,
    response_mask: torch.Tensor,
    coefficient: float = 0.01,
    loss_agg_mode: str = "token-mean",
) -> torch.Tensor:
    """Aggregate candidate forward KL loss weighted by distillation coefficient beta."""
    loss = agg_loss(loss_mat=opsd_kl, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
    return loss * float(coefficient)
