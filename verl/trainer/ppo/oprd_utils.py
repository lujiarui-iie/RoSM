"""OPRD (On-Policy Representation Distillation) loss utilities for PR-OPD.

Instead of matching teacher/student token log-probabilities in the output space, PR-OPD
aligns the student's intermediate hidden states (optionally mapped through per-layer MLP
projectors) with the stop-gradient privileged teacher branch's hidden states on the same
sampled response tokens across transformer layers.

Loss (averaged over selected layers l and valid response tokens t):
    L = mean_l  masked_mean_t  w_t * s * || h_student^(l,t) - sg(h_teacher^(l,t)) ||^2
where:
    - normalize=True  -> s = 1 on L2-normalized vectors (equivalent to 2 - 2 * cos, in [0, 4])
    - normalize=False -> s = 1 / d
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F


def last_k_position_mask(response_mask: torch.Tensor, last_k: int) -> torch.Tensor:
    """Restrict a (bs, response_len) validity mask to the last ``last_k`` valid tokens per row."""
    if last_k <= 0:
        return response_mask
    rev_cum = response_mask.flip(-1).cumsum(dim=-1).flip(-1)
    return response_mask * (rev_cum <= last_k)


def compute_oprd_loss(
    student_hidden: Dict[int, torch.Tensor],
    teacher_hidden: Dict[int, torch.Tensor],
    response_mask: torch.Tensor,
    last_k: int = -1,
    normalize: bool = True,
    gate: Optional[torch.Tensor] = None,
    layer_weights: Optional[Dict[int, float]] = None,
    topk_frac: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    """Compute multi-layer representation alignment loss between student and teacher hidden states."""
    assert student_hidden.keys() == teacher_hidden.keys(), (
        f"layer mismatch: {sorted(student_hidden)} vs {sorted(teacher_hidden)}"
    )

    mask = last_k_position_mask(response_mask, last_k).float()
    weight = mask if gate is None else mask * gate.detach().float()
    denom = weight.sum().clamp(min=1.0)
    mask_denom = mask.sum().clamp(min=1.0)

    layer_losses = []
    sq_errs = []
    cos_sum = torch.zeros((), device=response_mask.device, dtype=torch.float32)

    for layer in sorted(student_hidden.keys()):
        hs = student_hidden[layer].float()
        ht = teacher_hidden[layer].detach().float()

        if normalize:
            hs_n = F.normalize(hs, dim=-1)
            ht_n = F.normalize(ht, dim=-1)
            sq_err = (hs_n - ht_n).pow(2).sum(dim=-1)
        else:
            d = hs.size(-1)
            sq_err = (hs - ht).pow(2).sum(dim=-1) / d

        sq_errs.append(sq_err)

        with torch.no_grad():
            cos = F.cosine_similarity(hs, ht, dim=-1)
            cos_sum = cos_sum + (cos * mask).sum() / mask_denom

    if topk_frac and 0.0 < topk_frac < 1.0:
        with torch.no_grad():
            score = torch.stack(sq_errs).mean(0)
            flat = score.reshape(-1)
            vmask = mask.reshape(-1) > 0
            if int(vmask.sum().item()) > 0:
                k = max(int(vmask.sum().item() * topk_frac), 1)
                thr = torch.topk(flat[vmask], k, largest=True).values.min()
                sel = (score >= thr).float() * mask
            else:
                sel = mask
        weight = sel if gate is None else sel * gate.detach().float()
        denom = weight.sum().clamp(min=1.0)

    for sq_err in sq_errs:
        layer_losses.append((sq_err * weight).sum() / denom)

    if layer_weights:
        w = torch.tensor(
            [float(layer_weights.get(layer, 1.0)) for layer in sorted(student_hidden.keys())],
            device=layer_losses[0].device,
            dtype=layer_losses[0].dtype,
        )
        loss = (torch.stack(layer_losses) * w).sum() / w.sum().clamp(min=1e-8)
    else:
        loss = torch.stack(layer_losses).mean()

    with torch.no_grad():
        metrics = {
            "oprd/loss": loss.detach().item(),
            "oprd/cos_sim": (cos_sum / max(len(layer_losses), 1)).item(),
            "oprd/num_layers": float(len(layer_losses)),
            "oprd/supervised_token_frac": (mask.sum() / response_mask.float().sum().clamp(min=1.0)).item(),
        }
        if topk_frac and 0.0 < topk_frac < 1.0:
            metrics["oprd/topk_frac"] = float(topk_frac)
            metrics["oprd/topk_kept"] = ((weight > 0).float().sum() / mask.sum().clamp(min=1.0)).item()
        if layer_weights:
            metrics["oprd/layer_weighted"] = 1.0
        if gate is not None:
            metrics["oprd/gate_mean"] = ((gate.float() * mask).sum() / mask_denom).item()

    return loss, metrics


def resolve_layer_spec(spec, num_layers: int) -> list[int]:
    """Resolve a layer-selection spec into HF ``hidden_states`` indices (1..num_layers)."""
    if spec is None:
        return [num_layers]
    if isinstance(spec, int):
        stride = max(spec, 1)
        layers = list(range(stride, num_layers + 1, stride))
        return layers or [num_layers]
    spec = str(spec).strip().lower()
    if spec == "last":
        return [num_layers]
    if spec == "all":
        return list(range(1, num_layers + 1))
    if spec == "even":
        return list(range(2, num_layers + 1, 2))
    layers = set()
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-")
            layers.update(range(int(a), int(b) + 1))
        else:
            layers.add(int(tok))
    resolved = sorted(layers)
    for layer in resolved:
        assert 1 <= layer <= num_layers, f"layer {layer} out of range [1, {num_layers}]"
    return resolved
