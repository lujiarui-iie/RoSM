"""Per-layer MLP projection heads for PR-OPD.

With ``oprd_proj_mode="mlp"``, the student's hidden state at every supervised layer is
passed through a lightweight two-layer MLP (d -> hidden -> d, GELU) before being aligned
with the stop-gradient privileged teacher's hidden state at the same layer; the teacher
branch is untouched. The projectors are trained jointly with the policy using their own
AdamW optimizer.

The projectors are intentionally NOT registered inside the FSDP-wrapped actor module:
verl feeds ``actor_module.state_dict()`` into vLLM's ``load_weights`` during rollout
weight sync, and extra keys would break weight loading. Instead, projectors are saved
and restored alongside actor shards as ``oprd_projectors.pt``.
"""

from __future__ import annotations

from typing import List

import torch
import torch.distributed as dist
import torch.nn as nn


class _LayerMLP(nn.Module):
    """Two-layer MLP (d_in -> d_hidden -> d_out) with GELU activation."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_hidden, d_out)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, std=0.02)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class OPRDProjectors(nn.Module):
    """One MLP per supervised layer. ``layer_ids`` index HF ``hidden_states`` (1..L)."""

    def __init__(self, layer_ids: List[int], d: int, hidden: int = 512, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.layer_ids = list(layer_ids)
        self.proj = nn.ModuleDict({str(layer): _LayerMLP(d, hidden, d) for layer in self.layer_ids})
        self.to(dtype)

    def forward(self, layer: int, hs: torch.Tensor) -> torch.Tensor:
        module = self.proj[str(layer)]
        if module.fc1.weight.device != hs.device:
            module = module.to(hs.device)
        return module(hs.to(module.fc1.weight.dtype))

    def allreduce_grads(self) -> None:
        """Average projector gradients across DP ranks (projectors live outside FSDP)."""
        if not dist.is_initialized():
            return
        world = dist.get_world_size()
        if world <= 1:
            return
        for param in self.parameters():
            if param.grad is not None:
                dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                param.grad /= world
