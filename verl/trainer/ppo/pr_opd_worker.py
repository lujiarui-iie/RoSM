"""Worker and Actor Subclasses for PR-OPD.

Subclasses ``DataParallelPPOActor``,
``ActorRolloutRefWorker``, and ``AsyncActorRolloutRefWorker`` without modifying any
existing files in ``verl/`` or ``agent_system/``.

Includes a mathematically equivalent peak-VRAM optimization: during ``update_policy``,
the ``torch.no_grad()`` teacher forward runs *before* the student forward pass, slicing
and detaching only the response-position hidden states and immediately releasing the
full-sequence teacher activations before building the student autograd graph.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch
import torch.distributed as dist
from omegaconf import OmegaConf, open_dict
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.single_controller.base.decorator import Dispatch, register
from verl.trainer.ppo.core_algos import (
    agg_loss,
    compute_policy_loss,
    compute_policy_loss_gspo,
    kl_penalty,
)
from verl.utils.debug import GPUMemoryLogger
from verl.utils.device import get_torch_device, is_cuda_available, is_npu_available
from verl.utils.fsdp_utils import (
    FSDPModule,
    fsdp2_clip_grad_norm_,
    load_fsdp_model_to_gpu,
    offload_fsdp_model_to_cpu,
)
from verl.utils.fs import copy_to_local
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import rearrange_micro_batches
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import (
    gather_outpus_and_unpad,
    ulysses_pad,
    ulysses_pad_and_slice_inputs,
)
from verl.workers.actor.dp_actor import DataParallelPPOActor
from verl.workers.fsdp_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker

if is_cuda_available:
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
elif is_npu_available:
    from transformers.integrations.npu_flash_attention import (
        index_first_axis,
        pad_input,
        rearrange,
        unpad_input,
    )


logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

__all__ = [
    "AsyncPROPDActorRolloutRefWorker",
    "PROPDActorRolloutRefWorker",
    "PROPDPPOActor",
]


def _unwrap_model_config(module: nn.Module):
    """Retrieve HuggingFace PretrainedConfig across raw, DDP, FSDP1, or FSDP2 wrappers."""
    for candidate in (
        module,
        getattr(module, "_fsdp_wrapped_module", None),
        getattr(module, "module", None),
    ):
        if candidate is not None and hasattr(candidate, "config"):
            return candidate.config
    raise AttributeError(f"Cannot locate .config on actor_module of type {type(module)}")


class PROPDPPOActor(DataParallelPPOActor):
    """DataParallelPPOActor subclass adding PR-OPD hidden-state alignment and MLP projectors."""

    def __init__(
        self,
        config,
        actor_module: nn.Module,
        actor_optimizer: Optional[torch.optim.Optimizer] = None,
    ):
        super().__init__(config=config, actor_module=actor_module, actor_optimizer=actor_optimizer)

        self.use_oprd_loss = bool(self.config.get("use_oprd_loss", False))
        self._oprd_projectors = None
        self._oprd_proj_optim = None
        self._oprd_layer_ids = None

        if self.use_oprd_loss:
            self.oprd_loss_coef = float(self.config.get("oprd_loss_coef", 0.01))
            self.oprd_layer_spec = self.config.get("oprd_layers", "all")
            self.oprd_last_k = int(self.config.get("oprd_last_k", -1))
            self.oprd_normalize = bool(self.config.get("oprd_normalize", True))

            proj_mode = self.config.get("oprd_proj_mode", None)
            if proj_mode in ("", "none", "None", False):
                proj_mode = None
            assert proj_mode in (None, "mlp"), f"unknown oprd_proj_mode: {proj_mode!r}"
            self.oprd_proj_mode = proj_mode
            self.oprd_proj_hidden = int(self.config.get("oprd_proj_hidden", 512))
            self.oprd_proj_lr = float(self.config.get("oprd_proj_lr", 1e-4))
            self.oprd_proj_allow_missing = bool(self.config.get("oprd_proj_allow_missing", False))

            if actor_optimizer is not None:
                print(
                    f"[PR-OPD] Actor initialized: use_oprd_loss=True coef={self.oprd_loss_coef} "
                    f"layers={self.oprd_layer_spec} last_k={self.oprd_last_k} "
                    f"normalize={self.oprd_normalize} proj={self.oprd_proj_mode}"
                )

    def _get_oprd_layer_ids(self) -> list[int]:
        if self._oprd_layer_ids is None:
            from verl.trainer.ppo.oprd_utils import resolve_layer_spec

            num_layers = int(_unwrap_model_config(self.actor_module).num_hidden_layers)
            self._oprd_layer_ids = resolve_layer_spec(self.oprd_layer_spec, num_layers)
            print(f"[PR-OPD] Supervised hidden_states layer indices: {self._oprd_layer_ids}")
        return self._oprd_layer_ids

    def _get_oprd_projectors(self, device: Optional[torch.device] = None):
        """Lazily initialize per-layer MLP projectors and their dedicated AdamW optimizer."""
        if getattr(self, "oprd_proj_mode", None) is None:
            return None
        if self._oprd_projectors is not None:
            return self._oprd_projectors

        from verl.trainer.ppo.oprd_projector import OPRDProjectors

        d = int(_unwrap_model_config(self.actor_module).hidden_size)
        layer_ids = self._get_oprd_layer_ids()
        if device is None:
            try:
                device = torch.device(get_torch_device().current_device())
            except Exception:
                device = next(self.actor_module.parameters()).device
        proj = OPRDProjectors(layer_ids, d, hidden=self.oprd_proj_hidden).to(device)
        self._oprd_proj_optim = torch.optim.AdamW(proj.parameters(), lr=self.oprd_proj_lr)
        n_millions = sum(p.numel() for p in proj.parameters()) / 1e6
        print(
            f"[PR-OPD] Trainable MLP projectors initialized: {len(layer_ids)} layers, "
            f"{n_millions:.2f}M params, lr={self.oprd_proj_lr}, device={device}"
        )
        self._oprd_projectors = proj
        return proj

    def oprd_proj_save(self, local_path: str) -> None:
        """Rank 0 writes trainable projectors + optimizer state into the actor checkpoint dir."""
        if self._oprd_proj_optim is None or self._oprd_projectors is None:
            return
        if dist.is_initialized() and dist.get_rank() != 0:
            return
        os.makedirs(local_path, exist_ok=True)
        path = os.path.join(local_path, "oprd_projectors.pt")
        torch.save(
            {
                "projectors": self._oprd_projectors.state_dict(),
                "optimizer": self._oprd_proj_optim.state_dict(),
                "proj_mode": self.oprd_proj_mode,
                "hidden": self.oprd_proj_hidden,
                "layers": list(self._get_oprd_layer_ids()),
            },
            path,
        )
        print(f"[PR-OPD] Saved projectors + optimizer to {path}")

    def oprd_proj_load(self, local_path: str) -> None:
        """Restore projectors on resume; allow missing when branching from a GRPO checkpoint."""
        if (
            not self.use_oprd_loss
            or getattr(self, "oprd_proj_mode", None) != "mlp"
            or float(getattr(self, "oprd_loss_coef", 0.0)) == 0.0
        ):
            return
        path = os.path.join(local_path, "oprd_projectors.pt")
        if not os.path.exists(path):
            msg = f"[PR-OPD] No projector state at {path}: projectors will start from random init"
            if self.oprd_proj_allow_missing or os.environ.get("OPRD_PROJ_ALLOW_MISSING", "0") == "1":
                print(msg + " (allowed: oprd_proj_allow_missing=True)")
                return
            raise RuntimeError(
                msg + " -- set +algorithm.pr_opd.proj_allow_missing=True when branching from a "
                "non-PR-OPD checkpoint."
            )
        proj = self._get_oprd_projectors()
        dev = next(proj.parameters()).device
        ck = torch.load(path, map_location=dev, weights_only=False)
        assert ck["layers"] == list(self._get_oprd_layer_ids()), (
            f"layer set mismatch: {ck['layers']} vs {self._get_oprd_layer_ids()}"
        )
        proj.load_state_dict(ck["projectors"])
        self._oprd_proj_optim.load_state_dict(ck["optimizer"])
        print(f"[PR-OPD] Restored projectors + optimizer from {path} ({len(ck['layers'])} layers)")

    def _forward_micro_batch_oprd(
        self,
        micro_batch: dict,
        temperature: float,
        calculate_entropy: bool = False,
        compute_log_probs: bool = True,
        return_hidden_layers: Optional[list[int]] = None,
    ):
        """Forward pass extracting response log-probs/entropy and/or response hidden states."""
        if return_hidden_layers is not None and self.use_fused_kernels:
            raise NotImplementedError("return_hidden_layers is not supported with use_fused_kernels=True")
        if calculate_entropy and not compute_log_probs:
            raise ValueError("calculate_entropy=True requires compute_log_probs=True")

        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch:
            for key in micro_batch["multi_modal_inputs"][0].keys():
                multi_modal_inputs[key] = torch.cat(
                    [inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0
                )

        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            log_probs = None

            if position_ids.dim() == 3:
                position_ids = position_ids.transpose(0, 1)

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)

                if position_ids.dim() == 3:
                    position_ids_rmpad = (
                        index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                        .transpose(0, 1)
                        .unsqueeze(1)
                    )
                else:
                    position_ids_rmpad = index_first_axis(
                        rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                    ).transpose(0, 1)

                input_ids_rmpad_rolled = None
                if compute_log_probs:
                    input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)

                if self.use_ulysses_sp:
                    is_vlm_model = "multi_modal_inputs" in micro_batch
                    if is_vlm_model:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    if compute_log_probs:
                        input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad_rolled,
                            position_ids_rmpad=None,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )

                if compute_log_probs:
                    input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)

                extra_args = {}
                if return_hidden_layers is not None:
                    extra_args["output_hidden_states"] = True
                if not compute_log_probs and self.tail_logits_arg is not None:
                    # Skip full-sequence LM head allocation during teacher hidden-state pass.
                    extra_args[self.tail_logits_arg] = 1

                output = self.actor_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )

                if compute_log_probs:
                    logits_rmpad = output.logits.squeeze(0)
                    logits_rmpad.div_(temperature)
                    log_probs_rmpad = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=not calculate_entropy,
                    )
                    if calculate_entropy:
                        entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)

                    if self.use_ulysses_sp:
                        log_probs_rmpad = gather_outpus_and_unpad(
                            log_probs_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size
                        )
                        if calculate_entropy:
                            entropy_rmpad = gather_outpus_and_unpad(
                                entropy_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size
                            )

                    if calculate_entropy:
                        full_entropy = pad_input(
                            hidden_states=entropy_rmpad.unsqueeze(-1),
                            indices=indices,
                            batch=batch_size,
                            seqlen=seqlen,
                        )
                        entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]

                    full_log_probs = pad_input(
                        hidden_states=log_probs_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                    log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]

                hidden = None
                if return_hidden_layers is not None:
                    hidden = {}
                    for layer_idx in return_hidden_layers:
                        h = output.hidden_states[layer_idx].squeeze(0)
                        if self.use_ulysses_sp:
                            h = gather_outpus_and_unpad(
                                h, gather_dim=0, unpad_dim=0, padding_size=pad_size
                            )
                        full_h = pad_input(
                            hidden_states=h,
                            indices=indices,
                            batch=batch_size,
                            seqlen=seqlen,
                        )
                        hidden[layer_idx] = full_h[:, -response_length - 1 : -1, :]
            else:
                extra_args = {}
                if return_hidden_layers is not None:
                    extra_args["output_hidden_states"] = True
                if not compute_log_probs and self.tail_logits_arg is not None:
                    extra_args[self.tail_logits_arg] = 1
                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )

                if compute_log_probs:
                    logits = output.logits
                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1 : -1, :]
                    log_probs = logprobs_from_logits(
                        logits,
                        micro_batch["responses"],
                        inplace_backward=not calculate_entropy,
                    )
                    if calculate_entropy:
                        entropy = verl_F.entropy_from_logits(logits)

                hidden = None
                if return_hidden_layers is not None:
                    hidden = {
                        layer_idx: output.hidden_states[layer_idx][:, -response_length - 1 : -1, :]
                        for layer_idx in return_hidden_layers
                    }

            if return_hidden_layers is not None:
                return entropy, log_probs, hidden
            return entropy, log_probs

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(
                self.actor_module.parameters(), max_norm=self.config.grad_clip
            )
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.actor_module.parameters(), max_norm=self.config.grad_clip
            )

        proj_optim = getattr(self, "_oprd_proj_optim", None)
        has_proj_grad = False
        if proj_optim is not None and self._oprd_projectors is not None:
            has_proj_grad = any(p.grad is not None for p in self._oprd_projectors.parameters())
            if has_proj_grad:
                self._oprd_projectors.allreduce_grads()
                torch.nn.utils.clip_grad_norm_(
                    self._oprd_projectors.parameters(), max_norm=self.config.grad_clip
                )

        if not torch.isfinite(grad_norm):
            print(f"WARN: rank {dist.get_rank() if dist.is_initialized() else 0} grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
            if proj_optim is not None:
                proj_optim.zero_grad()
        else:
            self.actor_optimizer.step()
            if proj_optim is not None and has_proj_grad:
                proj_optim.step()
                proj_optim.zero_grad()
        return grad_norm

    @GPUMemoryLogger(role="pr_opd dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        oprd_active = self.use_oprd_loss and ("teacher_input_ids" in data.batch.keys())
        if not oprd_active:
            # During GRPO warm-start (or pure GRPO control), run standard parent update_policy.
            return super().update_policy(data)

        from verl.trainer.ppo.oprd_utils import compute_oprd_loss

        self.actor_module.train()

        temperature = data.meta_info["temperature"]
        multi_turn = data.meta_info.get("multi_turn", False)

        select_keys = [
            "responses",
            "input_ids",
            "attention_mask",
            "position_ids",
            "old_log_probs",
            "advantages",
            "teacher_input_ids",
            "teacher_attention_mask",
            "teacher_position_ids",
        ]
        if multi_turn:
            select_keys.append("loss_mask")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        if "oprd_pos_mask" in data.batch.keys():
            select_keys.append("oprd_pos_mask")

        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        if has_multi_modal_inputs:
            num_mini_batches = data.batch.batch_size[0] // self.config.ppo_mini_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            dataloader = data.select(select_keys, non_tensor_select_keys).chunk(num_mini_batches)
        else:
            dataloader = batch.split(self.config.ppo_mini_batch_size)

        oprd_layer_ids = self._get_oprd_layer_ids()
        metrics = {}

        for _epoch in range(self.config.ppo_epochs):
            for _batch_idx, mini_batch in enumerate(dataloader):
                if has_multi_modal_inputs:
                    self.gradient_accumulation = (
                        self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    )
                    num_micro_batches = (
                        mini_batch.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu
                    )
                    micro_batches = mini_batch.select(select_keys, non_tensor_select_keys).chunk(
                        num_micro_batches
                    )
                elif self.config.use_dynamic_bsz:
                    max_token_len = (
                        self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    )
                    micro_batches, _ = rearrange_micro_batches(
                        batch=mini_batch, max_token_len=max_token_len
                    )
                else:
                    self.gradient_accumulation = (
                        self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    )
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()
                if self._oprd_proj_optim is not None:
                    self._oprd_proj_optim.zero_grad()

                for mb in micro_batches:
                    if isinstance(mb, DataProto):
                        mb = {
                            **mb.batch.to(get_torch_device().current_device()),
                            **mb.non_tensor_batch,
                        }
                    else:
                        mb = mb.to(get_torch_device().current_device())

                    responses = mb["responses"]
                    response_length = responses.size(1)
                    attention_mask = mb["attention_mask"]
                    if multi_turn:
                        response_mask = mb["loss_mask"][:, -response_length:]
                    else:
                        response_mask = attention_mask[:, -response_length:]

                    old_log_prob = mb["old_log_probs"]
                    advantages = mb["advantages"]

                    clip_ratio = self.config.clip_ratio
                    clip_ratio_low = (
                        self.config.clip_ratio_low
                        if self.config.clip_ratio_low is not None
                        else clip_ratio
                    )
                    clip_ratio_high = (
                        self.config.clip_ratio_high
                        if self.config.clip_ratio_high is not None
                        else clip_ratio
                    )
                    clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode
                    calculate_entropy = entropy_coeff != 0

                    # 1. Peak-VRAM safe order: run stop-gradient teacher forward FIRST so
                    #    full-sequence teacher activations are freed before student autograd.
                    teacher_micro_batch = {
                        "input_ids": mb["teacher_input_ids"],
                        "attention_mask": mb["teacher_attention_mask"],
                        "position_ids": mb["teacher_position_ids"],
                        "responses": responses,
                    }
                    if "multi_modal_inputs" in mb:
                        teacher_micro_batch["multi_modal_inputs"] = mb["multi_modal_inputs"]

                    with torch.no_grad():
                        _, _, teacher_hidden = self._forward_micro_batch_oprd(
                            micro_batch=teacher_micro_batch,
                            temperature=temperature,
                            calculate_entropy=False,
                            compute_log_probs=False,
                            return_hidden_layers=oprd_layer_ids,
                        )
                        teacher_hidden = {k: v.detach() for k, v in teacher_hidden.items()}

                    # 2. Student forward WITH grad, extracting log_prob + student_hidden.
                    entropy, log_prob, student_hidden = self._forward_micro_batch_oprd(
                        micro_batch=mb,
                        temperature=temperature,
                        calculate_entropy=calculate_entropy,
                        compute_log_probs=True,
                        return_hidden_layers=oprd_layer_ids,
                    )

                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                    if loss_mode == "vanilla":
                        policy_loss_fn = compute_policy_loss
                    elif loss_mode == "gspo":
                        policy_loss_fn = compute_policy_loss_gspo
                    else:
                        raise ValueError(f"Unsupported loss_mode: {loss_mode}")

                    pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = policy_loss_fn(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        response_mask=response_mask,
                        cliprange=clip_ratio,
                        cliprange_low=clip_ratio_low,
                        cliprange_high=clip_ratio_high,
                        clip_ratio_c=clip_ratio_c,
                        loss_agg_mode=loss_agg_mode,
                    )

                    pg_loss_coef = self.config.get("pg_loss_coef", 1.0)
                    if entropy_coeff != 0:
                        entropy_loss = agg_loss(
                            loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode
                        )
                        policy_loss = pg_loss * pg_loss_coef - entropy_loss * entropy_coeff
                    else:
                        policy_loss = pg_loss * pg_loss_coef

                    if self.config.use_kl_loss:
                        ref_log_prob = mb["ref_log_prob"]
                        kld = kl_penalty(
                            logprob=log_prob,
                            ref_logprob=ref_log_prob,
                            kl_penalty=self.config.kl_loss_type,
                        )
                        kl_loss = agg_loss(
                            loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode
                        )
                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics["actor/kl_loss"] = kl_loss.detach().item()
                        metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    # 3. PR-OPD multi-layer representation alignment loss.
                    oprd_token_mask = None
                    if "oprd_pos_mask" in mb:
                        oprd_token_mask = mb["oprd_pos_mask"].float()

                    projectors = self._get_oprd_projectors(device=responses.device)
                    if projectors is not None:
                        with torch.no_grad():
                            raw_loss, _ = compute_oprd_loss(
                                student_hidden={l: h.detach() for l, h in student_hidden.items()},
                                teacher_hidden=teacher_hidden,
                                response_mask=response_mask,
                                last_k=self.oprd_last_k,
                                normalize=True,
                                gate=oprd_token_mask,
                            )
                        metrics["oprd/raw_loss"] = raw_loss.item()
                        metrics["oprd/raw_cos"] = 1.0 - raw_loss.item() / 2.0
                        student_hidden = {l: projectors(l, h) for l, h in student_hidden.items()}

                    oprd_loss, oprd_metrics = compute_oprd_loss(
                        student_hidden=student_hidden,
                        teacher_hidden=teacher_hidden,
                        response_mask=response_mask,
                        last_k=self.oprd_last_k,
                        normalize=self.oprd_normalize,
                        gate=oprd_token_mask,
                    )
                    policy_loss = policy_loss + oprd_loss * self.oprd_loss_coef
                    if self._oprd_proj_optim is not None:
                        metrics["oprd/proj_trainable"] = 1.0
                    metrics.update(oprd_metrics)
                    metrics["oprd/coef"] = self.oprd_loss_coef

                    if self.config.use_dynamic_bsz:
                        loss = policy_loss * (len(mb["responses"]) / self.config.ppo_mini_batch_size)
                    else:
                        loss = policy_loss / self.gradient_accumulation
                    loss.backward()

                    del student_hidden, teacher_hidden

                    step_stats = {
                        "actor/pg_loss": pg_loss.detach().item(),
                        "actor/pg_clipfrac": pg_clipfrac.detach().item(),
                        "actor/ppo_kl": ppo_kl.detach().item(),
                        "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                    }
                    append_to_dict(metrics, step_stats)

                grad_norm = self._optimizer_step()
                append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})

        self.actor_optimizer.zero_grad()
        if self._oprd_proj_optim is not None:
            self._oprd_proj_optim.zero_grad()
        return metrics


class _PROPDWorkerMixin:
    """Mixin installing ``PROPDPPOActor`` and projector checkpoint hooks."""

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        ref_override = self.config.ref.get("model_path", None) if self._is_ref else None
        orig_model_path = self.config.model.path
        if ref_override and ref_override != orig_model_path and not self._is_actor and not self._is_rollout:
            # Pure RefPolicy worker with custom KL reference model path.
            print(f"[PR-OPD ref] Using custom KL reference model: {ref_override}")
            with open_dict(self.config.model):
                self.config.model.path = ref_override
            try:
                super().init_model()
            finally:
                with open_dict(self.config.model):
                    self.config.model.path = orig_model_path
        else:
            super().init_model()
            if self._is_ref and ref_override and ref_override != orig_model_path:
                print(f"[PR-OPD ref] Rebuilding ref_module_fsdp from {ref_override}")
                local_path = copy_to_local(ref_override, use_shm=self.config.model.get("use_shm", False))
                use_remove_padding = self.config.model.get("use_remove_padding", False)
                use_fused_kernels = self.config.model.get("use_fused_kernels", False)
                override_model_config = OmegaConf.to_container(
                    self.config.model.get("override_config", OmegaConf.create())
                )
                self.ref_module_fsdp = self._build_model_optimizer(
                    model_path=local_path,
                    fsdp_config=self.config.ref.fsdp_config,
                    optim_config=None,
                    override_model_config=override_model_config,
                    use_remove_padding=use_remove_padding,
                    use_fused_kernels=use_fused_kernels,
                    trust_remote_code=self.config.model.get("trust_remote_code", False),
                    use_liger=self.config.model.get("use_liger", False),
                    role="ref",
                )[0]
                self.ref_policy = DataParallelPPOActor(
                    config=self.config.ref, actor_module=self.ref_module_fsdp
                )

        if self._is_actor:
            with open_dict(self.config.actor):
                self.config.actor.use_remove_padding = self.config.model.get("use_remove_padding", False)
                self.config.actor.use_fused_kernels = self.config.model.get("use_fused_kernels", False)
            self.actor = PROPDPPOActor(
                config=self.config.actor,
                actor_module=self.actor_module_fsdp,
                actor_optimizer=self.actor_optimizer,
            )

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        super().save_checkpoint(
            local_path=local_path,
            hdfs_path=hdfs_path,
            global_step=global_step,
            max_ckpt_to_keep=max_ckpt_to_keep,
        )
        dist.barrier()
        if hasattr(self.actor, "oprd_proj_save"):
            self.actor.oprd_proj_save(local_path)
        dist.barrier()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)
        super().load_checkpoint(
            local_path=local_path,
            hdfs_path=hdfs_path,
            del_local_after_load=del_local_after_load,
        )
        if hasattr(self.actor, "oprd_proj_load"):
            self.actor.oprd_proj_load(local_path)
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)


class PROPDActorRolloutRefWorker(_PROPDWorkerMixin, ActorRolloutRefWorker):
    """Synchronous FSDP ActorRolloutRefWorker for PR-OPD."""


class AsyncPROPDActorRolloutRefWorker(_PROPDWorkerMixin, AsyncActorRolloutRefWorker):
    """Asynchronous FSDP ActorRolloutRefWorker for PR-OPD."""
