"""Worker and Actor Subclasses for pi-Distill.

Subclasses ``ActorRolloutRefWorker`` and
``DataParallelPPOActor`` without modifying any existing files in ``verl/`` or
``agent_system/``.
"""

from __future__ import annotations

import itertools
import logging
import os
from typing import Optional

import torch
from omegaconf import open_dict

from verl import DataProto
from verl.single_controller.base.decorator import Dispatch, register
from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss_gspo, kl_penalty
from verl.trainer.ppo.pi_distill_utils import (
    VALID_EQ3_KL_MODES,
    VALID_LOSS_VARIANTS,
    VALID_REWARD_KL_AGG_MODES,
    compute_chunked_rb_reverse_kl_and_stats,
    compute_eq3_forward_kl_loss,
    compute_pi_distill_alpha,
    compute_pi_distill_clipped_pg_loss,
)
from verl.utils.debug import GPUMemoryLogger, log_gpu_memory_usage
from verl.utils.device import get_torch_device, is_cuda_available, is_npu_available
from verl.utils.fsdp_utils import fsdp_version, load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches
from verl.workers.actor.dp_actor import DataParallelPPOActor
from verl.workers.fsdp_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker

if is_cuda_available:
    from flash_attn.bert_padding import index_first_axis, rearrange, unpad_input
elif is_npu_available:
    from transformers.integrations.npu_flash_attention import index_first_axis, rearrange, unpad_input


logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

__all__ = [
    "AsyncPiDistillActorRolloutRefWorker",
    "PiDistillActorRolloutRefWorker",
    "PiDistillPPOActor",
    "VALID_EQ3_KL_MODES",
    "VALID_LOSS_VARIANTS",
    "VALID_REWARD_KL_AGG_MODES",
    "compute_chunked_rb_reverse_kl_and_stats",
    "compute_eq3_forward_kl_loss",
    "compute_pi_distill_alpha",
    "compute_pi_distill_clipped_pg_loss",
]


class PiDistillPPOActor(DataParallelPPOActor):
    """DataParallelPPOActor subclass supporting paired Teacher/Student forward & backward."""

    def _extract_valid_response_logits_no_grad(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        response_length: int,
        valid_mask: torch.Tensor,
        temperature: float,
        multi_modal_inputs: dict,
    ) -> torch.Tensor:
        """Run a single no-grad forward pass and extract logits only at ``valid_mask``."""
        n_valid = int(valid_mask.sum().item())
        if n_valid == 0:
            return torch.empty((0, 1), dtype=torch.bfloat16, device=input_ids.device)

        batch_size, seqlen = input_ids.shape
        use_rmpad = self.use_remove_padding and (self.sparse_logits_arg is not None)

        with torch.no_grad(), torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            pos_ids = position_ids.transpose(0, 1) if position_ids.dim() == 3 else position_ids

            if use_rmpad:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)
                if pos_ids.dim() == 3:
                    pos_ids_rmpad = (
                        index_first_axis(rearrange(pos_ids, "c b s ... -> (b s) c ..."), indices)
                        .transpose(0, 1)
                        .unsqueeze(1)
                    )
                else:
                    pos_ids_rmpad = index_first_axis(
                        rearrange(pos_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                    ).transpose(0, 1)

                flat_to_rmpad = torch.full(
                    (batch_size * seqlen,), -1, dtype=torch.long, device=indices.device
                )
                flat_to_rmpad[indices] = torch.arange(indices.numel(), device=indices.device)
                response_slots = flat_to_rmpad.view(batch_size, seqlen)[:, -response_length - 1 : -1]
                selected_slots = response_slots[valid_mask]
                if not bool((selected_slots >= 0).all()):
                    raise RuntimeError(
                        "Invalid rmpad response slot (< 0) encountered at valid response token; "
                        "ensure every sample has at least one non-padding prompt token."
                    )
                output = self.actor_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=pos_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                    **{self.sparse_logits_arg: selected_slots},
                )
                resp_logits = output.logits.squeeze(0)
                if resp_logits.dim() == 1:
                    resp_logits = resp_logits.unsqueeze(0)
                return resp_logits / temperature

            extra_args = {}
            if self.tail_logits_arg is not None:
                extra_args[self.tail_logits_arg] = response_length + 1
            output = self.actor_module(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=pos_ids,
                **multi_modal_inputs,
                use_cache=False,
                **extra_args,
            )
            resp_logits_3d = output.logits[:, -response_length - 1 : -1, :]
            return resp_logits_3d[valid_mask] / temperature

    @GPUMemoryLogger(role="pi_distill dual stats", logger=logger)
    def compute_dual_stats(
        self,
        data: DataProto,
        *,
        kl_chunk_size: int = 256,
        topk: Optional[int] = None,
    ) -> dict[str, torch.Tensor]:
        """Compute Teacher/Student old log-probs, entropies, Rao-Blackwellized KL, and optional Top-K."""
        if self.use_fused_kernels or self.use_ulysses_sp:
            raise NotImplementedError(
                "pi-Distill dual stats require use_fused_kernels=False and ulysses_sequence_parallel_size=1"
            )
        self.actor_module.eval()

        micro_batch_size = int(data.meta_info["micro_batch_size"])
        temperature = float(data.meta_info["temperature"])
        use_dynamic_bsz = bool(data.meta_info.get("use_dynamic_bsz", False))

        select_keys = [
            "responses",
            "input_ids",
            "attention_mask",
            "position_ids",
            "student_input_ids",
            "student_attention_mask",
            "student_position_ids",
        ]
        if "loss_mask" in data.batch:
            select_keys.append("loss_mask")

        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch

        if has_multi_modal_inputs:
            num_micro_batches = max(1, data.batch.batch_size[0] // micro_batch_size)
            micro_batches = data.select(select_keys, ["multi_modal_inputs"]).chunk(num_micro_batches)
        elif use_dynamic_bsz:
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
        else:
            micro_batches = batch.split(micro_batch_size)

        t_lp_list, s_lp_list, rb_kl_list, t_ent_list, s_ent_list = [], [], [], [], []
        tk_ids_list, tk_logits_list = [], []

        for micro_batch in micro_batches:
            mb = (
                {**micro_batch.batch, **micro_batch.non_tensor_batch}
                if isinstance(micro_batch, DataProto)
                else micro_batch
            )
            responses = mb["responses"]
            bsz, resp_len = responses.shape
            device = responses.device

            multi_modal_inputs = {}
            if "multi_modal_inputs" in mb:
                for key in mb["multi_modal_inputs"][0].keys():
                    multi_modal_inputs[key] = torch.cat(
                        [inp[key] for inp in mb["multi_modal_inputs"]], dim=0
                    )

            valid_mask = (
                mb["attention_mask"][:, -resp_len:].bool()
                & mb["student_attention_mask"][:, -resp_len:].bool()
            )
            if "loss_mask" in mb:
                valid_mask = valid_mask & mb["loss_mask"][:, -resp_len:].bool()

            n_valid = int(valid_mask.sum().item())
            t_lp = torch.zeros((bsz, resp_len), dtype=torch.float32, device=device)
            s_lp = torch.zeros((bsz, resp_len), dtype=torch.float32, device=device)
            rb_kl = torch.zeros((bsz, resp_len), dtype=torch.float32, device=device)
            t_ent = torch.zeros((bsz, resp_len), dtype=torch.float32, device=device)
            s_ent = torch.zeros((bsz, resp_len), dtype=torch.float32, device=device)

            if n_valid > 0:
                t_resp_logits = self._extract_valid_response_logits_no_grad(
                    input_ids=mb["input_ids"],
                    attention_mask=mb["attention_mask"],
                    position_ids=mb["position_ids"],
                    response_length=resp_len,
                    valid_mask=valid_mask,
                    temperature=temperature,
                    multi_modal_inputs=multi_modal_inputs,
                )
                s_resp_logits = self._extract_valid_response_logits_no_grad(
                    input_ids=mb["student_input_ids"],
                    attention_mask=mb["student_attention_mask"],
                    position_ids=mb["student_position_ids"],
                    response_length=resp_len,
                    valid_mask=valid_mask,
                    temperature=temperature,
                    multi_modal_inputs=multi_modal_inputs,
                )
                stats = compute_chunked_rb_reverse_kl_and_stats(
                    teacher_resp_logits=t_resp_logits,
                    student_resp_logits=s_resp_logits,
                    valid_labels=responses[valid_mask],
                    chunk_size=kl_chunk_size,
                    topk=topk,
                )
                t_lp[valid_mask] = stats["teacher_log_probs"]
                s_lp[valid_mask] = stats["student_log_probs"]
                rb_kl[valid_mask] = stats["rb_reverse_kl"]
                t_ent[valid_mask] = stats["teacher_entropy"]
                s_ent[valid_mask] = stats["student_entropy"]

                if topk is not None:
                    k_actual = stats["teacher_topk_ids"].size(-1)
                    mb_tk_ids = torch.zeros((bsz, resp_len, k_actual), dtype=torch.int32, device=device)
                    mb_tk_logits = torch.zeros(
                        (bsz, resp_len, k_actual),
                        dtype=stats["teacher_topk_logits"].dtype,
                        device=device,
                    )
                    mb_tk_ids[valid_mask] = stats["teacher_topk_ids"]
                    mb_tk_logits[valid_mask] = stats["teacher_topk_logits"]
                    tk_ids_list.append(mb_tk_ids)
                    tk_logits_list.append(mb_tk_logits)

                del t_resp_logits, s_resp_logits, stats
            elif topk is not None:
                k_actual = int(topk)
                tk_ids_list.append(torch.zeros((bsz, resp_len, k_actual), dtype=torch.int32, device=device))
                tk_logits_list.append(
                    torch.zeros((bsz, resp_len, k_actual), dtype=torch.bfloat16, device=device)
                )

            t_lp_list.append(t_lp)
            s_lp_list.append(s_lp)
            rb_kl_list.append(rb_kl)
            t_ent_list.append(t_ent)
            s_ent_list.append(s_ent)

        out = {
            "old_log_probs": torch.cat(t_lp_list, dim=0),
            "student_old_log_probs": torch.cat(s_lp_list, dim=0),
            "rb_reverse_kl": torch.cat(rb_kl_list, dim=0),
            "entropys": torch.cat(t_ent_list, dim=0),
            "student_entropys": torch.cat(s_ent_list, dim=0),
        }
        if topk is not None:
            out["teacher_topk_ids"] = torch.cat(tk_ids_list, dim=0)
            out["teacher_topk_logits"] = torch.cat(tk_logits_list, dim=0)

        if use_dynamic_bsz:
            flat_indices = list(itertools.chain.from_iterable(indices))
            revert_indices = torch.tensor(get_reverse_idx(flat_indices), dtype=torch.long)
            out = {k: v[revert_indices] for k, v in out.items()}
        return out

    @GPUMemoryLogger(role="pi_distill actor", logger=logger)
    def update_policy(self, data: DataProto) -> dict:
        """Two-pass memory-neutral joint Teacher + Student policy update."""
        self.actor_module.train()

        temperature = float(data.meta_info["temperature"])
        multi_turn = bool(data.meta_info.get("multi_turn", False))
        alpha = float(data.meta_info.get("pi_distill_alpha", self.config.get("pi_distill_alpha", 0.5)))
        loss_variant = str(
            data.meta_info.get("pi_distill_loss_variant", self.config.get("pi_distill_loss_variant", "alg1"))
        )
        eq3_kl_mode = str(self.config.get("pi_distill_eq3_kl_mode", "full_vocab_topk"))
        eq3_beta_fwd = float(self.config.get("pi_distill_beta_fwd", self.config.get("pi_distill_beta", 0.25)))

        if loss_variant not in VALID_LOSS_VARIANTS:
            raise ValueError(f"Unsupported pi_distill loss_variant: {loss_variant!r}")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"pi_distill_alpha must be in [0, 1], got {alpha}")

        select_keys = [
            "responses",
            "input_ids",
            "attention_mask",
            "position_ids",
            "student_input_ids",
            "student_attention_mask",
            "student_position_ids",
            "old_log_probs",
            "advantages",
            "student_advantages",
        ]
        if (multi_turn or "loss_mask" in data.batch) and "loss_mask" in data.batch:
            select_keys.append("loss_mask")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
            if "student_ref_log_prob" in data.batch:
                select_keys.append("student_ref_log_prob")
        if loss_variant == "eq3":
            select_keys.extend(["teacher_topk_ids", "teacher_topk_logits"])

        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch

        if has_multi_modal_inputs:
            num_mini_batches = data.batch.batch_size[0] // self.config.ppo_mini_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            dataloader = data.select(select_keys, non_tensor_select_keys).chunk(num_mini_batches)
        else:
            dataloader = batch.split(self.config.ppo_mini_batch_size)

        loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
        if loss_mode == "vanilla":
            policy_loss_fn = compute_pi_distill_clipped_pg_loss
        elif loss_mode == "gspo":
            policy_loss_fn = compute_policy_loss_gspo
        else:
            raise ValueError(f"Unsupported loss_mode: {loss_mode}")

        metrics: dict = {}
        for _epoch in range(self.config.ppo_epochs):
            for mini_batch in dataloader:
                if has_multi_modal_inputs:
                    self.gradient_accumulation = (
                        self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    )
                    mini_batch_len = mini_batch.batch.batch_size[0]
                    num_micro_batches = max(
                        1, mini_batch_len // self.config.ppo_micro_batch_size_per_gpu
                    )
                    micro_batches = mini_batch.select(select_keys, non_tensor_select_keys).chunk(
                        num_micro_batches
                    )
                elif self.config.use_dynamic_bsz:
                    mini_batch_len = len(mini_batch)
                    max_token_len = (
                        self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    )
                    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = (
                        self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    )
                    mini_batch_len = len(mini_batch)
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()
                did_backward = False

                for mb_raw in micro_batches:
                    if isinstance(mb_raw, DataProto):
                        mb = {
                            **mb_raw.batch.to(get_torch_device().current_device()),
                            **mb_raw.non_tensor_batch,
                        }
                        mb_len = mb_raw.batch.batch_size[0]
                    else:
                        mb = mb_raw.to(get_torch_device().current_device())
                        mb_len = len(mb)

                    responses = mb["responses"]
                    response_length = responses.size(1)
                    if multi_turn and "loss_mask" in mb:
                        response_mask = mb["loss_mask"][:, -response_length:]
                    else:
                        response_mask = mb["attention_mask"][:, -response_length:]

                    old_log_prob_teacher = mb["old_log_probs"]
                    teacher_advantages = mb["advantages"]
                    student_advantages = mb["student_advantages"]

                    clip_ratio = self.config.clip_ratio
                    clip_ratio_low = (
                        self.config.clip_ratio_low if self.config.clip_ratio_low is not None else clip_ratio
                    )
                    clip_ratio_high = (
                        self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
                    )
                    clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode
                    pg_loss_coef = self.config.get("pg_loss_coef", 1.0)
                    calculate_entropy = entropy_coeff != 0

                    loss_scale = (
                        mb_len / self.config.ppo_mini_batch_size
                        if self.config.use_dynamic_bsz
                        else mb_len / max(mini_batch_len, 1)
                    )

                    step_metrics = {}
                    combined_pg_loss_val = 0.0
                    mask_bool = response_mask.bool()
                    has_aux_loss = calculate_entropy or bool(self.config.use_kl_loss)

                    # ---- Pass 1: Teacher On-Policy Branch (alpha * L_Teacher) ----
                    t_has_signal = has_aux_loss or bool(
                        mask_bool.any() and (teacher_advantages[mask_bool].abs() > 1e-12).any()
                    )
                    if alpha > 0.0 and t_has_signal:
                        teacher_mb = {
                            "responses": responses,
                            "input_ids": mb["input_ids"],
                            "attention_mask": mb["attention_mask"],
                            "position_ids": mb["position_ids"],
                        }
                        if "loss_mask" in mb:
                            teacher_mb["loss_mask"] = mb["loss_mask"]
                        if "multi_modal_inputs" in mb:
                            teacher_mb["multi_modal_inputs"] = mb["multi_modal_inputs"]

                        entropy_t, log_prob_t, _, _ = self._forward_micro_batch(
                            micro_batch=teacher_mb,
                            temperature=temperature,
                            calculate_entropy=calculate_entropy,
                        )
                        t_pg_loss, t_clipfrac, t_ppo_kl, t_clipfrac_low = policy_loss_fn(
                            old_log_prob=old_log_prob_teacher,
                            log_prob=log_prob_t,
                            advantages=teacher_advantages,
                            response_mask=response_mask,
                            cliprange=clip_ratio,
                            cliprange_low=clip_ratio_low,
                            cliprange_high=clip_ratio_high,
                            clip_ratio_c=clip_ratio_c,
                            loss_agg_mode=loss_agg_mode,
                        )
                        t_loss = t_pg_loss * pg_loss_coef
                        if calculate_entropy:
                            t_ent_loss = agg_loss(
                                loss_mat=entropy_t, loss_mask=response_mask, loss_agg_mode=loss_agg_mode
                            )
                            t_loss = t_loss - t_ent_loss * entropy_coeff
                        if self.config.use_kl_loss:
                            t_kld = kl_penalty(
                                logprob=log_prob_t,
                                ref_logprob=mb["ref_log_prob"],
                                kl_penalty=self.config.kl_loss_type,
                            )
                            t_kl_loss = agg_loss(
                                loss_mat=t_kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode
                            )
                            t_loss = t_loss + t_kl_loss * self.config.kl_loss_coef
                            step_metrics["pi_distill/teacher_ref_kl_loss"] = t_kl_loss.detach().item()

                        (alpha * loss_scale * t_loss).backward()
                        did_backward = True
                        combined_pg_loss_val += alpha * t_pg_loss.detach().item()
                        step_metrics.update(
                            {
                                "pi_distill/teacher_pg_loss": t_pg_loss.detach().item(),
                                "pi_distill/teacher_clipfrac": t_clipfrac.detach().item(),
                                "pi_distill/teacher_ppo_kl": t_ppo_kl.detach().item(),
                                "pi_distill/teacher_clipfrac_lower": t_clipfrac_low.detach().item(),
                            }
                        )
                        del t_loss, log_prob_t, entropy_t, t_pg_loss
                    elif alpha > 0.0:
                        step_metrics.update(
                            {
                                "pi_distill/teacher_pg_loss": 0.0,
                                "pi_distill/teacher_clipfrac": 0.0,
                                "pi_distill/teacher_ppo_kl": 0.0,
                                "pi_distill/teacher_clipfrac_lower": 0.0,
                            }
                        )

                    # ---- Pass 2: Student Off-Policy Branch ((1 - alpha) * L_Student) ----
                    student_weight = 1.0 - alpha
                    s_has_signal = (
                        has_aux_loss
                        or (loss_variant == "eq3" and eq3_beta_fwd > 0.0 and bool(mask_bool.any()))
                        or bool(mask_bool.any() and (student_advantages[mask_bool].abs() > 1e-12).any())
                    )
                    if student_weight > 0.0 and s_has_signal:
                        student_mb = {
                            "responses": responses,
                            "input_ids": mb["student_input_ids"],
                            "attention_mask": mb["student_attention_mask"],
                            "position_ids": mb["student_position_ids"],
                        }
                        if "loss_mask" in mb:
                            student_mb["loss_mask"] = mb["loss_mask"]
                        if "multi_modal_inputs" in mb:
                            student_mb["multi_modal_inputs"] = mb["multi_modal_inputs"]

                        if loss_variant == "eq3":
                            use_full_vocab_norm = eq3_kl_mode == "full_vocab_topk"
                            fwd_out = self._forward_micro_batch(
                                micro_batch=student_mb,
                                temperature=temperature,
                                calculate_entropy=calculate_entropy,
                                selected_token_ids=mb["teacher_topk_ids"],
                                return_label_logits=use_full_vocab_norm,
                            )
                            if use_full_vocab_norm:
                                entropy_s, log_prob_s, _, student_topk_logits, student_label_logits = fwd_out
                            else:
                                entropy_s, log_prob_s, _, student_topk_logits = fwd_out
                                student_label_logits = None
                        else:
                            entropy_s, log_prob_s, _, _ = self._forward_micro_batch(
                                micro_batch=student_mb,
                                temperature=temperature,
                                calculate_entropy=calculate_entropy,
                            )
                            student_topk_logits = None
                            student_label_logits = None

                        s_pg_loss, s_clipfrac, s_off_kl, s_clipfrac_low = policy_loss_fn(
                            old_log_prob=old_log_prob_teacher,
                            log_prob=log_prob_s,
                            advantages=student_advantages,
                            response_mask=response_mask,
                            cliprange=clip_ratio,
                            cliprange_low=clip_ratio_low,
                            cliprange_high=clip_ratio_high,
                            clip_ratio_c=clip_ratio_c,
                            loss_agg_mode=loss_agg_mode,
                        )
                        s_loss = s_pg_loss * pg_loss_coef
                        if loss_variant == "eq3" and eq3_beta_fwd > 0.0:
                            eq3_fwd_kl_loss, eq3_fwd_kl_mean = compute_eq3_forward_kl_loss(
                                student_log_probs=log_prob_s,
                                student_sampled_logits=student_label_logits,
                                student_topk_logits=student_topk_logits,
                                teacher_topk_logits=mb["teacher_topk_logits"],
                                response_mask=response_mask,
                                loss_agg_mode=loss_agg_mode,
                                eq3_kl_mode=eq3_kl_mode,
                            )
                            s_loss = s_loss + eq3_beta_fwd * eq3_fwd_kl_loss
                            step_metrics["pi_distill/eq3_fwd_kl_loss"] = eq3_fwd_kl_loss.detach().item()
                            step_metrics["pi_distill/eq3_fwd_kl_token_mean"] = eq3_fwd_kl_mean.item()

                        if calculate_entropy:
                            s_ent_loss = agg_loss(
                                loss_mat=entropy_s, loss_mask=response_mask, loss_agg_mode=loss_agg_mode
                            )
                            s_loss = s_loss - s_ent_loss * entropy_coeff
                        if self.config.use_kl_loss:
                            s_ref_lp = mb.get("student_ref_log_prob", mb["ref_log_prob"])
                            s_kld = kl_penalty(
                                logprob=log_prob_s,
                                ref_logprob=s_ref_lp,
                                kl_penalty=self.config.kl_loss_type,
                            )
                            s_kl_loss = agg_loss(
                                loss_mat=s_kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode
                            )
                            s_loss = s_loss + s_kl_loss * self.config.kl_loss_coef
                            step_metrics["pi_distill/student_ref_kl_loss"] = s_kl_loss.detach().item()

                        (student_weight * loss_scale * s_loss).backward()
                        did_backward = True
                        combined_pg_loss_val += student_weight * s_pg_loss.detach().item()
                        step_metrics.update(
                            {
                                "pi_distill/student_pg_loss": s_pg_loss.detach().item(),
                                "pi_distill/student_is_clipfrac": s_clipfrac.detach().item(),
                                "pi_distill/student_teacher_logprob_gap": s_off_kl.detach().item(),
                                "pi_distill/student_is_clipfrac_lower": s_clipfrac_low.detach().item(),
                            }
                        )
                        del s_loss, log_prob_s, entropy_s, s_pg_loss
                    elif student_weight > 0.0:
                        step_metrics.update(
                            {
                                "pi_distill/student_pg_loss": 0.0,
                                "pi_distill/student_is_clipfrac": 0.0,
                                "pi_distill/student_teacher_logprob_gap": 0.0,
                                "pi_distill/student_is_clipfrac_lower": 0.0,
                            }
                        )

                    step_metrics["actor/pg_loss"] = combined_pg_loss_val
                    step_metrics["actor/pg_clipfrac"] = step_metrics.get(
                        "pi_distill/student_is_clipfrac",
                        step_metrics.get("pi_distill/teacher_clipfrac", 0.0),
                    )
                    step_metrics["actor/ppo_kl"] = step_metrics.get(
                        "pi_distill/teacher_ppo_kl",
                        step_metrics.get("pi_distill/student_teacher_logprob_gap", 0.0),
                    )
                    step_metrics["actor/pg_clipfrac_lower"] = step_metrics.get(
                        "pi_distill/student_is_clipfrac_lower",
                        step_metrics.get("pi_distill/teacher_clipfrac_lower", 0.0),
                    )
                    step_metrics["pi_distill/alpha"] = alpha
                    append_to_dict(metrics, step_metrics)

                if did_backward:
                    grad_norm = self._optimizer_step()
                    grad_norm_val = grad_norm.detach().item()
                else:
                    self.actor_optimizer.zero_grad()
                    grad_norm_val = 0.0
                append_to_dict(metrics, {"actor/grad_norm": grad_norm_val})

        self.actor_optimizer.zero_grad()
        return metrics


class _PiDistillWorkerMixin:
    """Mixin installing PiDistillPPOActor and exposing distributed dual-stats RPC."""

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        super().init_model()
        if self._is_actor:
            with open_dict(self.config.actor):
                self.config.actor.use_remove_padding = self.config.model.get("use_remove_padding", False)
                self.config.actor.use_fused_kernels = self.config.model.get("use_fused_kernels", False)
            self.actor = PiDistillPPOActor(
                config=self.config.actor,
                actor_module=self.actor_module_fsdp,
                actor_optimizer=self.actor_optimizer,
            )

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_pi_distill_dual_stats(self, data: DataProto) -> DataProto:
        """Compute old_log_probs (Teacher), student_old_log_probs, and exact RB reverse KL."""
        assert self._is_actor
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        data = data.to(get_torch_device().current_device())
        data.meta_info["micro_batch_size"] = self.config.actor.get(
            "pi_distill_dual_stats_micro_batch_size_per_gpu",
            self.config.rollout.log_prob_micro_batch_size_per_gpu,
        )
        data.meta_info["max_token_len"] = self.config.rollout.log_prob_max_token_len_per_gpu
        data.meta_info["use_dynamic_bsz"] = self.config.rollout.log_prob_use_dynamic_bsz
        data.meta_info["temperature"] = self.config.rollout.temperature

        kl_chunk_size = int(data.meta_info.get("pi_distill_kl_chunk_size", 256))
        topk_meta = data.meta_info.get("pi_distill_topk", None)
        topk = int(topk_meta) if topk_meta is not None else None

        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data)
            tensors = self.actor.compute_dual_stats(
                data=data,
                kl_chunk_size=kl_chunk_size,
                topk=topk,
            )
            output = DataProto.from_dict(
                tensors=tensors,
                meta_info={"temperature": self.config.rollout.temperature},
            )
            output = self.ulysses_sharding_manager.postprocess_data(output)

        output = output.to("cpu")
        if self.world_size > 1 and fsdp_version(self.actor.actor_module) == 1:
            self.actor.actor_module._handle.reshard(True)
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
            log_gpu_memory_usage("After offload actor model during compute_pi_distill_dual_stats", logger=logger)
        del data, tensors
        get_torch_device().empty_cache()
        return output


class PiDistillActorRolloutRefWorker(_PiDistillWorkerMixin, ActorRolloutRefWorker):
    """Synchronous FSDP ActorRolloutRefWorker for pi-Distill."""


class AsyncPiDistillActorRolloutRefWorker(_PiDistillWorkerMixin, AsyncActorRolloutRefWorker):
    """Asynchronous FSDP ActorRolloutRefWorker for pi-Distill."""
