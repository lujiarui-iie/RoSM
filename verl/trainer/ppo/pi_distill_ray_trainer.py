"""Trainer and Dual-Prompt Trajectory Collector for pi-Distill.

Wraps ``TrajectoryCollector`` (matching ``SkillTrajectoryCollector``
in ``main_skill_grpo.py`` and ``build_teacher_batch`` in ``rlsd_ray_trainer.py``) and extends
``RayPPOTrainer`` without modifying any existing source files.
"""

from __future__ import annotations

from pprint import pprint

import numpy as np
import ray
import torch
from tqdm import tqdm

from agent_system.multi_turn_rollout import TrajectoryCollector, adjust_batch
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
)
from verl.trainer.ppo.pi_distill_utils import (
    VALID_EQ3_KL_MODES,
    VALID_LOSS_VARIANTS,
    VALID_POP_ZERO_MODES,
    VALID_REWARD_KL_AGG_MODES,
    apply_pi_distill_reward_kl,
    attach_student_sequences,
    compute_env_score_variance_keep_mask,
    compute_env_variance_keep_mask,
    compute_nonzero_advantage_mask,
    compute_pi_distill_alpha,
    inject_pi_distill_skill_into_obs_text,
)
from verl.trainer.ppo.ray_trainer import (
    RayPPOTrainer,
    _timer,
    apply_invalid_action_penalty,
    apply_kl_penalty,
    compute_advantage,
    compute_response_mask,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.trainer.ppo.rlsd_utils import SkillProvider
from verl.utils.metric import reduce_metrics
from verl.utils.torch_functional import masked_mean


def _build_actor_update_batch(config, batch: DataProto, keep_mask: torch.Tensor) -> DataProto:
    """Filter batch to ``keep_mask`` rows and pad safely to actor/ref DP micro-batch divisor."""
    keep_indices = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1).detach().cpu().numpy()
    filtered = batch.select_idxs(keep_indices)

    world_size = int(config.trainer.n_gpus_per_node) * int(config.trainer.nnodes)
    actor_cfg = config.actor_rollout_ref.actor
    if "multi_modal_inputs" in filtered.non_tensor_batch:
        divisor_actor = int(actor_cfg.ppo_mini_batch_size)
    else:
        divisor_actor = int(actor_cfg.ppo_micro_batch_size_per_gpu) * world_size

    divisors = [divisor_actor]
    if bool(actor_cfg.get("use_kl_loss", False)):
        ref_cfg = config.actor_rollout_ref.get("ref", {})
        ref_mb = int(ref_cfg.get("log_prob_micro_batch_size_per_gpu", actor_cfg.ppo_micro_batch_size_per_gpu))
        divisors.append(ref_mb * world_size)
    divisor = int(np.lcm.reduce(np.array(divisors, dtype=np.int64)).item())

    bs = len(filtered)
    rem = bs % divisor
    if rem != 0:
        to_add = divisor - rem
        dup_indices = np.random.choice(bs, to_add, replace=(bs < to_add))
        filtered = DataProto.concat([filtered, filtered.select_idxs(dup_indices)])
    return filtered


class PiDistillTrajectoryCollector:
    """TrajectoryCollector wrapper that rolls out with Teacher and caches paired Student prompts.

    Follows ``SkillTrajectoryCollector`` (``main_skill_grpo.py``) by injecting
    ``[Privileged Skill Information]`` into ``obs['text']`` before ``TrajectoryCollector``
    applies the ChatML template, and follows ``build_teacher_batch`` (``rlsd_ray_trainer.py``)
    for skill lookup priority (``gamefile`` -> ``data_source`` -> ``prompt``).
    """

    def __init__(self, config, tokenizer, processor=None, skill_provider: SkillProvider = None):
        self._collector = TrajectoryCollector(config=config, tokenizer=tokenizer, processor=processor)
        self.skill_provider = skill_provider
        self.inject_skill = True
        self._active_envs = None
        self.config = config
        self.tokenizer = tokenizer
        self.processor = processor

    def __getattr__(self, name: str):
        return getattr(self._collector, name)

    def _dual_preprocess_single_sample(self, orig_preprocess, item: int, gen_batch: DataProto, obs: dict):
        student_row = orig_preprocess(item=item, gen_batch=gen_batch, obs=obs)
        if not self.inject_skill or self.skill_provider is None:
            return student_row

        obs_texts = obs.get("text", None)
        if obs_texts is None or obs_texts[item] is None:
            student_row["student_prompt_ids"] = student_row["input_ids"].clone()
            student_row["student_prompt_mask"] = student_row["attention_mask"].clone()
            return student_row

        obs_text = obs_texts[item]
        gamefile = None
        if (
            self._active_envs is not None
            and hasattr(self._active_envs, "gamefile")
            and self._active_envs.gamefile is not None
            and item < len(self._active_envs.gamefile)
            and self._active_envs.gamefile[item] is not None
        ):
            gamefile = str(self._active_envs.gamefile[item])

        data_sources = gen_batch.non_tensor_batch.get("data_source", None)
        data_source = str(data_sources[item]) if data_sources is not None else None

        teacher_obs_text = inject_pi_distill_skill_into_obs_text(
            obs_text,
            self.skill_provider,
            gamefile=gamefile,
            data_source=data_source,
        )
        teacher_texts = list(obs_texts)
        teacher_texts[item] = teacher_obs_text
        teacher_obs = {**obs, "text": teacher_texts}

        teacher_row = orig_preprocess(item=item, gen_batch=gen_batch, obs=teacher_obs)
        teacher_row["student_prompt_ids"] = student_row["input_ids"].clone()
        teacher_row["student_prompt_mask"] = student_row["attention_mask"].clone()
        return teacher_row

    def multi_turn_loop(self, gen_batch: DataProto, actor_rollout_wg, envs, is_train: bool = True) -> DataProto:
        if is_train:
            self.inject_skill = True

        orig_preprocess_single = self._collector.preprocess_single_sample

        def patched_preprocess_single(item: int, gen_batch: DataProto, obs: dict):
            return self._dual_preprocess_single_sample(orig_preprocess_single, item, gen_batch, obs)

        self._active_envs = envs
        self._collector.preprocess_single_sample = patched_preprocess_single
        try:
            return self._collector.multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
                is_train=is_train,
            )
        finally:
            self._collector.preprocess_single_sample = orig_preprocess_single
            self._active_envs = None


class PiDistillRayTrainer(RayPPOTrainer):
    """Ray trainer implementing pi-Distill (Teacher rollout + Joint Teacher/Student update)."""

    def __init__(self, *args, skill_provider: SkillProvider = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.skill_provider = skill_provider
        pi_cfg = self.config.algorithm.get("pi_distill", {})

        self.loss_variant = str(pi_cfg.get("loss_variant", "alg1"))
        if self.loss_variant not in VALID_LOSS_VARIANTS:
            raise ValueError(
                f"algorithm.pi_distill.loss_variant must be in {VALID_LOSS_VARIANTS}, got {self.loss_variant!r}"
            )
        self.alpha = float(pi_cfg.get("alpha", 0.5))
        alpha_start_raw = pi_cfg.get("alpha_start", 0.0)
        self.alpha_start = None if alpha_start_raw is None else float(alpha_start_raw)
        self.alpha_warmup_epochs = int(pi_cfg.get("alpha_warmup_epochs", 15))
        self.alpha_warmup_steps_override = int(pi_cfg.get("alpha_warmup_steps", -1))

        self.beta = float(pi_cfg.get("beta", 0.25))
        self.env_reward_scale = float(pi_cfg.get("env_reward_scale", 1.0))
        self.reward_kl_agg = str(pi_cfg.get("reward_kl_agg", "traj_token_mean"))
        if self.reward_kl_agg not in VALID_REWARD_KL_AGG_MODES:
            raise ValueError(
                f"algorithm.pi_distill.reward_kl_agg must be in {VALID_REWARD_KL_AGG_MODES}, "
                f"got {self.reward_kl_agg!r}"
            )
        self.kl_chunk_size = int(pi_cfg.get("kl_chunk_size", 256))
        self.topk = int(pi_cfg.get("topk", 64))
        self.eq3_kl_mode = str(pi_cfg.get("eq3_kl_mode", "full_vocab_topk"))
        if self.eq3_kl_mode not in VALID_EQ3_KL_MODES:
            raise ValueError(
                f"algorithm.pi_distill.eq3_kl_mode must be in {VALID_EQ3_KL_MODES}, got {self.eq3_kl_mode!r}"
            )
        self.eq3_student_use_penalized_adv = bool(pi_cfg.get("eq3_student_use_penalized_adv", False))
        self.pop_zero_advantage = bool(pi_cfg.get("pop_zero_advantage", True))
        self.pop_zero_mode = str(pi_cfg.get("pop_zero_mode", "env_variance"))
        if self.pop_zero_mode not in VALID_POP_ZERO_MODES:
            raise ValueError(
                f"algorithm.pi_distill.pop_zero_mode must be in {VALID_POP_ZERO_MODES}, "
                f"got {self.pop_zero_mode!r}"
            )
        self.eval_teacher = bool(pi_cfg.get("eval_teacher", False))

    def _attach_reference_log_probs(self, target_batch: DataProto) -> DataProto:
        ref_non_tensor = (
            ["multi_modal_inputs"] if "multi_modal_inputs" in target_batch.non_tensor_batch else []
        )
        t_ref_req = target_batch.select(
            batch_keys=["responses", "input_ids", "attention_mask", "position_ids"],
            non_tensor_batch_keys=ref_non_tensor,
        )
        s_ref_req = DataProto.from_dict(
            tensors={
                "responses": target_batch.batch["responses"],
                "input_ids": target_batch.batch["student_input_ids"],
                "attention_mask": target_batch.batch["student_attention_mask"],
                "position_ids": target_batch.batch["student_position_ids"],
            },
            non_tensors={k: target_batch.non_tensor_batch[k] for k in ref_non_tensor},
        )
        if not self.ref_in_actor:
            t_ref_lp = self.ref_policy_wg.compute_ref_log_prob(t_ref_req)
            s_ref_lp = self.ref_policy_wg.compute_ref_log_prob(s_ref_req)
        else:
            t_ref_lp = self.actor_rollout_wg.compute_ref_log_prob(t_ref_req)
            s_ref_lp = self.actor_rollout_wg.compute_ref_log_prob(s_ref_req)
        target_batch = target_batch.union(t_ref_lp)
        target_batch.batch["student_ref_log_prob"] = s_ref_lp.batch["ref_log_prob"]
        return target_batch

    def _resolve_alpha_warmup_steps(self) -> int:
        if self.alpha_warmup_steps_override >= 0:
            return self.alpha_warmup_steps_override
        if self.alpha_warmup_epochs <= 0:
            return 0
        steps_per_epoch = max(len(self.train_dataloader), 1)
        return self.alpha_warmup_epochs * steps_per_epoch

    def _validate_student_and_optional_teacher(self) -> dict:
        """Primary val/* always evaluates the unconditioned student policy."""
        self.traj_collector.inject_skill = False
        student_metrics = self._validate()
        if not self.eval_teacher:
            return student_metrics

        self.traj_collector.inject_skill = True
        teacher_metrics = self._validate()
        self.traj_collector.inject_skill = False

        combined = dict(student_metrics)
        for k, v in teacher_metrics.items():
            t_key = f"val_teacher/{k[4:]}" if k.startswith("val/") else f"val_teacher/{k}"
            combined[t_key] = v
        return combined

    def fit(self):
        from omegaconf import OmegaConf
        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self._load_checkpoint()

        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate_student_and_optional_teacher()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics (Student): {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        alpha_warmup_steps = self._resolve_alpha_warmup_steps()
        progress_bar = tqdm(
            total=self.total_training_steps, initial=self.global_steps, desc="pi-Distill Training"
        )
        self.global_steps += 1
        last_val_metrics = None

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids", "data_source"]
                for opt_key in ("multi_modal_data", "raw_prompt", "tools_kwargs", "env_kwargs"):
                    if opt_key in batch.non_tensor_batch:
                        non_tensor_batch_keys_to_pop.append(opt_key)
                gen_batch = batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                is_last_step = self.global_steps >= self.total_training_steps

                with _timer("step", timing_raw):
                    # ---- Step 1: Teacher Rollout (with Privileged Skill Info) ----
                    with _timer("gen", timing_raw):
                        self.traj_collector.inject_skill = True
                        gen_batch_output = self.traj_collector.multi_turn_loop(
                            gen_batch=gen_batch,
                            actor_rollout_wg=self.actor_rollout_wg,
                            envs=self.envs,
                            is_train=True,
                        )

                    del batch
                    batch = gen_batch_output
                    batch = adjust_batch(self.config, batch)
                    batch = attach_student_sequences(batch)
                    batch.batch["response_mask"] = compute_response_mask(batch)

                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    batch.meta_info["global_token_num"] = (
                        torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
                    )

                    # ---- Step 2: Environment Reward ----
                    with _timer("reward", timing_raw):
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    # ---- Step 3: Paired Teacher/Student Forward & Rao-Blackwellized KL ----
                    with _timer("old_log_prob", timing_raw):
                        dual_keys = [
                            "responses",
                            "input_ids",
                            "attention_mask",
                            "position_ids",
                            "student_input_ids",
                            "student_attention_mask",
                            "student_position_ids",
                        ]
                        if "loss_mask" in batch.batch:
                            dual_keys.append("loss_mask")
                        non_tensor_dual = (
                            ["multi_modal_inputs"]
                            if "multi_modal_inputs" in batch.non_tensor_batch
                            else []
                        )
                        dual_req = batch.select(batch_keys=dual_keys, non_tensor_batch_keys=non_tensor_dual)
                        dual_req.meta_info["pi_distill_kl_chunk_size"] = self.kl_chunk_size
                        if self.loss_variant == "eq3":
                            dual_req.meta_info["pi_distill_topk"] = self.topk

                        dual_out = self.actor_rollout_wg.compute_pi_distill_dual_stats(dual_req)
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode

                        t_ent = agg_loss(
                            loss_mat=dual_out.batch.pop("entropys"),
                            loss_mask=response_masks,
                            loss_agg_mode=loss_agg_mode,
                        )
                        s_ent = agg_loss(
                            loss_mat=dual_out.batch.pop("student_entropys"),
                            loss_mask=response_masks,
                            loss_agg_mode=loss_agg_mode,
                        )
                        rb_reverse_kl = dual_out.batch.pop("rb_reverse_kl")
                        student_old_lp = dual_out.batch.pop("student_old_log_probs")
                        batch = batch.union(dual_out)

                        sampled_gap = (batch.batch["old_log_probs"] - student_old_lp) * response_masks
                        metrics.update(
                            {
                                "actor/entropy_loss": t_ent.detach().item(),
                                "pi_distill/teacher_entropy": t_ent.detach().item(),
                                "pi_distill/student_entropy": s_ent.detach().item(),
                                "pi_distill/sampled_teacher_student_kl": masked_mean(
                                    sampled_gap, response_masks
                                ).item(),
                            }
                        )

                    if self.use_reference_policy and self.config.algorithm.use_kl_in_reward:
                        with _timer("ref", timing_raw):
                            batch = self._attach_reference_log_probs(batch)

                    # ---- Step 4: KL-Penalized Rewards & Advantages ----
                    with _timer("adv", timing_raw):
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        if self.env_reward_scale != 1.0:
                            reward_tensor = reward_tensor * self.env_reward_scale
                        batch.batch["token_level_scores"] = reward_tensor
                        metrics["pi_distill/env_reward_scale"] = self.env_reward_scale

                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update(
                                {k: np.array(v) for k, v in reward_extra_infos_dict.items()}
                            )

                        if self.config.actor_rollout_ref.actor.get("use_invalid_action_penalty", True):
                            batch, invalid_metrics = apply_invalid_action_penalty(
                                batch,
                                invalid_action_penalty_coef=self.config.actor_rollout_ref.actor.invalid_action_penalty_coef,
                            )
                            metrics.update(invalid_metrics)

                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(
                                batch,
                                kl_ctrl=self.kl_ctrl_in_reward,
                                kl_penalty=self.config.algorithm.kl_penalty,
                            )
                            metrics.update(kl_metrics)
                            base_scores = batch.batch["token_level_rewards"].clone()
                        else:
                            base_scores = batch.batch["token_level_scores"].clone()

                        prompt_length = batch.batch["prompts"].size(1)
                        penalized_rewards, pi_kl_metrics = apply_pi_distill_reward_kl(
                            token_level_scores=base_scores,
                            rb_reverse_kl=rb_reverse_kl,
                            response_mask=batch.batch["response_mask"],
                            attention_mask=batch.batch["attention_mask"],
                            prompt_length=prompt_length,
                            traj_uids=batch.non_tensor_batch["traj_uid"],
                            turn_steps=batch.non_tensor_batch.get("turn_step", None),
                            beta=self.beta,
                            reward_kl_agg=self.reward_kl_agg,
                        )
                        metrics.update(pi_kl_metrics)

                        norm_adv_by_std = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                        adv_kwargs = dict(
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std,
                            multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                            use_pf_ppo=self.config.algorithm.use_pf_ppo,
                            pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,
                            pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,
                            step_advantage_w=self.config.algorithm.gigpo.step_advantage_w,
                            gigpo_mode=self.config.algorithm.gigpo.mode,
                            gigpo_enable_similarity=self.config.algorithm.gigpo.enable_similarity,
                            gigpo_similarity_thresh=self.config.algorithm.gigpo.similarity_thresh,
                        )

                        if self.loss_variant == "eq3" and not self.eq3_student_use_penalized_adv:
                            batch.batch["token_level_rewards"] = base_scores
                            batch = compute_advantage(batch, **adv_kwargs)
                            env_only_advantages = batch.batch["advantages"].clone()
                        else:
                            env_only_advantages = None

                        batch.batch["token_level_rewards"] = penalized_rewards
                        batch = compute_advantage(batch, **adv_kwargs)
                        student_advantages = (
                            env_only_advantages if env_only_advantages is not None else batch.batch["advantages"].clone()
                        )
                        batch.batch["student_advantages"] = student_advantages

                        (
                            env_var_keep_mask,
                            zero_env_var_group_ratio,
                            popped_env_var_row_ratio,
                        ) = compute_env_variance_keep_mask(
                            uids=batch.non_tensor_batch["uid"],
                            traj_uids=batch.non_tensor_batch["traj_uid"],
                            episode_rewards=batch.non_tensor_batch["episode_rewards"],
                            response_mask=batch.batch["response_mask"],
                        )
                        metrics["pi_distill/zero_env_var_group_ratio"] = zero_env_var_group_ratio
                        metrics["pi_distill/popped_env_var_row_ratio"] = popped_env_var_row_ratio
                        (
                            env_score_var_keep_mask,
                            zero_env_score_var_group_ratio,
                            popped_env_score_var_row_ratio,
                        ) = compute_env_score_variance_keep_mask(
                            uids=batch.non_tensor_batch["uid"],
                            token_level_scores=base_scores,
                            response_mask=batch.batch["response_mask"],
                        )
                        metrics["pi_distill/zero_env_score_var_group_ratio"] = zero_env_score_var_group_ratio
                        metrics["pi_distill/popped_env_score_var_row_ratio"] = popped_env_score_var_row_ratio
                        nonzero_adv_mask, zero_adv_row_ratio = compute_nonzero_advantage_mask(
                            advantages=batch.batch["advantages"],
                            response_mask=batch.batch["response_mask"],
                            student_advantages=student_advantages,
                        )
                        metrics["pi_distill/zero_adv_row_ratio"] = zero_adv_row_ratio
                        if self.pop_zero_mode == "env_variance":
                            active_keep_mask = env_var_keep_mask
                        elif self.pop_zero_mode == "env_score_variance":
                            active_keep_mask = env_score_var_keep_mask
                        else:
                            active_keep_mask = nonzero_adv_mask

                    # ---- Step 5: Joint Teacher + Student Policy Update ----
                    current_alpha = compute_pi_distill_alpha(
                        self.global_steps,
                        alpha=self.alpha,
                        alpha_start=self.alpha_start,
                        warmup_steps=alpha_warmup_steps,
                    )
                    metrics["pi_distill/alpha_scheduled"] = current_alpha

                    if self.config.trainer.critic_warmup <= self.global_steps:
                        skip_actor_update = (
                            self.pop_zero_advantage
                            and self.loss_variant == "alg1"
                            and not bool(active_keep_mask.any().item())
                        )
                        if skip_actor_update:
                            metrics["pi_distill/skipped_zero_adv_step"] = 1.0
                        else:
                            metrics["pi_distill/skipped_zero_adv_step"] = 0.0
                            if (
                                self.pop_zero_advantage
                                and self.loss_variant == "alg1"
                                and not bool(active_keep_mask.all().item())
                            ):
                                actor_batch = _build_actor_update_batch(
                                    self.config, batch, active_keep_mask
                                )
                                if self.config.trainer.balance_batch:
                                    self._balance_batch(actor_batch, metrics={})
                                actor_batch.meta_info["global_token_num"] = (
                                    torch.sum(actor_batch.batch["attention_mask"], dim=-1).tolist()
                                )
                            else:
                                actor_batch = batch
                            if self.use_reference_policy and not self.config.algorithm.use_kl_in_reward:
                                with _timer("ref", timing_raw):
                                    actor_batch = self._attach_reference_log_probs(actor_batch)
                            with _timer("update_actor", timing_raw):
                                actor_batch.meta_info["multi_turn"] = (
                                    self.config.actor_rollout_ref.rollout.multi_turn.enable
                                )
                                actor_batch.meta_info["pi_distill_alpha"] = current_alpha
                                actor_batch.meta_info["pi_distill_loss_variant"] = self.loss_variant
                                actor_output = self.actor_rollout_wg.update_actor(actor_batch)
                                actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                                metrics.update(actor_output_metrics)

                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        with _timer("dump_rollout_generations", timing_raw):
                            inputs = self.tokenizer.batch_decode(
                                batch.batch["prompts"], skip_special_tokens=True
                            )
                            outputs = self.tokenizer.batch_decode(
                                batch.batch["responses"], skip_special_tokens=True
                            )
                            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                            self._dump_generations(
                                inputs=inputs,
                                outputs=outputs,
                                scores=scores,
                                reward_extra_infos_dict=reward_extra_infos_dict,
                                dump_path=rollout_data_dir,
                            )

                    test_start_step = self.config.trainer.get("test_start_step", 0)
                    if (
                        self.val_reward_fn is not None
                        and self.config.trainer.test_freq > 0
                        and (
                            is_last_step
                            or (
                                self.global_steps >= test_start_step
                                and self.global_steps % self.config.trainer.test_freq == 0
                            )
                        )
                    ):
                        with _timer("testing", timing_raw):
                            val_metrics = self._validate_student_and_optional_teacher()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and (
                        is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                    ):
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(
                    compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus)
                )

                logger.log(data=metrics, step=self.global_steps)
                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    pprint(f"Final validation metrics (Student): {last_val_metrics}")
                    progress_bar.close()
                    return
