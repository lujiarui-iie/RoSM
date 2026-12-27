"""PR-OPD (Privileged Representation On-Policy Distillation) Ray Trainer.

Subclasses ``SkillSDRayTrainer`` to support GRPO warm-start followed by on-policy
hindsight-skill generation and intermediate hidden-state alignment.
"""

from __future__ import annotations

import numpy as np
import torch

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.trainer.ppo.pr_opd_utils import (
    build_hindsight_teacher_batch,
    build_skill_gen_batch,
    extract_skill_texts,
    serialize_trajectories,
)
from verl.trainer.ppo.rlsd_ray_trainer import build_teacher_batch as build_static_teacher_batch
from verl.trainer.ppo.skillsd_ray_trainer import SkillSDRayTrainer


class PROPDRayTrainer(SkillSDRayTrainer):
    """PR-OPD trainer: GRPO warm-start + on-policy hindsight-skill generation + OPRD."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("skill_provider", None)
        super().__init__(*args, **kwargs)
        cfg = self.config.algorithm.get("pr_opd", {})
        self.max_obs_chars = int(cfg.get("max_obs_chars", 500))
        self.max_action_chars = int(cfg.get("max_action_chars", 300))
        self.max_turns = int(cfg.get("max_turns", 12))
        self.max_skill_chars = int(cfg.get("max_skill_chars", 2000))
        self.skill_tag = str(cfg.get("skill_tag", "[Hindsight Skill Information]"))
        self.log_skill_examples = int(cfg.get("log_skill_examples", 1))
        self.skill_think = str(cfg.get("skill_think", "template"))
        self.skill_strip_think = bool(cfg.get("skill_strip_think", False))
        self.skill_source = str(cfg.get("skill_source", "self"))
        assert self.skill_source in ("self", "static"), (
            f"unknown skill_source: {self.skill_source!r}"
        )
        self.oprd_pos_mask = str(cfg.get("oprd_pos_mask", "none")).lower()
        assert self.oprd_pos_mask in ("none", "", "success"), (
            f"unknown oprd_pos_mask: {self.oprd_pos_mask!r}"
        )
        if self.skill_source == "static":
            assert self.skill_provider is not None, "skill_source=static requires a SkillProvider"

        self.warmstart_steps = int(cfg.get("warmstart_steps", 0))
        self.use_oprd = float(cfg.get("oprd_coef", 0.01)) > 0.0
        self.teacher_enabled = self.use_oprd

        if not self.teacher_enabled:
            print(
                "[PR-OPD] all distillation coefficients are 0 -> pure GRPO baseline: "
                "hindsight-skill generation and teacher forward DISABLED"
            )
        elif self.warmstart_steps > 0:
            print(
                f"[PR-OPD] two-stage paper schedule enabled: pure GRPO warm-start for steps "
                f"1..{self.warmstart_steps}, then PR-OPD (skill_source={self.skill_source}) "
                f"from step {self.warmstart_steps + 1}"
            )

    def _generate_hindsight_skills(self, batch: DataProto) -> dict[str, str]:
        """Generate one hindsight skill per completed trajectory using the current policy."""
        records = serialize_trajectories(
            batch,
            tokenizer=self.tokenizer,
            max_obs_chars=self.max_obs_chars,
            max_action_chars=self.max_action_chars,
            max_turns=self.max_turns,
        )

        gen_batch = build_skill_gen_batch(
            records,
            tokenizer=self.tokenizer,
            max_prompt_length=self.config.data.max_prompt_length,
            skill_think=self.skill_think,
        )

        gen_batch_padded, pad_size = pad_dataproto_to_divisor(
            gen_batch, self.actor_rollout_wg.world_size
        )
        gen_output_padded = self.actor_rollout_wg.generate_sequences(gen_batch_padded)
        gen_output = unpad_dataproto(gen_output_padded, pad_size=pad_size)

        skills = extract_skill_texts(
            gen_output,
            tokenizer=self.tokenizer,
            max_skill_chars=self.max_skill_chars,
            skill_strip_think=self.skill_strip_think,
        )

        skill_by_traj = {uid: skill for (uid, _text, _r), skill in zip(records, skills)}

        n_success = sum(1 for (_u, _t, r) in records if r > 0)
        avg_len = sum(len(s) for s in skills) / max(len(skills), 1)
        avg_rec = sum(len(t) for (_u, t, _r) in records) / max(len(records), 1)
        print(
            f"[PR-OPD] step {getattr(self, 'global_steps', -1)}: "
            f"{len(records)} trajectories analyzed ({n_success} success), "
            f"avg skill length = {avg_len:.0f} chars, avg analyzer prompt = {avg_rec:.0f} chars"
        )
        for (_uid, _text, reward), skill in list(zip(records, skills))[: self.log_skill_examples]:
            preview = skill[:400].replace("\n", " | ")
            print(f"[PR-OPD]   example (reward={reward:.1f}): {preview}")

        return skill_by_traj

    def _compute_teacher_log_probs(self, batch: DataProto) -> torch.Tensor:
        """Build privileged teacher context, attach it to ``batch``, and return teacher log-probs."""
        step = int(getattr(self, "global_steps", 0))
        if not self.teacher_enabled or (self.warmstart_steps > 0 and step <= self.warmstart_steps):
            if self.teacher_enabled and (step == 1 or step % 20 == 0 or step == self.warmstart_steps):
                print(
                    f"[PR-OPD] step {step}/{self.warmstart_steps}: GRPO warm-start active "
                    "(skipping hindsight skill generation and teacher forward)"
                )
            return batch.batch["old_log_probs"].clone()

        if self.skill_source == "static":
            teacher_batch = build_static_teacher_batch(
                batch=batch,
                skill_provider=self.skill_provider,
                tokenizer=self.tokenizer,
                max_prompt_length=self.config.data.max_prompt_length,
                truncation=self.config.data.get("truncation", "left"),
            )
        else:
            skill_by_traj = self._generate_hindsight_skills(batch)
            teacher_batch = build_hindsight_teacher_batch(
                batch=batch,
                skill_by_traj=skill_by_traj,
                tokenizer=self.tokenizer,
                max_prompt_length=self.config.data.max_prompt_length,
                skill_tag=self.skill_tag,
            )

        if self.use_oprd:
            batch.batch["teacher_input_ids"] = teacher_batch.batch["input_ids"]
            batch.batch["teacher_attention_mask"] = teacher_batch.batch["attention_mask"]
            batch.batch["teacher_position_ids"] = teacher_batch.batch["position_ids"]
            if self.oprd_pos_mask == "success":
                resp_len = batch.batch["responses"].size(1)
                resp_mask_f = batch.batch["attention_mask"][:, -resp_len:].float()
                ep_r = np.asarray(batch.non_tensor_batch["episode_rewards"], dtype=np.float64)
                keep = torch.as_tensor(ep_r > 0, device=resp_mask_f.device).float()
                pm = (resp_mask_f * keep.unsqueeze(-1)).contiguous()
                batch.batch["oprd_pos_mask"] = pm
                valid = resp_mask_f.sum().item()
                print(
                    f"[PR-OPD] oprd_pos_mask=success: {keep.mean().item():.1%} successful rows, "
                    f"{pm.sum().item():.0f}/{valid:.0f} response tokens supervised "
                    f"({pm.sum().item() / max(valid, 1):.1%})"
                )

        teacher_output = self.actor_rollout_wg.compute_log_prob(teacher_batch)
        return teacher_output.batch["old_log_probs"]
