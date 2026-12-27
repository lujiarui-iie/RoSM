"""
Trainer-side privileged teacher Top-K candidate collection for RoSM.
"""

from verl import DataProto
from verl.trainer.ppo.rlsd_ray_trainer import build_teacher_batch
from verl.trainer.ppo.skillsd_ray_trainer import SkillSDRayTrainer


class RoSMRayTrainer(SkillSDRayTrainer):
    """GRPO trainer that caches privileged teacher Top-K candidate logits per rollout step."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rosm_cfg = self.config.algorithm.get("rosm", {})
        self.rosm_topk = int(self.rosm_cfg.get("topk", 64))

    def _attach_rosm_teacher_data(self, batch: DataProto) -> DataProto:
        teacher_batch = build_teacher_batch(
            batch=batch,
            skill_provider=self.skill_provider,
            tokenizer=self.tokenizer,
            max_prompt_length=self.config.data.max_prompt_length,
            truncation=self.config.data.get("truncation", "error"),
        )
        teacher_batch.meta_info["rosm_topk"] = self.rosm_topk
        teacher_output = self.actor_rollout_wg.compute_rosm_teacher_logits(teacher_batch)
        return batch.union(teacher_output)
