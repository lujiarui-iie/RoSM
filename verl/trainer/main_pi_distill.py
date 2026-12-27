"""Hydra entry point for pi-Distill (Privileged Information Distillation)."""

from __future__ import annotations

from pathlib import Path

import hydra
import ray
from omegaconf import OmegaConf

from verl.trainer.ppo.pi_distill_utils import validate_and_forward_pi_distill_config


@hydra.main(
    config_path=str(Path(__file__).resolve().parent / "config"),
    config_name="ppo_trainer",
    version_base=None,
)
def main(config):
    run_pi_distill(config)


def run_pi_distill(config) -> None:
    if not ray.is_initialized():
        from verl.trainer.constants_ppo import get_ppo_ray_runtime_env

        default_runtime_env = get_ppo_ray_runtime_env()
        ray_init_kwargs = config.get("ray_init", {})
        runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})

        runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        print(f"ray init kwargs: {ray_init_kwargs}")
        ray.init(**OmegaConf.to_container(ray_init_kwargs))

    runner = PiDistillTaskRunner.remote()
    ray.get(runner.run.remote(config))


@ray.remote(num_cpus=1)
class PiDistillTaskRunner:
    def run(self, config):
        from pprint import pprint

        from agent_system.environments import make_envs
        from agent_system.reward_manager import EpisodeRewardManager
        from verl.single_controller.ray import RayWorkerGroup
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler
        from verl.trainer.ppo.pi_distill_ray_trainer import (
            PiDistillRayTrainer,
            PiDistillTrajectoryCollector,
        )
        from verl.trainer.ppo.pi_distill_worker import (
            AsyncPiDistillActorRolloutRefWorker,
            PiDistillActorRolloutRefWorker,
        )
        from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role
        from verl.trainer.ppo.rlsd_utils import SkillProvider
        from verl.utils import hf_processor, hf_tokenizer
        from verl.utils.dataset.rl_dataset import collate_fn
        from verl.utils.fs import copy_to_local
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, CriticWorker, RewardModelWorker

        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        validate_and_forward_pi_distill_config(config)

        local_path = copy_to_local(
            config.actor_rollout_ref.model.path,
            use_shm=config.actor_rollout_ref.model.get("use_shm", False),
        )

        envs, val_envs = make_envs(config)

        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

        if config.actor_rollout_ref.rollout.name in ["vllm"]:
            from verl.utils.vllm_utils import is_version_ge

            if config.actor_rollout_ref.model.get("lora_rank", 0) > 0:
                if not is_version_ge(pkg="vllm", minver="0.7.3"):
                    raise NotImplementedError("PPO LoRA is not supported before vllm 0.7.3")

        assert config.critic.strategy in ["fsdp", "fsdp2"]
        actor_rollout_cls = (
            AsyncPiDistillActorRolloutRefWorker
            if config.actor_rollout_ref.rollout.mode == "async"
            else PiDistillActorRolloutRefWorker
        )
        ray_worker_group_cls = RayWorkerGroup

        role_worker_mapping = {
            Role.ActorRollout: ray.remote(actor_rollout_cls),
            Role.Critic: ray.remote(CriticWorker),
        }

        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }
        mapping = {
            Role.ActorRollout: global_pool_id,
            Role.Critic: global_pool_id,
        }

        if config.reward_model.enable:
            role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
            mapping[Role.RewardModel] = global_pool_id

        if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
            role_worker_mapping[Role.RefPolicy] = ray.remote(ActorRolloutRefWorker)
            mapping[Role.RefPolicy] = global_pool_id

        reward_manager_name = config.reward_model.get("reward_manager", "episode")
        if reward_manager_name != "episode":
            raise NotImplementedError(f"Unsupported reward_manager: {reward_manager_name}")

        reward_fn = EpisodeRewardManager(tokenizer=tokenizer, num_examine=0, normalize_by_length=False)
        val_reward_fn = EpisodeRewardManager(tokenizer=tokenizer, num_examine=1, normalize_by_length=False)

        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        assert config.actor_rollout_ref.rollout.n == 1, (
            "In verl, actor_rollout_ref.rollout.n>1 is for GRPO. "
            "In verl+env, we keep n=1, and achieve GRPO by env.rollout.n"
        )

        pi_cfg = config.algorithm.get("pi_distill", {})
        skills_dir = pi_cfg.get("skills_dir", "skills/alfworld")
        skill_all = bool(pi_cfg.get("skill_all", False))
        skill_provider = SkillProvider(skills_dir=skills_dir, skill_all=skill_all)
        print(f"[pi-Distill] Loaded skills from {skills_dir}")
        print(f"[pi-Distill] Available skills: {list(skill_provider.skill_contents.keys())}")
        print(f"[pi-Distill] Config: {OmegaConf.to_container(pi_cfg, resolve=True)}")

        traj_collector = PiDistillTrajectoryCollector(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            skill_provider=skill_provider,
        )

        train_dataset = create_rl_dataset(config.data.train_files, config.data, tokenizer, processor)
        val_dataset = create_rl_dataset(config.data.val_files, config.data, tokenizer, processor)
        train_sampler = create_rl_sampler(config.data, train_dataset)

        trainer = PiDistillRayTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn=reward_fn,
            val_reward_fn=val_reward_fn,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
            device_name=config.trainer.device,
            traj_collector=traj_collector,
            envs=envs,
            val_envs=val_envs,
            skill_provider=skill_provider,
        )
        trainer.init_workers()
        trainer.fit()


if __name__ == "__main__":
    main()
