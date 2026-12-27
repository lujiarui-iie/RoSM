"""Main entry point for PR-OPD (Privileged Representation On-Policy Distillation).

Wires ``PROPDActorRolloutRefWorker`` and ``PROPDRayTrainer``.

Supported ``+algorithm.pr_opd.*`` options:
    warmstart_steps:    pure GRPO warm-start steps before enabling PR-OPD    (default 100)
    oprd_coef:          weight of the representation-distillation loss       (default 0.01)
    oprd_layers:        hidden layers to align: "all" | "last" | "1,5,9"     (default "all")
    oprd_last_k:        supervise only the last k response tokens (<=0: all) (default -1)
    oprd_normalize:     L2-normalize hidden states before MSE                (default True)
    oprd_proj_mode:     "mlp" | "none"                                       (default "mlp")
    oprd_proj_hidden:   MLP hidden width                                     (default 512)
    oprd_proj_lr:       MLP learning rate                                    (default 1e-4)
    proj_allow_missing: allow missing projector state when resuming from GRPO (default True)
    skill_source:       "self" | "static"                                    (default "self")
    skills_dir / skill_all: static skill library (when skill_source="static")
    oprd_pos_mask:      "none" | "success"                                   (default "none")
"""

from __future__ import annotations

import hydra
import ray
from omegaconf import OmegaConf


@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    run_pr_opd(config)


def run_pr_opd(config) -> None:
    if not ray.is_initialized():
        from verl.trainer.constants_ppo import get_ppo_ray_runtime_env

        default_runtime_env = get_ppo_ray_runtime_env()
        ray_init_kwargs = config.get("ray_init", {})
        runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})

        runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        print(f"ray init kwargs: {ray_init_kwargs}")
        ray.init(**OmegaConf.to_container(ray_init_kwargs))

    runner = PROPDTaskRunner.remote()
    ray.get(runner.run.remote(config))


@ray.remote(num_cpus=1)
class PROPDTaskRunner:
    def run(self, config):
        from pprint import pprint

        from omegaconf import OmegaConf, open_dict

        from verl.utils.fs import copy_to_local

        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        cfg = config.algorithm.get("pr_opd", {})
        warmstart_steps = int(cfg.get("warmstart_steps", 100))
        with open_dict(config):
            oprd_coef = float(cfg.get("oprd_coef", 0.01))
            config.actor_rollout_ref.actor.use_oprd_loss = oprd_coef > 0.0
            config.actor_rollout_ref.actor.oprd_loss_coef = oprd_coef
            config.actor_rollout_ref.actor.oprd_layers = cfg.get("oprd_layers", "all")
            config.actor_rollout_ref.actor.oprd_last_k = int(cfg.get("oprd_last_k", -1))
            config.actor_rollout_ref.actor.oprd_normalize = bool(cfg.get("oprd_normalize", True))

            proj_mode = cfg.get("oprd_proj_mode", "mlp")
            if proj_mode in ("", "none", "None", False):
                proj_mode = None
            config.actor_rollout_ref.actor.oprd_proj_mode = proj_mode
            config.actor_rollout_ref.actor.oprd_proj_hidden = int(cfg.get("oprd_proj_hidden", 512))
            config.actor_rollout_ref.actor.oprd_proj_lr = float(cfg.get("oprd_proj_lr", 1e-4))
            # Allow missing projector checkpoint when resuming from a warm-start GRPO step (<= warmstart_steps).
            default_allow_missing = warmstart_steps > 0
            config.actor_rollout_ref.actor.oprd_proj_allow_missing = bool(
                cfg.get("proj_allow_missing", default_allow_missing)
            )

        local_path = copy_to_local(
            config.actor_rollout_ref.model.path,
            use_shm=config.actor_rollout_ref.model.get("use_shm", False),
        )

        from agent_system.environments import make_envs

        envs, val_envs = make_envs(config)

        from verl.utils import hf_processor, hf_tokenizer

        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

        if config.actor_rollout_ref.rollout.name in ["vllm"]:
            from verl.utils.vllm_utils import is_version_ge

            if config.actor_rollout_ref.model.get("lora_rank", 0) > 0:
                if not is_version_ge(pkg="vllm", minver="0.7.3"):
                    raise NotImplementedError("PPO LoRA is not supported before vllm 0.7.3")

        if config.actor_rollout_ref.actor.strategy in ["fsdp", "fsdp2"]:
            assert config.critic.strategy in ["fsdp", "fsdp2"]
            from verl.single_controller.ray import RayWorkerGroup
            from verl.trainer.ppo.pr_opd_worker import (
                AsyncPROPDActorRolloutRefWorker,
                PROPDActorRolloutRefWorker,
            )
            from verl.workers.fsdp_workers import CriticWorker

            actor_rollout_cls = (
                AsyncPROPDActorRolloutRefWorker
                if config.actor_rollout_ref.rollout.mode == "async"
                else PROPDActorRolloutRefWorker
            )
            ref_worker_cls = PROPDActorRolloutRefWorker
            ray_worker_group_cls = RayWorkerGroup
        else:
            raise NotImplementedError(
                f"PR-OPD worker supports fsdp/fsdp2, got {config.actor_rollout_ref.actor.strategy!r}"
            )

        from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role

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
            if config.reward_model.strategy in ["fsdp", "fsdp2"]:
                from verl.workers.fsdp_workers import RewardModelWorker
            else:
                raise NotImplementedError
            role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
            mapping[Role.RewardModel] = global_pool_id

        if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
            role_worker_mapping[Role.RefPolicy] = ray.remote(ref_worker_cls)
            mapping[Role.RefPolicy] = global_pool_id

        reward_manager_name = config.reward_model.get("reward_manager", "episode")
        if reward_manager_name == "episode":
            from agent_system.reward_manager import EpisodeRewardManager

            reward_manager_cls = EpisodeRewardManager
        else:
            raise NotImplementedError

        reward_fn = reward_manager_cls(tokenizer=tokenizer, num_examine=0, normalize_by_length=False)
        val_reward_fn = reward_manager_cls(tokenizer=tokenizer, num_examine=1, normalize_by_length=False)

        resource_pool_manager = ResourcePoolManager(
            resource_pool_spec=resource_pool_spec, mapping=mapping
        )

        assert config.actor_rollout_ref.rollout.n == 1, (
            "In verl, actor_rollout_ref.rollout.n>1 is for GRPO. "
            "In verl+env, we keep n=1, and achieve GRPO by env.rollout.n"
        )

        from agent_system.multi_turn_rollout import TrajectoryCollector

        traj_collector = TrajectoryCollector(config=config, tokenizer=tokenizer, processor=processor)

        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler
        from verl.utils.dataset.rl_dataset import collate_fn

        train_dataset = create_rl_dataset(config.data.train_files, config.data, tokenizer, processor)
        val_dataset = create_rl_dataset(config.data.val_files, config.data, tokenizer, processor)
        train_sampler = create_rl_sampler(config.data, train_dataset)

        a = config.actor_rollout_ref.actor
        print(
            f"[PR-OPD] representation distillation: coef={a.oprd_loss_coef} "
            f"(enabled={a.use_oprd_loss}, warmstart_steps={warmstart_steps}, "
            f"layers={a.oprd_layers}, last_k={a.oprd_last_k}, normalize={a.oprd_normalize}, "
            f"proj={a.oprd_proj_mode})"
        )

        from verl.trainer.ppo.pr_opd_ray_trainer import PROPDRayTrainer

        skill_source = str(cfg.get("skill_source", "self"))
        skill_provider = None
        if skill_source == "static":
            from verl.trainer.ppo.rlsd_utils import SkillProvider

            skill_provider = SkillProvider(
                skills_dir=cfg.get("skills_dir", "skills/alfworld"),
                skill_all=bool(cfg.get("skill_all", False)),
            )
            print(
                f"[PR-OPD] skill_source=static: teacher = current policy + static skills from "
                f"{cfg.get('skills_dir')} ({list(skill_provider.skill_contents.keys())})"
            )
        else:
            print(
                f"[PR-OPD] skill_source={skill_source}: teacher = current policy + "
                "self-generated hindsight skills"
            )

        trainer = PROPDRayTrainer(
            skill_provider=skill_provider,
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
        )
        trainer.init_workers()
        trainer.fit()


if __name__ == "__main__":
    main()
