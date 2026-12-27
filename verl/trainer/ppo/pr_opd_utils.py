"""PR-OPD (Privileged Representation On-Policy Distillation) trajectory & skill utilities."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.utils.model import compute_position_id_with_mask


SKILL_ANALYSIS_INSTRUCTION = (
    "The interaction record above is now COMPLETE.\n"
    "You are reviewing it with hindsight. Write a short hindsight skill that would "
    "help an agent solve THIS task better on a fresh attempt.\n"
    "- If the attempt SUCCEEDED: summarize the reusable workflow and the decisive "
    "observations that led to success (e.g., where the target object was found, "
    "which actions mattered).\n"
    "- If the attempt FAILED: identify the critical mistakes and give concrete "
    "corrective rules to avoid them (e.g., locations searched in vain, invalid or "
    "repeated actions, wrong ordering of subgoals).\n"
    "Requirements: at most 120 words, imperative voice, numbered list of 2-5 rules, "
    "no restating of the full trajectory. Output ONLY the skill."
)


def _extract_user_content(text: str) -> str:
    """Strip chat-template wrappers ('system\\n...', 'user\\n', trailing 'assistant')."""
    idx = text.find("user\n")
    if idx != -1:
        text = text[idx + len("user\n") :]
    stripped = text.rstrip()
    if stripped.endswith("assistant"):
        text = stripped[: -len("assistant")]
    return text.strip()


def _truncate(text: str, max_chars: int) -> str:
    if max_chars > 0 and len(text) > max_chars:
        return text[:max_chars] + " ...[truncated]"
    return text


def serialize_trajectories(
    batch: DataProto,
    tokenizer,
    max_obs_chars: int = 500,
    max_action_chars: int = 300,
    max_turns: int = 12,
) -> List[Tuple[str, str, float]]:
    """Group per-turn batch rows back into trajectories and format analyzer prompts."""
    traj_uids = batch.non_tensor_batch["traj_uid"]
    turn_steps = batch.non_tensor_batch.get("turn_step", np.zeros(len(traj_uids)))
    episode_rewards = batch.non_tensor_batch.get("episode_rewards", np.zeros(len(traj_uids)))

    prompts = batch.batch["prompts"]
    responses = batch.batch["responses"]

    turns_by_traj: Dict[str, List[Tuple[int, str, str]]] = {}
    order: List[str] = []
    reward_by_traj: Dict[str, float] = {}

    for i in range(len(traj_uids)):
        uid = str(traj_uids[i])
        obs_text = _extract_user_content(tokenizer.decode(prompts[i], skip_special_tokens=True))
        action_text = tokenizer.decode(responses[i], skip_special_tokens=True).strip()
        if uid not in turns_by_traj:
            turns_by_traj[uid] = []
            order.append(uid)
            reward_by_traj[uid] = float(episode_rewards[i])
        turns_by_traj[uid].append((int(turn_steps[i]), obs_text, action_text))

    records = []
    for uid in order:
        turns = sorted(turns_by_traj[uid], key=lambda t: t[0])
        if len(turns) > max_turns:
            turns = [turns[0]] + turns[-(max_turns - 1) :]

        parts = []
        for step, obs, act in turns:
            parts.append(
                f"[Turn {step}]\nObservation: {_truncate(obs, max_obs_chars)}\n"
                f"Action: {_truncate(act, max_action_chars)}"
            )
        reward = reward_by_traj[uid]
        outcome = "SUCCEEDED" if reward > 0 else "FAILED"
        header = "Below is the complete interaction record of an agent attempting a task.\n\n"
        footer = f"\n\n[Outcome] The attempt {outcome} (episode reward = {reward:.2f}).\n\n"
        records.append((uid, header + "\n\n".join(parts) + footer + SKILL_ANALYSIS_INSTRUCTION, reward))

    return records


def build_skill_gen_batch(
    records: List[Tuple[str, str, float]],
    tokenizer,
    max_prompt_length: int,
    skill_think: str = "template",
) -> DataProto:
    """Build a generation DataProto (one row per trajectory) for hindsight skill generation."""
    input_ids_list, attention_mask_list, raw_prompt_ids_list = [], [], []

    for _uid, analysis_text, _reward in records:
        chat = [{"role": "user", "content": analysis_text}]
        tmpl_kw = {"enable_thinking": False} if skill_think == "off" else {}
        try:
            prompt_with_template = tokenizer.apply_chat_template(
                chat, add_generation_prompt=True, tokenize=False, **tmpl_kw
            )
        except TypeError:
            prompt_with_template = tokenizer.apply_chat_template(
                chat, add_generation_prompt=True, tokenize=False
            )
        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(
            prompt=prompt_with_template,
            tokenizer=tokenizer,
            max_length=max_prompt_length,
            pad_token_id=tokenizer.pad_token_id,
            left_pad=True,
            truncation="left",
        )
        raw_prompt_ids = tokenizer.encode(prompt_with_template, add_special_tokens=False)
        if len(raw_prompt_ids) > max_prompt_length:
            raw_prompt_ids = raw_prompt_ids[-max_prompt_length:]

        input_ids_list.append(input_ids[0])
        attention_mask_list.append(attention_mask[0])
        raw_prompt_ids_list.append(raw_prompt_ids)

    input_ids = torch.stack(input_ids_list)
    attention_mask = torch.stack(attention_mask_list)
    position_ids = compute_position_id_with_mask(attention_mask)

    return DataProto.from_dict(
        tensors={
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        },
        non_tensors={
            "raw_prompt_ids": np.array(raw_prompt_ids_list, dtype=object),
        },
    )


_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def strip_think(text: str) -> str:
    """Remove a <think>...</think> block from analyzer output."""
    cleaned = _THINK_RE.sub("", text)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1]
    return cleaned.strip()


def extract_skill_texts(
    gen_output: DataProto,
    tokenizer,
    max_skill_chars: int = 2000,
    skill_strip_think: bool = False,
) -> List[str]:
    """Decode analyzer generations into plain hindsight skill strings."""
    responses = gen_output.batch["responses"]
    skills = []
    for i in range(responses.size(0)):
        skill = tokenizer.decode(responses[i], skip_special_tokens=True).strip()
        if skill_strip_think:
            skill = strip_think(skill)
        skills.append(_truncate(skill, max_skill_chars))
    return skills


def build_hindsight_teacher_batch(
    batch: DataProto,
    skill_by_traj: Dict[str, str],
    tokenizer,
    max_prompt_length: int,
    skill_tag: str = "[Hindsight Skill Information]",
) -> DataProto:
    """Build the privileged teacher batch by prepending each trajectory's hindsight skill."""
    bs = batch.batch["input_ids"].size(0)
    response_length = batch.batch["responses"].size(1)
    traj_uids = batch.non_tensor_batch["traj_uid"]

    teacher_input_ids_list, teacher_attention_mask_list, teacher_position_ids_list = [], [], []

    for i in range(bs):
        original_input_ids = batch.batch["input_ids"][i]
        original_attention_mask = batch.batch["attention_mask"][i]
        prompt_length = original_input_ids.size(0) - response_length

        prompt_ids = original_input_ids[:prompt_length]
        prompt_mask = original_attention_mask[:prompt_length]

        valid_start = prompt_mask.nonzero(as_tuple=True)[0]
        valid_start = valid_start[0].item() if len(valid_start) > 0 else 0
        valid_prompt_ids = prompt_ids[valid_start:]
        prompt_text = tokenizer.decode(valid_prompt_ids, skip_special_tokens=False)

        skill_text = skill_by_traj.get(str(traj_uids[i]), "")
        if skill_text:
            teacher_prompt_text = f"{skill_tag}\n{skill_text}\n\n" + prompt_text
        else:
            teacher_prompt_text = prompt_text

        teacher_prompt_ids = tokenizer.encode(teacher_prompt_text, add_special_tokens=False)
        if len(teacher_prompt_ids) > max_prompt_length:
            teacher_prompt_ids = teacher_prompt_ids[-max_prompt_length:]

        teacher_prompt_ids = torch.tensor(teacher_prompt_ids, dtype=torch.long)
        actual_prompt_len = len(teacher_prompt_ids)

        pad_length = max_prompt_length - actual_prompt_len
        if pad_length > 0:
            pad_ids = torch.full((pad_length,), tokenizer.pad_token_id, dtype=torch.long)
            teacher_prompt_ids = torch.cat([pad_ids, teacher_prompt_ids])
            t_prompt_mask = torch.cat(
                [
                    torch.zeros(pad_length, dtype=torch.long),
                    torch.ones(actual_prompt_len, dtype=torch.long),
                ]
            )
        else:
            t_prompt_mask = torch.ones(actual_prompt_len, dtype=torch.long)

        response_ids = batch.batch["responses"][i]
        response_mask = original_attention_mask[-response_length:]

        teacher_full_ids = torch.cat([teacher_prompt_ids, response_ids])
        teacher_full_mask = torch.cat([t_prompt_mask, response_mask])
        teacher_position_ids = compute_position_id_with_mask(teacher_full_mask.unsqueeze(0))[0]

        teacher_input_ids_list.append(teacher_full_ids)
        teacher_attention_mask_list.append(teacher_full_mask)
        teacher_position_ids_list.append(teacher_position_ids)

    return DataProto.from_dict(
        tensors={
            "input_ids": torch.stack(teacher_input_ids_list),
            "attention_mask": torch.stack(teacher_attention_mask_list),
            "position_ids": torch.stack(teacher_position_ids_list),
            "responses": batch.batch["responses"],
        },
    )
