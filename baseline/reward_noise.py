"""Flip binary GRPO rewards independently and audit the applied feedback."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from pathlib import Path


class RewardNoiseAudit:
    """Wrap the clean reward function for the single-process GRPO runner."""

    def __init__(
        self,
        clean_reward: Callable,
        output_dir: Path,
        probability: float,
        seed: int,
        group_size: int,
    ) -> None:
        self.clean_reward = clean_reward
        self.output_dir = output_dir
        self.probability = probability
        self.seed = seed
        self.group_size = group_size
        self.random = random.Random(seed)
        self.batches = 0
        self.rollouts = 0
        self.flips = 0
        self.groups = 0
        self.clean_correct = 0
        self.applied_correct = 0
        self.clean_zero_variance = 0
        self.applied_zero_variance = 0

    def correctness_reward(
        self,
        completions: list[list[dict]],
        answer: list[str],
        prompt_id: list[str],
        trainer_state,
        **_,
    ) -> list[float]:
        clean = self.clean_reward(completions=completions, answer=answer)
        size = len(clean)
        if size != len(prompt_id) or not size or size % self.group_size:
            raise ValueError("GRPO reward batch must contain complete prompt groups.")
        if any(value not in (0.0, 1.0) for value in clean):
            raise ValueError("Reward noise requires a binary clean verifier.")
        group_starts = range(0, size, self.group_size)
        for start in group_starts:
            if len(set(prompt_id[start : start + self.group_size])) != 1:
                raise ValueError("Each GRPO reward group must contain a single prompt ID.")

        # Use a private random stream with one independent draw per rollout.
        flips = [self.random.random() < self.probability for _ in clean]
        applied = [1.0 - reward if flipped else reward for reward, flipped in zip(clean, flips, strict=True)]
        clean_zero = sum(len(set(clean[start : start + self.group_size])) == 1 for start in group_starts)
        applied_zero = sum(len(set(applied[start : start + self.group_size])) == 1 for start in group_starts)
        groups = size // self.group_size

        with (self.output_dir / "reward_rollouts.jsonl").open("a", encoding="utf-8") as stream:
            for index in range(size):
                row = {
                    "rollout_index": self.rollouts + index,
                    "generation_batch_index": self.batches,
                    "optimizer_steps_completed": trainer_state.global_step,
                    "group_index": self.groups + index // self.group_size,
                    "group_member_index": index % self.group_size,
                    "prompt_id": prompt_id[index],
                    "reference_answer": answer[index],
                    "completion": completions[index][0]["content"],
                    "clean_reward": clean[index],
                    "applied_reward": applied[index],
                    "flipped": flips[index],
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        batch = {
            "generation_batch_index": self.batches,
            "optimizer_steps_completed": trainer_state.global_step,
            "rollout_count": size,
            "flip_count": sum(flips),
            "realized_flip_rate": sum(flips) / size,
            "group_count": groups,
            "clean_zero_variance_groups": clean_zero,
            "applied_zero_variance_groups": applied_zero,
            "clean_fraction_zero_reward_variance": clean_zero / groups,
            "applied_fraction_zero_reward_variance": applied_zero / groups,
        }
        with (self.output_dir / "reward_noise_batches.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(batch) + "\n")
        self.batches += 1
        self.rollouts += size
        self.flips += batch["flip_count"]
        self.groups += groups
        self.clean_correct += int(sum(clean))
        self.applied_correct += int(sum(applied))
        self.clean_zero_variance += clean_zero
        self.applied_zero_variance += applied_zero
        summary = self.summary()
        temporary = self.output_dir / ".reward_noise.json.tmp"
        temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.output_dir / "reward_noise.json")
        return applied

    def summary(self) -> dict:
        return {
            "probability": self.probability,
            "seed": self.seed,
            "rng": "python.random.Random",
            "group_size": self.group_size,
            "generation_batch_count": self.batches,
            "rollout_count": self.rollouts,
            "flip_count": self.flips,
            "realized_flip_rate": self.flips / self.rollouts if self.rollouts else None,
            "clean_correct_count": self.clean_correct,
            "applied_correct_count": self.applied_correct,
            "clean_mean_reward": self.clean_correct / self.rollouts if self.rollouts else None,
            "applied_mean_reward": self.applied_correct / self.rollouts if self.rollouts else None,
            "group_count": self.groups,
            "clean_zero_variance_groups": self.clean_zero_variance,
            "applied_zero_variance_groups": self.applied_zero_variance,
            "clean_fraction_zero_reward_variance": self.clean_zero_variance / self.groups if self.groups else None,
            "applied_fraction_zero_reward_variance": self.applied_zero_variance / self.groups if self.groups else None,
        }
