"""Build and audit a replay mixture at the clean SFT supervised-token budget."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from transformers import AutoTokenizer
from trl import SFTTrainer

from baseline import MODEL_ID, MODEL_REVISION
from baseline.data import load_rows
from baseline.evaluate import setup_benchmarks, write_json, write_jsonl

DOLLY_ID = "databricks/databricks-dolly-15k"
DOLLY_REVISION = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
DEFAULT_GENERAL_FRACTION = .25
CATEGORIES = ("brainstorming", "creative_writing", "open_qa", "summarization")
MATH_TERMS = re.compile(
    r"\b(?:arithmetic|calculat\w*|equations?|algebra|geometry|trigonometry|calculus|"
    r"math(?:s|emat\w+)?|percent(?:age)?|sum of|ratio of|solve for|multiplication|"
    r"numerator|denominator|square root|factorial|compute|probability)\b|\b\d+\s*[=+*/×÷]\s*\d+\b",
    re.IGNORECASE,
)


def token_counts(tokenizer, row: dict) -> tuple[int, int]:
    prompt = tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True)
    joined = tokenizer.apply_chat_template(row["prompt"] + row["completion"], tokenize=True)
    if not prompt or joined[: len(prompt)] != prompt or len(joined) <= len(prompt):
        raise ValueError(f"Cannot verify the completion mask for {row['id']}.")
    return len(joined), len(joined) - len(prompt)


def clean_schedule(train_path: Path, control_dir: Path, tokenizer, seed: int):
    import torch

    clean = json.loads((control_dir / "run.json").read_text())
    state = json.loads((control_dir / "trainer_state.json").read_text())
    source_hash = hashlib.sha256(train_path.read_bytes()).hexdigest()
    args, trainer = clean["args"], clean["trainer"]
    if (
        clean["status"] != "complete"
        or args["method"] != "sft"
        or clean["train_sha256"] != source_hash
        or clean["resolved_model_revision"] != MODEL_REVISION
        or args["seed"] != seed
        or trainer["data_seed"] != seed
        or trainer["group_by_length"]
        or trainer["shuffle_dataset"]
        or trainer["packing"]
        or not trainer["completion_only_loss"]
        or not trainer["accelerator_config"]["use_seedable_sampler"]
    ):
        raise ValueError("The clean control does not match the expected one-GPU SFT sampler.")
    steps = clean["optimizer_steps"]
    examples_per_step = args["batch_size"] * args["gradient_accumulation_steps"]
    rows = load_rows(train_path)
    if steps * examples_per_step > len(rows):
        raise ValueError("Replay reconstruction requires at most one pass over the clean split.")
    indices = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed)).tolist()
    indices = indices[: steps * examples_per_step]
    counts = {i: token_counts(tokenizer, rows[i]) for i in indices}
    observed = {x["step"]: x["num_tokens"] for x in state["log_history"] if "num_tokens" in x}
    if steps not in observed or any(
        sum(counts[i][0] for i in indices[:step * examples_per_step]) != total
        for step, total in observed.items()
    ):
        raise ValueError("Reconstructed sampler order does not match the clean logged input-token totals.")
    return clean, source_hash, rows, indices, counts, examples_per_step


def normalized(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def shingles(text: str) -> set[tuple[str, ...]]:
    words = text.split()
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


def benchmark_prompts(seed: int, limit: int) -> set[str]:
    paths = os.environ.get("NLTK_DATA") or str(Path.home() / "nltk_data")
    tasks, panel = setup_benchmarks(seed, Path(paths.split(os.pathsep)[0]).expanduser().resolve())
    prompts = set()
    for name, task in tasks.items():
        for index in panel["tasks"][name]["panels"]["dev"][:limit]:
            document = task.eval_docs[index]
            text = document["sentence"] if name == "winogrande" else task.doc_to_text(document)
            prompts.add(normalized(text))
    return prompts


def dolly_pool(tokenizer, path: Path, lengths: set[int], protected: set[str], seed: int):
    relevant = [shingles(text) for text in protected if len(text.split()) >= 5]
    pool = defaultdict(list)
    seen = set()
    for index, record in enumerate(load_rows(path)):
        category = record["category"]
        if category not in CATEGORIES:
            continue
        instruction = record["instruction"].strip()
        context = record.get("context", "").strip()
        target = record["response"].strip()
        user_text = f"{instruction}\n\n{context}" if context else instruction
        if not instruction or not target or MATH_TERMS.search(f"{user_text}\n{target}"):
            continue
        text = normalized(instruction)
        if text in seen or text in protected:
            continue
        tokens = shingles(text)
        if tokens and any(
            5 * len(tokens & own) >= 4 * len(tokens | own) for own in relevant
        ):
            continue
        row = {
            "id": f"dolly/train/{index:05d}",
            "question": instruction,
            "prompt": [{"role": "user", "content": user_text}],
            "completion": [{"role": "assistant", "content": target}],
            "answer": "",
            "replay_source": "general",
        }
        try:
            input_tokens, assistant = token_counts(tokenizer, row)
        except ValueError:
            continue
        if input_tokens <= 1024 and assistant in lengths:
            pool[assistant].append((row, category))
            seen.add(text)
    rng = random.Random(seed)
    for candidates in pool.values():
        rng.shuffle(candidates)
    return pool


def choose_slots(indices: list[int], counts: dict, pool: dict, target: int, seed: int) -> list[int]:
    """Choose seeded replacements with an exact assistant-token sum where feasible."""
    ordering = indices.copy()
    random.Random(seed).shuffle(ordering)
    available = {length: len(examples) for length, examples in pool.items()}
    solution = {0: None}
    for index in ordering:
        length = counts[index][1]
        if available.get(length, 0) == 0:
            continue
        available[length] -= 1
        for previous in tuple(solution):
            amount = previous + length
            if amount <= target and amount not in solution:
                solution[amount] = (previous, index)
        if target in solution:
            break
    chosen = []
    amount = max(solution)
    while amount:
        amount, index = solution[amount]
        chosen.append(index)
    if not chosen:
        raise ValueError("No non-math Dolly rows match the clean completion token lengths.")
    return chosen


def cumulative_checkpoint_tokens(by_step: dict, save_steps: int, final_step: int) -> dict:
    running = Counter()
    checkpoints = {}
    for step in range(1, final_step + 1):
        running.update(by_step[step])
        if step % save_steps == 0 or step == final_step:
            total = running.total()
            checkpoints[str(step)] = {
                "general_supervised_assistant_tokens": running["general"],
                "math_supervised_assistant_tokens": running["math"],
                "total_supervised_assistant_tokens": total,
                "realized_general_fraction": running["general"] / total,
            }
    return checkpoints


def prepare_mix(args: argparse.Namespace) -> dict:
    from huggingface_hub import hf_hub_download

    general_fraction = getattr(args, "general_fraction", DEFAULT_GENERAL_FRACTION)
    if not 0 < general_fraction <= 1:
        raise ValueError("General replay fraction must be greater than zero and at most one.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    clean, source_hash, rows, indices, counts, examples_per_step = clean_schedule(
        args.train_data, args.clean_control, tokenizer, args.seed,
    )
    total = sum(counts[i][1] for i in indices)
    target = round(total * Decimal(str(general_fraction)))
    path = Path(hf_hub_download(
        DOLLY_ID, "databricks-dolly-15k.jsonl", revision=DOLLY_REVISION, repo_type="dataset",
    ))
    protected = benchmark_prompts(args.seed, args.benchmark_limit)
    pool = dolly_pool(tokenizer, path, {count[1] for count in counts.values()}, protected, args.seed)
    selected = choose_slots(indices, counts, pool, target, args.seed)
    schedule = []
    replacements = []
    by_step = defaultdict(Counter)
    mixed = rows.copy()
    selected_indices = set(selected)
    for pos, index in enumerate(indices):
        count = counts[index][1]
        step = pos // examples_per_step + 1
        source = "general" if index in selected_indices else "math"
        by_step[step][source] += count
        if source == "general":
            mixed[index], category = pool[count].pop()
            replacements.append({
                "clean_prompt_id": rows[index]["id"],
                "dolly_id": mixed[index]["id"],
                "category": category,
                "supervised_assistant_tokens": count,
                "prompt": mixed[index]["prompt"],
                "completion": mixed[index]["completion"],
            })
        schedule.append({
            "dataset_index": index,
            "optimizer_step": step,
            "example_id": mixed[index]["id"],
            "clean_prompt_id": rows[index]["id"],
            "source": source,
            "supervised_assistant_tokens": count,
        })
    general = sum(row["supervised_assistant_tokens"] for row in schedule if row["source"] == "general")
    manifest = {
        "intervention": f"{100 * general_fraction:g}_percent_dolly_replay",
        "seed": args.seed,
        "model_revision": MODEL_REVISION,
        "clean_control": str(args.clean_control),
        "control_train_sha256": source_hash,
        "dolly_id": DOLLY_ID,
        "dolly_revision": DOLLY_REVISION,
        "dolly_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "dolly_license": "CC-BY-SA-3.0",
        "included_categories": list(CATEGORIES),
        "benchmark_prompt_deduplication": f"exact or 5-word-shingle overlap index >=0.8 on seed-{args.seed} development prompts",
        "deduplication_panel_size_per_task": args.benchmark_limit,
        "target_general_fraction": general_fraction,
        "target_general_tokens": target,
        "clean_supervised_assistant_tokens": total,
        "general_supervised_assistant_tokens": general,
        "math_supervised_assistant_tokens": total - general,
        "realized_general_fraction": general / total,
        "optimizer_steps": clean["optimizer_steps"],
        "examples_per_step": examples_per_step,
        "cumulative_tokens_by_checkpoint": cumulative_checkpoint_tokens(
            by_step, clean["trainer"]["save_steps"], clean["optimizer_steps"],
        ),
        "schedule": schedule,
        "replacements": replacements,
    }
    if args.output_dir.exists():
        raise FileExistsError(f"Choose a fresh replay data directory: {args.output_dir}")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".replay-", dir=args.output_dir.parent) as temporary:
        staging = Path(temporary) / "mix"
        staging.mkdir()
        train_out = staging / "train.jsonl"
        write_jsonl(train_out, mixed)
        manifest["replay_train_sha256"] = hashlib.sha256(train_out.read_bytes()).hexdigest()
        write_json(staging / "manifest.json", manifest)
        staging.rename(args.output_dir)
    return manifest


class AuditedReplayTrainer(SFTTrainer):
    """Count actual non-masked assistant labels and verify their sampling order."""

    def __init__(self, *args, replay_manifest: dict, **kwargs):
        import torch

        super().__init__(*args, **kwargs)
        self.replay_manifest = replay_manifest
        self.observed_replay_rows = []
        collator = self.data_collator

        def collate(examples):
            batch = collator(examples)
            batch["replay_indices"] = torch.tensor([row["replay_index"] for row in examples])
            batch["replay_general"] = torch.tensor([row["replay_general"] for row in examples])
            return batch

        self.data_collator = collate

    def _set_signature_columns_if_needed(self):
        super()._set_signature_columns_if_needed()
        for name in ("replay_index", "replay_general"):
            if name not in self._signature_columns:
                self._signature_columns.append(name)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        indices = inputs.pop("replay_indices").tolist()
        general = inputs.pop("replay_general").tolist()
        labels = inputs["labels"][:, 1:].ne(-100).sum(dim=1).tolist()
        if model.training:
            start = len(self.observed_replay_rows)
            for offset, (index, is_general, tokens) in enumerate(zip(indices, general, labels, strict=True)):
                position = start + offset
                expected = self.replay_manifest["schedule"][position]
                source = "general" if is_general else "math"
                if (index, source, tokens) != (
                    expected["dataset_index"], expected["source"], expected["supervised_assistant_tokens"]
                ):
                    raise ValueError(f"Unexpected replay data or token exposure at position {position}.")
                self.observed_replay_rows.append(expected)
        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)

    def realized(self) -> dict:
        manifest = self.replay_manifest
        if self.observed_replay_rows != manifest["schedule"]:
            raise ValueError("Actual replay training did not consume the planned budget.")
        counts = Counter()
        by_step = defaultdict(Counter)
        for row in self.observed_replay_rows:
            counts[row["source"]] += row["supervised_assistant_tokens"]
            by_step[row["optimizer_step"]][row["source"]] += row["supervised_assistant_tokens"]
        total = counts.total()
        return {
            "control_train_sha256": manifest["control_train_sha256"],
            "replay_train_sha256": manifest["replay_train_sha256"],
            "clean_supervised_assistant_tokens": manifest["clean_supervised_assistant_tokens"],
            "total_supervised_assistant_tokens": total,
            "general_supervised_assistant_tokens": counts["general"],
            "math_supervised_assistant_tokens": counts["math"],
            "realized_general_fraction": counts["general"] / total,
            "observed_training_examples": len(self.observed_replay_rows),
            "assistant_tokens_by_optimizer_step": by_step,
            "cumulative_tokens_by_checkpoint": cumulative_checkpoint_tokens(
                by_step, self.state.save_steps, manifest["optimizer_steps"],
            ),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--clean-control", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--benchmark-limit", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--general-fraction", type=float, default=DEFAULT_GENERAL_FRACTION)
    args = parser.parse_args()
    result = prepare_mix(args)
    print(
        f"Scheduled {result['general_supervised_assistant_tokens']} general and "
        f"{result['math_supervised_assistant_tokens']} math assistant tokens."
    )


if __name__ == "__main__":
    main()
