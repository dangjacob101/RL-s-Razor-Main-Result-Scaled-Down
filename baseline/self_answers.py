"""Sample frozen Qwen and keep one verified answer per eligible training prompt."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from baseline import MODEL_ID, MODEL_REVISION
from baseline.data import grade, load_rows
from baseline.evaluate import digest_json, load_model, write_json, write_jsonl
from baseline.train import positive_int


SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.1}


def choose_prompts(train_path: Path, limit: int, seed: int) -> tuple[list[dict], str]:
    checksum = hashlib.sha256(train_path.read_bytes()).hexdigest()
    source = json.loads((train_path.parent / "manifest.json").read_text(encoding="utf-8"))
    expected = source["splits"]["train"]
    if checksum != expected["sha256"]:
        raise ValueError("Generation requires the prepared GSM8K training split, as identified by its manifest.")
    rows = load_rows(train_path)
    if [row["id"] for row in rows] != expected["ids"]:
        raise ValueError("The training prompt IDs do not match the source manifest.")
    if limit > len(rows):
        raise ValueError(f"Requested {limit} prompts from only {len(rows)} training rows.")
    return random.Random(seed).sample(rows, limit), checksum


def sample_verified(rows: list[dict], args: argparse.Namespace) -> tuple[dict, dict]:
    import torch
    from transformers import GenerationConfig

    torch.manual_seed(args.seed)
    model, tokenizer, _ = load_model(
        argparse.Namespace(model=MODEL_ID, revision=MODEL_REVISION, device="cuda", dtype="float16")
    )
    eos = model.generation_config.eos_token_id
    if eos is None:
        raise ValueError("The frozen generator must define EOS token IDs.")
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    config = GenerationConfig(
        do_sample=True,
        max_new_tokens=args.completion_length,
        eos_token_id=eos,
        pad_token_id=tokenizer.pad_token_id,
        **SAMPLING,
    )
    accepted = {}
    pending = rows
    generated_tokens = 0
    truncated_total = 0
    attempt_stats = []
    for attempt in range(1, args.attempts + 1):
        if not pending:
            break
        unanswered = []
        truncated_count = 0
        accepted_count = len(accepted)
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start : start + args.batch_size]
            prompts = tokenizer.apply_chat_template(
                [row["prompt"] for row in batch], tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt")
            inputs = inputs.to(model.device)
            with torch.inference_mode():
                output = model.generate(**inputs, generation_config=config, use_model_defaults=False)
            completions = output[:, inputs["input_ids"].shape[1] :].tolist()
            for row, tokens in zip(batch, completions, strict=True):
                stop = next((index for index, token in enumerate(tokens) if token in eos_ids), None)
                generated_tokens += len(tokens) if stop is None else stop + 1
                if stop is None:
                    truncated_count += 1
                    unanswered.append(row)
                    continue
                text = tokenizer.decode(tokens[:stop], skip_special_tokens=True)
                if grade(text, row["answer"]):
                    accepted[row["id"]] = (text, attempt)
                else:
                    unanswered.append(row)
        stats = {
            "attempt": attempt,
            "sampled": len(pending),
            "accepted": len(accepted) - accepted_count,
            "truncated": truncated_count,
        }
        attempt_stats.append(stats)
        truncated_total += truncated_count
        pending = unanswered
        print(json.dumps(stats), flush=True)
    return accepted, {
        "generated_candidates": sum(stats["sampled"] for stats in attempt_stats),
        "generated_tokens": generated_tokens,
        "truncated_candidates": truncated_total,
        "attempts": attempt_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompt-limit", type=positive_int, default=256)
    parser.add_argument("--attempts", type=positive_int, default=4)
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--completion-length", type=positive_int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"Choose a fresh cohort directory: {args.output_dir}")
    rows, train_checksum = choose_prompts(args.train_data, args.prompt_limit, args.seed)
    print(f"Sampling {len(rows)} training prompts from {MODEL_ID} at {MODEL_REVISION}", flush=True)
    accepted, stats = sample_verified(rows, args)
    if not accepted:
        raise RuntimeError("The frozen generator produced no verified answers.")

    gold_rows = [row for row in rows if row["id"] in accepted]
    self_rows = [
        {**row, "completion": [{"role": "assistant", "content": accepted[row["id"]][0]}]}
        for row in gold_rows
    ]
    manifest = {
        "source_train_data": str(args.train_data),
        "source_train_sha256": train_checksum,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "generation_dtype": "float16",
        "sampling": {**SAMPLING, "do_sample": True},
        "batch_size": args.batch_size,
        "completion_length": args.completion_length,
        "max_attempts_per_prompt": args.attempts,
        "seed": args.seed,
        "candidate_prompt_ids": [row["id"] for row in rows],
        "accepted_prompt_ids": [row["id"] for row in gold_rows],
        "accepted_attempt_by_id": {row["id"]: accepted[row["id"]][1] for row in gold_rows},
        "accepted_count": len(accepted),
        "coverage": len(accepted) / len(rows),
        "accepted_prompt_sha256": digest_json([[row["id"], row["prompt"]] for row in gold_rows]),
        **stats,
    }
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".cohort-", dir=args.output_dir.parent) as temp:
        staging = Path(temp) / "cohort"
        for name, split in (("gold", gold_rows), ("self", self_rows)):
            path = staging / name / "train.jsonl"
            path.parent.mkdir(parents=True)
            write_jsonl(path, split)
        write_json(staging / "manifest.json", manifest)
        staging.rename(args.output_dir)
    print(f"Kept {len(accepted)}/{len(rows)} prompts in {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
