"""Run clean, full-parameter SFT or Dr. GRPO from the starting checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from importlib.metadata import version
from pathlib import Path

from baseline import MODEL_ID, MODEL_REVISION
from baseline.data import grade, load_rows
from baseline.reward_noise import RewardNoiseAudit


def correctness_reward(completions: list[list[dict]], answer: list[str], **_) -> list[float]:
    if len(completions) != len(answer):
        raise ValueError("GRPO returned a different number of completions and answers")
    return [
        float(grade(completion[0]["content"], reference))
        for completion, reference in zip(completions, answer)
    ]


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("sft", "grpo"), required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--model-revision", help="Hugging Face commit hash")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=positive_int, default=50)
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=positive_int, default=4)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--replay-manifest", type=Path)
    parser.add_argument("--warmup-steps", type=int, help="Override the step-based warmup.")
    parser.add_argument("--save-steps", type=positive_int, default=10)
    parser.add_argument("--checkpoint-limit", type=positive_int, default=2)
    parser.add_argument("--log-steps", type=positive_int, default=5)
    parser.add_argument("--completion-length", type=positive_int, default=512)
    parser.add_argument("--max-sequence-length", type=positive_int, default=1024)
    parser.add_argument("--generations", type=positive_int, default=4)
    parser.add_argument("--reward-noise-probability", type=float, default=0.0)
    args = parser.parse_args()
    if args.model == MODEL_ID and args.model_revision is None:
        args.model_revision = MODEL_REVISION
    if args.learning_rate is not None and not 0 < args.learning_rate < float("inf"):
        parser.error("--learning-rate must be a positive, finite value")
    if args.warmup_steps is not None and not 0 <= args.warmup_steps < args.max_steps:
        parser.error("--warmup-steps must be between zero and max steps minus one")
    if not 0 <= args.reward_noise_probability <= 1:
        parser.error("--reward-noise-probability must be between zero and one")
    if args.method != "grpo" and args.reward_noise_probability:
        parser.error("--reward-noise-probability is available only for GRPO")
    if args.replay_manifest is not None and args.method != "sft":
        parser.error("--replay-manifest is available only for SFT")
    if args.method == "grpo":
        if args.generations < 2:
            parser.error("GRPO requires at least two completions per group")
        if args.batch_size * args.gradient_accumulation_steps % args.generations:
            parser.error("GRPO requires batch size times accumulation steps to be divisible by generations")
    return args


def write_run_record(output_dir: Path, record: dict) -> None:
    temporary = output_dir / ".run.json.tmp"
    temporary.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(output_dir / "run.json")


def main() -> None:
    args = parse_args()

    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise SystemExit("The pilot supports one process. Use python directly on a single GPU.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Use the GPU host or --device cpu --precision fp32 for a smoke test.")
    if args.device == "cuda" and torch.cuda.device_count() != 1:
        raise SystemExit("Expose one CUDA device with CUDA_VISIBLE_DEVICES before starting the pilot.")
    if (
        args.precision == "bf16"
        and args.device == "cuda"
        and not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise SystemExit("The selected CUDA device does not support BF16. Use --precision fp32.")

    train_path = args.data_dir / "train.jsonl"
    rows = load_rows(train_path)
    if not rows:
        raise SystemExit(f"Training split is empty: {train_path}")
    if args.method == "grpo" and len(rows) < args.batch_size * args.gradient_accumulation_steps // args.generations:
        raise SystemExit("Training split is too small to fill a GRPO generation batch.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise SystemExit(f"Run directory is not empty: {args.output_dir}. Choose a fresh directory.")

    learning_rate = args.learning_rate or (3e-6 if args.method == "sft" else 1e-6)
    prompt_manifest = [(row.get("id"), row["prompt"], row["answer"]) for row in rows]
    prompt_bytes = json.dumps(
        prompt_manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    record = {
        "status": "running",
        "args": {**vars(args), "learning_rate": learning_rate},
        "train_rows": len(rows),
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "train_prompt_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
        "versions": {name: version(name) for name in ("torch", "transformers", "trl", "datasets", "accelerate")},
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
    }
    with (args.output_dir / "run.json").open("x", encoding="utf-8") as run_file:
        json.dump(record, run_file, indent=2, default=str)
        run_file.write("\n")

    reward_audit = None
    started = time.perf_counter()
    try:
        set_seed(args.seed)
        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
        if not tokenizer.chat_template:
            raise ValueError("The model tokenizer must provide a chat template.")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right" if args.method == "sft" else "left"
        model = AutoModelForCausalLM.from_pretrained(
            args.model, revision=args.model_revision, dtype=torch.float32
        )
        record["resolved_model_revision"] = model.config._commit_hash or args.model_revision
        common = {
            "output_dir": str(args.output_dir),
            "max_steps": args.max_steps,
            "learning_rate": learning_rate,
            "lr_scheduler_type": "constant_with_warmup",
            "warmup_steps": (
                args.warmup_steps if args.warmup_steps is not None else min(5, args.max_steps // 10)
            ),
            "optim": "adamw_torch",
            "per_device_train_batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "gradient_checkpointing": args.device == "cuda",
            "weight_decay": 0.0,
            "max_grad_norm": 1.0,
            "bf16": args.precision == "bf16",
            "use_cpu": args.device == "cpu",
            "seed": args.seed,
            "data_seed": args.seed,
            "save_steps": args.save_steps,
            "save_total_limit": args.checkpoint_limit,
            "logging_steps": args.log_steps,
            "logging_first_step": True,
            "include_num_input_tokens_seen": args.method == "sft",
            "report_to": "none",
        }
        if args.method == "sft":
            examples = [{"prompt": row["prompt"], "completion": row["completion"]} for row in rows]
            config = SFTConfig(**common, completion_only_loss=True, packing=False, max_length=None)
            if args.replay_manifest is None:
                trainer_type, trainer_extras = SFTTrainer, {}
            else:
                from baseline.replay import AuditedReplayTrainer

                manifest = json.loads(args.replay_manifest.read_text(encoding="utf-8"))
                if (
                    manifest["replay_train_sha256"] != record["train_sha256"]
                    or manifest["seed"] != args.seed
                    or manifest["optimizer_steps"] != args.max_steps
                    or manifest["examples_per_step"] != args.batch_size * args.gradient_accumulation_steps
                ):
                    raise ValueError("Replay data and training settings must match the mixture manifest.")
                for i, (example, row) in enumerate(zip(examples, rows, strict=True)):
                    example["replay_index"] = i
                    example["replay_general"] = row.get("replay_source") == "general"
                trainer_type = AuditedReplayTrainer
                trainer_extras = {"replay_manifest": manifest}
            trainer = trainer_type(
                model=model, args=config, train_dataset=Dataset.from_list(examples),
                processing_class=tokenizer, **trainer_extras,
            )
            # The full worked solution, including its final answer, must survive preprocessing.
            longest = max(len(ids) for ids in trainer.train_dataset["input_ids"])
            if longest > args.max_sequence_length:
                raise ValueError(
                    f"A rendered training example is {longest} tokens. Increase --max-sequence-length "
                    "to keep its final answer intact."
                )
            context_length = getattr(model.config, "max_position_embeddings", None)
            if context_length is not None and longest > context_length:
                raise ValueError(
                    f"A rendered training example is {longest} tokens, but the model supports {context_length}."
                )
        else:
            reward = correctness_reward
            data = [{"prompt": row["prompt"], "answer": row["answer"]} for row in rows]
            if args.reward_noise_probability:
                reward_audit = RewardNoiseAudit(
                    correctness_reward, args.output_dir, args.reward_noise_probability, args.seed, args.generations,
                )
                reward = reward_audit.correctness_reward
                for example, row in zip(data, rows, strict=True):
                    example["prompt_id"] = row["id"]
            dataset = Dataset.from_list(data)
            config = GRPOConfig(
                **common,
                beta=0.0,
                loss_type="dr_grpo",
                scale_rewards="none",
                num_iterations=1,
                num_generations=args.generations,
                max_completion_length=args.completion_length,
                max_prompt_length=None,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                use_vllm=False,
                remove_unused_columns=False,
                disable_dropout=True,
            )
            trainer = GRPOTrainer(
                model=model, args=config, train_dataset=dataset, processing_class=tokenizer,
                reward_funcs=reward,
            )
        record["trainer"] = config.to_dict()
        write_run_record(args.output_dir, record)
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        result = trainer.train()
        trainer.save_model(str(args.output_dir / "final"))
        trainer.save_state()
        if args.replay_manifest is not None:
            record["replay"] = trainer.realized()
            (args.output_dir / "replay_realized.json").write_text(
                json.dumps(record["replay"], indent=2) + "\n", encoding="utf-8"
            )
        record["status"] = "complete"
        record["metrics"] = result.metrics
        record["optimizer_steps"] = result.global_step
        if args.device == "cuda":
            record["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
    except BaseException as error:
        record["status"] = "failed"
        record["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if reward_audit is not None:
            record["reward_noise"] = reward_audit.summary()
        record["wall_seconds"] = time.perf_counter() - started
        write_run_record(args.output_dir, record)


if __name__ == "__main__":
    main()
