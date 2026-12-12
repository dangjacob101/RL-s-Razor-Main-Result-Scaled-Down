"""Run the clean baseline and write a development-set pilot comparison."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from baseline import MODEL_ID, MODEL_REVISION
from baseline.data import prepare_data
from baseline.train import positive_int


def run_module(module: str, *arguments: object) -> None:
    command = [sys.executable, "-m", module, *map(str, arguments)]
    print(f"Running {module} for {command[-1]}", flush=True)
    subprocess.run(command, check=True)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--data-dir", default=Path("data/gsm8k"), type=Path)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--model-revision")
    parser.add_argument("--train-size", type=positive_int, default=2_000)
    parser.add_argument("--validation-size", type=positive_int, default=512)
    parser.add_argument("--steps", type=positive_int, default=25)
    parser.add_argument("--save-steps", type=positive_int, default=5)
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=positive_int, default=4)
    parser.add_argument("--math-limit", type=positive_int, default=32)
    parser.add_argument("--benchmark-limit", type=positive_int, default=32)
    parser.add_argument("--completion-length", type=positive_int, default=512)
    parser.add_argument("--ifeval-max-new-tokens", type=positive_int, default=1280)
    parser.add_argument("--generations", type=positive_int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("bf16", "fp32"))
    args = parser.parse_args()

    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Run on the GPU host or use --device cpu.")
    if args.precision is None:
        has_bf16 = args.device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        args.precision = "bf16" if has_bf16 else "fp32"
    if args.model == MODEL_ID and args.model_revision is None:
        args.model_revision = MODEL_REVISION

    args.run_dir.mkdir(parents=True, exist_ok=False)
    prepare_data(args.data_dir, args.train_size, args.validation_size, args.seed)
    evaluation_args = [
        "--math-data", args.data_dir / "validation.jsonl",
        "--math-limit", args.math_limit,
        "--benchmark-split", "dev",
        "--benchmark-limit", args.benchmark_limit,
        "--device", args.device,
        "--dtype", {"bf16": "bfloat16", "fp32": "float32"}[args.precision],
        "--seed", args.seed,
        "--batch-size", args.batch_size,
        "--math-max-new-tokens", args.completion_length,
        "--ifeval-max-new-tokens", args.ifeval_max_new_tokens,
    ]
    base_revision = ["--revision", args.model_revision] if args.model_revision else []
    base_directory = args.run_dir / "base-eval"
    base_path = base_directory / "summary.json"
    run_module(
        "baseline.evaluate", *evaluation_args, *base_revision,
        "--model", args.model, "--output-dir", base_directory,
    )
    report = {"split": "development", "base": read_json(base_path), "arms": {}}
    train_revision = ["--model-revision", args.model_revision] if args.model_revision else []
    for method in ("sft", "grpo"):
        train_directory = args.run_dir / method
        evaluation_dir = args.run_dir / f"{method}-eval"
        run_module(
            "baseline.train", "--method", method, "--model", args.model,
            "--data-dir", args.data_dir, "--device", args.device, "--precision", args.precision,
            "--seed", args.seed, "--max-steps", args.steps, "--save-steps", args.save_steps,
            "--batch-size", args.batch_size,
            "--gradient-accumulation-steps", args.gradient_accumulation_steps,
            "--completion-length", args.completion_length, "--generations", args.generations,
            *train_revision, "--output-dir", train_directory,
        )
        run_module(
            "baseline.evaluate", *evaluation_args,
            "--model", train_directory / "final", "--base-summary", base_path,
            "--output-dir", evaluation_dir,
        )
        report["arms"][method] = {
            "training": read_json(train_directory / "run.json"),
            "evaluation": read_json(evaluation_dir / "summary.json"),
        }
    path = args.run_dir / "pilot-summary.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Pilot results saved to {path}")


if __name__ == "__main__":
    main()
