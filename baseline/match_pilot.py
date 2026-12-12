"""Select and confirm GSM8K-matched checkpoints from completed pilot runs."""

from __future__ import annotations

import argparse
import math
from itertools import product
from pathlib import Path

from baseline import MODEL_ID
from baseline.data import load_rows
from baseline.evaluate import write_json, write_jsonl
from baseline.pilot import read_json, run_module
from baseline.train import positive_int


def checkpoints(directory: Path) -> list[tuple[int, Path]]:
    run = read_json(directory / "run.json")
    if run["status"] != "complete":
        raise ValueError(f"Training has not completed in {directory}.")
    paths = [
        (int(path.name.removeprefix("checkpoint-")), path)
        for path in directory.glob("checkpoint-*")
        if path.is_dir() and path.name.removeprefix("checkpoint-").isdigit()
    ]
    if not paths:
        raise ValueError(f"No checkpoints found in {directory}.")
    return sorted(paths)


def choose_checkpoints(
    screen: dict, arms: list[str] | tuple[str, ...], tolerance: float, truncation_limit: float
) -> dict | None:
    def healthy(entry: dict) -> bool:
        metrics = entry["gsm8k"]
        return metrics["accuracy"] > 0 and metrics["truncation_rate"] <= truncation_limit

    eligible = ([entry for entry in screen[name] if healthy(entry)] for name in arms)
    best = None
    best_rank = None
    for candidates in product(*eligible):
        accuracies = [entry["gsm8k"]["accuracy"] for entry in candidates]
        minimum_accuracy = min(accuracies)
        gap = max(accuracies) - minimum_accuracy
        if gap > tolerance:
            continue
        steps = tuple(entry["step"] for entry in candidates)
        rank = (-minimum_accuracy, gap, sum(steps), steps)
        if best_rank is None or rank < best_rank:
            best = dict(zip(arms, candidates, strict=True))
            best_rank = rank
    return best


def choose_pair(screen: dict, tolerance: float, truncation_limit: float) -> dict | None:
    return choose_checkpoints(screen, ("sft", "grpo"), tolerance, truncation_limit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Contains the completed training runs.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=("sft", "grpo", "self-sft"), default=["sft", "grpo"])
    parser.add_argument("--validation-data", type=Path, default=Path("data/gsm8k/validation.jsonl"))
    parser.add_argument("--validation-offset", type=int, default=0)
    parser.add_argument("--selection-size", type=positive_int, default=64)
    parser.add_argument("--confirmation-size", type=positive_int, default=128)
    parser.add_argument("--math-gap-pp", type=float, default=2.0)
    parser.add_argument("--max-truncation-rate", type=float, default=0.15)
    parser.add_argument("--completion-length", type=positive_int, default=512)
    parser.add_argument("--benchmark-limit", type=positive_int, default=32)
    parser.add_argument("--batch-size", type=positive_int, default=16)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--screen-only", action="store_true", help="Select checkpoints without confirming or scoring forgetting.")
    args = parser.parse_args()
    if not math.isfinite(args.math_gap_pp) or not 0 <= args.math_gap_pp <= 100:
        parser.error("--math-gap-pp must be between 0 and 100")
    if not 0 <= args.max_truncation_rate <= 1:
        parser.error("--max-truncation-rate must be between 0 and 1")
    if args.validation_offset < 0:
        parser.error("--validation-offset must be nonnegative")
    if len(set(args.arms)) != len(args.arms) or not {"sft", "grpo"}.issubset(args.arms):
        parser.error("--arms must include sft and grpo exactly once")
    run_records = {name: read_json(args.run_dir / name / "run.json") for name in args.arms}
    if "self-sft" in run_records:
        prompt_hashes = {record.get("train_prompt_sha256") for record in run_records.values()}
        if len(prompt_hashes) != 1 or not next(iter(prompt_hashes)):
            raise ValueError("The training runs must record the same ordered prompt/reference fingerprint.")
    elif len({record["train_sha256"] for record in run_records.values()}) != 1:
        raise ValueError("The SFT and GRPO training splits differ.")
    if len({record["resolved_model_revision"] for record in run_records.values()}) != 1:
        raise ValueError("The training runs started from different checkpoints.")
    base_model = run_records["sft"]["args"].get("model", MODEL_ID)
    base_revision = run_records["sft"]["resolved_model_revision"]
    candidates = {name: checkpoints(args.run_dir / name) for name in args.arms}
    # JSONL records are separated by physical newlines. Questions may themselves
    # contain Unicode line separators that str.splitlines() treats as delimiters.
    validation_rows = load_rows(args.validation_data)
    start = args.validation_offset
    selection_end = start + args.selection_size
    confirmation_end = selection_end + args.confirmation_size
    required_rows = selection_end if args.screen_only else confirmation_end
    if len(validation_rows) < required_rows:
        raise ValueError("The GSM8K validation split is too small for both panels.")
    panel_ids = [row["id"] for row in validation_rows[start:required_rows]]
    if len(set(panel_ids)) != len(panel_ids):
        raise ValueError("The GSM8K validation panels must contain distinct questions.")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    selection = args.output_dir / "selection.jsonl"
    confirmation = args.output_dir / "confirmation.jsonl"
    write_jsonl(selection, validation_rows[start:selection_end])
    if not args.screen_only:
        write_jsonl(confirmation, validation_rows[selection_end:confirmation_end])
    print(f"Screening {', '.join(args.arms)} from {args.run_dir} at validation offset {start}.")
    common = [
        "--device", "cuda", "--dtype", args.dtype, "--batch-size", args.batch_size,
        "--math-max-new-tokens", args.completion_length,
    ]

    def evaluate(model, panel, directory, *extra):
        revision = ["--revision", base_revision] if model == base_model and base_revision else []
        run_module(
            "baseline.evaluate", *common, *revision, *extra,
            "--model", model, "--math-data", panel, "--output-dir", directory,
        )
        return read_json(directory / "summary.json")

    screen = {name: [] for name in args.arms}
    screen["base"] = evaluate(base_model, selection, args.output_dir / "screen-base", "--skip-benchmarks")
    for name, entries in candidates.items():
        for step, path in entries:
            metrics = evaluate(path, selection, args.output_dir / f"screen-{name}-{step}", "--skip-benchmarks")
            screen[name].append({"step": step, "checkpoint": str(path), "gsm8k": metrics["gsm8k"]})
    tolerance = args.math_gap_pp / 100
    selected = choose_checkpoints(screen, args.arms, tolerance, args.max_truncation_rate)
    report = {
        "status": "awaiting_confirmation" if selected else "no_selection_match",
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "training": run_records,
        "screen": screen,
        "selected": selected,
    }
    summary = args.output_dir / "matched-pilot.json"
    write_json(summary, report)
    if selected is None:
        print(f"No eligible checkpoint match. Screening scores saved to {summary}")
        return
    print(f"Selected checkpoints: {', '.join(entry['checkpoint'] for entry in selected.values())}")
    if args.screen_only:
        print(f"Screening scores saved to {summary}")
        return

    benchmark_args = ["--benchmark-split", "dev", "--benchmark-limit", args.benchmark_limit]
    base_output = args.output_dir / "confirm-base"
    final = {"base": evaluate(base_model, confirmation, base_output, *benchmark_args)}
    for name, entry in selected.items():
        final[name] = evaluate(
            entry["checkpoint"], confirmation, args.output_dir / f"confirm-{name}",
            *benchmark_args, "--base-summary", base_output / "summary.json",
        )
    math_scores = [final[name]["gsm8k"]["accuracy"] for name in args.arms]
    minimum_accuracy = min(math_scores)
    gap = max(math_scores) - minimum_accuracy
    completion_health = all(
        final[name]["gsm8k"]["truncation_rate"] <= args.max_truncation_rate for name in args.arms
    )
    matched = gap <= tolerance and completion_health and minimum_accuracy > 0
    improved = minimum_accuracy > final["base"]["gsm8k"]["accuracy"]
    report.update(
        status="matched_on_confirmation" if matched else "unmatched_on_confirmation",
        confirmation=final,
        math_gap_pp=gap * 100,
        all_improved_over_base=improved,
    )
    if len(args.arms) == 2:
        report["both_improved_over_base"] = improved
    write_json(summary, report)
    print(f"Pilot comparison saved to {summary}")


if __name__ == "__main__":
    main()
