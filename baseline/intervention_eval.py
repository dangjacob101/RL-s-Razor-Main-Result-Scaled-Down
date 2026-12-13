"""Score the intervention pilots and their clean controls on shared items."""

from __future__ import annotations

import argparse
import hashlib
import math
import subprocess
import time
from itertools import product
from pathlib import Path
from statistics import mean

from baseline import MODEL_ID
from baseline.data import load_rows
from baseline.evaluate import BENCHMARKS, digest_json, write_json, write_jsonl
from baseline.match_pilot import checkpoints
from baseline.pilot import read_json, run_module
from baseline.train import positive_int

PAIRS = {
    "label-noise-sft": "clean-sft",
    "reward-noise-grpo": "clean-grpo",
    "replay-sft": "clean-sft",
}
SECOND_PAIRS = {
    "label-noise-25-sft": "clean-sft",
    "reward-noise-25-grpo": "clean-grpo",
    "replay-10-sft": "clean-sft",
    "replay-50-sft": "clean-sft",
}
SECOND_REPLAY_FRACTIONS = {"replay-10-sft": 0.10, "replay-50-sft": 0.50}
CLEAN_SFT_TOKEN_BUDGET = 17108
TRAINER_FIELDS = (
    "learning_rate", "warmup_steps", "per_device_train_batch_size", "gradient_accumulation_steps",
    "seed", "data_seed", "lr_scheduler_type", "optim", "weight_decay", "max_grad_norm",
    "gradient_checkpointing", "fp16", "bf16", "max_steps",
)
GRPO_FIELDS = (
    "beta", "loss_type", "scale_rewards", "num_iterations", "num_generations",
    "max_completion_length", "max_prompt_length", "temperature", "top_p", "top_k",
    "use_vllm", "disable_dropout",
)


def accuracy(point: dict) -> float:
    return point["gsm8k"]["accuracy"]


def select_pair(treatments: list[dict], controls: list[dict], tolerance_pp: float) -> dict:
    treatment_range = [min(map(accuracy, treatments)), max(map(accuracy, treatments))]
    control_range = [min(map(accuracy, controls)), max(map(accuracy, controls))]
    lower = max(treatment_range[0], control_range[0])
    upper = min(treatment_range[1], control_range[1])
    options = list(product(treatments, controls))
    in_overlap = [
        (t, c) for t, c in options
        if lower <= accuracy(t) <= upper and lower <= accuracy(c) <= upper
    ]

    def rank(candidate: tuple[dict, dict]) -> tuple:
        treatment, control = candidate
        gap = abs(accuracy(treatment) - accuracy(control))
        return (
            gap,
            -min(accuracy(treatment), accuracy(control)),
            treatment["step"] + control["step"],
            treatment["step"],
            control["step"],
        )

    treatment, control = min(in_overlap or options, key=rank)
    gap_pp = (accuracy(treatment) - accuracy(control)) * 100
    return {
        "treatment": treatment,
        "control": control,
        "math_accuracy_ranges": {"treatment": treatment_range, "control": control_range},
        "overlap_accuracy_range": [lower, upper] if lower <= upper else None,
        "both_selected_points_in_overlap": bool(in_overlap),
        "math_gap_pp": gap_pp,
        "absolute_math_gap_pp": abs(gap_pp),
        "within_math_tolerance": abs(gap_pp) <= tolerance_pp,
    }


def training_compatibility(arm: str, treated: dict, clean: dict) -> dict:
    method = "grpo" if arm in {"reward-noise-grpo", "reward-noise-25-grpo"} else "sft"
    differences = {}
    for key in ("model", "method", "seed", "precision"):
        left, right = treated["args"].get(key), clean["args"].get(key)
        if left != right:
            differences[f"args.{key}"] = [left, right]
    if clean["args"].get("method") != method:
        differences["expected_method"] = method
    for key in ("resolved_model_revision", "versions"):
        if treated.get(key) != clean.get(key):
            differences[key] = [treated.get(key), clean.get(key)]
    fields = TRAINER_FIELDS + (GRPO_FIELDS if method == "grpo" else ("completion_only_loss", "packing"))
    for key in fields:
        left, right = treated["trainer"].get(key), clean["trainer"].get(key)
        if left != right:
            differences[f"trainer.{key}"] = [left, right]
    if method == "grpo":
        if treated["train_sha256"] != clean["train_sha256"]:
            differences["training_data"] = "GRPO training rows differ."
        expected_probability = 0.25 if arm == "reward-noise-25-grpo" else 0.10
        probability = treated["args"].get("reward_noise_probability")
        clean_probability = clean["args"].get("reward_noise_probability", 0.0)
        if probability != expected_probability or clean_probability != 0.0:
            differences["reward_noise_probability"] = [probability, clean_probability]
        if arm == "reward-noise-25-grpo" and treated.get("reward_noise", {}).get("probability") != expected_probability:
            differences["reward_noise_audit_probability"] = "The rollout audit does not record the assigned probability."
    if arm in {"label-noise-sft", "label-noise-25-sft"}:
        clean_path = Path(clean["args"]["data_dir"]) / "train.jsonl"
        if hashlib.sha256(clean_path.read_bytes()).hexdigest() != clean["train_sha256"]:
            raise ValueError("The clean SFT training data file does not match its recorded fingerprint.")
        clean_prompts = [(row.get("id"), row["prompt"], row["answer"]) for row in load_rows(clean_path)]
        if treated.get("train_prompt_sha256") != digest_json(clean_prompts):
            differences["training_prompts_and_references"] = "Ordered IDs, prompts, or reference answers differ."
        if arm == "label-noise-25-sft":
            manifest = read_json(Path(treated["args"]["data_dir"]) / "manifest.json")
            expected_count = len(clean_prompts) // 4
            if (
                manifest.get("requested_noise_rate") != 0.25
                or manifest.get("affected_count") != expected_count
                or manifest.get("seed") != treated["args"]["seed"]
                or manifest.get("source_train_sha256") != clean["train_sha256"]
                or manifest.get("noisy_train_sha256") != treated["train_sha256"]
            ):
                differences["label_noise_manifest"] = "The seeded 25% corruption manifest does not match these runs."
    if arm == "replay-sft" or arm in SECOND_REPLAY_FRACTIONS:
        replay = treated.get("replay") or {}
        if replay.get("control_train_sha256") != clean["train_sha256"]:
            differences["replay_control_training_data"] = "The replay budget came from a different clean training file."
        if replay.get("replay_train_sha256") != treated["train_sha256"]:
            differences["replay_training_data"] = "The realized token counts refer to a different replay file."
        math_tokens = replay.get("math_supervised_assistant_tokens", 0)
        general_tokens = replay.get("general_supervised_assistant_tokens", 0)
        actual = replay.get("total_supervised_assistant_tokens")
        budget = replay.get("clean_supervised_assistant_tokens")
        if not (math_tokens > 0 and general_tokens > 0 and actual == budget == math_tokens + general_tokens):
            differences["replay_token_budget"] = {"clean": budget, "realized": actual, "math": math_tokens, "general": general_tokens}
        if arm in SECOND_REPLAY_FRACTIONS:
            fraction = SECOND_REPLAY_FRACTIONS[arm]
            manifest = read_json(Path(treated["args"]["replay_manifest"]))
            if (
                manifest.get("target_general_fraction") != fraction
                or manifest.get("seed") != treated["args"]["seed"]
                or manifest.get("control_train_sha256") != clean["train_sha256"]
                or manifest.get("replay_train_sha256") != treated["train_sha256"]
                or budget != CLEAN_SFT_TOKEN_BUDGET
                or general_tokens != round(CLEAN_SFT_TOKEN_BUDGET * fraction)
            ):
                differences["replay_dose"] = {
                    "target_general_fraction": fraction,
                    "manifest_general_fraction": manifest.get("target_general_fraction"),
                    "expected_total": CLEAN_SFT_TOKEN_BUDGET,
                    "observed_total": actual,
                    "observed_general": general_tokens,
                }
    return {"compatible": not differences, "unexpected_differences": differences}


def verify_math(folder: Path, report: dict, panel: list[dict], completion_length: int) -> None:
    metrics = report["gsm8k"]
    rows = load_rows(folder / "gsm8k.jsonl")
    if (
        metrics["rows_sha256"] != digest_json(panel)
        or metrics["n"] != len(panel)
        or metrics["decoding"] != "greedy"
        or metrics["max_new_tokens"] != completion_length
        or [(r["id"], r["target"]) for r in rows] != [(r["id"], r["answer"]) for r in panel]
        or not math.isclose(metrics["accuracy"], mean(row["correct"] for row in rows))
    ):
        raise ValueError(f"GSM8K predictions or scoring settings differ from the common panel at {folder}.")


def benchmark_items(folder: Path, report: dict, limit: int) -> dict:
    retention = report["retention"]
    manifest = read_json(folder / "benchmark_panels.json")
    panel = {task: manifest["tasks"][task]["panels"]["dev"][:limit] for task in BENCHMARKS}
    if (
        retention["protocol"]["split"] != "dev"
        or retention["protocol"]["sample_ids_sha256"] != digest_json(panel)
        or retention["protocol"]["source_sha256"] != digest_json(manifest)
    ):
        raise ValueError(f"The recorded benchmark panel differs from its evaluation protocol at {folder}.")
    observed = {}
    for task in BENCHMARKS:
        metric, revision = BENCHMARKS[task]
        rows = load_rows(folder / f"{task}.jsonl")
        task_score = retention["tasks"][task]
        if (
            sorted(row["id"] for row in rows) != sorted(panel[task])
            or len(rows) != limit
            or task_score["n"] != limit
            or task_score["metric"] != metric
            or manifest["tasks"][task]["revision"] != revision
            or not math.isclose(task_score["accuracy"], mean(row["score"] for row in rows))
        ):
            raise ValueError(f"{task} scores, revision, or item IDs differ from the shared panel at {folder}.")
        # Recover source IDs for exports made before the evaluator sorted harness requests.
        legacy_ids = dict(zip(panel[task], sorted(panel[task]), strict=True))
        observed[task] = sorted(
            (row["id"] if "harness_id" in row else legacy_ids[row["id"]], row["doc_hash"])
            for row in rows
        )
    return observed


def checkpoint_state(directory: Path) -> list:
    suffixes = {".safetensors", ".json", ".bin", ".txt"}
    state = []
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix in suffixes:
            info = path.stat()
            state.append([path.name, info.st_size, info.st_mtime_ns])
    return state


def save(path: Path, value: dict) -> None:
    staging = path.with_suffix(".tmp")
    write_json(staging, value)
    staging.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--clean-run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch", choices=("first", "second"), default="first")
    parser.add_argument("--screen-only", action="store_true", help="Lock selections without scoring retention.")
    parser.add_argument("--validation-data", type=Path, default=Path("data/gsm8k/validation.jsonl"))
    parser.add_argument("--validation-offset", type=int, default=0)
    parser.add_argument("--math-size", type=positive_int, default=64)
    parser.add_argument("--math-gap-pp", type=float, default=2)
    parser.add_argument("--benchmark-limit", type=positive_int, default=32)
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--completion-length", type=positive_int, default=512)
    parser.add_argument("--ifeval-max-new-tokens", type=positive_int, default=1280)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.validation_offset < 0 or not 0 <= args.math_gap_pp <= 100:
        parser.error("Use a nonnegative validation offset and a math tolerance from 0 to 100.")
    pairs = SECOND_PAIRS if args.batch == "second" else PAIRS

    rows = load_rows(args.validation_data)
    panel = rows[args.validation_offset : args.validation_offset + args.math_size]
    if (
        len(panel) != args.math_size
        or len({row["id"] for row in panel}) != len(panel)
        or any(not row["id"].startswith("gsm8k/train/") for row in panel)
    ):
        raise ValueError("Use a full, distinct development panel from the official training split.")
    dirs = {
        "clean-sft": args.clean_run_dir / "sft",
        "clean-grpo": args.clean_run_dir / "grpo",
        **{arm: args.run_dir / arm for arm in pairs},
    }
    errors, training, candidates = {}, {}, {}
    for name, directory in dirs.items():
        try:
            training[name] = read_json(directory / "run.json")
            points = checkpoints(directory)
            if args.batch == "second" and [step for step, _ in points] != [4, 8, 12]:
                raise ValueError(f"Expected saved checkpoints at steps 4, 8, and 12 for {name}.")
            candidates[name] = points
        except (OSError, ValueError, KeyError) as error:
            errors[name] = str(error)
    for name in ("clean-sft", "clean-grpo"):
        if name in candidates:
            control_rows = load_rows(Path(training[name]["args"]["data_dir"]) / "train.jsonl")
            if {r["id"] for r in panel} & {r["id"] for r in control_rows}:
                raise ValueError("The common development panel overlaps the clean training prompts.")
    base = next((training[name] for name in ("clean-sft", "clean-grpo") if name in candidates), None)
    if base is None:
        raise ValueError("At least one completed clean control is required.")
    revision = base["resolved_model_revision"]
    for name in list(candidates):
        if training[name]["resolved_model_revision"] != revision:
            errors[name] = "The model revision differs from the common untuned checkpoint."
            del candidates[name]

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    # Existing first-batch evaluation directories can still resume with the same settings.
    if args.batch == "first" and not args.screen_only:
        del config["batch"], config["screen_only"]
    context = {
        "config": config,
        "math_panel_sha256": digest_json(panel),
        "training_record_fingerprints": {name: digest_json(record) for name, record in training.items()},
        "checkpoints": {name: {str(step): checkpoint_state(path) for step, path in points} for name, points in candidates.items()},
    }
    context_path = out / "evaluation-context.json"
    if context_path.exists() and read_json(context_path) != context:
        raise ValueError("The settings, panels, or checkpoints changed. Choose a fresh evaluation directory.")
    save(context_path, context)
    panel_path = out / "math-panel.jsonl"
    write_jsonl(panel_path, panel)
    summary_path = out / "pilot-summary.json"
    report = {
        "status": "running",
        "settings": config,
        "math_panel": {"path": str(panel_path), "sha256": digest_json(panel), "ids": [row["id"] for row in panel]},
        "training": training,
        "errors": errors,
        "checkpoint_metrics": {},
        "comparisons": {},
        "selection_rule": (
            "Use observed checkpoint pairs within the common GSM8K accuracy range when available. "
            "Minimize the GSM8K accuracy gap, then favor higher shared accuracy and earlier steps. "
            "Falling outside the prespecified accuracy tolerance is reported for the selected comparison."
        ),
    }
    save(summary_path, report)

    def evaluate(model: str | Path, folder: Path, *extra, pin: bool = False) -> dict:
        summary = folder / "summary.json"
        if not summary.exists():
            started = time.perf_counter()
            run_module(
                "baseline.evaluate", "--model", model, "--device", "cuda", "--dtype", args.dtype,
                "--batch-size", args.batch_size, "--seed", args.seed,
                "--math-max-new-tokens", args.completion_length,
                *(["--revision", revision] if pin else []), *extra, "--output-dir", folder,
            )
            save(folder / "evaluation-runtime.json", {"wall_seconds": time.perf_counter() - started})
        loaded = read_json(summary)
        if loaded["model"] != str(model) or loaded["dtype"] != args.dtype or (pin and loaded["revision"] != revision):
            raise ValueError(f"The evaluated checkpoint or dtype differs at {folder}.")
        return loaded

    def score_math(model: str | Path, name: str, step: int, pin: bool = False) -> dict:
        folder = out / "math" / name / f"checkpoint-{step}"
        result = evaluate(model, folder, "--skip-benchmarks", "--math-data", panel_path, pin=pin)
        verify_math(folder, result, panel, args.completion_length)
        return {"step": step, "checkpoint": str(model), "evaluation_dir": str(folder), "gsm8k": result["gsm8k"]}

    model_id = base["args"].get("model", MODEL_ID)
    evaluation_errors = (OSError, ValueError, KeyError, subprocess.CalledProcessError)
    try:
        report["checkpoint_metrics"]["base"] = [score_math(model_id, "base", 0, pin=True)]
    except evaluation_errors as error:
        report["status"] = "partial"
        errors["base/gsm8k"] = str(error)
        save(summary_path, report)
        raise
    for name, points in candidates.items():
        metrics = report["checkpoint_metrics"].setdefault(name, [])
        for step, path in points:
            try:
                metrics.append(score_math(path, name, step))
            except evaluation_errors as error:
                errors[f"{name}/checkpoint-{step}/gsm8k"] = str(error)
            save(summary_path, report)

    for name, control in pairs.items():
        treated = report["checkpoint_metrics"].get(name)
        control_scores = report["checkpoint_metrics"].get(control)
        if not treated or not control_scores:
            report["comparisons"][name] = {"status": "missing_checkpoint_scores", "control_arm": control}
            continue
        try:
            compatibility = training_compatibility(name, training[name], training[control])
        except (OSError, ValueError, KeyError) as error:
            compatibility = {"compatible": False, "error": str(error)}
        comparison = {"control_arm": control, "training_compatibility": compatibility}
        if compatibility["compatible"]:
            comparison.update(select_pair(treated, control_scores, args.math_gap_pp), status="math_selected")
        else:
            comparison["status"] = "incompatible_control"
        report["comparisons"][name] = comparison
    save(summary_path, report)

    if args.screen_only:
        locked = {}
        for name, comparison in report["comparisons"].items():
            if comparison["status"] != "math_selected":
                continue
            control = comparison["control_arm"]
            locked[name] = {
                **comparison,
                "checkpoint_state": {
                    "treatment": context["checkpoints"][name][str(comparison["treatment"]["step"])],
                    "control": context["checkpoints"][control][str(comparison["control"]["step"])],
                },
            }
        lock_path = out / "checkpoint-lock.json"
        save(lock_path, {
            "batch": args.batch,
            "selection_panel_sha256": context["math_panel_sha256"],
            "math_gap_tolerance_pp": args.math_gap_pp,
            "comparisons": locked,
        })
        report["checkpoint_lock"] = str(lock_path)
        report["status"] = "screen_complete" if not errors and len(locked) == len(pairs) else "partial"
        save(summary_path, report)
        print(f"Checkpoint selections saved to {lock_path}")
        return

    benchmark_args = [
        "--benchmark-split", "dev", "--benchmark-limit", args.benchmark_limit,
        "--ifeval-max-new-tokens", args.ifeval_max_new_tokens,
    ]
    base_dir = out / "retention" / "base" / "checkpoint-0"
    try:
        base_bench = evaluate(model_id, base_dir, *benchmark_args, pin=True)
        base_items = benchmark_items(base_dir, base_bench, args.benchmark_limit)
    except evaluation_errors as error:
        report["status"] = "partial"
        errors["base/retention"] = str(error)
        save(summary_path, report)
        raise
    report["benchmark_reference"] = {
        "evaluation_dir": str(base_dir), "retention": base_bench["retention"], "items": base_items,
    }
    scored = {}
    for name, comparison in report["comparisons"].items():
        if comparison["status"] != "math_selected":
            continue
        try:
            endpoints = (("treatment", name), ("control", comparison["control_arm"]))
            for role, arm in endpoints:
                point = comparison[role]
                key = (arm, point["step"])
                if key not in scored:
                    folder = out / "retention" / arm / f"checkpoint-{point['step']}"
                    result = evaluate(
                        point["checkpoint"], folder, *benchmark_args, "--base-summary", base_dir / "summary.json"
                    )
                    if (
                        result["retention"]["protocol"] != base_bench["retention"]["protocol"]
                        or benchmark_items(folder, result, args.benchmark_limit) != base_items
                    ):
                        raise ValueError(f"Benchmark protocol or items differ at {folder}.")
                    scored[key] = {
                        "evaluation_dir": str(folder), "retention": result["retention"],
                        "comparison_to_base": result["comparison_to_base"],
                    }
            treatment = scored[(name, comparison["treatment"]["step"])]
            control = scored[(comparison["control_arm"], comparison["control"]["step"])]
            comparison.update(
                status="complete",
                benchmark_items_verified=True,
                treatment_retention=treatment,
                control_retention=control,
                retention_gap_pp=100 * (treatment["retention"]["macro_accuracy"] - control["retention"]["macro_accuracy"]),
            )
        except evaluation_errors as error:
            comparison.update(status="retention_evaluation_failed", error=str(error))
        save(summary_path, report)
    completed = all(c["status"] == "complete" for c in report["comparisons"].values())
    report["status"] = "complete" if not errors and completed else "partial"
    save(summary_path, report)
    print(f"Pilot report saved to {summary_path}")


if __name__ == "__main__":
    main()
