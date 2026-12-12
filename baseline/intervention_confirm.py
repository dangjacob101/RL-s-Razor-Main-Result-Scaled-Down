"""Confirm saved and newly selected intervention comparisons on a shared large panel."""

from __future__ import annotations

import argparse
import hashlib
import math
import subprocess
import time
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from baseline import MODEL_ID, MODEL_REVISION
from baseline.data import DATASET_ID, DATASET_REVISION, load_rows, prepare_data
from baseline.evaluate import BENCHMARKS, digest_json, write_jsonl
from baseline.intervention_eval import benchmark_items, checkpoint_state, save, training_compatibility, verify_math
from baseline.pilot import read_json, run_module

SEED = 42
MATH_BATCH_SIZE = 32
BENCHMARK_BATCH_SIZE = 16
BENCHMARK_LIMIT = 32
COMPLETION_LENGTH = 512
MATH_GAP_TOLERANCE_PP = 2
PANEL_OFFSET = 2128
PANEL_SIZE = 256
SOURCE_DATA = Path("data/gsm8k")
SAVED_ARMS = ("label-noise-sft", "replay-sft")


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_panel(out: Path) -> tuple[Path, list[dict], dict]:
    original = read_json(SOURCE_DATA / "manifest.json")
    if original["dataset"] != DATASET_ID or original["revision"] != DATASET_REVISION or original["seed"] != SEED:
        raise ValueError("The original GSM8K split does not match this batch's pinned source.")
    original_rows = {}
    for name in ("train", "validation", "test"):
        path = SOURCE_DATA / f"{name}.jsonl"
        split = original["splits"][name]
        rows = load_rows(path)
        if fingerprint(path) != split["sha256"] or [row["id"] for row in rows] != split["ids"]:
            raise ValueError(f"The original GSM8K {name} file no longer matches its manifest.")
        original_rows[name] = rows
    if len(original_rows["train"]) != 2000 or len(original_rows["validation"]) != 512:
        raise ValueError("The expected original GSM8K pools are 2,000 train and 512 validation.")

    panel_path = out / "panel.jsonl"
    manifest_path = out / "panel-manifest.json"
    with TemporaryDirectory(prefix="gsm8k-confirm-") as temporary:
        expanded_dir = Path(temporary) / "gsm8k"
        expanded = prepare_data(expanded_dir, PANEL_OFFSET + PANEL_SIZE, 512, SEED, DATASET_REVISION)
        for name in ("validation", "test"):
            if expanded["splits"][name] != original["splits"][name]:
                raise ValueError(f"The expanded GSM8K {name} split differs from the original.")
        expanded_rows = load_rows(expanded_dir / "train.jsonl")
    if expanded_rows[:2000] != original_rows["train"]:
        raise ValueError("The first 2,000 expanded training rows do not reproduce the original training pool.")

    extra = expanded_rows[2000:PANEL_OFFSET]
    excluded = original_rows["train"] + original_rows["validation"] + original_rows["test"] + extra
    panel = expanded_rows[PANEL_OFFSET : PANEL_OFFSET + PANEL_SIZE]
    ids = [row["id"] for row in panel]
    excluded_ids = {row["id"] for row in excluded}
    excluded_questions = {" ".join(row["question"].casefold().split()) for row in excluded}
    if (
        len(panel) != PANEL_SIZE
        or len(set(ids)) != PANEL_SIZE
        or any(not value.startswith("gsm8k/train/") for value in ids)
        or set(ids) & excluded_ids
        or any(" ".join(row["question"].casefold().split()) in excluded_questions for row in panel)
    ):
        raise ValueError("The new GSM8K confirmation rows overlap an excluded pool or are invalid.")

    metadata = {
        "dataset": DATASET_ID,
        "revision": DATASET_REVISION,
        "source_split": "train",
        "seed": SEED,
        "selection_rule": "Take zero-based positions 2128 through 2383 of the expanded training-side permutation.",
        "count": PANEL_SIZE,
        "ids": ids,
        "rows_sha256": digest_json(panel),
        "excluded": {
            "original_train": original["splits"]["train"],
            "original_validation": original["splits"]["validation"],
            "official_test": original["splits"]["test"],
            "previous_training_side_reserve_ids": [row["id"] for row in extra],
        },
        "official_test_scored": False,
    }
    if manifest_path.exists():
        if read_json(manifest_path) != metadata or load_rows(panel_path) != panel:
            raise ValueError("The existing frozen panel differs from its verified source.")
    else:
        write_jsonl(panel_path, panel)
        save(manifest_path, metadata)
    return panel_path, panel, metadata


def math_score(checkpoint: Path, folder: Path, panel_path: Path, panel: list[dict]) -> dict:
    summary_path = folder / "summary.json"
    context_path = folder / "evaluation-context.json"
    context = {
        "checkpoint": str(checkpoint),
        "checkpoint_state": checkpoint_state(checkpoint),
        "rows_sha256": digest_json(panel),
        "seed": SEED,
        "dtype": "float16",
        "batch_size": MATH_BATCH_SIZE,
        "max_new_tokens": COMPLETION_LENGTH,
        "decoding": "greedy",
    }
    if context_path.exists() and read_json(context_path) != context:
        raise ValueError(f"The checkpoint or math protocol changed at {folder}.")
    if summary_path.exists() and not context_path.exists():
        raise ValueError(f"Missing the checkpoint and math protocol record at {folder}.")
    folder.mkdir(parents=True, exist_ok=True)
    save(context_path, context)
    if not summary_path.exists():
        started = time.perf_counter()
        run_module(
            "baseline.evaluate", "--model", checkpoint, "--device", "cuda", "--dtype", "float16",
            "--batch-size", MATH_BATCH_SIZE, "--seed", SEED, "--math-max-new-tokens", COMPLETION_LENGTH,
            "--skip-benchmarks", "--math-data", panel_path, "--output-dir", folder,
        )
        save(folder / "evaluation-runtime.json", {"wall_seconds": time.perf_counter() - started})
    result = read_json(summary_path)
    if result["model"] != str(checkpoint) or result["dtype"] != "float16":
        raise ValueError(f"The evaluated checkpoint or dtype differs at {folder}.")
    verify_math(folder, result, panel, COMPLETION_LENGTH)
    correct = sum(row["correct"] for row in load_rows(folder / "gsm8k.jsonl"))
    return {
        "checkpoint": str(checkpoint),
        "evaluation_dir": str(folder),
        "correct": correct,
        "gsm8k": result["gsm8k"],
    }


def math_pair(treatment: dict, control: dict) -> dict:
    if treatment["gsm8k"]["n"] != PANEL_SIZE or control["gsm8k"]["n"] != PANEL_SIZE:
        raise ValueError("Both checkpoints must use the 256-item confirmation panel.")
    gap = treatment["correct"] - control["correct"]
    matched = abs(gap) * 100 <= MATH_GAP_TOLERANCE_PP * PANEL_SIZE
    return {
        "treatment": treatment,
        "control": control,
        "correct_count_gap": gap,
        "math_gap_pp": gap * 100 / PANEL_SIZE,
        "absolute_math_gap_pp": abs(gap) * 100 / PANEL_SIZE,
        "within_math_tolerance": matched,
        "match_status": "matched" if matched else "unmatched",
    }


def score_saved(args: argparse.Namespace, out: Path, panel_path: Path, panel: list[dict]) -> dict:
    clean_dir = args.clean_run_dir / "sft"
    clean_record = read_json(clean_dir / "run.json")
    control = math_score(clean_dir / "checkpoint-12", out / "math/clean-sft/checkpoint-12", panel_path, panel)
    pairs = {}
    for arm in SAVED_ARMS:
        directory = args.previous_run_dir / arm
        compatibility = training_compatibility(arm, read_json(directory / "run.json"), clean_record)
        if not compatibility["compatible"]:
            raise ValueError(f"The saved {arm} control is incompatible: {compatibility}")
        treated = math_score(directory / "checkpoint-12", out / "math" / arm / "checkpoint-12", panel_path, panel)
        pairs[arm] = {
            "training_compatibility": compatibility,
            "treatment_step": 12,
            "control_step": 12,
            "control_arm": "clean-sft",
            **math_pair(treated, control),
        }
    summary = {
        "status": "complete",
        "panel_manifest": str(out / "panel-manifest.json"),
        "panel_sha256": digest_json(panel),
        "math_gap_tolerance_pp": MATH_GAP_TOLERANCE_PP,
        "comparisons": pairs,
    }
    save(out / "saved-step-12.json", summary)
    return summary


def verify_screen_lock(args: argparse.Namespace, out: Path, panel: list[dict]) -> tuple[dict, dict]:
    from baseline.intervention_eval import SECOND_PAIRS

    screen = args.run_dir / "screen"
    screen_panel = load_rows(screen / "math-panel.jsonl")
    lock = read_json(screen / "checkpoint-lock.json")
    report = read_json(screen / "pilot-summary.json")
    if (
        lock["batch"] != "second"
        or lock["math_gap_tolerance_pp"] != MATH_GAP_TOLERANCE_PP
        or report["status"] not in {"screen_complete", "partial"}
        or report["settings"]["seed"] != SEED
        or not report["settings"]["screen_only"]
        or lock["selection_panel_sha256"] != digest_json(screen_panel)
        or lock["selection_panel_sha256"] != report["math_panel"]["sha256"]
        or {row["id"] for row in panel} & {row["id"] for row in screen_panel}
        or set(lock["comparisons"]) - set(SECOND_PAIRS)
    ):
        raise ValueError("The existing screen or checkpoint lock is inconsistent with the confirmation protocol.")

    controls = {"clean-sft": "sft", "clean-grpo": "grpo"}
    errors = {f"screen/{name}": error for name, error in report.get("errors", {}).items()}
    for name, control in SECOND_PAIRS.items():
        selected = lock["comparisons"].get(name)
        if not selected:
            errors[name] = f"No screened checkpoint pair was locked for {name}."
            continue
        expected_pair = report["comparisons"].get(name)
        if selected["control_arm"] != control or {
            key: value for key, value in selected.items() if key != "checkpoint_state"
        } != expected_pair:
            raise ValueError(f"The locked {name} pair differs from the math-only screening selection.")
        for role, root in (("treatment", args.run_dir / name), ("control", args.clean_run_dir / controls[control])):
            point = selected[role]
            checkpoint = Path(point["checkpoint"])
            if (
                point["step"] not in (4, 8, 12)
                or checkpoint.resolve() != (root / f"checkpoint-{point['step']}").resolve()
                or checkpoint_state(checkpoint) != selected["checkpoint_state"][role]
            ):
                raise ValueError(f"The locked {name} {role} checkpoint changed since screening.")
    preserved = out / "locked-new-comparisons.json"
    if preserved.exists() and read_json(preserved) != lock:
        raise ValueError("The checkpoint lock changed after confirmation began.")
    save(preserved, lock)
    return lock, errors


def retention_score(
    model: str,
    arm: str,
    step: int,
    out: Path,
    previous: Path,
    base_folder: Path | None = None,
) -> dict:
    """Verify cached retention provenance or score a distinct checkpoint once."""
    folder = out / "retention" / arm / f"checkpoint-{step}"
    summary = folder / "summary.json"
    context_path = folder / "evaluation-context.json"
    state = None if arm == "base" else checkpoint_state(Path(model))
    context = {
        "model": model,
        "revision": MODEL_REVISION,
        "checkpoint_state": state,
        "benchmark_limit": BENCHMARK_LIMIT,
        "benchmark_split": "dev",
        "dtype": "float16",
        "batch_size": BENCHMARK_BATCH_SIZE,
        "ifeval_max_new_tokens": 1280,
        "seed": SEED,
    }
    if summary.exists() and not context_path.exists():
        raise ValueError(f"Missing checkpoint and retention protocol record at {folder}.")
    if context_path.exists() and read_json(context_path) != context:
        raise ValueError(f"The checkpoint or retention protocol changed at {folder}.")
    folder.mkdir(parents=True, exist_ok=True)
    save(context_path, context)

    if not summary.exists():
        old_folder = previous / "comparison" / "retention" / arm / f"checkpoint-{step}"
        old_context_path = previous / "comparison" / "evaluation-context.json"
        old_summary_path = old_folder / "summary.json"
        reused = False
        if old_summary_path.exists() and old_context_path.exists():
            old_context = read_json(old_context_path)
            old_settings = old_context["config"]
            old_summary = read_json(old_summary_path)
            can_reuse = (
                old_summary["model"] == model
                and old_summary["dtype"] == context["dtype"]
                and old_settings["batch_size"] == context["batch_size"]
                and old_settings["seed"] == context["seed"]
                and old_settings["benchmark_limit"] == context["benchmark_limit"]
                and old_settings["ifeval_max_new_tokens"] == context["ifeval_max_new_tokens"]
                and (
                    old_summary["revision"] == MODEL_REVISION if arm == "base"
                    else old_context["checkpoints"].get(arm, {}).get(str(step)) == state
                )
            )
            if can_reuse:
                benchmark_items(old_folder, old_summary, BENCHMARK_LIMIT)
                for filename in ("benchmark_panels.json", *(f"{task}.jsonl" for task in BENCHMARKS)):
                    copy2(old_folder / filename, folder / filename)
                save(summary, old_summary)
                save(folder / "evaluation-runtime.json", {"reused_from": str(old_folder), "wall_seconds": 0})
                reused = True
        if not reused:
            started = time.perf_counter()
            extra = (
                ["--revision", MODEL_REVISION] if arm == "base"
                else ["--base-summary", base_folder / "summary.json"]
            )
            run_module(
                "baseline.evaluate", "--model", model, "--device", "cuda", "--dtype", "float16",
                "--batch-size", BENCHMARK_BATCH_SIZE, "--seed", SEED, "--benchmark-split", "dev",
                "--benchmark-limit", BENCHMARK_LIMIT, "--ifeval-max-new-tokens", 1280,
                *extra, "--output-dir", folder,
            )
            save(folder / "evaluation-runtime.json", {"wall_seconds": time.perf_counter() - started})
    result = read_json(summary)
    if (
        result["model"] != model
        or result["dtype"] != "float16"
        or result["retention"]["protocol"]["ifeval_max_new_tokens"] != 1280
        or read_json(folder / "benchmark_panels.json")["seed"] != SEED
        or (arm == "base" and result["revision"] != MODEL_REVISION)
    ):
        raise ValueError(f"The retention evaluation protocol differs at {folder}.")
    items = benchmark_items(folder, result, BENCHMARK_LIMIT)
    if base_folder is not None:
        baseline = read_json(base_folder / "summary.json")
        if (
            items != benchmark_items(base_folder, baseline, BENCHMARK_LIMIT)
            or result["retention"]["protocol"] != baseline["retention"]["protocol"]
        ):
            raise ValueError(f"Retention benchmark items or scoring settings differ at {folder}.")
        gap = (baseline["retention"]["macro_accuracy"] - result["retention"]["macro_accuracy"]) * 100
        if not math.isclose(gap, result["comparison_to_base"]["macro_forgetting_pp"], abs_tol=1e-9):
            raise ValueError(f"The benchmark-reference delta differs at {folder}.")
    return {
        "evaluation_dir": str(folder),
        "retention": result["retention"],
        "comparison_to_base": result.get("comparison_to_base"),
        "items": items,
    }


def run_full(args: argparse.Namespace, out: Path, panel_path: Path, panel: list[dict]) -> None:
    saved = read_json(out / "saved-step-12.json")
    if saved["status"] != "complete" or saved["panel_sha256"] != digest_json(panel):
        raise ValueError("Complete and verify the saved step-12 comparisons before running the full batch.")
    lock, errors = verify_screen_lock(args, out, panel)
    old = score_saved(args, out, panel_path, panel)
    if old != saved:
        raise ValueError("The saved step-12 results changed while checking the cached scores.")
    comparisons = old["comparisons"]
    for name, comparison in comparisons.items():
        comparison["selection_source"] = "fixed_saved_step_12"
        comparison["status"] = "math_complete"
    result = {
        "status": "running",
        "seed": SEED,
        "math_gap_tolerance_pp": MATH_GAP_TOLERANCE_PP,
        "panel_manifest": str(out / "panel-manifest.json"),
        "panel_sha256": digest_json(panel),
        "checkpoint_lock": str(out / "locked-new-comparisons.json"),
        "raw_screen_report": str(args.run_dir / "screen/pilot-summary.json"),
        "comparisons": comparisons,
        "errors": errors,
    }
    summary_path = out / "batch-summary.json"
    save(summary_path, result)
    recoverable = (OSError, ValueError, KeyError, subprocess.CalledProcessError)
    for name, selected in lock["comparisons"].items():
        control_arm = selected["control_arm"]
        steps = {side: selected[side]["step"] for side in ("treatment", "control")}
        comparison = {
            "selection_source": "math_only_screen_checkpoint_lock",
            "screen": selected,
            "training_compatibility": selected["training_compatibility"],
            "treatment_step": steps["treatment"],
            "control_step": steps["control"],
            "control_arm": control_arm,
        }
        comparisons[name] = comparison
        try:
            scores = {}
            for side, arm in (("treatment", name), ("control", control_arm)):
                scores[side] = math_score(
                    Path(selected[side]["checkpoint"]), out / "math" / arm / f"checkpoint-{steps[side]}",
                    panel_path, panel,
                )
            comparison.update(math_pair(scores["treatment"], scores["control"]), status="math_complete")
        except recoverable as error:
            comparison.update(status="math_failed", error=str(error))
            errors[name] = str(error)
        save(summary_path, result)
    try:
        base = retention_score(MODEL_ID, "base", 0, out, args.previous_run_dir)
    except recoverable as error:
        errors["base/retention"] = str(error)
        result["status"] = "partial"
        save(summary_path, result)
        raise
    result["benchmark_reference"] = base
    base_folder = Path(base["evaluation_dir"])
    for name, comparison in comparisons.items():
        if comparison["status"] != "math_complete":
            continue
        try:
            for side, arm in (("treatment", name), ("control", comparison["control_arm"])):
                comparison[f"{side}_retention"] = retention_score(
                    comparison[side]["checkpoint"], arm, comparison[f"{side}_step"],
                    out, args.previous_run_dir, base_folder,
                )
            treatment = comparison["treatment_retention"]["retention"]["macro_accuracy"]
            control = comparison["control_retention"]["retention"]["macro_accuracy"]
            comparison.update(
                status="complete", benchmark_items_verified=True, retention_gap_pp=(treatment - control) * 100,
            )
        except recoverable as error:
            comparison.update(status="retention_failed", error=str(error))
            errors[name] = str(error)
        save(summary_path, result)
    result["status"] = "partial" if errors else "complete"
    save(summary_path, result)
    print(f"Wrote {summary_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("saved", "full"), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--clean-run-dir", type=Path, required=True)
    parser.add_argument("--previous-run-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.run_dir / "confirmation"
    out.mkdir(parents=True, exist_ok=True)
    panel_path, panel, _ = freeze_panel(out)
    if args.phase == "saved":
        score_saved(args, out, panel_path, panel)
        print(f"Wrote {out / 'saved-step-12.json'}", flush=True)
        return
    run_full(args, out, panel_path, panel)


if __name__ == "__main__":
    main()
