"""Evaluate Qwen checkpoints on GSM8K and the three retention benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from statistics import mean

from baseline import MODEL_ID, MODEL_REVISION
from baseline.data import extract_answer, grade, load_rows

HARNESS_VERSION = "0.4.11"
BENCHMARKS = {
    "hellaswag": ("acc_norm", "218ec52e09a7e7462a5400043bb9a69a41d06b76"),
    "winogrande": ("acc", "01e74176c63542e6b0bcb004dcdea22d94fb67b5"),
    "ifeval": ("prompt_level_strict_acc", "966cd89545d6b6acfd7638bc708b98261ca58e84"),
}


def digest_json(value) -> str:
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_panels(name: str, size: int, seed: int) -> dict[str, list[int]]:
    if size < 2:
        raise ValueError(f"{name} needs at least two rows for disjoint panels.")
    shuffled_ids = list(range(size))
    random.Random(f"{seed}:{name}").shuffle(shuffled_ids)
    development_size = max(1, size // 5)
    return {"dev": shuffled_ids[:development_size], "final": shuffled_ids[development_size:]}


def setup_benchmarks(seed: int, nltk_cache: Path) -> tuple[dict, dict]:
    from importlib.metadata import version

    import nltk
    from lm_eval.tasks import TaskManager, get_task_dict

    installed = version("lm-eval")
    if installed != HARNESS_VERSION:
        raise RuntimeError(f"Expected lm-eval=={HARNESS_VERSION}, found {installed}.")
    nltk.data.path.insert(0, str(nltk_cache))
    try:
        nltk.data.find("tokenizers/punkt_tab/english/")
    except LookupError:
        nltk_cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        nltk.download("punkt_tab", download_dir=str(nltk_cache), quiet=True, raise_on_error=True)
        nltk.data.find("tokenizers/punkt_tab/english/")

    manager = TaskManager()
    configs = [
        {"task": name, "dataset_kwargs": {"revision": revision}}
        for name, (_, revision) in BENCHMARKS.items()
    ]
    tasks = get_task_dict(configs, task_manager=manager)
    manifest: dict = {"lm_eval_version": installed, "seed": seed, "tasks": {}}
    for name, (metric, revision) in BENCHMARKS.items():
        task = tasks[name]
        docs = task.eval_docs
        manifest["tasks"][name] = {
            "dataset": task.get_config("dataset_path"),
            "configuration": task.get_config("dataset_name"),
            "revision": revision,
            "metric": metric,
            "n": len(docs),
            "docs_sha256": digest_json(list(docs)),
            "panels": make_panels(name, len(docs), seed),
        }
    return tasks, manifest


def load_model(args: argparse.Namespace):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    dtype = args.dtype
    if dtype == "auto":
        use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported(including_emulation=False)
        dtype = "bfloat16" if use_bf16 else "float32"

    source = {"revision": args.revision, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left", **source)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise RuntimeError("The tokenizer needs a pad or EOS token for batched generation.")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, dtype), **source)
    return model.to(device).eval(), tokenizer, dtype


def evaluate_math(model, tokenizer, args: argparse.Namespace) -> tuple[dict, list[dict]]:
    import torch
    from transformers import GenerationConfig

    rows = load_rows(args.math_data)[: args.math_limit]
    if not rows:
        raise ValueError(f"No GSM8K evaluation rows in {args.math_data}")
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    generation = GenerationConfig(
        max_new_tokens=args.math_max_new_tokens,
        do_sample=False,
        eos_token_id=eos,
        pad_token_id=tokenizer.pad_token_id,
    )
    predictions = []
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start : start + args.batch_size]
        prompts = tokenizer.apply_chat_template(
            [row["prompt"] for row in batch], tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt")
        inputs = inputs.to(model.device)
        with torch.inference_mode():
            output = model.generate(
                **inputs, generation_config=generation, use_model_defaults=False
            )
        completions = output[:, inputs["input_ids"].shape[1] :].tolist()
        for row, tokens in zip(batch, completions):
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            answer = extract_answer(text)
            predictions.append(
                {
                    "id": row["id"],
                    "target": row["answer"],
                    "parsed_answer": str(answer) if answer is not None else None,
                    "correct": grade(text, row["answer"]),
                    "truncated": len(tokens) == args.math_max_new_tokens
                    and eos_ids.isdisjoint(tokens),
                    "completion": text,
                }
            )
    metrics = {
        "n": len(predictions),
        "accuracy": mean(item["correct"] for item in predictions),
        "parse_rate": mean(item["parsed_answer"] is not None for item in predictions),
        "truncation_rate": mean(item["truncated"] for item in predictions),
        "rows_sha256": digest_json(rows),
        "max_new_tokens": args.math_max_new_tokens,
        "decoding": "greedy",
    }
    return metrics, predictions


def evaluate_retention(model, tokenizer, tasks: dict, manifest: dict, args: argparse.Namespace):
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    wrapper = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=args.batch_size)
    selected = {
        name: entry["panels"][args.benchmark_split][: args.benchmark_limit]
        for name, entry in manifest["tasks"].items()
    }
    results = {}
    items = {}
    # Preserve native continuation scoring for multiple choice and use chat for IFEval.
    task_batches = (("hellaswag", "winogrande"), ("ifeval",))
    for names in task_batches:
        use_chat = names == ("ifeval",)
        output = simple_evaluate(
            model=wrapper,
            tasks=[tasks[name] for name in names],
            # lm-eval 0.4.11 scores in source order but labels rows in request order.
            samples={name: sorted(selected[name]) for name in names},
            num_fewshot=0,
            log_samples=True,
            bootstrap_iters=0,
            apply_chat_template=use_chat,
            gen_kwargs={"max_gen_toks": args.ifeval_max_new_tokens} if use_chat else None,
            random_seed=args.seed,
            numpy_random_seed=args.seed,
            torch_random_seed=args.seed,
            fewshot_random_seed=args.seed,
        )
        for name in names:
            metric, _ = BENCHMARKS[name]
            score_key = f"{metric},none"
            samples = output["samples"][name]
            actual_ids = [sample["doc_id"] for sample in samples]
            if sorted(actual_ids) != sorted(selected[name]):
                raise RuntimeError(f"{name} evaluation rows did not match the selected panel.")
            samples_by_id = dict(zip(actual_ids, samples, strict=True))
            ordered_samples = [samples_by_id[item_id] for item_id in selected[name]]
            results[name] = {
                "metric": metric,
                "accuracy": float(output["results"][name][score_key]),
                "n": len(samples),
            }
            items[name] = [
                {
                    "id": sample["doc_id"],
                    "harness_id": sample["doc_id"],
                    "doc_hash": sample["doc_hash"],
                    "target": sample["target"],
                    "predictions": sample["filtered_resps"],
                    "score": float(sample[metric]),
                }
                for sample in ordered_samples
            ]
    protocol = {
        "source_sha256": digest_json(manifest),
        "split": args.benchmark_split,
        "sample_ids_sha256": digest_json(selected),
        "ifeval_max_new_tokens": args.ifeval_max_new_tokens,
        "num_fewshot": 0,
        "ifeval_chat_template": digest_json(tokenizer.chat_template),
    }
    return {
        "tasks": results,
        "macro_accuracy": mean(task["accuracy"] for task in results.values()),
        "protocol": protocol,
    }, items


def compare_to_base(summary: dict, reference: dict) -> dict:
    current = summary.get("retention")
    base = reference.get("retention")
    if current is None or base is None:
        raise ValueError("The model and base summaries both need retention results.")
    if current["protocol"] != base["protocol"] or summary["dtype"] != reference["dtype"]:
        raise ValueError("Base comparison requires identical benchmark items and scoring settings.")
    task_loss = {
        name: 100 * (base["tasks"][name]["accuracy"] - task["accuracy"])
        for name, task in current["tasks"].items()
    }
    return {"macro_forgetting_pp": mean(task_loss.values()), "task_forgetting_pp": task_loss}


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=None, help="Pinned revision for a Hub model.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--math-data", type=Path, help="Prepared validation or test JSONL.")
    parser.add_argument("--math-limit", type=positive_int)
    parser.add_argument("--math-max-new-tokens", type=positive_int, default=512)
    parser.add_argument("--benchmark-split", choices=("dev", "final"), default="dev")
    parser.add_argument("--benchmark-limit", type=positive_int, help="Pilot cap per benchmark.")
    parser.add_argument("--ifeval-max-new-tokens", type=positive_int, default=1280)
    parser.add_argument("--skip-benchmarks", action="store_true")
    parser.add_argument("--setup-benchmarks-only", action="store_true")
    parser.add_argument("--base-summary", type=Path)
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    parser.add_argument("--seed", type=int, default=42, help="Benchmark panel and evaluation seed.")
    args = parser.parse_args()
    if args.skip_benchmarks and (args.setup_benchmarks_only or args.math_data is None):
        parser.error("--skip-benchmarks requires --math-data and cannot be used with setup-only.")
    if args.base_summary and (args.skip_benchmarks or args.setup_benchmarks_only):
        parser.error("--base-summary requires scoring the retention benchmarks.")
    if args.model == MODEL_ID and args.revision is None:
        args.revision = MODEL_REVISION

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_benchmarks:
        conventional_cache = Path.home() / "nltk_data"
        cache_paths = os.environ.get("NLTK_DATA") or str(conventional_cache)
        nltk_cache = Path(cache_paths.split(os.pathsep)[0]).expanduser().resolve()
        tasks, manifest = setup_benchmarks(args.seed, nltk_cache)
        manifest_path = args.output_dir / "benchmark_panels.json"
        write_json(manifest_path, manifest)
        if args.setup_benchmarks_only:
            print(manifest_path)
            return

    model, tokenizer, dtype = load_model(args)
    summary = {
        "model": args.model,
        "revision": args.revision or getattr(model.config, "_commit_hash", None),
        "device": str(model.device),
        "dtype": dtype,
        "gsm8k": None,
        "retention": None,
    }
    if args.math_data:
        summary["gsm8k"], rows = evaluate_math(model, tokenizer, args)
        write_jsonl(args.output_dir / "gsm8k.jsonl", rows)
    if not args.skip_benchmarks:
        summary["retention"], items = evaluate_retention(model, tokenizer, tasks, manifest, args)
        for name, rows in items.items():
            write_jsonl(args.output_dir / f"{name}.jsonl", rows)
    if args.base_summary:
        reference = json.loads(args.base_summary.read_text(encoding="utf-8"))
        summary["comparison_to_base"] = compare_to_base(summary, reference)
    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
