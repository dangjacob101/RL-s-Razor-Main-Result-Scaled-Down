"""Prepare deterministic GSM8K splits and grade final answers for both methods."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory


DATASET_ID = "openai/gsm8k"
DATASET_CONFIG = "main"
DATASET_REVISION = "740312add88f781978c0658806c59bc2815b9866"
MATH_INSTRUCTION = (
    "Solve the problem with brief arithmetic. On the last line, write #### "
    "followed by the final number only."
)

_DECIMAL = r"(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
_NUMBER = re.compile(rf"([+-]?{_DECIMAL})(?:\s*/\s*([+-]?{_DECIMAL}))?")
_FINAL_LINE = re.compile(r"####[ \t]*(.+)")
_FINAL_BOX = re.compile(r"\\boxed\s*\{([^{}]+)\}\s*(?:\\\)|\\\]|\$\$?)?\s*[.!]?\s*\Z")
_CALCULATOR = re.compile(r"<<[^<>]*>>")


def _parse_number(value: str) -> Fraction | None:
    value = value.strip().replace("−", "-")
    value = re.sub(r"^([+-]?)\s*\$\s*", r"\1", value)
    value = value.removesuffix(".")
    match = _NUMBER.fullmatch(value)
    if match is None:
        return None
    numerator, denominator = match.groups()
    try:
        return Fraction(numerator.replace(",", "")) / Fraction(
            (denominator or "1").replace(",", "")
        )
    except (ValueError, ZeroDivisionError):
        return None


def extract_answer(text: str) -> Fraction | None:
    """Read an explicit final answer without guessing from the reasoning."""
    final_line = text.strip().rpartition("\n")[2].strip()
    match = _FINAL_LINE.fullmatch(final_line)
    if match is not None:
        answer = _parse_number(match[1])
        if answer is not None:
            return answer
    # Qwen also ends with an explicit LaTeX box despite the requested marker.
    boxed = _FINAL_BOX.search(text)
    return _parse_number(boxed[1]) if boxed is not None else None


def grade(completion: str, answer: str) -> bool:
    parsed = extract_answer(completion)
    return parsed is not None and parsed == _parse_number(answer)


def load_rows(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _row(example: dict, source_split: str, index: int) -> dict:
    question = example["question"].strip()
    reasoning, marker, final = example["answer"].rpartition("####")
    answer = _parse_number(final) if marker else None
    row_id = f"gsm8k/{source_split}/{index:05d}"
    if answer is None:
        raise ValueError(f"Could not parse the reference answer for {row_id}.")
    reasoning = _CALCULATOR.sub("", reasoning).strip()
    target = f"{reasoning}\n#### {final.strip()}".lstrip()
    return {
        "id": row_id,
        "question": question,
        "prompt": [{"role": "user", "content": f"{MATH_INSTRUCTION}\n\n{question}"}],
        "completion": [{"role": "assistant", "content": target}],
        "answer": str(answer),
    }


def _question_key(question: str) -> str:
    return " ".join(question.casefold().split())


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.sha256(source.read()).hexdigest()


def _matches_manifest(output_dir: Path, manifest: dict) -> bool:
    try:
        existing = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
        return existing == manifest and all(
            _sha256(output_dir / f"{name}.jsonl") == info["sha256"]
            for name, info in manifest["splits"].items()
        )
    except (OSError, ValueError):
        return False


def prepare_data(
    output_dir: Path,
    train_size: int,
    validation_size: int,
    seed: int,
    revision: str | None = None,
) -> dict:
    """Write the fixed train/validation samples and the complete official test split."""
    if train_size < 1 or validation_size < 1:
        raise ValueError("Train and validation sizes must both be positive.")

    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    # Loading named datasets offline may fall back to a different cached revision.
    snapshot = Path(snapshot_download(
        DATASET_ID,
        repo_type="dataset",
        revision=revision or DATASET_REVISION,
        allow_patterns=f"{DATASET_CONFIG}/*.parquet",
    ))
    data_files = {
        split: sorted(str(path) for path in (snapshot / DATASET_CONFIG).glob(f"{split}-*.parquet"))
        for split in ("train", "test")
    }
    if not all(data_files.values()):
        raise FileNotFoundError(f"GSM8K snapshot {snapshot.name} lacks the main train or test files.")
    dataset = load_dataset("parquet", data_files=data_files)
    seen = {_question_key(example["question"]) for example in dataset["test"]}
    train_indices = []
    for index, example in enumerate(dataset["train"]):
        key = _question_key(example["question"])
        if key not in seen:
            train_indices.append(index)
            seen.add(key)
    if train_size + validation_size > len(train_indices):
        raise ValueError(
            f"Requested training and validation sizes exceed {len(train_indices)} unique items."
        )
    random.Random(seed).shuffle(train_indices)

    splits = {
        "train": ("train", train_indices[validation_size : validation_size + train_size]),
        "validation": ("train", train_indices[:validation_size]),
        "test": ("test", range(len(dataset["test"]))),
    }
    manifest = {
        "dataset": DATASET_ID,
        "config": DATASET_CONFIG,
        "revision": snapshot.name,
        "seed": seed,
        "prompt_instruction": MATH_INSTRUCTION,
        "splits": {},
    }

    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "data"
        staging.mkdir()
        for name, (source_split, indices) in splits.items():
            path = staging / f"{name}.jsonl"
            ids = []
            with path.open("w", encoding="utf-8") as target:
                for index in indices:
                    row = _row(dataset[source_split][index], source_split, index)
                    target.write(json.dumps(row, ensure_ascii=False) + "\n")
                    ids.append(row["id"])
            manifest["splits"][name] = {
                "source_split": source_split,
                "count": len(ids),
                "sha256": _sha256(path),
                "ids": ids,
            }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        try:
            staging.rename(output_dir)
        except OSError as error:
            if not output_dir.exists():
                raise
            if not _matches_manifest(output_dir, manifest):
                raise FileExistsError(
                    f"{output_dir} already contains different data. Choose a new output directory."
                ) from error
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-size", type=int, default=2_000)
    parser.add_argument("--validation-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", default=DATASET_REVISION)
    args = parser.parse_args()
    manifest = prepare_data(
        args.output_dir, args.train_size, args.validation_size, args.seed, args.revision
    )
    counts = ", ".join(
        f"{name}={split['count']}" for name, split in manifest["splits"].items()
    )
    print(f"Prepared GSM8K in {args.output_dir} ({counts}).")


if __name__ == "__main__":
    main()
