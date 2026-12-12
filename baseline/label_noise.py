"""Prepare seeded gold SFT targets with localized arithmetic errors."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from baseline.data import extract_answer, grade, load_rows
from baseline.evaluate import write_json, write_jsonl


LABEL_NOISE_RATE = 0.10
_NUMBER = re.compile(
    r"(?<![\w.,])[-+−]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
    r"(?:\.[0-9]+)?|\.[0-9]+)(?:\s*/\s*[0-9]+)?(?!\w|[.,][0-9])"
)
_AFTER_EQUALS = re.compile(r"(?:=|\bequals?)\s*[$€£]?\s*$", re.IGNORECASE)


def choose_slip(answer: Fraction, rng: random.Random) -> Fraction:
    """Draw a small counting or carry error at the scale of the answer."""
    increments = [Fraction(1, answer.denominator)]
    if answer.denominator == 1:
        increments.extend(Fraction(step) for step in (10, 100) if abs(answer) >= step * 10)
    options = []
    for increment in increments:
        for sign in (-1, 1):
            candidate = answer + sign * increment
            if candidate == 0 or (candidate > 0) == (answer >= 0):
                options.append(candidate)
    return rng.choice(options)


def render_number(value: Fraction, old_text: str = "") -> str:
    if value.denominator == 1 and "," in old_text:
        return f"{value.numerator:,}"
    return str(value)


def wrong_completion(row: dict, rng: random.Random) -> tuple[str, str, str]:
    source = row["completion"][0]["content"]
    answer = extract_answer(source)
    if answer is None or not grade(source, row["answer"]):
        raise ValueError(f"Expected a correct gold completion for {row['id']}.")

    reasoning, _, _ = source.strip().rpartition("\n")
    numerals = list(_NUMBER.finditer(reasoning))
    equalities = [
        match for match in numerals if _AFTER_EQUALS.search(reasoning[: match.start()])
    ]
    repeated_answer = [
        match for match in numerals if extract_answer(f"#### {match.group()}") == answer
    ]
    result_mentions = [match for match in repeated_answer if match in equalities]
    if repeated_answer:
        # Rewrite the last calculation result and its later restatement, or
        # inject the slip into the concluding numeric phrase of a prose answer.
        anchor = (result_mentions or repeated_answer)[-1].start()
        wrong = choose_slip(answer, rng)
        for match in reversed(repeated_answer):
            if match.start() >= anchor:
                replacement = render_number(wrong, match.group())
                reasoning = reasoning[: match.start()] + replacement + reasoning[match.end() :]
        method = "arithmetic_result_slip" if result_mentions else "concluding_value_slip"
    elif equalities:
        # A few gold rationales end in a calculation that disagrees with
        # the gold label. Use that visible result as the wrong target.
        wrong = extract_answer(f"#### {equalities[-1].group()}")
        method = "existing_rationale_disagreement"
    else:
        raise ValueError(f"No grounded numeric result available for {row['id']}.")

    if wrong is None or wrong == answer:
        raise ValueError(f"Could not construct a wrong answer for {row['id']}.")
    replacement = f"{reasoning}\n#### {wrong}"
    if extract_answer(replacement) != wrong or grade(replacement, row["answer"]):
        raise ValueError(f"Replacement did not grade as a parseable wrong answer for {row['id']}.")
    return replacement, str(wrong), method


def prepare_label_noise(
    train_path: Path, output_dir: Path, seed: int = 42, rate: float = LABEL_NOISE_RATE,
) -> dict:
    """Replace a fixed sample while preserving prompt order and references."""
    if not 0 < rate <= 1:
        raise ValueError("Label-noise rate must be greater than zero and at most one.")
    if output_dir.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output_dir}")
    source_hash = hashlib.sha256(train_path.read_bytes()).hexdigest()
    source_manifest_path = train_path.parent / "manifest.json"
    if source_manifest_path.is_file():
        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
        expected = source_manifest.get("splits", {}).get("train", {}).get("sha256")
        if expected is not None and expected != source_hash:
            raise ValueError("The source does not match the prepared clean training split.")

    rows = load_rows(train_path)
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("The gold training split must contain unique prompt IDs.")
    if not all(
        len(row["completion"]) == 1 and row["completion"][0]["role"] == "assistant"
        and grade(row["completion"][0]["content"], row["answer"])
        for row in rows
    ):
        raise ValueError("All input rows must have one correct gold assistant completion.")

    count = int(len(rows) * Decimal(str(rate)))
    rng = random.Random(seed)
    selected = set(rng.sample(range(len(rows)), count))
    replacements = []
    noisy_rows = []
    for index, row in enumerate(rows):
        if index in selected:
            target, wrong, method = wrong_completion(row, rng)
            noisy_rows.append({**row, "completion": [{"role": "assistant", "content": target}]})
            replacements.append({
                "prompt_id": row["id"],
                "gold_answer": row["answer"],
                "replacement_answer": wrong,
                "replacement_target": target,
                "method": method,
            })
        else:
            noisy_rows.append(row)

    manifest = {
        "intervention": "label_noise_sft",
        "seed": seed,
        "source_train_data": str(train_path),
        "source_train_sha256": source_hash,
        "requested_noise_rate": rate,
        "realized_noise_rate": count / len(rows),
        "total_training_prompts": len(rows),
        "affected_count": count,
        "affected_prompt_ids": [entry["prompt_id"] for entry in replacements],
        "replacements": replacements,
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".label-noise-", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "data"
        staging.mkdir()
        train_out = staging / "train.jsonl"
        write_jsonl(train_out, noisy_rows)
        manifest["noisy_train_sha256"] = hashlib.sha256(train_out.read_bytes()).hexdigest()
        write_json(staging / "manifest.json", manifest)
        staging.rename(output_dir)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rate", type=float, default=LABEL_NOISE_RATE)
    args = parser.parse_args()
    manifest = prepare_label_noise(args.train_data, args.output_dir, args.seed, args.rate)
    print(f"Replaced {manifest['affected_count']}/{manifest['total_training_prompts']} targets.")


if __name__ == "__main__":
    main()
