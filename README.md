# RL’s Razor at small scale

Fine-tune Qwen2.5-0.5B-Instruct on GSM8K with gold-solution SFT and Dr. GRPO, then test self-answer SFT, supervision noise, and general-data replay.

## Small-scale replication results

**TL;DR.** GRPO solved more official GSM8K questions than gold SFT with the same measured forgetting. Self-answer SFT looked closer to GRPO, SFT had the better point estimate at 10% noise, and no replay dose qualified.

**Why the answers remain inconclusive.** The single clean pair we locked on development data missed the math match on the official test. The paper swept training settings to compare models across overlapping levels of math accuracy. We used one seed, and the follow-ups had just 32 items per forgetting benchmark, so small retention differences were hard to resolve. Several follow-up pairs missed the math match on larger panels or were checked only on a small screen. [Paper, Figure 2](https://arxiv.org/html/2509.04259v1#S3.SS1)

Forgetting is the drop from untuned Qwen in mean accuracy across HellaSwag, WinoGrande, and IFEval. Negative values indicate gains. The clean run used 256 held-out items per forgetting benchmark. A GSM8K match means a gap of at most 2 percentage points (pp).

### Does GRPO forget less at matched math accuracy?

**Inconclusive.** The locked checkpoints tied at **121/256** on the development panel. On the official test, GRPO led by **6.52 pp**, beyond the 2 pp tolerance. Both checkpoints forgot **0.39 pp** (paired retention gap **0.00 pp**, 95% CI **−1.82 to +1.82 pp**).

| Model | Official GSM8K | Forgetting (pp) |
| --- | ---: | ---: |
| Untuned Qwen | 425/1,319 (32.22%) | 0.00 |
| Gold SFT, step 12 | 434/1,319 (32.90%) | +0.39 |
| GRPO, step 8 | 520/1,319 (39.42%) | +0.39 |

[Held-out score summary](results/held-out-clean.json)

### Does SFT on the model's own correct answers forget like SFT or like RL?

**Closer to GRPO in the observed scores. (Still largely Inconclusive though)** All three arms trained on the same 152 prompts with verified correct answers from untuned Qwen. Self-answer SFT missed the GSM8K match with both controls, leaving the matched comparison inconclusive.

| Training method | GSM8K correct | Forgetting (pp) |
| --- | ---: | ---: |
| Gold SFT | 103/256 | +4.17 |
| GRPO | 128/256 | −1.04 |
| Self-answer SFT | 121/256 | −2.08 |

### Which method holds up better when you add noise to the labels or rewards?

**No clear winner.** SFT had the better GSM8K point estimate at 10% noise. Both methods dropped by the same amount at 25%, and both paired intervals span zero.

| Noise rate | SFT clean → noisy | GRPO clean → noisy | SFT advantage in noise effect (pp, paired 95% CI) |
| --- | ---: | ---: | ---: |
| 10% | 29/64 → 30/64 | 33/64 → 29/64 | +7.81 [−3.13, +18.75] |
| 25% | 29/64 → 27/64 | 33/64 → 31/64 | 0.00 [−10.94, +10.94] |

The table uses the same 12-step budget. Both 10% arms forgot **1.04 pp** more than their clean controls in the saved retention comparisons. Only the 10% SFT pair had a verified match on 256 math items. SFT used wrong targets and GRPO used flipped rewards, so the doses perturbed different signals.

### How much general data do you need to mix into SFT before it forgets as little as RL?

**The minimum is unknown.** All saved replay checkpoints missed both criteria against clean GRPO (131/256). We required a math gap of at most 2 pp and a one-sided 95% upper bound of at most +1 pp on excess forgetting.

| Target share of general-data tokens | GSM8K correct | Excess forgetting vs. GRPO (pp) | 95% upper bound (pp) |
| --- | ---: | ---: | ---: |
| 10% | 118/256 | −2.08 | +2.08 |
| 25% | 111/256 | +3.13 | +8.33 |
| 50% | 103/256 | +3.13 | +8.33 |

The early checkpoint from the 10% arm had seen **17.84%** general-data tokens. The final checkpoint reached **10%** and was scored on the 64-item screen only.

[Development scorecard](https://github.com/dangjacob101/RL-s-Razor-Main-Result-Scaled-Down/blob/0dca7960bc3e0b77de22d9daf34960c53e5b9ff1/results/scorecard.csv) · [Checkpoint metrics](https://github.com/dangjacob101/RL-s-Razor-Main-Result-Scaled-Down/blob/0dca7960bc3e0b77de22d9daf34960c53e5b9ff1/results/pilots.json) · [Item scores](https://github.com/dangjacob101/RL-s-Razor-Main-Result-Scaled-Down/blob/0dca7960bc3e0b77de22d9daf34960c53e5b9ff1/results/item-scores.csv)

## Hypothetical next steps

1. **Find overlapping math accuracies.** Keep Qwen2.5-0.5B-Instruct and the same GSM8K training prompts. Try SFT learning rates of `3e-6`, `1e-5`, and `2e-5`, saving checkpoints at ¼, ½, and 1 epoch. Try GRPO at `1e-6` and `3e-6` with 8 completions per prompt. Keep a 4-completion reference at `1e-6` and try 16 if groups rarely contain both correct and incorrect answers. Save early GRPO checkpoints and screen through ¼ pass over the prompts. Extend promising runs if needed to find overlap.
2. **Confirm the clean comparison.** Use all 512 development questions to lock several pairs above untuned Qwen and within 2 pp of each other. Check the matches on fresh held-out math questions and estimate paired forgetting gaps on larger shared benchmark panels across three training seeds.
3. **Recheck the follow-ups.** Match self-answer SFT to both controls trained on the same prompts. Compare noise-induced math drops at a fixed budget and compare forgetting at matched math accuracy. For replay, verify the actual general-token share at each checkpoint and apply the 1 pp excess-forgetting margin against clean GRPO at matched math accuracy.

## Environment and data

Use Python 3.10 through 3.12. On the GPU host, confirm that PyTorch can see the CUDA device before starting. The runner uses BF16 on a supported GPU and FP32 otherwise.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'

export HF_HOME="$PWD/.cache/huggingface"
export NLTK_DATA="$PWD/.cache/nltk"
.venv/bin/python -m baseline.data --output-dir data/gsm8k
.venv/bin/python -m baseline.evaluate --setup-benchmarks-only --output-dir data/benchmarks
```

The GSM8K manifest records the pinned source revision, split membership, and file checksums. The standard split has 2,000 training, 512 validation, and all 1,319 official test questions. The benchmark manifest records fixed, disjoint development and final panels of HellaSwag, WinoGrande, and IFEval. Model and dataset revisions are defined in the baseline package.

## Run the clean pilot

```sh
.venv/bin/python -m baseline.pilot --run-dir runs/clean-pilot --steps 12 --save-steps 4
```

The runner evaluates the untuned model, trains SFT and GRPO from the same starting revision, and evaluates both final checkpoints on the same development examples. It uses 32 validation questions and 32 items per forgetting benchmark by default. GRPO uses four fresh samples per prompt, correctness-only rewards, and zero explicit KL penalty. GSM8K generation is capped at 512 tokens. The shared grader accepts a final `####` answer or an explicit terminal LaTeX box, which the untuned Qwen often emits. The latest two trainer checkpoints and the final weights are kept for each arm.

Read `runs/clean-pilot/pilot-summary.json` for the combined report. Each method also writes `run.json` with package versions, optimizer steps, runtime, and peak CUDA memory. `trainer_state.json` records training diagnostics, including the GRPO reward and the fraction of groups with zero reward variance. A pilot with no reward variation checks execution but provides no evidence of GRPO learning.

The evaluation directories contain per-item predictions and scores. Accuracy uses a 0–1 scale. Positive forgetting in percentage points means that a benchmark score fell relative to the untuned model. The pilot compares checkpoints at a fixed step budget. The replication comparison requires checkpoints with matched GSM8K validation accuracy before testing on the final panels.

To rerun an individual stage, use `python -m baseline.train --help` or `python -m baseline.evaluate --help` with the project environment. Use a fresh output directory to preserve previous runs.

## Compare accuracy-matched checkpoints

The first full-parameter GRPO pilot at `1e-5` developed repetitive output, and its later groups stopped providing usable reward differences. The clean rerun used `1e-6` for GRPO and `3e-6` for SFT, with the same binary verifier, zero KL coefficient for GRPO, and the same two warmup steps.

```sh
for method in sft grpo; do
  .venv/bin/python -m baseline.train --method "$method" --precision fp32 \
    --data-dir data/gsm8k --output-dir "runs/clean-rerun/$method" \
    --max-steps 12 --warmup-steps 2 --save-steps 4 --checkpoint-limit 3 --log-steps 1
done
.venv/bin/python -m baseline.match_pilot --run-dir runs/clean-rerun \
  --output-dir runs/clean-rerun/comparison
```

The comparison screens the retained checkpoints on 64 GSM8K development items and selects healthy pairs within two percentage points. It scores the selected pair and the untuned model on 128 disjoint development items and the same 32 items per forgetting benchmark. The development results are in `matched-pilot.json`. The held-out evaluation above kept the selected checkpoints fixed.

## Frozen self-answer follow-up

Sample from the pinned untuned Qwen checkpoint and keep the first completed response that passes the common final-answer verifier for each prompt. The manifest records the candidate prompts, accepted prompts, and sampling settings. Gold SFT and GRPO use the accepted prompts from `cohort/gold`. Self-answer SFT uses the same prompts and reference numbers from `cohort/self` with the generated completions as its training targets.

```sh
run=runs/frozen-self-answer
.venv/bin/python -m baseline.self_answers --train-data data/gsm8k/train.jsonl \
  --output-dir "$run/cohort" --prompt-limit 256 --attempts 4 --batch-size 32

for arm in sft grpo self-sft; do
  case "$arm" in
    self-sft) method=sft; split=self ;;
    *) method="$arm"; split=gold ;;
  esac
  .venv/bin/python -m baseline.train --method "$method" --precision fp32 \
    --data-dir "$run/cohort/$split" --output-dir "$run/$arm" \
    --max-steps 12 --warmup-steps 2 --save-steps 3 --checkpoint-limit 4 --log-steps 1
done
.venv/bin/python -m baseline.match_pilot --run-dir "$run" --output-dir "$run/comparison" \
  --arms sft grpo self-sft --validation-offset 320 --batch-size 32
```

The three-arm matcher checks that the ordered prompt/reference fingerprint agrees across runs. It selects checkpoints by GSM8K accuracy alone and reports retention on the shared benchmark panel. The result estimates the effect of replacing gold SFT targets among prompts the untuned model can already solve under the sampling budget.

## Sources

- [RL’s Razor, v1](https://arxiv.org/abs/2509.04259v1)
- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [GSM8K](https://huggingface.co/datasets/openai/gsm8k)
- [LM Evaluation Harness v0.4.11](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.11)
