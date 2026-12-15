# Amazon Review Sentiment: TF-IDF + Logistic Regression vs Flan-T5 Prompting

[![tests](https://github.com/barisgovercin/ce807-text-analytics/actions/workflows/tests.yml/badge.svg)](https://github.com/barisgovercin/ce807-text-analytics/actions/workflows/tests.yml)

**Module:** CE807 Text Analytics, University of Essex (coursework submitted April 2026)
**Author:** Muhammed Baris Govercin
**Revised:** December 2026. The evaluation protocol and code were rebuilt; see [What changed](#what-changed-in-the-december-2026-revision).

Binary sentiment classification (positive / negative) of Amazon product reviews
(module dataset 67, about 80 % positive). The project compares two approaches:

1. **Supervised:** TF-IDF features with Logistic Regression.
2. **Prompted LLM:** instruction-tuned Flan-T5 (small / base / large) with no fine-tuning.

Macro-F1 is the primary metric because of the class imbalance.

## Results

Numbers come from three different protocols and **should not be compared across sections**.

### A. Reported in the original coursework (April 2026)

The same file, `valid.csv`, was used both to choose the configuration and to report its
score. The figures are therefore optimistic.

| System | Selection | valid.csv macro-F1 | Accuracy |
|---|---|---|---|
| LR, best of 60 configurations | best on valid.csv | 0.8285 | 0.9000 |
| Flan-T5-large, Prompt 3 (three-shot) | model chosen on 100 valid reviews, prompt chosen on valid.csv | 0.9331 | 0.9557 |

The Flan-T5 runs used a Colab T4 GPU. The coursework's output parser mapped
unrecognised outputs to `positive`.

### B. Independently reproduced: coursework protocol, pinned environment

`amazon-sentiment reproduce-original` reruns the 60-configuration LR grid exactly as the
coursework did, and `amazon-sentiment reproduce-original-llm` does the same for Flan-T5
([`results/original_protocol/`](results/original_protocol)). As in section A, selection and
reporting share `valid.csv`, so these scores are optimistic.

| System | valid.csv macro-F1 | Accuracy | Note |
|---|---|---|---|
| LR, best of 60: basic cleaning + TF-IDF (1,2)-grams, C = 10 | **0.8274** | 0.9000 | The report states 0.8285 and a tie between *raw* and *basic* cleaning. Here *raw* scores 0.8182, so the tie is not reproduced. See the note on feature ties below. |
| Flan-T5-large, Prompt 3 (coursework protocol: size chosen on 100 reviews, 400-character cut, lenient parser) | **0.9331** | 0.9557 | Matches the report (0.9331 / 0.9557). See [GPU experiments](#gpu-experiments). |

Flan-T5 in detail; every reproduced score equals the reported one to four decimal places:

| Step | Candidate | Reproduced macro-F1 | Reported macro-F1 |
|---|---|---|---|
| Model size (Prompt 1, 100 reviews) | small | 0.8667 | 0.8667 |
| | base | 0.8567 | 0.8567 |
| | **large** | 0.9646 | 0.9646 |
| Prompt (large, all 700 rows of `valid.csv`) | Prompt 1 | 0.9311 | 0.9311 |
| | Prompt 2 | 0.9291 | 0.9291 |
| | **Prompt 3** | 0.9331 | 0.9331 |
| | Prompt 4 | 0.9291 | 0.9291 |
| | Prompt 5 | 0.9291 | 0.9291 |

**Note on feature ties (LR).** The 0.8274 above was obtained on macOS (arm64). The same
package versions on Windows (x86-64) give 0.8285, the reported figure, for the same
configuration; *raw* scores 0.8266 there, so the tie is still not reproduced. All 23 grid
scores that differ between the two machines use (1,2)-grams. The likely cause is the
50,000-feature limit: many terms are tied at the cut-off frequency, and scikit-learn's
choice among them depends on an unstable sort. Breaking the ties at random ten times moved
the score of the selected configuration between 0.8178 and 0.8296. The revised LR has no
such limit, and its cross-validation and dev scores are identical on both machines. The
Windows and random-tie figures come from one-off checks whose outputs are not in `results/`.

### C. Revised protocol: grouped holdout, each system scored once

The holdout has 950 reviews (200 negative, 750 positive). It was carved from `train.csv` and
shares no review text with the training or development data. Every configuration choice was
made before the holdout was used ([`results/final/`](results/final)).

| System | How it was chosen | Holdout macro-F1 (95 % CI) | Accuracy | Negative-class recall | Negative-class F1 |
|---|---|---|---|---|---|
| Majority class | n/a | 0.4412 (0.433–0.449) | 0.7895 | 0.000 | 0.000 |
| Coursework configuration (basic + TF-IDF (1,2), C = 10), refitted on the training split | as chosen by the coursework | 0.7866 (0.749–0.819) | 0.8789 | 0.525 | 0.646 |
| **Revised LR**: word (1,2) + char (2–5) TF-IDF, C = 10, balanced class weights | grouped 5-fold CV on the training split (CV macro-F1 0.819 ± 0.008) | **0.8340** (0.805–0.863) | 0.8884 | 0.750 | 0.739 |
| **Flan-T5-large**, Prompt 3 (three-shot), label scoring; no fine-tuning | dev macro-F1 (0.9311), best of 30 size × prompt × method candidates | **0.9203** (0.898–0.940) | 0.9453 | 0.915 | 0.876 |

- **Revised LR vs coursework configuration:** the macro-F1 difference is +0.047 (paired
  bootstrap 95 % CI +0.016 to +0.076). An exact McNemar test on per-review correctness is
  not significant (p = 0.37; 45 vs 36 discordant reviews). The gain comes from negative-class
  recall (0.525 → 0.750), paid for with some positive-class recall (0.973 → 0.925). Overall
  accuracy hardly changes.
- **Flan-T5 vs revised LR:** the macro-F1 difference is +0.086 (paired bootstrap 95 % CI
  +0.057 to +0.114). An exact McNemar test on per-review correctness is significant
  (p = 2.7 × 10⁻⁸; 75 vs 21 discordant reviews). Flan-T5 has higher recall on both classes
  (negative 0.750 → 0.915, positive 0.925 → 0.953). Flan-T5's instruction tuning included
  Amazon review sentiment tasks (see [Limitations](#limitations)), so this is not a
  comparison with a model that has never seen the task.
- **Flan-T5 dev selection:** the choice of prompt is not conclusive. With the large model the
  five prompts score between 0.9271 and 0.9311, and Prompt 3 classifies one more dev review
  correctly than Prompts 1 and 5. Label scoring and generation gave identical predictions in
  all 15 size × prompt combinations, with no invalid outputs; the tie-break rule picks label
  scoring ([`results/llm/dev_scores.csv`](results/llm/dev_scores.csv)).
- **LR development-set scores** were checks only and were not used to choose the revised LR
  configuration: majority 0.4435, coursework configuration 0.8101, revised LR 0.8390. The
  coursework configuration was originally chosen on this same file, so its dev score is
  optimistic.
- The bootstrap intervals are about ±3 points wide. Differences smaller than that are not
  conclusive with a 950-review holdout.

## Data

| File | Rows | Labels | Notes |
|---|---|---|---|
| `data/67/train.csv` | 4,914 | 3,912 positive / 1,002 negative | 3 missing and 5 blank texts |
| `data/67/valid.csv` | 700 | 558 / 142 | 1 blank text |
| `legacy/test_predictions_original.csv` | 1,386 | **no labels** | official test set with the coursework's predictions; it cannot be scored |

Checks done for the revision (text compared after lower-casing, removing HTML tags and
collapsing whitespace):

- 159 training rows repeat a review that also appears in `valid.csv`. Most are short,
  generic texts such as "great product".
- 60 further texts occur more than once within the training file.

### Splits (`amazon-sentiment make-splits`, seed 42)

| Split | Source | Rows | Negative / positive | Used for |
|---|---|---|---|---|
| train | `train.csv` minus holdout and minus rows duplicating dev | 3,797 | 799 / 2,998 | fitting; LR cross-validation |
| dev | `valid.csv` (blank row dropped) | 699 | 142 / 557 | LLM size / prompt / method selection; LR sanity check |
| holdout | first fold of `StratifiedGroupKFold(5)` on `train.csv`; groups = normalised text | 950 | 200 / 750 | one final evaluation per system |

[`data/splits/manifest.json`](data/splits/manifest.json) stores the row assignments and the
SHA-256 of both source files. Every command refuses to run if a source file has changed.
`.gitattributes` keeps the CSVs and the manifest byte-identical across operating systems.

## Method

- **Coursework grid (reproduction only):** five cleaning variants (raw, basic, stop words,
  stemming, lemmatisation) × count / TF-IDF × (1,1) / (1,2)-grams × C ∈ {0.1, 1, 10}, with
  up to 50,000 features.
- **Revised LR grid (16 configurations):** word (1,2)-gram TF-IDF, optionally plus `char_wb`
  (2–5)-grams (sublinear TF, min_df = 2). Each is combined with C ∈ {0.1, 1, 10, 100} and with
  or without balanced class weights. The configuration is selected by
  `StratifiedGroupKFold(5)` macro-F1 on the training split, so duplicate reviews never sit
  on both sides of a fold. The grid is kept small on purpose to avoid over-tuning.
- **Flan-T5:** the five coursework prompts are kept verbatim
  ([`llm.py`](src/amazon_sentiment/llm.py)). Two inference methods are compared on dev:
  - *label scoring* (recommended): the label whose token has the higher log-probability at
    the first decoder step wins. Both labels are single tokens in the T5 vocabulary
    (`positive` = 1465, `negative` = 2841). Every review gets a valid label.
  - *generation*: greedy decoding with `max_new_tokens = 10`, as in the coursework, followed
    by a strict parser. An output counts only if, after trimming quotes and punctuation and
    lower-casing, it is exactly `positive` or `negative`. Any other output is recorded as
    `invalid`, counted and scored as an error. There is no fallback class.
- **Truncation:** reviews are cut by tokens, and only the review is cut, so the instruction
  and the closing cue (`Sentiment:`, `Label:`) always fit within Flan-T5's 512-token input.
  This affects 3 of the 699 dev reviews and 4 of the 950 holdout reviews. The coursework's
  400-character cut affected 64 dev and 93 holdout reviews.
- **Prompt 4** asks for step-by-step analysis. With a 10-token output limit, or with label
  scoring, the model cannot write out any reasoning. It is therefore an instruction variant,
  not chain-of-thought prompting.
- **Metrics:** macro-F1 (primary), accuracy, balanced accuracy, per-class precision, recall
  and F1, and the confusion matrix. Also reported: a percentile bootstrap 95 % CI (1,000
  resamples), an exact McNemar test and a paired bootstrap of the macro-F1 difference.

## Quick start (CPU)

```bash
git clone https://github.com/barisgovercin/ce807-text-analytics.git
cd ce807-text-analytics
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e . --no-deps
amazon-sentiment download-nltk          # stop words + WordNet, once

amazon-sentiment make-splits            # rewrites data/splits (identical for seed 42)
amazon-sentiment reproduce-original     # ~30 s
amazon-sentiment baselines --n-jobs 4   # ~25 s
amazon-sentiment final-eval --system majority
amazon-sentiment final-eval --system coursework_lr
amazon-sentiment final-eval --system revised_lr
amazon-sentiment compare
```

`final-eval` refuses to overwrite an existing result. This makes "scored once" a property of
the code rather than a convention. To rerun the evaluation from scratch, delete
`results/final/` first. Timings were measured on an Apple M4 Pro CPU.

## GPU experiments

The Flan-T5 runs were done on 15 December 2026 on Windows 11 with an NVIDIA GeForce RTX 5080
(16 GB), driver 621.47, Python 3.12.10 and `torch 2.11.0+cu128`, in float32 with the default
batch size of 8.

| Command | Runtime |
|---|---|
| `reproduce-original-llm --device cuda` | 123 s, including model downloads |
| `llm-select --device cuda` (30 runs) | about 2 min 20 s in total; 1.4–9.0 s of inference per run |
| `final-eval --system flan_t5 --device cuda` (run once) | 11 s of inference, 19 s in total |

The Flan-T5 result files and `results/final/comparison.json` record a different
`split_manifest_sha256` (`6408316c…`) from the LR files (`6833c5dc…`). The splits are the same:
Git had checked out `manifest.json` with Windows line endings, which changes its hash but not
its content. `.gitattributes` now prevents this conversion, and a test checks it.

To repeat the runs on a CUDA machine:

```bash
# Linux / Colab: the PyPI torch wheel includes CUDA.
# Windows: install the CUDA build first, e.g.
#   pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
#   (choose the CUDA variant on pytorch.org that matches `nvidia-smi`)
pip install -r requirements-llm.txt -r requirements-dev.txt && pip install -e . --no-deps
RUN_LLM_SMOKE=1 LLM_DEVICE=cuda pytest tests/test_llm_smoke.py   # optional set-up check

amazon-sentiment reproduce-original-llm --device cuda   # section B: coursework Flan-T5 protocol
amazon-sentiment llm-select --device cuda               # 3 sizes x 5 prompts x 2 methods on the 699 dev reviews
amazon-sentiment final-eval --system flan_t5 --device cuda
amazon-sentiment compare                                # adds Flan-T5 to the holdout comparison
```

On Windows PowerShell, set the environment variables with `$env:RUN_LLM_SMOKE="1"` and
`$env:LLM_DEVICE="cuda"`.

- `reproduce-original-llm` repeats the coursework's Flan-T5 protocol exactly: it draws the
  same 100-review subset, cuts reviews to 400 characters and uses the lenient parser. Its
  output goes to `results/original_protocol/llm_*`.
- `llm-select` writes `results/llm/dev_scores.csv`, the per-run predictions and raw outputs
  (`results/llm/dev_runs/`) and `results/llm/selection.json`.
- `final-eval --system flan_t5` uses only that selection. A run with `--limit` is treated as a
  smoke test: it writes to `outputs/` and cannot be used for the final evaluation.

## Repository layout

```
src/amazon_sentiment/   data.py · preprocessing.py · baselines.py · evaluation.py · llm.py · cli.py · config.py · io_utils.py
tests/                  unit tests and end-to-end CLI tests (fake LLM); optional real-model smoke test
data/67/                train.csv, valid.csv (as supplied by the module)
data/splits/            split assignments + manifest (SHA-256 of the source files)
results/                original_protocol/ · baselines/ · final/ (JSON/CSV, each with command, seed and package versions)
legacy/                 the submitted coursework script and its test-set predictions
report/                 coursework report and presentation (PDF)
docs/methodology.md     coursework vs revised protocol, item by item
```

## Tests

```bash
pytest --cov                    # 64 passed, 2 skipped (real-model smoke tests), 93 % line coverage
ruff check . && mypy src/amazon_sentiment --ignore-missing-imports
```

CI (GitHub Actions, CPU only, without torch) runs lint, type checks and the tests. In that
environment one more test, which needs torch, is skipped: 63 passed and 3 skipped, with
92 % coverage locally. Warnings about deprecated library APIs are treated as errors.

## Limitations

- **Single split, single seed.** The holdout is 950 reviews from the same product dataset as
  the training data. It measures in-distribution performance, not robustness to new
  products or domains.
- **No official test labels.** The official test set has no labels, so neither the coursework
  nor this revision reports a test-set score.
- **Exact duplicates only.** Duplicate detection matches exact texts after normalisation;
  near-duplicates are not grouped.
- **Dev set used twice.** The dev set (`valid.csv`) already informed the coursework's choices,
  and the revision uses it again to select the LLM configuration. Only holdout numbers are
  unbiased.
- **"Unsupervised" Flan-T5.** No fine-tuning was done here. However, Flan-T5's
  instruction-tuning collection includes public sentiment datasets (for example IMDB, SST-2
  and Yelp). The [published task list](https://github.com/google-research/FLAN/blob/main/flan/v2/flan_collection_info.csv)
  also names Amazon review sentiment tasks (`amazon_polarity` and `amazon_fine_food_reviews`).
  Whether any review in this dataset was among them has not been checked. The claim is
  therefore "no fine-tuning in this project", not "no labelled sentiment data" or "unseen
  task".
- **No threshold tuning.** Label scoring uses the raw first-token log-probabilities.
  Calibration and threshold tuning were deliberately not done, because they would need
  another labelled split.
- **Scope.** English only, binary labels; there is no neutral or mixed class.

## Data and ethics

The reviews were supplied by the CE807 module as dataset 67. Check the module's terms before
reusing them outside this project. Review texts can contain personal details written by
customers, so the data should not be enriched or linked to other sources. Sentiment
classifiers make systematic errors on sarcasm, negation and minority dialects. Their outputs
are suitable for aggregate analysis, not for decisions about individual customers or
sellers.

## What changed in the December 2026 revision

See [`docs/methodology.md`](docs/methodology.md) for the item-by-item comparison. In short:

- Selection and reporting no longer share a dataset. Each system is scored once on a
  grouped holdout.
- Baselines were added: the majority class, and a class-weighted word + character TF-IDF
  model chosen by cross-validation.
- LLM outputs are parsed strictly, with no default class, and label-likelihood scoring is
  offered. Truncation is token-based and keeps the prompt cue.
- The monolithic `code.py` became a tested package with a CLI. Dependencies are pinned,
  nothing is downloaded at import time, and every result file records the command and
  package versions.
- The submitted script is kept in [`legacy/`](legacy), with personal identifiers removed
  and its behaviour unchanged. As submitted, it expected
  `data/67/test.csv` while the file sat at the repository root, and its `train_unsup`
  ignored the `train_file` argument it was given.
