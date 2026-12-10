# Coursework (April 2026) vs revised (December 2026) methodology

## Evaluation protocol

| Aspect | Coursework | Revised | Why |
|---|---|---|---|
| Data used to choose LR settings | `valid.csv` (60 configurations ranked by macro-F1) | grouped, stratified 5-fold CV on the training split | the reported score must not come from the data used to pick the winner |
| Data used to choose the Flan-T5 size | 100 random `valid.csv` reviews, Prompt 1 only | full dev set (699), every size × prompt × method | a 100-review subset gives a very noisy ranking (one review ≈ 1 point of accuracy) |
| Data used to choose the prompt | `valid.csv` | dev set | unchanged role, but no longer also the reporting set |
| Reported scores | the same `valid.csv` scores used for selection | a 950-review holdout carved from `train.csv`, scored once per system (`final-eval` refuses a second run) | unbiased estimate; single use is enforced in code |
| Official test set | predictions written back into `test.csv`; no labels, never scored | kept unchanged in `legacy/`; not used | no labels are available |
| Duplicates | not checked (34 exact train/valid duplicates; 159 training rows after normalisation) | grouped splitting by normalised text; training rows duplicating dev removed | duplicates inflate held-out scores |
| Empty texts | 3 missing + 5 blank training texts kept as `""` | dropped and counted (8 train, 1 dev) | an empty review has no sentiment to learn |
| Uncertainty | none | bootstrap 95 % CI, exact McNemar, paired bootstrap of the macro-F1 difference | a 950-review holdout has intervals of about ±3 points |
| Per-class reporting | printed classification report | per-class P/R/F1, confusion matrix and balanced accuracy saved as JSON | the minority (negative) class is the hard part |

## Models

| Aspect | Coursework | Revised |
|---|---|---|
| Reference baseline | none | majority class (macro-F1 ≈ 0.44) |
| LR features | word counts or TF-IDF, (1,1) or (1,2)-grams, 50k features | word (1,2) TF-IDF, optionally + `char_wb` (2–5)-grams; sublinear TF; min_df = 2 |
| Class imbalance | not handled | `class_weight="balanced"` is a grid option (chosen by CV) |
| LR grid | 60 configurations | 16 configurations (kept small to limit selection noise) |
| scikit-learn API | `LogisticRegression(C=...)` | `alpha = 1 / C` (identical model; `C` is deprecated in scikit-learn 1.10) |
| LLM input | first 400 characters of the review (affects ~9 % of reviews, cuts mid-word) | token-based truncation of the review only; prompt cue always kept; affects < 0.5 % |
| LLM output | 10 generated tokens; lenient parser (word counts, `pos`/`neg`, keyword lists); anything unrecognised → `positive` | label-likelihood scoring (no parsing needed) or generation with a strict exact-label parser; invalid outputs counted and scored as errors |
| Prompt 4 | described as chain-of-thought | described as a step-by-step instruction; no reasoning can be produced in 10 tokens |
| Numerical precision | default | float32 explicitly (T5 is unstable in float16) |

## Engineering

| Aspect | Coursework | Revised |
|---|---|---|
| Structure | one 471-line `code.py` (shadows the stdlib `code` module, patched via `sys.path`) | `src/amazon_sentiment/` package with a CLI; original kept in `legacy/` |
| Side effects at import | NLTK downloads, model directories created | none (tested); NLTK data via `amazon-sentiment download-nltk` |
| Paths | expected `data/67/test.csv`, but the file sat at the repository root | explicit CLI options with defaults |
| Interfaces | `train_unsup(train_file, ...)` ignored `train_file` | each command reads only what it uses |
| Dependencies | unpinned, included unused `accelerate` | exact pins for CPU (`requirements.txt`), LLM (`requirements-llm.txt`) and development |
| Provenance | printed logs | every result JSON stores the command, seed, UTC time, split-manifest hash and package versions; result files are UTF-8 with `\n` line endings on every OS |
| Tests / CI | none | 65 tests (fake tokenizer/model for the LLM code), ruff, mypy, GitHub Actions on CPU |
