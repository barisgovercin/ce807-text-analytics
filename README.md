# Sentiment Classification — Discriminative LR vs. LLM Prompting

**Module:** CE807 — Text Analytics
**Student:** Muhammed Baris Govercin
**Registration No:** 2501385

## Overview

Binary sentiment classification (positive / negative) on Amazon product
reviews (Dataset 67), comparing two fundamentally different approaches:

1. **Discriminative** — a Logistic Regression classifier trained on
   Bag-of-Words / TF-IDF features, with a 60-configuration grid search over
   preprocessing and hyperparameters.
2. **Unsupervised** — zero/few-shot prompting of an instruction-tuned LLM
   (Google **Flan-T5**) with **no task-specific training at all**.

The dataset is imbalanced (~80% positive), so **macro-F1** is the primary
metric rather than accuracy.

## Dataset

| Split | Size | % Positive | % Negative |
|-------|------|-----------|-----------|
| Train | 4,914 | 79.6 | 20.4 |
| Valid | 700 | 79.7 | 20.3 |
| Test  | 1,386 | hidden | hidden |

## Approach 1 — Logistic Regression (discriminative)

Grid search over **60 configurations**:

- **Preprocessing:** raw / basic / stop-word removal / Porter stemming / WordNet lemmatization
- **Vectoriser:** CountVectorizer (BoW) or TF-IDF, max 50,000 features
- **N-grams:** unigrams `(1,1)` or bigrams `(1,2)`
- **Regularisation:** `C ∈ {0.1, 1.0, 10.0}`

**Best configuration:** raw text + TF-IDF + bigrams + `C=10.0`

| Metric | Validation |
|--------|-----------|
| Macro F1 | **0.8285** |
| Accuracy | 0.9000 |

> Counter-intuitively, **aggressive preprocessing hurt performance** — every
> config with stop-word removal / stemming / lemmatization scored lower.
> Keeping sentiment-bearing phrases intact (e.g. *doesn't work*, *not good*)
> with TF-IDF + bigrams beat every reduced-vocabulary variant.

## Approach 2 — Flan-T5 Prompting (unsupervised)

Model selection across Flan-T5 **small / base / large** on a 100-sample
validation subset → **Flan-T5-Large** won (macro F1 0.9646). Five prompt
strategies were then evaluated on the full validation set:

| Prompt | Strategy | Macro F1 | Accuracy |
|--------|----------|---------|---------|
| Prompt 1 | Zero-shot | 0.9311 | 0.9543 |
| Prompt 2 | Contextual (role) | 0.9291 | 0.9529 |
| **Prompt 3** | **Few-shot** | **0.9331** | **0.9557** |
| Prompt 4 | Chain-of-thought | 0.9291 | 0.9529 |
| Prompt 5 | Structured | 0.9291 | 0.9529 |

Generated text is post-processed by matching against the `positive` /
`negative` label vocabulary. Inference runs batched on GPU (batch size 8).

## Key Result

| Model | Macro F1 | Accuracy |
|-------|---------|---------|
| Logistic Regression (best of 60) | 0.8285 | 0.9000 |
| Flan-T5-Large, few-shot | **0.9331** | **0.9557** |

The prompted LLM beats the tuned discriminative baseline by **~10.5 macro-F1
points without seeing a single labelled training example** — a practical
alternative when task-specific labelled data is scarce. The main remaining
LR weakness is negative-class recall (0.63), driven by the 80/20 imbalance.

## Setup & Run

```bash
pip install -r requirements.txt
```

Data must be at `data/67/train.csv`, `data/67/valid.csv`, and `test.csv`, then:

```bash
python code.py
```

This runs `train_dis` / `test_dis` (LR) and `train_unsup` / `test_unsup`
(Flan-T5), writing prediction columns (`out_label_LR`,
`out_label_Prompt_1..5`) back to the test CSV and saving models under
`model/2501385/`.

## Structure

```
├── code.py        LR grid search + Flan-T5 prompting, train/test for both
├── data/67/       train.csv, valid.csv
├── test.csv       Held-out test set (labels hidden)
├── requirements.txt
└── report/        Full report and presentation (PDF)
```
