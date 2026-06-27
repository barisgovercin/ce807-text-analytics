# Text Classification

**Module:** CE807 — Text Analytics
**Student:** Muhammed Baris Govercin
**Registration No:** 2501385

## Overview

A text classification pipeline that compares a classical machine-learning
baseline against a transformer-based model. The classical track uses
`CountVectorizer` / `TF-IDF` features with Logistic Regression; the deep
track fine-tunes a pre-trained transformer (Hugging Face `transformers`)
on the same train/validation/test split.

Text is preprocessed with NLTK (stop-word removal, stemming, lemmatisation)
and models are evaluated with accuracy, macro-F1, and full classification
reports / confusion matrices.

## Setup

```bash
pip install -r requirements.txt
```

## How to run

Data must be present at `data/67/train.csv`, `data/67/valid.csv`, and
`test.csv`, then:

```bash
python code.py
```

Trained models are written to `model/2501385/`.

## Project structure

```
├── code.py                 Preprocessing, feature extraction, training & evaluation
├── data/67/                train.csv, valid.csv
├── test.csv                Held-out test set
├── requirements.txt        Python dependencies
└── report/                 Final report and presentation (PDF)
```
