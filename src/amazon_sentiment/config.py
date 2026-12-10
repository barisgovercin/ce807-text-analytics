"""Single place for paths, labels, seeds and experiment settings."""

from pathlib import Path

LABELS: tuple[str, str] = ("negative", "positive")
NEGATIVE, POSITIVE = LABELS

SEED = 42

DATA_DIR = Path("data/67")
TRAIN_FILE = DATA_DIR / "train.csv"
DEV_FILE = DATA_DIR / "valid.csv"
SPLITS_DIR = Path("data/splits")
RESULTS_DIR = Path("results")

HOLDOUT_FRACTION = 0.2   # of the original training file, group-aware and stratified
CV_FOLDS = 5             # StratifiedGroupKFold on the training split

LLM_MODELS: tuple[str, ...] = ("google/flan-t5-small", "google/flan-t5-base", "google/flan-t5-large")
MAX_INPUT_TOKENS = 512   # Flan-T5 was trained with 512-token inputs
GENERATION_MAX_NEW_TOKENS = 10
LLM_BATCH_SIZE = 8
BOOTSTRAP_RESAMPLES = 1000
