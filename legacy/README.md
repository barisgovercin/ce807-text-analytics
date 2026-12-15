# Legacy coursework files (April 2026)

Kept as the record of the CE807 submission. The only edit since submission is cosmetic:
personal identifiers were removed from the script's header and printed output, and its
seed variable was renamed. The seed value is unchanged, so the script behaves as submitted.

| File | What it is |
|------|------------|
| `coursework_code.py` | The submitted single-file implementation (originally `code.py`; renamed because a module called `code.py` shadows Python's standard-library `code` module). As submitted, it expects `data/67/test.csv`, but the file was stored at the repository root, so `python code.py` failed at the test stage. |
| `test_predictions_original.csv` | The official, unlabelled test set (1,386 reviews) with the predictions the submitted system wrote back into it (`out_label_LR`, `out_label_Prompt_1..5`). The test labels were never available, so these predictions cannot be scored. |

The revised implementation lives in `src/amazon_sentiment/`. See `docs/methodology.md` for what changed and why.
