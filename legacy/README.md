# Legacy coursework files (April 2026)

Kept unchanged as the record of the CE807 submission.

| File | What it is |
|------|------------|
| `coursework_code.py` | The submitted single-file implementation (originally `code.py`; renamed because a module called `code.py` shadows Python's standard-library `code` module). As submitted, it expects `data/67/test.csv`, but the file was stored at the repository root, so `python code.py` failed at the test stage. |
| `test_predictions_original.csv` | The official, unlabelled test set (1,386 reviews) with the predictions the submitted system wrote back into it (`out_label_LR`, `out_label_Prompt_1..5`). The test labels were never available, so these predictions cannot be scored. |

The revised implementation lives in `src/amazon_sentiment/`. See `docs/methodology.md` for what changed and why.
