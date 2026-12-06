"""Accuracy/F1, cost bookkeeping and mean +/- std aggregation across folds/seeds.

Every run writes the same three files to its output folder so all rungs of the
ladder can be summarised by one script:

- predictions.csv : image_id, fold, seed, label, score, pred  (test images only)
- folds.csv       : one row of metrics + costs per (fold, seed)
- run.json        : model name, variant, settings
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def classification_metrics(y: np.ndarray, pred: np.ndarray, score: np.ndarray) -> dict:
    """Defective (label 1) is the positive class."""
    return {
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "auc": roc_auc_score(y, score) if len(np.unique(y)) == 2 else np.nan,
    }


@contextmanager
def timer():
    """``with timer() as t: ...`` then ``t()`` gives elapsed seconds."""
    start = time.perf_counter()
    end = None

    def elapsed():
        return (end or time.perf_counter()) - start

    try:
        yield elapsed
    finally:
        end = time.perf_counter()


def write_run(out_dir: Path, predictions: pd.DataFrame, fold_rows: list[dict], info: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out_dir / "folds.csv", index=False)
    (out_dir / "run.json").write_text(json.dumps(info, indent=2, default=str))


def mean_std(values: pd.Series, digits: int = 3) -> str:
    return f"{values.mean():.{digits}f} ± {values.std(ddof=1):.{digits}f}" if len(values) > 1 \
        else f"{values.mean():.{digits}f}"
