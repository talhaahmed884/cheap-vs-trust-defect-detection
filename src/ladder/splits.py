"""Grouped, stratified K-fold splits shared by MP1-MP3.

Close-up shots of the same pole must stay in the same fold, otherwise test scores
are inflated. The dataset has no structure ids, so we derive them from EXIF: photos
taken by the same camera less than ``group_gap_seconds`` apart form one group
(a "burst" at one pole). With 60 s this gives 64 groups (largest 17 photos) and no
group mixes Normal and Defective photos.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def make_groups(index: pd.DataFrame, gap_seconds: float = 60) -> pd.Series:
    """Integer group id per image (aligned with ``index``)."""
    df = index.sort_values("taken_at")
    gap = df["taken_at"].diff().dt.total_seconds()
    new_group = gap.isna() | (gap > gap_seconds) | (df["camera"] != df["camera"].shift())
    return new_group.cumsum().sub(1).reindex(index.index).rename("group")


def make_folds(index: pd.DataFrame, n_folds: int = 5, seed: int = 42,
               gap_seconds: float = 60) -> pd.DataFrame:
    """DataFrame with image_id, label, camera, group, fold."""
    groups = make_groups(index, gap_seconds)
    out = index[["image_id", "label", "camera"]].copy()
    out["group"] = groups
    out["fold"] = -1
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, test) in enumerate(cv.split(out, out["label"], out["group"])):
        out.iloc[test, out.columns.get_loc("fold")] = k
    return out


def load_folds(cfg: dict | None = None) -> pd.DataFrame:
    from .config import load_config, repo_path
    cfg = cfg or load_config()
    return pd.read_csv(repo_path(cfg["data"]["folds_csv"]))


def inner_split(train: pd.DataFrame, val_fraction: float = 0.2, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group-aware, stratified train/validation split inside a training fold
    (used by the deep models for early stopping)."""
    n = max(2, round(1 / val_fraction))
    cv = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    tr, va = next(cv.split(train, train["label"], train["group"]))
    return train.iloc[tr], train.iloc[va]
