"""Grouped, stratified K-fold splits shared by MP1-MP3.

Close-up shots of the same pole must stay in the same fold, otherwise test scores
are inflated. The dataset has no structure ids, so we derive them from EXIF: photos
taken by the same camera less than ``group_gap_seconds`` apart form one group
(a "burst" at one pole). With 60 s this gives 64 groups (largest 17 photos) and no
group mixes Normal and Defective photos.

Three split schemes, each with its own folds file and results folder:

- ``grouped`` (default): bursts stay together, folds balanced by label only.
  data/folds.csv, results/mp1/
- ``camera``: bursts stay together, folds balanced by label *and* camera, so each
  fold gets a similar share of Canon normals and of FinePix/Nikon/Panasonic photos.
  Bursts limit how even this can be (the Canon normals are 8 bursts of 6-17 photos,
  8 of the 12 Nikon defectives are one burst), so it tries ``CAMERA_TRIES`` shuffles
  and keeps the most balanced one; the choice never looks at model results.
  data/folds_camera.csv, results/mp1_camera/
- ``random``: no grouping (every image is its own group), folds balanced by label.
  Burst photos can land in both train and test, so scores are expected to be
  inflated; it exists to measure that leakage. data/folds_random.csv, results/mp1_random/
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SCHEMES = ("grouped", "camera", "random")
DEFAULT_SCHEME = "grouped"
CAMERA_TRIES = 500


def scheme_suffix(scheme: str) -> str:
    """'' for the default scheme, '_<scheme>' otherwise (folds file and results folder)."""
    if scheme not in SCHEMES:
        raise ValueError(f"unknown split scheme {scheme!r}, expected one of {SCHEMES}")
    return "" if scheme == DEFAULT_SCHEME else f"_{scheme}"


def folds_path(cfg: dict, scheme: str = DEFAULT_SCHEME):
    """data/folds.csv for the default scheme, data/folds_<scheme>.csv otherwise."""
    from .config import repo_path
    base = repo_path(cfg["data"]["folds_csv"])
    return base.with_name(f"{base.stem}{scheme_suffix(scheme)}{base.suffix}")


def results_root(cfg: dict, project: str, scheme: str = DEFAULT_SCHEME):
    """results/<project> for the default scheme, results/<project>_<scheme> otherwise."""
    from .config import repo_path
    return repo_path(cfg["results_dir"]) / f"{project}{scheme_suffix(scheme)}"


def _strata(df: pd.DataFrame, scheme: str, n_folds: int) -> pd.Series:
    """What each fold should be balanced on."""
    if scheme != "camera":
        return df["label"].astype(str)
    strata = df["label"].astype(str) + "_" + df["camera"]
    # a label/camera pair with fewer groups than folds cannot be spread over every
    # fold; pool those into one "<label>_other" stratum (e.g. the single Nikon normal)
    n_groups = df.groupby(strata)["group"].nunique()
    rare = strata.map(n_groups) < n_folds
    return strata.where(~rare, df["label"].astype(str) + "_other")


def make_groups(index: pd.DataFrame, gap_seconds: float = 60) -> pd.Series:
    """Integer group id per image (aligned with ``index``)."""
    df = index.sort_values("taken_at")
    gap = df["taken_at"].diff().dt.total_seconds()
    new_group = gap.isna() | (gap > gap_seconds) | (df["camera"] != df["camera"].shift())
    return new_group.cumsum().sub(1).reindex(index.index).rename("group")


def make_folds(index: pd.DataFrame, n_folds: int = 5, seed: int = 42,
               gap_seconds: float = 60, scheme: str = DEFAULT_SCHEME) -> pd.DataFrame:
    """DataFrame with image_id, label, camera, group, fold.

    ``group`` is what the training code keeps together (also for the inner
    validation split and the SVM's inner CV): EXIF bursts, or one image per group
    for the ``random`` scheme.
    """
    scheme_suffix(scheme)  # validates the name
    out = index[["image_id", "label", "camera"]].copy()
    out["group"] = range(len(out)) if scheme == "random" else make_groups(index, gap_seconds)
    strata = _strata(out, scheme, n_folds)
    if scheme != "camera":
        out["fold"] = _assign(out, strata, n_folds, seed)
        return out
    tries = [_assign(out, strata, n_folds, seed + i) for i in range(CAMERA_TRIES)]
    out["fold"] = min(tries, key=lambda f: _imbalance(out, strata, f, n_folds))
    return out


def _assign(df: pd.DataFrame, strata: pd.Series, n_folds: int, seed: int) -> np.ndarray:
    fold = np.full(len(df), -1)
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    with warnings.catch_warnings():  # strata smaller than n_folds are expected (e.g. 1 Nikon normal)
        warnings.simplefilter("ignore", UserWarning)
        for k, (_, test) in enumerate(cv.split(df, strata, df["group"])):
            fold[test] = k
    return fold


def _imbalance(df: pd.DataFrame, strata: pd.Series, fold: np.ndarray, n_folds: int) -> float:
    """How far each fold is from an even share of every label and every label/camera
    pair (sum of squared deviations from count / n_folds). Label balance weighs 5x."""
    def dev(keys: pd.Series) -> float:
        counts = pd.crosstab(fold, keys).reindex(range(n_folds), fill_value=0)
        return float(((counts - counts.sum() / n_folds) ** 2).to_numpy().sum())
    return 5 * dev(df["label"]) + dev(strata)


def load_folds(cfg: dict | None = None, scheme: str = DEFAULT_SCHEME) -> pd.DataFrame:
    from .config import load_config
    cfg = cfg or load_config()
    path = folds_path(cfg, scheme)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run python scripts/make_folds.py --split {scheme}")
    return pd.read_csv(path)


def inner_split(train: pd.DataFrame, val_fraction: float = 0.2, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group-aware, stratified train/validation split inside a training fold
    (used by the deep models for early stopping)."""
    n = max(2, round(1 / val_fraction))
    cv = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    tr, va = next(cv.split(train, train["label"], train["group"]))
    return train.iloc[tr], train.iloc[va]
