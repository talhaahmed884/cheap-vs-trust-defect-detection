"""Write data/folds.csv (grouped stratified 5-fold). See ladder/splits.py.

Usage: python scripts/make_folds.py
"""

import pandas as pd

from ladder.config import load_config, repo_path
from ladder.data import load_index
from ladder.splits import make_folds


def main() -> None:
    cfg = load_config()
    cv = cfg["cv"]
    folds = make_folds(load_index(cfg), cv["n_folds"], cv["seed"], cv["group_gap_seconds"])
    out = repo_path(cfg["data"]["folds_csv"])
    folds.to_csv(out, index=False)

    mixed = folds.groupby("group")["label"].nunique().gt(1).sum()
    print(f"wrote {out}: {folds['group'].nunique()} groups, {mixed} mixed-class groups")
    print(pd.crosstab(folds["fold"], folds["label"].map({0: "normal", 1: "defective"}), margins=True))
    print(pd.crosstab(folds["fold"], folds["camera"]))


if __name__ == "__main__":
    main()
