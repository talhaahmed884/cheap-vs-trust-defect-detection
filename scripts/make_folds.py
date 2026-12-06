"""Write the 5-fold split files. See ladder/splits.py for the schemes.

Usage:
  python scripts/make_folds.py                   # grouped (default) -> data/folds.csv
  python scripts/make_folds.py --split camera    # -> data/folds_camera.csv
  python scripts/make_folds.py --split all       # all three
"""

import argparse

import pandas as pd

from ladder.config import load_config
from ladder.data import load_index
from ladder.splits import DEFAULT_SCHEME, SCHEMES, folds_path, make_folds


def write(scheme: str, cfg: dict) -> None:
    cv = cfg["cv"]
    folds = make_folds(load_index(cfg), cv["n_folds"], cv["seed"], cv["group_gap_seconds"], scheme)
    out = folds_path(cfg, scheme)
    folds.to_csv(out, index=False)

    mixed = folds.groupby("group")["label"].nunique().gt(1).sum()
    print(f"\n[{scheme}] wrote {out}: {folds['group'].nunique()} groups, {mixed} mixed-class groups")
    print(pd.crosstab(folds["fold"], folds["label"].map({0: "normal", 1: "defective"}), margins=True))
    print(pd.crosstab(folds["fold"], [folds["label"].map({0: "N", 1: "D"}), folds["camera"].str.split().str[0]]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=[*SCHEMES, "all"], default=DEFAULT_SCHEME)
    args = p.parse_args()
    cfg = load_config()
    for scheme in SCHEMES if args.split == "all" else [args.split]:
        write(scheme, cfg)


if __name__ == "__main__":
    main()
