"""Summarise MP2 (YOLO) runs, next to the MP1 ladder on the same folds.

Image-level columns are the same as MP1 (see ladder/report.py); YOLO rows add
detection mAP on the test folds. MP1 rows are copied from results/mp1[_<split>]/summary.csv
if it exists, so the table is the whole cost ladder on one set of folds.

Usage: python experiments/mp2_yolo/summarize.py [--split camera | authors]
Output: results/mp2[_<split>]/summary.csv and summary.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from ladder.config import load_config, repo_path
from ladder.metrics import mean_std
from ladder.report import camera_rule, summarise
from ladder.splits import results_root

sys.path.insert(0, str(Path(__file__).parent))
from run_yolo import SPLITS, folds_for, out_dir  # noqa: E402

MAP_COLS = ["map50", "map50_95", "map50_defective"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS, default="grouped")
    p.add_argument("--results-dir", default=None, help="read/write here instead of results_dir from the config")
    args = p.parse_args()
    cfg = load_config()
    if args.results_dir:
        cfg["results_dir"] = args.results_dir

    folds, _ = folds_for(args.split, cfg)
    root = out_dir(args.split, "", cfg)
    if not root.exists():
        raise SystemExit(f"{root} does not exist: run run_yolo.py --split {args.split} first")

    # the camera rule is scored on the folds YOLO is tested on (authors: val.txt only, not train.txt)
    tested = folds[folds.fold == 0] if args.split == "authors" else folds
    table = [summarise("camera rule (no pixels)", "-", *camera_rule(tested), folds)]
    mp1 = None if args.split == "authors" else results_root(cfg, "mp1", args.split) / "summary.csv"
    if mp1 is not None and mp1.exists():
        rows = pd.read_csv(mp1, dtype=str)
        table += rows[rows.model != "camera rule (no pixels)"].to_dict("records")
    for run_dir in sorted(d for d in root.iterdir() if (d / "run.json").exists()):
        info = json.loads((run_dir / "run.json").read_text())
        if info.get("tag"):  # quick tests, not real runs
            continue
        rows = pd.read_csv(run_dir / "folds.csv")
        row = summarise(info["model"], info["variant"], pd.read_csv(run_dir / "predictions.csv"), rows, folds)
        row.update({c: mean_std(rows[c]) for c in MAP_COLS})
        table.append(row)

    df = pd.DataFrame(table).fillna("-")
    df.to_csv(root / "summary.csv", index=False)
    (root / "summary.md").write_text(df.to_markdown(index=False), encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
