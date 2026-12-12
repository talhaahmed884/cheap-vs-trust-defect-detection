"""Summarise every MP1 run in results/mp1[_<split>]/ into one table.

Columns and the "camera rule" reference row are explained in ladder/report.py.

Usage: python experiments/mp1_cheap_ladder/summarize.py [--split camera] [--project mp3_controls]
Output: results/<project>[_<split>]/summary.csv and summary.md (project mp1 by default;
mp3_controls = the ResNet-18 controls of experiments/mp3_trust/run_controls.py)
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from ladder.config import load_config
from ladder.report import camera_rule, summarise
from ladder.splits import SCHEMES, load_folds, results_root


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SCHEMES, default="grouped")
    p.add_argument("--project", choices=["mp1", "mp3_controls"], default="mp1")
    p.add_argument("--results-dir", default=None, help="write here instead of results_dir from the config")
    args = p.parse_args()
    cfg = load_config()
    if args.results_dir:
        cfg["results_dir"] = args.results_dir
    folds = load_folds(cfg, args.split)  # the camera rule is scored on the same folds as the models
    root = results_root(cfg, args.project, args.split)
    if not root.exists():
        raise SystemExit(f"{root} does not exist: run run_svm.py / run_dl.py with --split {args.split} first")
    table = [summarise("camera rule (no pixels)", "-", *camera_rule(folds), folds)]
    for run_dir in sorted(p for p in root.iterdir() if (p / "run.json").exists()):
        info = json.loads((run_dir / "run.json").read_text())
        if info.get("tag"):  # quick tests, not real runs
            continue
        table.append(summarise(info["model"], info["variant"], pd.read_csv(run_dir / "predictions.csv"),
                               pd.read_csv(run_dir / "folds.csv"), folds))
    df = pd.DataFrame(table)
    df.to_csv(root / "summary.csv", index=False)
    (root / "summary.md").write_text(df.to_markdown(index=False), encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
