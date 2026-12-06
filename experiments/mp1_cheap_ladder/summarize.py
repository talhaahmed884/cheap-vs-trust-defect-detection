"""Summarise every MP1 run in results/mp1[_<split>]/ into one table.

Besides accuracy/F1/AUC and cost, it reports accuracy on Normal photos split by
camera. 96 of the 120 Normal photos are from the Canon; no Defective photo is. A
model that learned "Canon look -> normal" is right on Canon normals and wrong on
the 24 normals from the other cameras, so a big gap between those two columns is a
sign the model uses the camera, not the defect.

It also adds the "camera rule" reference row: predict Normal if the photo is from
the Canon, else Defective. It never looks at pixels.

Usage: python experiments/mp1_cheap_ladder/summarize.py [--split camera]
Output: results/mp1[_<split>]/summary.csv and summary.md
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from ladder.config import load_config
from ladder.metrics import classification_metrics, mean_std
from ladder.splits import SCHEMES, load_folds, results_root

CANON = "Canon EOS REBEL T5i"


def camera_rule(folds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pred = (folds["camera"] != CANON).astype(int)
    preds = folds.assign(seed=0, score=pred, pred=pred)[["image_id", "fold", "seed", "label", "score", "pred"]]
    rows = [{"fold": k, "seed": 0, **classification_metrics(g.label, g.pred, g.score)}
            for k, g in preds.groupby("fold")]
    return preds, pd.DataFrame(rows)


def summarise(name: str, variant: str, preds: pd.DataFrame, rows: pd.DataFrame, folds: pd.DataFrame) -> dict:
    p = preds.merge(folds[["image_id", "camera"]], on="image_id")
    p["correct"] = p["pred"] == p["label"]
    normal = p[p.label == 0]
    out = {
        "model": name, "variant": variant,
        "runs": len(rows),
        "accuracy": mean_std(rows["accuracy"]),
        "f1": mean_std(rows["f1"]),
        "auc": mean_std(rows["auc"]),
        "normal_acc_canon": f"{normal[normal.camera == CANON].correct.mean():.3f}",
        "normal_acc_other_cams": f"{normal[normal.camera != CANON].correct.mean():.3f}",
        "defective_acc": f"{p[p.label == 1].correct.mean():.3f}",
    }
    for col, fmt in [("train_time_s", "{:.1f}"), ("cpu_latency_ms", "{:.1f}"), ("gpu_latency_ms", "{:.2f}")]:
        out[col] = fmt.format(rows[col].median()) if col in rows else "-"
    out["params"] = f"{int(rows['params'].median()):,}" if "params" in rows else "-"
    out["size_mb"] = f"{rows['size_bytes'].median() / 1e6:.2f}" if "size_bytes" in rows else "-"
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SCHEMES, default="grouped")
    p.add_argument("--results-dir", default=None, help="write here instead of results_dir from the config")
    args = p.parse_args()
    cfg = load_config()
    if args.results_dir:
        cfg["results_dir"] = args.results_dir
    folds = load_folds(cfg, args.split)  # the camera rule is scored on the same folds as the models
    root = results_root(cfg, "mp1", args.split)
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
