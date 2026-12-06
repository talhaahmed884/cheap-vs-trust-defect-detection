"""MP1, rungs 4-5 (+ rung 2): small CNN from scratch and fine-tuned
MobileNetV3-Small / ResNet-18, on raw / CLAHE / Retinex images.

For each model, variant, fold and seed: hold out a grouped 20% of the training fold
for picking the best epoch, train, predict the test fold. The inner split is the same
for every seed, so seed-to-seed spread is training noise only.

Usage:
  python experiments/mp1_cheap_ladder/run_dl.py                       # everything
  python experiments/mp1_cheap_ladder/run_dl.py --models small_cnn --variants raw --seeds 0
  python experiments/mp1_cheap_ladder/run_dl.py --folds 0 --epochs 2 --tag smoke   # quick test
  python experiments/mp1_cheap_ladder/run_dl.py --split camera                     # other fold scheme
Output: results/mp1[_<split>]/<model>_<variant>[_<tag>]/ (+ weights/ with one .pt per fold/seed)
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from ladder.config import load_config
from ladder.metrics import classification_metrics, write_run
from ladder.models.pretrained import PretrainedClassifier
from ladder.models.small_cnn import SmallCNN
from ladder.splits import SCHEMES, inner_split, load_folds, results_root
from ladder.train import (TrainConfig, latency_ms, load_images, param_count, pick_device, predict_logits,
                          set_seed, size_bytes, train_model)


def build(name: str) -> torch.nn.Module:
    return SmallCNN() if name == "small_cnn" else PretrainedClassifier(name)


def run(name: str, variant: str, seeds: list[int], fold_ids: list[int], cfg: dict,
        epochs: int | None, tag: str, split: str) -> None:
    device = pick_device()
    folds = load_folds(cfg, split)
    size = tuple(cfg["image_size"])
    images = load_images(folds["image_id"].tolist(), variant, size, cfg)
    tc = TrainConfig(**cfg["mp1"]["models"][name])
    if epochs:
        tc.epochs = epochs

    out = results_root(cfg, "mp1", split) / f"{name}_{variant}{'_' + tag if tag else ''}"
    (out / "weights").mkdir(parents=True, exist_ok=True)
    preds, rows = [], []
    for k in fold_ids:
        train_df = folds[folds.fold != k]
        test_df = folds[folds.fold == k]
        fit_df, val_df = inner_split(train_df, val_fraction=0.2, seed=cfg["cv"]["seed"])
        x = {s: images[torch.tensor(d.index.to_list())] for s, d in
             (("fit", fit_df), ("val", val_df), ("test", test_df))}
        for seed in seeds:
            set_seed(seed)
            model, hist = train_model(build(name), x["fit"], fit_df.label.to_numpy(),
                                      x["val"], val_df.label.to_numpy(), tc, device, seed)
            logits = predict_logits(model, x["test"], device)
            pred = (logits > 0).astype(int)
            row = {"fold": k, "seed": seed,
                   **classification_metrics(test_df.label.to_numpy(), pred, logits),
                   "train_time_s": hist["train_time_s"], "best_epoch": hist["best_epoch"],
                   "best_val_loss": hist["best_val_loss"], "device": device.type,
                   "params": param_count(model), "size_bytes": size_bytes(model)}
            row["cpu_latency_ms"] = latency_ms(model, x["test"], torch.device("cpu"))
            if device.type == "cuda":
                row["gpu_latency_ms"] = latency_ms(model, x["test"], device)
            rows.append(row)
            preds.append(pd.DataFrame({"image_id": test_df.image_id, "fold": k, "seed": seed,
                                       "label": test_df.label, "score": logits, "pred": pred}))
            torch.save(model.state_dict(), out / "weights" / f"fold{k}_seed{seed}.pt")
            print(f"  {name}/{variant} fold {k} seed {seed}: acc={row['accuracy']:.3f} f1={row['f1']:.3f} "
                  f"best_epoch={hist['best_epoch']} train={hist['train_time_s']:.0f}s", flush=True)

    write_run(out, pd.concat(preds), rows,
              {"model": name, "variant": variant, "seeds": seeds, "folds": fold_ids, "train": vars(tc),
               "image_size": size, "device": device.type, "tag": tag, "split": split})
    df = pd.DataFrame(rows)
    print(f"{name}/{variant}: acc {df.accuracy.mean():.3f} ± {df.accuracy.std():.3f}, "
          f"f1 {df.f1.mean():.3f} ± {df.f1.std():.3f} -> {out}", flush=True)


def main() -> None:
    cfg = load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(cfg["mp1"]["models"]))
    p.add_argument("--variants", nargs="+", default=["raw", "clahe", "retinex"])
    p.add_argument("--seeds", nargs="+", type=int, default=cfg["seeds"])
    p.add_argument("--folds", nargs="+", type=int, default=list(range(cfg["cv"]["n_folds"])))
    p.add_argument("--epochs", type=int, default=None, help="override epochs (for quick tests)")
    p.add_argument("--split", choices=SCHEMES, default="grouped",
                   help="fold scheme (see ladder/splits.py); non-default ones write to results/mp1_<split>/")
    p.add_argument("--tag", default="", help="suffix for the output folder")
    p.add_argument("--results-dir", default=None, help="write here instead of results_dir from the config")
    args = p.parse_args()
    if args.results_dir:
        cfg["results_dir"] = args.results_dir
    print(f"device: {pick_device()} | split: {args.split}", flush=True)
    for name in args.models:
        for variant in args.variants:
            run(name, variant, args.seeds, args.folds, cfg, args.epochs, args.tag, args.split)


if __name__ == "__main__":
    main()
