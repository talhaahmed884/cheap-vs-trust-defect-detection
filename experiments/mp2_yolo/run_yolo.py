"""MP2: YOLO11n as the reference rung, on the same images and folds as MP1.

For each fold and seed: train on the training folds minus a grouped 20% validation
split (best epoch = best validation mAP50-95, as ultralytics does), pick the
image-level threshold on that validation split, then on the test fold record
- detection: mAP@0.5 and mAP@0.5:0.95 (all classes and the defective class),
- image level: accuracy / F1 / AUC, defective if the best class-0 box >= threshold,
- cost: train time, single-thread CPU and GPU latency, parameters, model size.

Usage:
  python experiments/mp2_yolo/run_yolo.py                          # 5 grouped folds x 3 seeds
  python experiments/mp2_yolo/run_yolo.py --split authors          # authors' train.txt / val.txt
  python experiments/mp2_yolo/run_yolo.py --split camera           # other fold schemes, as in MP1
  python experiments/mp2_yolo/run_yolo.py --folds 0 --seeds 0 --epochs 2 --tag smoke   # quick test
Output: results/mp2[_<split>]/yolo11n_<variant>[_<tag>]/ (+ weights/, ultralytics/ training logs)
"""

from __future__ import annotations

import argparse
import gc
import shutil

import numpy as np
import pandas as pd
import torch

from ladder.config import load_config, repo_path
from ladder.data import load_index
from ladder.metrics import classification_metrics, timer, write_run
from ladder.models.yolo import (build_dataset, default_workers, image_scores, latency_ms, pick_threshold,
                                quiet_ultralytics, write_data_yaml)
from ladder.splits import SCHEMES, inner_split, load_folds, results_root
from ladder.train import param_count, size_bytes

SPLITS = (*SCHEMES, "authors")


def folds_for(split: str, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Folds table (image_id, label, camera, group, fold) and notes.

    ``authors``: the dataset's own split as one fold. Test = val.txt (fold 0),
    train = train.txt (fold 1, never tested); A_F (80) is in neither and is left out
    (fold -1). Groups are the EXIF bursts, so the validation split stays grouped.
    """
    if split != "authors":
        return load_folds(cfg, split), {}
    folds = load_folds(cfg, "grouped").drop(columns="fold")
    folds = folds.merge(load_index(cfg)[["image_id", "yolo_split"]], on="image_id")
    folds["fold"] = folds["yolo_split"].map({"val": 0, "train": 1}).fillna(-1).astype(int)
    test, train = folds[folds.fold == 0], folds[folds.fold == 1]
    shared = test["group"].isin(train["group"])
    notes = {"authors_test_images_sharing_a_burst_with_train": int(shared.sum()), "authors_test_images": len(test)}
    print(f"authors' split: {notes['authors_test_images_sharing_a_burst_with_train']}/{len(test)} test images "
          f"come from a burst that also has training images", flush=True)
    return folds.drop(columns="yolo_split"), notes


def out_dir(split: str, name: str, cfg: dict):
    root = repo_path(cfg["results_dir"]) / "mp2_authors" if split == "authors" else results_root(cfg, "mp2", split)
    return root / name


def best_epoch(save_dir) -> tuple[int, int]:
    """(best epoch, epochs run) from ultralytics' results.csv (0-based like MP1)."""
    r = pd.read_csv(save_dir / "results.csv")
    r.columns = r.columns.str.strip()
    return int(r["metrics/mAP50-95(B)"].idxmax()), len(r)


def class_ap(box, cls: int) -> tuple[float, float]:
    idx = list(box.ap_class_index)
    if cls not in idx:
        return float("nan"), float("nan")
    i = idx.index(cls)
    return float(box.ap50[i]), float(box.ap[i])


def run(variant: str, split: str, seeds: list[int], fold_ids: list[int] | None, cfg: dict,
        epochs: int | None, tag: str, workers: int) -> None:
    from ultralytics import YOLO
    quiet_ultralytics()

    mc = cfg["mp2"]
    weights = repo_path(mc["model"])
    weights.parent.mkdir(parents=True, exist_ok=True)
    arch = weights.stem
    device = "0" if torch.cuda.is_available() else "cpu"
    epochs = epochs or mc["epochs"]

    folds, notes = folds_for(split, cfg)
    index = load_index(cfg).set_index("image_id").loc[folds.image_id].reset_index()
    paths = build_dataset(index, variant, cfg)
    fold_ids = fold_ids if fold_ids is not None else sorted(int(k) for k in folds.fold.unique() if k >= 0)
    if split == "authors":
        fold_ids = [0]

    out = out_dir(split, f"{arch}_{variant}{'_' + tag if tag else ''}", cfg)
    (out / "weights").mkdir(parents=True, exist_ok=True)
    preds, rows = [], []
    for k in fold_ids:
        train_df = folds[(folds.fold != k) & (folds.fold >= 0)]
        test_df = folds[folds.fold == k]
        fit_df, val_df = inner_split(train_df, val_fraction=0.2, seed=cfg["cv"]["seed"])
        part = {n: [paths[i] for i in d.image_id] for n, d in (("train", fit_df), ("val", val_df), ("test", test_df))}
        data = write_data_yaml(variant, f"{split}_fold{k}", part)
        for seed in seeds:
            model = YOLO(str(weights))
            with timer() as t:
                model.train(data=str(data), epochs=epochs, patience=mc["patience"], imgsz=mc["imgsz"],
                            batch=mc["batch"], seed=seed, deterministic=True, workers=workers,
                            device=device, project=str(out / "ultralytics"), name=f"fold{k}_seed{seed}",
                            exist_ok=True, plots=False, verbose=False)
                train_time = t()
            save_dir = model.trainer.save_dir
            del model  # free the trainer (and its dataloaders) before evaluating
            gc.collect()
            if device != "cpu":
                torch.cuda.empty_cache()
            best = save_dir / "weights" / "best.pt"
            ep, n_ep = best_epoch(save_dir)

            m = YOLO(str(best))
            det = m.val(data=str(data), split="test", imgsz=mc["imgsz"], batch=mc["batch"], device=device,
                        workers=workers, plots=False, verbose=False, project=str(out / "ultralytics"),
                        name=f"fold{k}_seed{seed}_test", exist_ok=True)
            ap50_d, ap_d = class_ap(det.box, 0)
            thr = pick_threshold(val_df.label.to_numpy(), image_scores(m, part["val"], mc["imgsz"], device))
            score = image_scores(m, part["test"], mc["imgsz"], device)
            pred = (score >= thr).astype(int)

            row = {"fold": k, "seed": seed,
                   **classification_metrics(test_df.label.to_numpy(), pred, score),
                   "threshold": thr,
                   "map50": float(det.box.map50), "map50_95": float(det.box.map),
                   "map50_defective": ap50_d, "map50_95_defective": ap_d,
                   "box_precision": float(det.box.mp), "box_recall": float(det.box.mr),
                   "train_time_s": train_time, "best_epoch": ep, "epochs_run": n_ep, "device": device,
                   "params": param_count(m.model), "size_bytes": size_bytes(m.model)}
            row["cpu_latency_ms"] = latency_ms(best, part["test"], mc["imgsz"], "cpu")
            if device != "cpu":
                row["gpu_latency_ms"] = latency_ms(best, part["test"], mc["imgsz"], device)
            rows.append(row)
            preds.append(pd.DataFrame({"image_id": test_df.image_id, "fold": k, "seed": seed,
                                       "label": test_df.label, "score": score, "pred": pred}))
            shutil.copy2(best, out / "weights" / f"fold{k}_seed{seed}.pt")
            for f in (save_dir / "weights").glob("*.pt"):  # keep results.csv / args.yaml, drop duplicates
                f.unlink()
            print(f"  {arch}/{variant} fold {k} seed {seed}: mAP50={row['map50']:.3f} "
                  f"mAP50-95={row['map50_95']:.3f} acc={row['accuracy']:.3f} f1={row['f1']:.3f} "
                  f"thr={thr:.2f} best_epoch={ep}/{n_ep} train={train_time:.0f}s", flush=True)

    import ultralytics
    write_run(out, pd.concat(preds), rows,
              {"model": arch, "variant": variant, "split": split, "seeds": seeds, "folds": fold_ids,
               "train": {k: mc[k] for k in ("epochs", "patience", "imgsz", "batch", "min_box_visible")}
               | {"epochs": epochs, "workers": workers}, "device": device, "tag": tag,
               "ultralytics": ultralytics.__version__, **notes})
    df = pd.DataFrame(rows)
    print(f"{arch}/{variant} [{split}]: mAP50 {df.map50.mean():.3f}, acc {df.accuracy.mean():.3f} "
          f"± {df.accuracy.std():.3f} -> {out}", flush=True)


def main() -> None:
    cfg = load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=["raw"], help="raw / clahe / retinex")
    p.add_argument("--split", choices=SPLITS, default="grouped",
                   help="fold scheme as in MP1, or 'authors' for the dataset's own train/val split")
    p.add_argument("--seeds", nargs="+", type=int, default=cfg["seeds"])
    p.add_argument("--folds", nargs="+", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None, help="override epochs (for quick tests)")
    p.add_argument("--workers", type=int, default=None,
                   help="data-loading processes (default: mp2.workers from the config, else up to 4)")
    p.add_argument("--tag", default="", help="suffix for the output folder")
    p.add_argument("--results-dir", default=None, help="write here instead of results_dir from the config")
    args = p.parse_args()
    if args.results_dir:
        cfg["results_dir"] = args.results_dir
    workers = args.workers if args.workers is not None else cfg["mp2"].get("workers")
    workers = default_workers() if workers is None else workers
    print(f"device: {'cuda' if torch.cuda.is_available() else 'cpu'} | split: {args.split} | workers: {workers}", flush=True)
    for variant in args.variants:
        run(variant, args.split, args.seeds, args.folds, cfg, args.epochs, args.tag, workers)


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()
