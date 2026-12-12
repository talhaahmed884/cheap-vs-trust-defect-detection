"""MP3 controls: why is YOLO11n the trustworthy rung?

YOLO differs from the MP1 classifiers in three ways at once: it is trained with box
labels, it is a detector, and it sees 640 px images instead of 336 x 224. These
ResNet-18 runs change one thing each, everything else as in MP1 (same folds,
inner validation split, seeds, augmentation, schedule, raw images):

  resnet18_swap    + the label boxes during training: every training photo keeps its
                   labelled components and gets the background of a random other
                   training photo (its components inpainted away), so the background
                   carries no label information ("Mixed-Rand", Xiao et al. 2021).
                   Test time is an ordinary ResNet-18 on ordinary photos.
  resnet18_640     plain MP1 training at 640 x 427 (YOLO's width, 3:2)
  resnet18_random  untrained (random weights, no ImageNet): the heatmap sanity check
                   of Adebayo et al. 2018 (a heatmap method that scores this model
                   like the trained ones is not showing what was learned)

The boxes are all label boxes of a photo (defective and normal components).
A_F (80) has no label file and is never swapped. Backgrounds come from the
training photos of the same fold only.

A first attempt penalised the input gradient outside the boxes ("right for the right
reasons", Ross et al. 2017). On fold 0 it pushed the training photos' outside share
from 0.70 to 0.26 but left the validation photos' at ~0.75, the same as without
the penalty: it fitted those 190 photos instead of learning a rule, so it was dropped.

Each run is written like an MP1 run, so MP3 (run_trust.py) scores it like any rung.
folds.csv adds val_background_auc: AUC on the validation photos with their labelled
components inpainted away (0.5 = the background alone says nothing to the model), a
check on photos outside the test fold. On fold 0 / 2 (seed 0, ~38 photos) plain
training gave 0.91 / 1.00 and swapping 0.81 / 0.80 at a small accuracy cost; swapping
half the samples was in between. Swapping every sample (Xiao et al.'s setting) is
kept, fixed before the test folds were scored.

Usage:
  python experiments/mp3_trust/run_controls.py                          # all three, 5 folds x 3 seeds
  python experiments/mp3_trust/run_controls.py --controls swap 640
  python experiments/mp3_trust/run_controls.py --folds 0 --seeds 0 --epochs 2 --tag smoke   # quick test
Output: results/mp3_controls[_<split>]/<model>_raw[_<tag>]/ (+ weights/)
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from torchvision.transforms import v2

from sklearn.metrics import roc_auc_score

from ladder.config import load_config
from ladder.data import crop_boxes, load_cached, load_index
from ladder.masking import box_mask, inpaint
from ladder.metrics import classification_metrics, write_run
from ladder.models.pretrained import PretrainedClassifier
from ladder.splits import SCHEMES, inner_split, load_folds, results_root
from ladder.train import (TrainConfig, latency_ms, load_images, param_count, pick_device, predict_logits,
                          set_seed, size_bytes, train_model)

ARCH, VARIANT = "resnet18", "raw"
CONTROLS = {  # name -> (model name in the results, input size (w, h); None = the MP1 size)
    "swap": ("resnet18_swap", None),
    "640": ("resnet18_640", (640, 427)),  # YOLO's 640 px width, 3:2 like every crop
    "random": ("resnet18_random", None),
}


def backgrounds_and_boxes(folds: pd.DataFrame, size: tuple[int, int], cfg: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Per photo: uint8 (3, H, W) with every label box inpainted away (as in MP3's
    components_removed, at the cached 768 x 512 then resized like load_images) and a
    bool (H, W) mask of the boxes (all True without boxes: such a photo keeps its own
    pixels when swapped and is not a background-only photo)."""
    index = load_index(cfg).set_index("image_id", drop=False)
    resize = v2.Resize((size[1], size[0]), antialias=True)
    bgs, inside = [], []
    for image_id in folds.image_id:
        rgb = load_cached(image_id, VARIANT, cfg)
        boxes = [b for _, b in crop_boxes(index.loc[image_id], cfg)]
        bg = inpaint(rgb, box_mask(boxes, rgb.shape[:2])) if boxes else rgb
        bgs.append(resize(torch.from_numpy(np.array(bg)).permute(2, 0, 1)))
        inside.append(box_mask(boxes, (size[1], size[0])) if boxes else np.ones((size[1], size[0]), bool))
    return torch.stack(bgs), torch.from_numpy(np.stack(inside))


def run(control: str, seeds: list[int], fold_ids: list[int], cfg: dict, epochs: int | None,
        tag: str, split: str) -> None:
    device = pick_device()
    name, size = CONTROLS[control]
    size = size or tuple(cfg["image_size"])
    folds = load_folds(cfg, split)
    images = load_images(folds["image_id"].tolist(), VARIANT, size, cfg)
    bgs, inside = backgrounds_and_boxes(folds, size, cfg)
    has_boxes = ~inside.flatten(1).all(1)
    tc = TrainConfig(**cfg["mp1"]["models"][ARCH])
    if epochs:
        tc.epochs = epochs

    out = results_root(cfg, "mp3_controls", split) / f"{name}_{VARIANT}{'_' + tag if tag else ''}"
    (out / "weights").mkdir(parents=True, exist_ok=True)
    preds, rows = [], []
    for k in fold_ids:
        train_df, test_df = folds[folds.fold != k], folds[folds.fold == k]
        fit_df, val_df = inner_split(train_df, val_fraction=0.2, seed=cfg["cv"]["seed"])
        pick = {s: torch.tensor(d.index.to_list()) for s, d in (("fit", fit_df), ("val", val_df), ("test", test_df))}
        x = {s: images[i] for s, i in pick.items()}
        val_bg = pick["val"][has_boxes[pick["val"]]]  # validation photos with boxes, components inpainted away
        val_bg_labels = folds.label.to_numpy()[val_bg.numpy()]
        for seed in seeds:
            set_seed(seed)
            if control == "random":
                model = PretrainedClassifier(ARCH, pretrained=False).to(device)
                hist = {"train_time_s": 0.0, "best_epoch": -1, "best_val_loss": np.nan}
            else:
                swap = (bgs[pick["fit"]], inside[pick["fit"]]) if control == "swap" else None
                model, hist = train_model(PretrainedClassifier(ARCH), x["fit"], fit_df.label.to_numpy(),
                                          x["val"], val_df.label.to_numpy(), tc, device, seed, swap=swap)
            logits = predict_logits(model, x["test"], device)
            pred = (logits > 0).astype(int)
            row = {"fold": k, "seed": seed,
                   **classification_metrics(test_df.label.to_numpy(), pred, logits),
                   "train_time_s": hist["train_time_s"], "best_epoch": hist["best_epoch"],
                   "best_val_loss": hist["best_val_loss"], "device": device.type,
                   "params": param_count(model), "size_bytes": size_bytes(model),
                   "val_background_auc": roc_auc_score(val_bg_labels, predict_logits(model, bgs[val_bg], device))
                   if len(set(val_bg_labels)) == 2 else np.nan}
            row["cpu_latency_ms"] = latency_ms(model, x["test"], torch.device("cpu"))
            if device.type == "cuda":
                row["gpu_latency_ms"] = latency_ms(model, x["test"], device)
            rows.append(row)
            preds.append(pd.DataFrame({"image_id": test_df.image_id, "fold": k, "seed": seed,
                                       "label": test_df.label, "score": logits, "pred": pred}))
            torch.save(model.state_dict(), out / "weights" / f"fold{k}_seed{seed}.pt")
            print(f"  {name} fold {k} seed {seed}: acc={row['accuracy']:.3f} best_epoch={hist['best_epoch']} "
                  f"val_background_auc={row['val_background_auc']:.3f} "
                  f"train={hist['train_time_s']:.0f}s", flush=True)

    write_run(out, pd.concat(preds), rows,
              {"model": name, "arch": ARCH, "variant": VARIANT, "control": control, "seeds": seeds,
               "folds": fold_ids, "train": vars(tc), "image_size": size, "device": device.type,
               "tag": tag, "split": split})
    df = pd.DataFrame(rows)
    print(f"{name}: acc {df.accuracy.mean():.3f} ± {df.accuracy.std():.3f}, validation background-only AUC "
          f"{df.val_background_auc.mean():.3f} -> {out}", flush=True)


def main() -> None:
    cfg = load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--controls", nargs="+", choices=list(CONTROLS), default=list(CONTROLS))
    p.add_argument("--seeds", nargs="+", type=int, default=cfg["seeds"])
    p.add_argument("--folds", nargs="+", type=int, default=list(range(cfg["cv"]["n_folds"])))
    p.add_argument("--epochs", type=int, default=None, help="override epochs (for quick tests)")
    p.add_argument("--split", choices=SCHEMES, default="grouped")
    p.add_argument("--tag", default="", help="suffix for the output folder")
    p.add_argument("--results-dir", default=None, help="write here instead of results_dir from the config")
    args = p.parse_args()
    if args.results_dir:
        cfg["results_dir"] = args.results_dir
    print(f"device: {pick_device()} | split: {args.split}", flush=True)
    for control in args.controls:
        run(control, args.seeds, args.folds, cfg, args.epochs, args.tag, args.split)


if __name__ == "__main__":
    main()
