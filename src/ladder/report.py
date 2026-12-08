"""Summary rows shared by the MP1 and MP2 summary scripts.

Besides accuracy/F1/AUC and cost, a row reports accuracy on Normal photos split by
camera. 96 of the 120 Normal photos are from the Canon; no Defective photo is. A
model that learned "Canon look -> normal" is right on Canon normals and wrong on
the 24 normals from the other cameras, so a big gap between those two columns is a
sign the model uses the camera, not the defect.

``camera_rule`` is the reference row: predict Normal if the photo is from the
Canon, else Defective. It never looks at pixels.
"""

from __future__ import annotations

import pandas as pd

from .metrics import classification_metrics, mean_std

CANON = "Canon EOS REBEL T5i"


def camera_rule(folds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predictions and per-fold metrics of the camera rule (only folds that are tested)."""
    folds = folds[folds["fold"] >= 0]
    pred = (folds["camera"] != CANON).astype(int)
    preds = folds.assign(seed=0, score=pred, pred=pred)[["image_id", "fold", "seed", "label", "score", "pred"]]
    rows = [{"fold": k, "seed": 0, **classification_metrics(g.label, g.pred, g.score)}
            for k, g in preds.groupby("fold")]
    return preds, pd.DataFrame(rows)


def summarise(name: str, variant: str, preds: pd.DataFrame, rows: pd.DataFrame, folds: pd.DataFrame) -> dict:
    """One table row: image-level metrics (mean ± std over folds x seeds), accuracy by
    camera, and median costs."""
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
