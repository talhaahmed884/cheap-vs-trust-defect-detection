"""MP1, rung 1 (+ rung 2): HOG + LBP + HSV -> SVM, on raw / CLAHE / Retinex images.

For each variant and each of the 5 folds: tune the SVM with a grouped inner CV on
the training fold, refit, predict the test fold.

Usage: python experiments/mp1_cheap_ladder/run_svm.py [--variants raw clahe retinex]
Usage: python experiments/mp1_cheap_ladder/run_svm.py [--variants raw clahe] [--split camera]
Output: results/mp1[_<split>]/svm_<variant>/
"""

from __future__ import annotations

import argparse
import pickle

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ladder.config import load_config
from ladder.data import load_cached
from ladder.features import block_slices, extract
from ladder.metrics import classification_metrics, timer, write_run
from ladder.models.classical import build_svm_search, svm_param_count
from ladder.splits import SCHEMES, load_folds, results_root


def _features(image_id: str, variant: str, cfg: dict) -> np.ndarray:
    return extract(load_cached(image_id, variant, cfg))


def latency_ms(model, images: list[np.ndarray]) -> float:
    """Median single-image CPU time: decoded image -> features -> decision."""
    times = []
    for rgb in images:
        with timer() as t:
            model.decision_function(extract(rgb)[None])
        times.append(t() * 1000)
    return float(np.median(times))


def run_variant(variant: str, cfg: dict, split: str) -> None:
    folds = load_folds(cfg, split)
    ids = folds["image_id"].tolist()
    with timer() as t:
        X = np.stack(Parallel(n_jobs=-1)(delayed(_features)(i, variant, cfg) for i in ids))
    feat_s_per_image = t() / len(ids)  # parallel wall time, so a lower bound; latency_ms is the honest number
    y, groups = folds["label"].to_numpy(), folds["group"].to_numpy()
    blocks = block_slices()

    preds, rows = [], []
    for k in sorted(folds["fold"].unique()):
        tr, te = (folds["fold"] != k).to_numpy(), (folds["fold"] == k).to_numpy()
        search = build_svm_search(blocks, seed=cfg["cv"]["seed"])
        with timer() as t:
            search.fit(X[tr], y[tr], groups=groups[tr])
        model = search.best_estimator_
        score = model.decision_function(X[te])
        pred = model.predict(X[te])

        test_images = [load_cached(i, variant, cfg) for i in folds.loc[te, "image_id"][:20]]
        rows.append({
            "fold": k, "seed": 0,
            **classification_metrics(y[te], pred, score),
            "train_time_s": t(),
            "feature_time_s_per_image": feat_s_per_image,
            "cpu_latency_ms": latency_ms(model, test_images),
            "params": svm_param_count(model),
            "size_bytes": len(pickle.dumps(model)),
            "best_params": search.best_params_,
            "n_support_vectors": int(model.named_steps["svm"].n_support_.sum()),
        })
        preds.append(pd.DataFrame({"image_id": folds.loc[te, "image_id"], "fold": k, "seed": 0,
                                   "label": y[te], "score": score, "pred": pred}))
        print(f"  {variant} fold {k}: acc={rows[-1]['accuracy']:.3f} f1={rows[-1]['f1']:.3f} "
              f"{search.best_params_}")

    out = results_root(cfg, "mp1", split) / f"svm_{variant}"
    write_run(out, pd.concat(preds), rows,
              {"model": "svm", "variant": variant, "split": split, "features": {k: (v.start, v.stop) for k, v in blocks.items()}})
    df = pd.DataFrame(rows)
    print(f"{variant}: acc {df.accuracy.mean():.3f} ± {df.accuracy.std():.3f}, "
          f"f1 {df.f1.mean():.3f} ± {df.f1.std():.3f} -> {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=["raw", "clahe", "retinex"])
    p.add_argument("--split", choices=SCHEMES, default="grouped",
                   help="fold scheme (see ladder/splits.py); non-default ones write to results/mp1_<split>/")
    p.add_argument("--results-dir", default=None, help="write here instead of results_dir from the config")
    args = p.parse_args()
    cfg = load_config()
    if args.results_dir:
        cfg["results_dir"] = args.results_dir
    for v in args.variants:
        run_variant(v, cfg, args.split)


if __name__ == "__main__":
    main()
