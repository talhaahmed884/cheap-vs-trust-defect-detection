"""Summarise MP3: heatmap-in-box and masking tables for every rung.

Each (fold, seed) model is one run; a run's value is the mean over its test images,
and the table gives mean ± std over runs (std = stability across folds and seeds).

Heatmaps (summary_heatmaps.csv), per model / variant / method:
  defect_energy   share of the heatmap inside the defect boxes, Defective photos
  defect_area     share of the image those boxes cover (= a heatmap spread evenly)
  defect_lift     defect_energy / defect_area (1 = no better than spread evenly)
  defect_hit      heatmap peak inside a defect box (pointing game)
  component_*     the same on Normal photos, against their component boxes
Masking (summary_masking.csv), per model / variant, accuracy on the same images:
  acc_original, acc_sky_masked, acc_components_only (+ change vs original)
  flagged_original / flagged_components_removed: share of Defective photos called
  Defective before / after the labelled components are inpainted away. A model that
  reads the defect should drop towards 0; one that keeps flagging uses something else.
  auc_original / auc_background: AUC on the photos as they are / with every labelled
  component inpainted away (both classes). auc_background = 0.5: the background alone
  says nothing to the model; close to auc_original: it decides from the background.

Usage: python experiments/mp3_trust/summarize.py [--split camera]
Output: results/mp3[_<split>]/summary_heatmaps.csv, summary_masking.csv, summary.md
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
from sklearn.metrics import roc_auc_score

from ladder.config import load_config
from ladder.metrics import mean_std
from ladder.splits import SCHEMES, results_root

METHOD_ORDER = {"gradcam": 0, "eigencam": 1, "occlusion": 2}
MODEL_ORDER = {"svm": 0, "small_cnn": 1, "mobilenet_v3_small": 2, "resnet18": 3, "yolo11n": 4,
               # MP3 controls (run_controls.py), after the ladder
               "resnet18_swap": 5, "resnet18_640": 6, "resnet18_random": 7}


def heat_row(info: dict, method: str, h: pd.DataFrame) -> dict:
    runs = []
    for (k, s), g in h.groupby(["fold", "seed"]):
        d, n = g[g.label == 1], g[g.label == 0]
        runs.append({"defect_energy": d.energy.mean(), "defect_area": d.area.mean(),
                     "defect_lift": d.energy.mean() / d.area.mean(), "defect_hit": d.hit.mean(),
                     "component_energy": n.energy.mean(), "component_area": n.area.mean(),
                     "component_lift": n.energy.mean() / n.area.mean(), "component_hit": n.hit.mean()})
    r = pd.DataFrame(runs)
    out = {"model": info["model"], "variant": info["variant"], "method": method, "runs": len(r)}
    for c in r:
        out[c] = mean_std(r[c], 2 if c.endswith("lift") else 3)
    return out


def mask_row(info: dict, m: pd.DataFrame) -> dict:
    runs = []
    m = m.assign(correct=m.pred == m.label)
    for (k, s), g in m.groupby(["fold", "seed"]):
        c = g.pivot_table(index="image_id", columns="condition", values="correct")
        p = g.pivot_table(index="image_id", columns="condition", values="pred")
        lab = g.drop_duplicates("image_id").set_index("image_id").label
        run = {"acc_original": c["original"].mean()}
        for cond in ("sky_masked", "components_only"):
            same = c[cond].notna()
            run[f"acc_{cond}"] = c.loc[same, cond].mean()
            run[f"change_{cond}"] = c.loc[same, cond].mean() - c.loc[same, "original"].mean()
        d = p[(lab.reindex(p.index) == 1) & p["components_removed"].notna()]
        run["flagged_original"] = d["original"].mean()
        run["flagged_components_removed"] = d["components_removed"].mean()
        for name, cond in (("original", "original"), ("background", "components_removed")):
            s = g[(g.condition == cond) & g.image_id.isin(p.index[p["components_removed"].notna()])]
            run[f"auc_{name}"] = roc_auc_score(s.label, s.score) if s.label.nunique() == 2 else float("nan")
        runs.append(run)
    r = pd.DataFrame(runs)
    return {"model": info["model"], "variant": info["variant"], "runs": len(r),
            **{c: mean_std(r[c]) for c in r}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SCHEMES, default="grouped")
    p.add_argument("--results-dir", default=None, help="read/write here instead of results_dir from the config")
    args = p.parse_args()
    cfg = load_config()
    if args.results_dir:
        cfg["results_dir"] = args.results_dir
    root = results_root(cfg, "mp3", args.split)
    if not root.exists():
        raise SystemExit(f"{root} does not exist: run run_trust.py first")

    heat, mask = [], []
    for f in sorted(root.glob("*/run.json")):
        info = json.loads(f.read_text())
        if info.get("tag"):  # quick tests
            continue
        h = pd.read_csv(f.parent / "heat.csv")
        heat += [heat_row(info, method, g) for method, g in h.groupby("method")]
        mask.append(mask_row(info, pd.read_csv(f.parent / "masking.csv")))
    if not mask:
        raise SystemExit(f"no untagged runs in {root}")

    def order(df: pd.DataFrame) -> pd.DataFrame:
        key = df.model.map(MODEL_ORDER).fillna(9).astype(str) + df.variant
        if "method" in df:
            key += df.method.map(METHOD_ORDER).astype(str)
        return df.assign(_k=key).sort_values("_k").drop(columns="_k")

    heat_df, mask_df = order(pd.DataFrame(heat)), order(pd.DataFrame(mask))
    heat_df.to_csv(root / "summary_heatmaps.csv", index=False)
    mask_df.to_csv(root / "summary_masking.csv", index=False)
    md = ["## Heatmap in the label boxes", "", heat_df.to_markdown(index=False), "",
          "## Masking", "", mask_df.to_markdown(index=False), "",
          "Columns are explained in experiments/mp3_trust/summarize.py."]
    (root / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(heat_df.to_string(index=False))
        print(mask_df.to_string(index=False))


if __name__ == "__main__":
    main()
