"""Write data/index.csv: one row per image with label, size and YOLO split.

Usage: python scripts/build_index.py
"""

from ladder.config import load_config, repo_path
from ladder.data import build_index


def main() -> None:
    cfg = load_config()
    df = build_index(cfg)
    out = repo_path(cfg["data"]["index_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} rows to {out}")
    print(df.groupby(["label", "yolo_split"]).size().unstack(fill_value=0))
    print("images without labels:", df.loc[~df.has_labels, "image_id"].tolist())
    print("EXIF orientations:", df.exif_orientation.value_counts().to_dict())


if __name__ == "__main__":
    main()
