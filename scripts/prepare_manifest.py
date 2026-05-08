from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd


def normalize_stem(path: Path) -> str:
    stem = path.stem.lower()
    prefixes = [
        "rgb-pansharpen_",
        "rgb-pan-sharpen_",
        "mul-pansharpen_",
        "mosaic_",
        "geo_",
        "labels_",
        "label_",
    ]
    for prefix in prefixes:
        if stem.startswith(prefix):
            stem = stem[len(prefix) :]
    return stem


def find_label(image_path: Path, labels: list[Path]) -> Path | None:
    image_id = normalize_stem(image_path)
    exact = [label for label in labels if normalize_stem(label) == image_id]
    if exact:
        return exact[0]
    contains = [
        label
        for label in labels
        if image_id in normalize_stem(label) or normalize_stem(label) in image_id
    ]
    return contains[0] if contains else None


def assign_splits(count: int, val_ratio: float, test_ratio: float, seed: int) -> list[str]:
    splits = ["train"] * count
    indices = list(range(count))
    random.Random(seed).shuffle(indices)
    test_count = int(count * test_ratio)
    val_count = int(count * val_ratio)
    for idx in indices[:test_count]:
        splits[idx] = "test"
    for idx in indices[test_count : test_count + val_count]:
        splits[idx] = "val"
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create image_path,label_path,split,dataset manifest for SpaceNet TIF data."
    )
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--label-dir", required=True)
    parser.add_argument("--dataset", default="spacenet")
    parser.add_argument("--output", default="data/manifest.csv")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    image_dir = Path(args.image_dir).resolve()
    label_dir = Path(args.label_dir).resolve()
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    images = sorted([*image_dir.rglob("*.tif"), *image_dir.rglob("*.tiff")])
    labels = sorted(
        [*label_dir.rglob("*.geojson"), *label_dir.rglob("*.json"), *label_dir.rglob("*.csv")]
    )
    if not images:
        raise SystemExit(f"No TIF images found under {image_dir}")
    if not labels:
        raise SystemExit(f"No labels found under {label_dir}")

    records = []
    missing = []
    for image_path in images:
        label_path = find_label(image_path, labels)
        if label_path is None:
            missing.append(image_path)
            continue
        records.append(
            {
                "image_path": str(image_path),
                "label_path": str(label_path),
                "dataset": args.dataset,
            }
        )

    splits = assign_splits(len(records), args.val_ratio, args.test_ratio, args.seed)
    for record, split in zip(records, splits, strict=True):
        record["split"] = split

    df = pd.DataFrame(records, columns=["image_path", "label_path", "split", "dataset"])
    df.to_csv(output, index=False)
    print(f"wrote {len(df)} records to {output}")
    if missing:
        print(f"warning: {len(missing)} images had no matched label")


if __name__ == "__main__":
    main()
