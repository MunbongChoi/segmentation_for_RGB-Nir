from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.features import shapes
from shapely.geometry import shape

from rgbnir_seg.config import load_config
from rgbnir_seg.models import build_model
from rgbnir_seg.utils import ensure_dir, get_device


def read_tif(path: Path, channel_indices: list[int], scale_divisor: float | None) -> tuple[torch.Tensor, dict]:
    with rasterio.open(path) as src:
        image = src.read([idx + 1 for idx in channel_indices]).astype(np.float32)
        profile = src.profile.copy()
    if scale_divisor:
        image = image / float(scale_divisor)
    return torch.from_numpy(image), profile


def prediction_to_geojson(
    prediction: dict[str, torch.Tensor],
    profile: dict,
    score_threshold: float,
    mask_threshold: float,
) -> dict:
    transform = profile["transform"]
    features = []
    scores = prediction["scores"].detach().cpu().numpy()
    masks = prediction["masks"].detach().cpu().numpy()
    labels = prediction["labels"].detach().cpu().numpy()
    for instance_id, (score, mask, label) in enumerate(zip(scores, masks, labels, strict=True), start=1):
        if float(score) < score_threshold:
            continue
        binary = (mask[0] >= mask_threshold).astype(np.uint8)
        if binary.sum() == 0:
            continue
        for geom_mapping, value in shapes(binary, mask=binary.astype(bool), transform=transform):
            if value != 1:
                continue
            geom = shape(geom_mapping)
            if geom.is_empty:
                continue
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "instance_id": instance_id,
                        "score": float(score),
                        "label": int(label),
                    },
                    "geometry": geom_mapping,
                }
            )
    return {"type": "FeatureCollection", "features": features}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="TIF file or directory")
    parser.add_argument("--output-dir", default="runs/predictions")
    args = parser.parse_args()

    config = load_config(args.config)
    device = get_device(str(config.get("device", "auto")))
    model = build_model(config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()

    input_path = Path(args.input)
    if input_path.is_dir():
        tif_paths = sorted([*input_path.rglob("*.tif"), *input_path.rglob("*.tiff")])
    else:
        tif_paths = [input_path]

    output_dir = ensure_dir(args.output_dir)
    data_cfg = config["data"]
    pred_cfg = config.get("predict", {})
    with torch.no_grad():
        for tif_path in tif_paths:
            image, profile = read_tif(
                tif_path,
                list(data_cfg["channel_indices"]),
                data_cfg.get("scale_divisor"),
            )
            prediction = model([image.to(device)])[0]
            geojson = prediction_to_geojson(
                prediction,
                profile,
                float(pred_cfg.get("score_threshold", 0.5)),
                float(pred_cfg.get("mask_threshold", 0.5)),
            )
            out_path = output_dir / f"{tif_path.stem}.geojson"
            out_path.write_text(json.dumps(geojson), encoding="utf-8")
            print(f"{tif_path} -> {out_path} ({len(geojson['features'])} features)")


if __name__ == "__main__":
    main()
