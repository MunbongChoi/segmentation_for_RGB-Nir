from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.features import rasterize
from rasterio.transform import Affine
from shapely import wkt
from shapely.geometry.base import BaseGeometry
from torch.utils.data import Dataset


@dataclass(frozen=True)
class DatasetConfig:
    manifest: Path
    split: str
    channel_indices: tuple[int, ...]
    scale_divisor: float | None
    min_mask_area: int
    all_touched: bool
    csv_geometry_column: str
    horizontal_flip_prob: float = 0.0
    vertical_flip_prob: float = 0.0


def build_dataset_config(config: dict[str, Any], split: str) -> DatasetConfig:
    data_cfg = config["data"]
    augment_cfg = data_cfg.get("augment", {})
    is_train = split == data_cfg.get("train_split", "train")
    return DatasetConfig(
        manifest=Path(data_cfg["manifest"]),
        split=split,
        channel_indices=tuple(data_cfg["channel_indices"]),
        scale_divisor=data_cfg.get("scale_divisor"),
        min_mask_area=int(data_cfg.get("min_mask_area", 1)),
        all_touched=bool(data_cfg.get("all_touched", False)),
        csv_geometry_column=str(data_cfg.get("csv_geometry_column", "auto")),
        horizontal_flip_prob=float(augment_cfg.get("horizontal_flip_prob", 0.0)) if is_train else 0.0,
        vertical_flip_prob=float(augment_cfg.get("vertical_flip_prob", 0.0)) if is_train else 0.0,
    )


class SpaceNetInstanceDataset(Dataset):
    """TIF + vector-label instance dataset for SpaceNet building footprints."""

    def __init__(self, cfg: DatasetConfig):
        self.cfg = cfg
        self.manifest_path = cfg.manifest.resolve()
        self.manifest_dir = self.manifest_path.parent
        df = pd.read_csv(self.manifest_path)
        required = {"image_path", "label_path", "split"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Manifest missing columns: {sorted(missing)}")
        self.records = df[df["split"].astype(str) == cfg.split].reset_index(drop=True)
        if self.records.empty:
            raise ValueError(f"No records found for split={cfg.split!r} in {self.manifest_path}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        record = self.records.iloc[index]
        image_path = self._resolve(record["image_path"])
        label_path = self._resolve(record["label_path"])

        with rasterio.open(image_path) as src:
            image = self._read_image(src)
            masks = self._read_masks(label_path, src)

        target = self._build_target(masks, image_path, index, image.shape[-2:])
        image_tensor = torch.from_numpy(image)
        image_tensor, target = self._apply_flips(image_tensor, target)
        return image_tensor, target

    def _resolve(self, value: str | Path) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        return (self.manifest_dir / path).resolve()

    def _read_image(self, src: rasterio.io.DatasetReader) -> np.ndarray:
        bands = [idx + 1 for idx in self.cfg.channel_indices]
        if min(bands) < 1 or max(bands) > src.count:
            raise ValueError(
                f"{src.name} has {src.count} bands, cannot read zero-based channels "
                f"{list(self.cfg.channel_indices)}"
            )
        image = src.read(bands).astype(np.float32)
        if self.cfg.scale_divisor:
            image = image / float(self.cfg.scale_divisor)
        return image

    def _read_masks(self, label_path: Path, src: rasterio.io.DatasetReader) -> list[np.ndarray]:
        suffix = label_path.suffix.lower()
        if suffix in {".geojson", ".json"}:
            geometries = self._read_geojson(label_path, src)
            transform = src.transform
        elif suffix == ".csv":
            geometries, transform = self._read_csv(label_path, src)
        else:
            raise ValueError(f"Unsupported label format: {label_path}")

        masks: list[np.ndarray] = []
        out_shape = (src.height, src.width)
        for geom in geometries:
            if geom is None or geom.is_empty:
                continue
            if not geom.is_valid:
                geom = geom.buffer(0)
            if geom.is_empty:
                continue
            mask = rasterize(
                [(geom, 1)],
                out_shape=out_shape,
                transform=transform,
                fill=0,
                dtype="uint8",
                all_touched=self.cfg.all_touched,
            )
            if int(mask.sum()) >= self.cfg.min_mask_area:
                masks.append(mask)
        return masks

    def _read_geojson(
        self, label_path: Path, src: rasterio.io.DatasetReader
    ) -> list[BaseGeometry]:
        gdf = gpd.read_file(label_path)
        if gdf.empty:
            return []
        if "ImageId" in gdf.columns:
            image_stem = Path(src.name).stem
            rows = gdf["ImageId"].astype(str).apply(
                lambda image_id: image_id in image_stem or image_stem in image_id
            )
            if rows.any():
                gdf = gdf[rows]
        if gdf.crs and src.crs and gdf.crs != src.crs:
            gdf = gdf.to_crs(src.crs)
        return [geom for geom in gdf.geometry if geom is not None]

    def _read_csv(
        self, label_path: Path, src: rasterio.io.DatasetReader
    ) -> tuple[list[BaseGeometry], Affine]:
        df = pd.read_csv(label_path)
        if "ImageId" in df.columns:
            image_stem = Path(src.name).stem
            rows = df["ImageId"].astype(str).apply(
                lambda image_id: image_id in image_stem or image_stem in image_id
            )
            df = df[rows]

        geometry_column = self.cfg.csv_geometry_column
        if geometry_column == "auto":
            if "PolygonWKT_Pix" in df.columns:
                geometry_column = "PolygonWKT_Pix"
            elif "PolygonWKT_Geo" in df.columns:
                geometry_column = "PolygonWKT_Geo"
            else:
                wkt_columns = [col for col in df.columns if "wkt" in col.lower()]
                if not wkt_columns:
                    raise ValueError(f"No WKT geometry column found in {label_path}")
                geometry_column = wkt_columns[0]

        transform = Affine.identity() if "pix" in geometry_column.lower() else src.transform
        geometries = []
        for value in df[geometry_column].dropna().astype(str):
            if "EMPTY" in value.upper():
                continue
            geometries.append(wkt.loads(value))
        return geometries, transform

    def _build_target(
        self, masks: list[np.ndarray], image_path: Path, index: int, image_shape: tuple[int, int]
    ) -> dict[str, torch.Tensor]:
        boxes = []
        valid_masks = []
        for mask in masks:
            ys, xs = np.where(mask > 0)
            if len(xs) == 0 or len(ys) == 0:
                continue
            x_min, x_max = xs.min(), xs.max()
            y_min, y_max = ys.min(), ys.max()
            if x_max <= x_min or y_max <= y_min:
                continue
            boxes.append([x_min, y_min, x_max, y_max])
            valid_masks.append(mask)

        if valid_masks:
            masks_tensor = torch.as_tensor(np.stack(valid_masks), dtype=torch.uint8)
            boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.ones((len(valid_masks),), dtype=torch.int64)
            area = (boxes_tensor[:, 2] - boxes_tensor[:, 0]) * (
                boxes_tensor[:, 3] - boxes_tensor[:, 1]
            )
            iscrowd = torch.zeros((len(valid_masks),), dtype=torch.int64)
        else:
            height, width = image_shape
            masks_tensor = torch.zeros((0, height, width), dtype=torch.uint8)
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            area = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)

        return {
            "boxes": boxes_tensor,
            "labels": labels,
            "masks": masks_tensor,
            "image_id": torch.tensor([index], dtype=torch.int64),
            "area": area,
            "iscrowd": iscrowd,
            "path": str(image_path),
        }

    def _apply_flips(
        self, image: torch.Tensor, target: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        _, height, width = image.shape
        if self.cfg.horizontal_flip_prob > 0 and torch.rand(()) < self.cfg.horizontal_flip_prob:
            image = torch.flip(image, dims=(-1,))
            target["masks"] = torch.flip(target["masks"], dims=(-1,))
            if target["boxes"].numel():
                x_min = width - target["boxes"][:, 2]
                x_max = width - target["boxes"][:, 0]
                target["boxes"][:, 0] = x_min
                target["boxes"][:, 2] = x_max
        if self.cfg.vertical_flip_prob > 0 and torch.rand(()) < self.cfg.vertical_flip_prob:
            image = torch.flip(image, dims=(-2,))
            target["masks"] = torch.flip(target["masks"], dims=(-2,))
            if target["boxes"].numel():
                y_min = height - target["boxes"][:, 3]
                y_max = height - target["boxes"][:, 1]
                target["boxes"][:, 1] = y_min
                target["boxes"][:, 3] = y_max
        return image, target
