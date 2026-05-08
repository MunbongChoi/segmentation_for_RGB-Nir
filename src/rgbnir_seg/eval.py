from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from rgbnir_seg.config import load_config
from rgbnir_seg.data import SpaceNetInstanceDataset, build_dataset_config
from rgbnir_seg.models import build_model
from rgbnir_seg.utils import collate_detection_batch, ensure_dir, get_device, move_target_to_device


def mask_iou_matrix(pred_masks: torch.Tensor, gt_masks: torch.Tensor) -> torch.Tensor:
    if pred_masks.numel() == 0 or gt_masks.numel() == 0:
        return torch.zeros((pred_masks.shape[0], gt_masks.shape[0]))
    pred = pred_masks.flatten(1).bool()
    gt = gt_masks.flatten(1).bool()
    intersection = (pred[:, None, :] & gt[None, :, :]).sum(dim=-1)
    union = (pred[:, None, :] | gt[None, :, :]).sum(dim=-1).clamp_min(1)
    return intersection.float() / union.float()


def mask_dice_matrix(pred_masks: torch.Tensor, gt_masks: torch.Tensor) -> torch.Tensor:
    if pred_masks.numel() == 0 or gt_masks.numel() == 0:
        return torch.zeros((pred_masks.shape[0], gt_masks.shape[0]))
    pred = pred_masks.flatten(1).bool()
    gt = gt_masks.flatten(1).bool()
    intersection = (pred[:, None, :] & gt[None, :, :]).sum(dim=-1)
    denominator = pred[:, None, :].sum(dim=-1) + gt[None, :, :].sum(dim=-1)
    return (2.0 * intersection.float()) / denominator.float().clamp_min(1)


def semantic_iou_and_dice(pred_masks: torch.Tensor, gt_masks: torch.Tensor) -> tuple[float, float]:
    if pred_masks.numel() == 0:
        pred_union = torch.zeros(gt_masks.shape[-2:], dtype=torch.bool)
    else:
        pred_union = pred_masks.bool().any(dim=0)

    if gt_masks.numel() == 0:
        gt_union = torch.zeros(pred_masks.shape[-2:], dtype=torch.bool)
    else:
        gt_union = gt_masks.bool().any(dim=0)

    intersection = (pred_union & gt_union).sum().item()
    union = (pred_union | gt_union).sum().item()
    pred_area = pred_union.sum().item()
    gt_area = gt_union.sum().item()
    iou = intersection / union if union else 1.0
    dice_denominator = pred_area + gt_area
    dice = (2.0 * intersection / dice_denominator) if dice_denominator else 1.0
    return float(iou), float(dice)


def greedy_matches(ious: torch.Tensor, threshold: float) -> list[tuple[int, int, float]]:
    pairs = [
        (float(ious[pred_idx, gt_idx]), pred_idx, gt_idx)
        for pred_idx in range(ious.shape[0])
        for gt_idx in range(ious.shape[1])
        if float(ious[pred_idx, gt_idx]) >= threshold
    ]
    matches = []
    used_pred = set()
    used_gt = set()
    for iou, pred_idx, gt_idx in sorted(pairs, reverse=True):
        if pred_idx in used_pred or gt_idx in used_gt:
            continue
        used_pred.add(pred_idx)
        used_gt.add(gt_idx)
        matches.append((pred_idx, gt_idx, iou))
    return matches


def average_precision(
    predictions: list[dict[str, Any]],
    gt_count_by_image: dict[int, int],
    threshold: float,
) -> float:
    total_gt = sum(gt_count_by_image.values())
    if total_gt == 0:
        return 0.0
    if not predictions:
        return 0.0

    sorted_predictions = sorted(predictions, key=lambda row: row["score"], reverse=True)
    used_gt: dict[int, set[int]] = defaultdict(set)
    true_positive = []
    false_positive = []

    for pred in sorted_predictions:
        image_id = int(pred["image_id"])
        ious = pred["ious"]
        best_gt_idx = None
        best_iou = threshold
        for gt_idx, iou in enumerate(ious):
            if gt_idx in used_gt[image_id]:
                continue
            if iou >= best_iou:
                best_gt_idx = gt_idx
                best_iou = iou
        if best_gt_idx is None:
            true_positive.append(0.0)
            false_positive.append(1.0)
        else:
            used_gt[image_id].add(best_gt_idx)
            true_positive.append(1.0)
            false_positive.append(0.0)

    tp = torch.tensor(true_positive).cumsum(0)
    fp = torch.tensor(false_positive).cumsum(0)
    recall = tp / total_gt
    precision = tp / torch.clamp(tp + fp, min=1e-8)

    recall = torch.cat([torch.tensor([0.0]), recall, torch.tensor([1.0])])
    precision = torch.cat([torch.tensor([0.0]), precision, torch.tensor([0.0])])
    for idx in range(precision.numel() - 1, 0, -1):
        precision[idx - 1] = torch.maximum(precision[idx - 1], precision[idx])
    changing = torch.where(recall[1:] != recall[:-1])[0]
    ap = torch.sum((recall[changing + 1] - recall[changing]) * precision[changing + 1])
    return float(ap)


@torch.no_grad()
def evaluate(config: dict, checkpoint_path: str, split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    device = get_device(str(config.get("device", "auto")))
    dataset = SpaceNetInstanceDataset(build_dataset_config(config, split))
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=int(config["data"].get("num_workers", 4)),
        collate_fn=collate_detection_batch,
    )

    model = build_model(config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()

    pred_cfg = config.get("predict", {})
    eval_cfg = config.get("eval", {})
    score_threshold = float(pred_cfg.get("score_threshold", 0.5))
    mask_threshold = float(pred_cfg.get("mask_threshold", 0.5))
    iou_thresholds = [float(value) for value in eval_cfg.get("iou_thresholds", [0.5])]

    image_rows = []
    ap_predictions: list[dict[str, Any]] = []
    gt_count_by_image: dict[int, int] = {}

    for image_id, (images, targets) in enumerate(tqdm(loader, desc=f"eval {split}")):
        images = [image.to(device) for image in images]
        targets = [move_target_to_device(target, device) for target in targets]
        prediction = model(images)[0]
        keep = prediction["scores"] >= score_threshold
        scores = prediction["scores"][keep].detach().cpu()
        pred_masks = (prediction["masks"][keep, 0].detach().cpu() >= mask_threshold).to(torch.uint8)
        gt_masks = targets[0]["masks"].detach().cpu()

        ious = mask_iou_matrix(pred_masks, gt_masks)
        dices = mask_dice_matrix(pred_masks, gt_masks)
        matches = greedy_matches(ious, threshold=0.5)
        semantic_iou, semantic_dice = semantic_iou_and_dice(pred_masks, gt_masks)

        matched_ious = [iou for _, _, iou in matches]
        matched_dices = [float(dices[pred_idx, gt_idx]) for pred_idx, gt_idx, _ in matches]
        predicted_count = int(pred_masks.shape[0])
        gt_count = int(gt_masks.shape[0])
        matched_count = len(matches)
        precision = matched_count / predicted_count if predicted_count else 0.0
        recall = matched_count / gt_count if gt_count else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0

        image_rows.append(
            {
                "image_id": image_id,
                "image_path": targets[0].get("path", ""),
                "split": split,
                "semantic_iou": semantic_iou,
                "semantic_dice": semantic_dice,
                "mean_matched_iou50": sum(matched_ious) / matched_count if matched_count else 0.0,
                "mean_matched_dice50": sum(matched_dices) / matched_count if matched_count else 0.0,
                "precision_iou50": precision,
                "recall_iou50": recall,
                "f1_iou50": f1,
                "predicted": predicted_count,
                "ground_truth": gt_count,
                "matched_iou50": matched_count,
            }
        )

        gt_count_by_image[image_id] = gt_count
        for pred_idx, score in enumerate(scores.tolist()):
            ap_predictions.append(
                {
                    "image_id": image_id,
                    "score": float(score),
                    "ious": ious[pred_idx].tolist() if ious.numel() else [],
                }
            )

    image_df = pd.DataFrame(image_rows)
    ap_by_threshold = {
        f"ap_{int(threshold * 100):02d}": average_precision(
            ap_predictions,
            gt_count_by_image,
            threshold,
        )
        for threshold in iou_thresholds
    }
    summary = {
        "split": split,
        "images": float(len(image_df)),
        "mean_semantic_iou": float(image_df["semantic_iou"].mean()) if not image_df.empty else 0.0,
        "mean_semantic_dice": float(image_df["semantic_dice"].mean()) if not image_df.empty else 0.0,
        "mean_matched_iou50": float(image_df["mean_matched_iou50"].mean()) if not image_df.empty else 0.0,
        "mean_matched_dice50": float(image_df["mean_matched_dice50"].mean()) if not image_df.empty else 0.0,
        "precision_iou50": (
            float(image_df["matched_iou50"].sum() / image_df["predicted"].sum())
            if not image_df.empty and image_df["predicted"].sum()
            else 0.0
        ),
        "recall_iou50": (
            float(image_df["matched_iou50"].sum() / image_df["ground_truth"].sum())
            if not image_df.empty and image_df["ground_truth"].sum()
            else 0.0
        ),
        "predicted": float(image_df["predicted"].sum()) if not image_df.empty else 0.0,
        "ground_truth": float(image_df["ground_truth"].sum()) if not image_df.empty else 0.0,
        "matched_iou50": float(image_df["matched_iou50"].sum()) if not image_df.empty else 0.0,
    }
    precision = summary["precision_iou50"]
    recall = summary["recall_iou50"]
    summary["f1_iou50"] = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    summary.update(ap_by_threshold)
    summary["map_50_95"] = (
        sum(ap_by_threshold.values()) / len(ap_by_threshold) if ap_by_threshold else 0.0
    )
    summary_df = pd.DataFrame([summary])
    return image_df, summary_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    image_df, summary_df = evaluate(config, args.checkpoint, args.split)

    output_dir = ensure_dir(args.output_dir or config.get("eval", {}).get("output_dir", "runs/eval"))
    per_image_path = output_dir / f"{args.split}_per_image_metrics.csv"
    summary_path = output_dir / f"{args.split}_summary_metrics.csv"
    image_df.to_csv(per_image_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print(summary_df.to_string(index=False))
    print(f"wrote per-image metrics: {per_image_path}")
    print(f"wrote summary metrics: {summary_path}")


if __name__ == "__main__":
    main()
