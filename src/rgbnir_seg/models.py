from __future__ import annotations

import torch
from torch import nn
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.models.detection.mask_rcnn import (
    MaskRCNN_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn,
)


def build_model(config: dict) -> MaskRCNN:
    model_cfg = config["model"]
    data_cfg = config["data"]
    in_channels = len(data_cfg["channel_indices"])
    if model_cfg.get("name", "maskrcnn_resnet50_fpn") != "maskrcnn_resnet50_fpn":
        raise ValueError("Only maskrcnn_resnet50_fpn is currently supported")

    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT if model_cfg.get("pretrained", True) else None
    model = maskrcnn_resnet50_fpn(
        weights=weights,
        trainable_backbone_layers=int(model_cfg.get("trainable_backbone_layers", 3)),
        min_size=int(model_cfg.get("min_size", 512)),
        max_size=int(model_cfg.get("max_size", 1024)),
        box_score_thresh=float(model_cfg.get("box_score_thresh", 0.05)),
        image_mean=data_cfg.get("image_mean"),
        image_std=data_cfg.get("image_std"),
    )

    _replace_first_conv(model, in_channels)
    _replace_heads(model, int(model_cfg.get("num_classes", 2)))
    return model


def _replace_first_conv(model: MaskRCNN, in_channels: int) -> None:
    old_conv = model.backbone.body.conv1
    if old_conv.in_channels == in_channels:
        return

    new_conv = nn.Conv2d(
        in_channels,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=old_conv.bias is not None,
    )
    with torch.no_grad():
        new_conv.weight.zero_()
        copied = min(old_conv.in_channels, in_channels)
        new_conv.weight[:, :copied] = old_conv.weight[:, :copied]
        if in_channels > old_conv.in_channels:
            mean_weight = old_conv.weight.mean(dim=1, keepdim=True)
            for channel in range(old_conv.in_channels, in_channels):
                new_conv.weight[:, channel : channel + 1] = mean_weight
        if old_conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)
    model.backbone.body.conv1 = new_conv


def _replace_heads(model: MaskRCNN, num_classes: int) -> None:
    box_in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(box_in_features, num_classes)

    mask_predictor = model.roi_heads.mask_predictor
    mask_in_channels = mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        mask_in_channels,
        hidden_layer,
        num_classes,
    )
