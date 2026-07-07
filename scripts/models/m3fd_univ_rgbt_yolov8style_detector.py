"""M3FD RGB-T UNIV YOLOv8-style detector with simple feature-level fusion."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from scripts.models.univ_yolov8_detector import (
    ConvBnSilu,
    UNIVYOLOv8Detector,
    YOLOv8StyleHead,
    build_univ_encoder,
    decode_predictions,
    load_univ_weights,
    tokens_to_feature_map,
)

LOGGER = logging.getLogger(__name__)


class M3FDUNIVRGBTYOLOv8StyleDetector(nn.Module):
    """UNIV encoder + YOLOv8-style head for M3FD visible/IR/feature-fused RGB-T detection.

    The first implementation intentionally keeps fusion stable and minimal:
    each branch is encoded by the same UNIV encoder by default, projected to the
    YOLOv8-style feature pyramid, and fused scale-by-scale with an average.
    """

    strides = UNIVYOLOv8Detector.strides

    def __init__(
        self,
        nc: int = 6,
        modality: str = "rgb_ir",
        fusion: str = "feature",
        univ_weights: str | None = None,
        shared_encoder: bool = True,
        freeze_backbone: bool | None = None,
        unfreeze_last_blocks: int = 0,
        head_channels: int = 128,
    ) -> None:
        super().__init__()
        if modality not in {"visible", "infrared", "rgb_ir"}:
            raise ValueError("modality must be visible/infrared/rgb_ir")
        if fusion != "feature":
            raise ValueError("M3FD UNIV detector currently supports --fusion feature")
        self.nc = int(nc)
        self.modality = modality
        self.fusion = fusion
        self.shared_encoder = bool(shared_encoder)
        self.univ_weights = univ_weights
        self.univ_weights_loaded = False
        self.univ_weights_exists = False
        self.freeze_backbone = False

        self.encoder = build_univ_encoder()
        self.ir_encoder = None if self.shared_encoder else build_univ_encoder()
        self._load_weights(univ_weights)
        freeze_backbone_final = self.univ_weights_loaded if freeze_backbone is None else bool(freeze_backbone)
        self.freeze_backbone = freeze_backbone_final
        self._configure_trainable_backbone(freeze_backbone_final, unfreeze_last_blocks)

        self.adapters = nn.ModuleList(ConvBnSilu(768, head_channels) for _ in self.strides)
        self.heads = nn.ModuleList(YOLOv8StyleHead(head_channels, self.nc) for _ in self.strides)

    def _load_weights(self, weights: str | None) -> None:
        if not weights:
            LOGGER.warning("UNIV weights are not provided; encoder is randomly initialized.")
            self.univ_weights_exists = False
            self.univ_weights_loaded = False
            return
        weights_path = Path(weights).expanduser()
        if not weights_path.exists():
            LOGGER.warning("UNIV weights not found at %s; encoder is randomly initialized.", weights)
            self.univ_weights_exists = False
            self.univ_weights_loaded = False
            return
        self.univ_weights_exists = True
        load_univ_weights(self.encoder, str(weights_path))
        if self.ir_encoder is not None:
            load_univ_weights(self.ir_encoder, str(weights_path))
        self.univ_weights_loaded = True

    def _configure_trainable_backbone(self, freeze_backbone: bool, unfreeze_last_blocks: int) -> None:
        encoders = [self.encoder] + ([] if self.ir_encoder is None else [self.ir_encoder])
        for encoder in encoders:
            if freeze_backbone:
                for parameter in encoder.parameters():
                    parameter.requires_grad = False
            if unfreeze_last_blocks > 0:
                for block in list(getattr(encoder, "blocks3", []))[-unfreeze_last_blocks:]:
                    for parameter in block.parameters():
                        parameter.requires_grad = True

    def _backbone_feature_map(self, x: torch.Tensor, *, infrared: bool = False) -> torch.Tensor:
        if x.shape[-2:] != (224, 224):
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        encoder = self.encoder if (self.shared_encoder or not infrared or self.ir_encoder is None) else self.ir_encoder
        out = encoder(x, mask_ratio=0.0)
        if isinstance(out, tuple):
            out = out[0]
        if isinstance(out, dict):
            out = next(iter(out.values()))
        return tokens_to_feature_map(out) if out.ndim == 3 else out

    def extract_features(self, x: torch.Tensor, *, infrared: bool = False, image_size: tuple[int, int] | None = None) -> list[torch.Tensor]:
        """Return per-stride YOLO head features before prediction heads."""
        image_h, image_w = image_size if image_size is not None else x.shape[-2:]
        feat = self._backbone_feature_map(x, infrared=infrared)
        sizes = [(max(1, image_h // stride), max(1, image_w // stride)) for stride in self.strides]
        return [adapter(F.interpolate(feat, size=size, mode="bilinear", align_corners=False)) for adapter, size in zip(self.adapters, sizes)]

    def fuse_features(self, visible_features: list[torch.Tensor], infrared_features: list[torch.Tensor]) -> list[torch.Tensor]:
        if len(visible_features) != len(infrared_features):
            raise ValueError("visible and infrared feature lists must have the same length")
        return [0.5 * vf + 0.5 * inf for vf, inf in zip(visible_features, infrared_features)]

    def forward_from_features(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        return [head(feature) for head, feature in zip(self.heads, features)]

    def forward(self, x: torch.Tensor | dict[str, torch.Tensor]) -> list[torch.Tensor]:
        if isinstance(x, dict):
            visible = x["visible"]
            infrared = x["infrared"]
        elif self.modality == "rgb_ir":
            raise ValueError("rgb_ir feature fusion expects a dict with 'visible' and 'infrared' tensors")
        else:
            visible = infrared = x

        if self.modality == "infrared":
            return self.forward_from_features(self.extract_features(infrared, infrared=True))
        if self.modality == "visible":
            return self.forward_from_features(self.extract_features(visible, infrared=False))

        image_size = visible.shape[-2:]
        vi_features = self.extract_features(visible, infrared=False, image_size=image_size)
        ir_features = self.extract_features(infrared, infrared=True, image_size=image_size)
        return self.forward_from_features(self.fuse_features(vi_features, ir_features))


def build_m3fd_univ_rgbt_yolov8style_detector(**kwargs: Any) -> M3FDUNIVRGBTYOLOv8StyleDetector:
    return M3FDUNIVRGBTYOLOv8StyleDetector(**kwargs)
