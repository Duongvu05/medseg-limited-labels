"""U-Nets, SAM loading, prompt generation and the SAM adapter forward pass."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import DATA_ROOT


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ScratchUNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        widths = (32, 64, 128, 256, 512)
        self.down = nn.ModuleList()
        channels = 3
        for width in widths:
            self.down.append(DoubleConv(channels, width))
            channels = width
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList()
        for index in range(len(widths) - 1, 0, -1):
            self.up.append(nn.ConvTranspose2d(widths[index], widths[index - 1], 2, stride=2))
            self.up.append(DoubleConv(widths[index], widths[index - 1]))
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for block in self.down[:-1]:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.down[-1](x)
        for index in range(0, len(self.up), 2):
            x = self.up[index](x)
            skip = skips[-1 - index // 2]
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([skip, x], dim=1)
            x = self.up[index + 1](x)
        return self.head(x)


def build_unet(kind: str) -> nn.Module:
    if kind == "unet_scratch":
        return ScratchUNet()
    if kind == "unet_pretrained":
        import segmentation_models_pytorch as smp

        return smp.Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=3,
            classes=1,
            activation=None,
        )
    if kind == "unet_random":
        import segmentation_models_pytorch as smp

        # Same ResNet-34 U-Net as unet_pretrained, but with random initialization.
        # This isolates the effect of ImageNet weights from the architecture.
        return smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=1,
            activation=None,
        )
    raise ValueError(f"Unknown U-Net kind {kind}")


def sam_checkpoint() -> Path:
    """Locate the SAM ViT-B checkpoint (SAM_CHECKPOINT or ``DATA_ROOT/checkpoints``)."""
    configured = os.environ.get("SAM_CHECKPOINT")
    candidates = [Path(configured)] if configured else []
    checkpoint_dir = DATA_ROOT / "checkpoints"
    candidates.extend([checkpoint_dir / "sam_vit_b_01ec64.pth", checkpoint_dir / "sam_vit_b.pth"])
    candidates.extend(checkpoint_dir.glob("*.pth"))
    for candidate in candidates:
        if candidate and candidate.exists() and candidate.stat().st_size > 100_000_000:
            return candidate
    raise FileNotFoundError(f"SAM ViT-B checkpoint was not found under {checkpoint_dir}")


def load_sam(device: torch.device):
    from segment_anything import SamPredictor, sam_model_registry

    checkpoint = sam_checkpoint()
    sam = sam_model_registry["vit_b"](checkpoint=str(checkpoint))
    sam.to(device=device)
    return sam, SamPredictor(sam), checkpoint


def prompt_from_mask(mask: np.ndarray, kind: str, seed: int, jitter: float = 0.10) -> dict:
    rng = np.random.default_rng(seed)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        height, width = mask.shape
        return {"kind": kind, "box": np.array([0, 0, width - 1, height - 1], dtype=np.float32)}
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    if kind in {"box", "noisy_box"}:
        width = max(1.0, x1 - x0 + 1.0)
        height = max(1.0, y1 - y0 + 1.0)
        if kind == "noisy_box":
            x0 += rng.uniform(-jitter, jitter) * width
            x1 += rng.uniform(-jitter, jitter) * width
            y0 += rng.uniform(-jitter, jitter) * height
            y1 += rng.uniform(-jitter, jitter) * height
        x0, x1 = np.clip(sorted((x0, x1)), 0, mask.shape[1] - 1)
        y0, y1 = np.clip(sorted((y0, y1)), 0, mask.shape[0] - 1)
        return {"kind": kind, "box": np.array([x0, y0, x1, y1], dtype=np.float32)}
    positive = int(rng.integers(len(xs)))
    outside = np.flatnonzero(mask == 0)
    if len(outside):
        negative = int(rng.integers(len(outside)))
        negative_y, negative_x = np.unravel_index(outside[negative], mask.shape)
    else:
        # A full-foreground mask has no valid background point. Keep the
        # point-prompt shape valid with the only available in-image fallback.
        negative_x = 0
        negative_y = 0
    return {
        "kind": "point",
        "points": np.array(
            [[xs[positive], ys[positive]], [negative_x, negative_y]], dtype=np.float32
        ),
        "labels": np.array([1, 0], dtype=np.int64),
    }


def predict_frozen_sam(
    predictor, image: np.ndarray, prompt: dict, multimask: bool = True
) -> np.ndarray:
    """Frozen SAM mask. With ``multimask`` SAM returns three candidates and the one with the
    highest predicted IoU is kept. Without it SAM returns its single-mask output."""
    predictor.set_image(image)
    kwargs = {"multimask_output": multimask}
    if "box" in prompt:
        kwargs["box"] = prompt["box"]
    else:
        kwargs["point_coords"] = prompt["points"]
        kwargs["point_labels"] = prompt["labels"]
    masks, scores, _ = predictor.predict(**kwargs)
    return masks[int(np.argmax(scores))].astype(np.uint8)


def sam_input_size(sam, image_shape: tuple[int, int]) -> tuple[int, int]:
    """Size of the resized image inside SAM's padded square input frame."""
    from segment_anything.utils.transforms import ResizeLongestSide

    return ResizeLongestSide.get_preprocess_shape(
        image_shape[0], image_shape[1], sam.image_encoder.img_size
    )


def sam_low_res_target(sam, target: np.ndarray, low_shape: tuple[int, int]) -> torch.Tensor:
    """Reference mask placed in SAM's padded frame, at the mask decoder resolution.

    SAM resizes the longest side to 1024 and pads the bottom and right. The decoder logits
    cover that padded square, so the training target must be built in the same frame.
    """
    device = next(sam.parameters()).device
    height, width = sam_input_size(sam, target.shape)
    size = sam.image_encoder.img_size
    mask = torch.from_numpy(target.astype(np.float32))[None, None].to(device)
    mask = F.interpolate(mask, size=(height, width), mode="nearest")
    mask = F.pad(mask, (0, size - width, 0, size - height))
    return (F.interpolate(mask, size=low_shape, mode="area") >= 0.5).float()


def sam_full_res_logits(sam, low: torch.Tensor, image_shape: tuple[int, int]) -> torch.Tensor:
    """Decoder logits mapped back to the original image, with the padding removed."""
    return sam.postprocess_masks(low, sam_input_size(sam, image_shape), tuple(image_shape))


def sam_adapter_forward(
    sam,
    embedding: torch.Tensor,
    prompt: dict,
    image_shape: tuple[int, int],
    multimask: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Low-resolution mask logits and predicted IoU from the prompt encoder and mask decoder.

    With ``multimask`` the decoder returns three candidate masks, as frozen SAM does.
    """
    from segment_anything.utils.transforms import ResizeLongestSide

    device = embedding.device
    transform = ResizeLongestSide(sam.image_encoder.img_size)
    if "box" in prompt:
        box = torch.as_tensor(prompt["box"], dtype=torch.float32, device=device)[None, :]
        box = transform.apply_boxes_torch(box, image_shape)
        sparse, dense = sam.prompt_encoder(points=None, boxes=box, masks=None)
    else:
        points = torch.as_tensor(prompt["points"], dtype=torch.float32, device=device)[None, :, :]
        labels = torch.as_tensor(prompt["labels"], dtype=torch.int64, device=device)[None, :]
        points = transform.apply_coords_torch(points, image_shape)
        sparse, dense = sam.prompt_encoder(points=(points, labels), boxes=None, masks=None)
    low, iou = sam.mask_decoder(
        image_embeddings=embedding,
        image_pe=sam.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=multimask,
    )
    return low, iou
