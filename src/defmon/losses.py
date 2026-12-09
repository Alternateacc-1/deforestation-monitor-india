"""U-Net training loss: BCE + Dice, both on labelled pixels only (label 255 = ignore)."""

import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

DICE = smp.losses.DiceLoss("binary", ignore_index=255)  # smp masks 255 out of both prediction and target


def loss_fn(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """logits: (B, 1, H, W) float; y: (B, 1, H, W) long with 0 / 1 / 255."""
    valid = y != 255
    bce = F.binary_cross_entropy_with_logits(logits[valid], y[valid].float())  # mean over labelled pixels only
    return bce + DICE(logits, y)
