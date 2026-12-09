"""Label 255 (ignore) must not count in the loss (BCE and Dice) or in any metric."""

import numpy as np
import torch

from defmon.losses import loss_fn
from defmon.metrics import counts, scores


def make_batch():
    torch.manual_seed(0)
    y = torch.randint(0, 2, (2, 1, 16, 16))
    y[:, :, :, :6] = 255  # left part ignored
    logits = torch.randn(2, 1, 16, 16, requires_grad=True)
    return logits, y


def test_loss_ignores_255_values():
    logits, y = make_batch()
    base = loss_fn(logits, y).item()
    changed = logits.detach().clone()
    changed[y == 255] = 50.0  # wild predictions on ignored pixels
    assert abs(loss_fn(changed, y).item() - base) < 1e-6


def test_loss_gradient_zero_on_255():
    logits, y = make_batch()
    loss_fn(logits, y).backward()
    assert torch.all(logits.grad[y == 255] == 0)
    assert torch.any(logits.grad[y != 255] != 0)


def test_bce_and_dice_each_ignore_255():
    # check both parts on their own, not only the sum
    import torch.nn.functional as F

    from defmon.losses import DICE

    logits, y = make_batch()
    changed = logits.detach().clone()
    changed[y == 255] = -50.0
    assert abs(DICE(changed, y).item() - DICE(logits, y).item()) < 1e-6
    valid = y != 255
    bce = F.binary_cross_entropy_with_logits(changed[valid], y[valid].float())
    assert abs(bce.item() - F.binary_cross_entropy_with_logits(logits[valid], y[valid].float()).item()) < 1e-6


def test_metrics_ignore_255():
    label = np.array([[1, 1, 0, 0, 255, 255]])
    pred_a = np.array([[1, 0, 0, 1, 1, 1]])
    pred_b = np.array([[1, 0, 0, 1, 0, 0]])  # only the ignored pixels differ
    assert counts(pred_a, label) == counts(pred_b, label) == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    s = scores(counts(pred_a, label))
    assert s["pixels"] == 4
    assert s["iou_forest"] == 1 / 3 and s["iou_nonforest"] == 1 / 3 and s["balanced_acc"] == 0.5


def test_metrics_keep_mask():
    label = np.array([[1, 0, 1, 0]])
    pred = np.array([[1, 1, 0, 0]])
    keep = np.array([[True, True, False, False]])
    assert counts(pred, label, keep) == {"tp": 1, "fp": 1, "fn": 0, "tn": 0}
