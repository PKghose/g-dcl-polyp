"""Segmentation and classification metrics.

Dice is accumulated *per image* and averaged, which is the convention in the
polyp-segmentation literature (CVC-ClinicDB, Kvasir).  A dataset-level Dice is
reported alongside it because the two differ noticeably when lesions are small.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional  # noqa: F401

import numpy as np
import torch


@dataclass
class SegMeter:
    """Dice / IoU for binary and multi-class segmentation.

    Multi-class is scored **per class** and averaged over the foreground
    classes.  Collapsing every class to "foreground" before scoring would make
    a model that swaps ripe and unripe look perfect, so the binarised numbers
    are reported separately as ``dice_fg`` / ``iou_fg``.
    """

    num_classes: int = 1
    threshold: float = 0.5
    eps: float = 1e-7
    per_image_dice: List[float] = field(default_factory=list)
    per_image_iou: List[float] = field(default_factory=list)
    per_image_dice_fg: List[float] = field(default_factory=list)
    per_image_iou_fg: List[float] = field(default_factory=list)
    _tp: float = 0.0
    _fp: float = 0.0
    _fn: float = 0.0
    _correct: float = 0.0
    _total: float = 0.0
    _class_tp: Optional[np.ndarray] = None
    _class_fp: Optional[np.ndarray] = None
    _class_fn: Optional[np.ndarray] = None

    def __post_init__(self):
        k = max(1, self.num_classes)
        self._class_tp = np.zeros(k)
        self._class_fp = np.zeros(k)
        self._class_fn = np.zeros(k)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        if self.num_classes == 1:
            pred = (torch.sigmoid(logits.float()) > self.threshold).float()
            tgt = (target > 0.5).float()
            before = len(self.per_image_dice_fg)
            self._accumulate_binary(pred, tgt)
            # binary: the class-averaged and binarised numbers are the same
            self.per_image_dice += self.per_image_dice_fg[before:]
            self.per_image_iou += self.per_image_iou_fg[before:]
            return

        # ---- multi-class ------------------------------------------------ #
        idx = logits.float().argmax(1)                       # (B, H, W)
        tgt_idx = target.squeeze(1) if target.dim() == 4 else target
        tgt_idx = tgt_idx.long()

        # binarised view, kept only as a secondary number
        self._accumulate_binary((idx > 0).float().unsqueeze(1),
                                (tgt_idx > 0).float().unsqueeze(1))

        dims = (1, 2)
        per_img_d, per_img_i = [], []
        for c in range(1, self.num_classes):                 # skip background
            p = (idx == c).float()
            t = (tgt_idx == c).float()
            tp = (p * t).sum(dims)
            fp = (p * (1 - t)).sum(dims)
            fn = ((1 - p) * t).sum(dims)
            self._class_tp[c] += float(tp.sum())
            self._class_fp[c] += float(fp.sum())
            self._class_fn[c] += float(fn.sum())
            # a class absent from both prediction and target is not scored
            present = (t.sum(dims) + p.sum(dims)) > 0
            d = (2 * tp + self.eps) / (2 * tp + fp + fn + self.eps)
            i = (tp + self.eps) / (tp + fp + fn + self.eps)
            per_img_d.append(torch.where(present, d, torch.full_like(d,
                                                                    float("nan"))))
            per_img_i.append(torch.where(present, i, torch.full_like(i,
                                                                    float("nan"))))
        d_stack = torch.stack(per_img_d, 1).cpu().numpy()     # (B, K-1)
        i_stack = torch.stack(per_img_i, 1).cpu().numpy()
        with np.errstate(invalid="ignore"):
            self.per_image_dice += np.nanmean(d_stack, axis=1).tolist()
            self.per_image_iou += np.nanmean(i_stack, axis=1).tolist()

        self._correct += float((idx == tgt_idx).sum())
        self._total += float(idx.numel())

    # ------------------------------------------------------------------ #
    def _accumulate_binary(self, pred: torch.Tensor, tgt: torch.Tensor) -> None:
        dims = tuple(range(1, pred.dim()))
        tp = (pred * tgt).sum(dims)
        fp = (pred * (1 - tgt)).sum(dims)
        fn = ((1 - pred) * tgt).sum(dims)
        self.per_image_dice_fg += ((2 * tp + self.eps) /
                                   (2 * tp + fp + fn + self.eps)).cpu().tolist()
        self.per_image_iou_fg += ((tp + self.eps) /
                                  (tp + fp + fn + self.eps)).cpu().tolist()
        self._tp += float(tp.sum())
        self._fp += float(fp.sum())
        self._fn += float(fn.sum())
        if self.num_classes == 1:
            self._correct += float((pred == tgt).sum())
            self._total += float(pred.numel())

    def compute(self) -> Dict[str, float]:
        tp, fp, fn = self._tp, self._fp, self._fn
        out = {
            "dice": _nanmean(self.per_image_dice),
            "iou": _nanmean(self.per_image_iou),
            "dice_fg": _nanmean(self.per_image_dice_fg),
            "iou_fg": _nanmean(self.per_image_iou_fg),
            "dice_dataset": (2 * tp + self.eps) / (2 * tp + fp + fn + self.eps),
            "iou_dataset": (tp + self.eps) / (tp + fp + fn + self.eps),
            "precision": (tp + self.eps) / (tp + fp + self.eps),
            "recall": (tp + self.eps) / (tp + fn + self.eps),
            "pixel_acc": self._correct / max(self._total, 1.0),
            "n": len(self.per_image_dice),
        }
        if self.num_classes > 1:
            for c in range(1, self.num_classes):
                t, p, f = self._class_tp[c], self._class_fp[c], self._class_fn[c]
                out[f"dice_class{c}"] = float(
                    (2 * t + self.eps) / (2 * t + p + f + self.eps))
        return out

    def reset(self) -> None:
        for lst in (self.per_image_dice, self.per_image_iou,
                    self.per_image_dice_fg, self.per_image_iou_fg):
            lst.clear()
        self._tp = self._fp = self._fn = 0.0
        self._correct = self._total = 0.0
        self._class_tp[:] = self._class_fp[:] = self._class_fn[:] = 0.0


def _nanmean(values: List[float]) -> float:
    if not values:
        return 0.0
    a = np.asarray(values, dtype=np.float64)
    if np.all(np.isnan(a)):
        return 0.0
    with np.errstate(invalid="ignore"):
        return float(np.nanmean(a))


@dataclass
class ClsMeter:
    """Top-1 accuracy + balanced accuracy for the paper's linear probe."""
    num_classes: int = 2
    _correct: int = 0
    _total: int = 0
    _per_class_correct: Optional[np.ndarray] = None
    _per_class_total: Optional[np.ndarray] = None

    def __post_init__(self):
        self._per_class_correct = np.zeros(self.num_classes)
        self._per_class_total = np.zeros(self.num_classes)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        pred = logits.argmax(1)
        ok = (pred == target)
        self._correct += int(ok.sum())
        self._total += int(target.numel())
        for c in range(self.num_classes):
            sel = target == c
            self._per_class_total[c] += int(sel.sum())
            self._per_class_correct[c] += int((ok & sel).sum())

    def compute(self) -> Dict[str, float]:
        per_class = np.divide(self._per_class_correct,
                              np.maximum(self._per_class_total, 1))
        seen = self._per_class_total > 0
        return {
            "accuracy": self._correct / max(self._total, 1),
            "balanced_accuracy": float(per_class[seen].mean()) if seen.any() else 0.0,
            "n": self._total,
        }

    def reset(self) -> None:
        self._correct = self._total = 0
        self._per_class_correct[:] = 0
        self._per_class_total[:] = 0


# --------------------------------------------------------------------------- #
def summarise(runs: List[Dict[str, float]], keys: Optional[List[str]] = None
              ) -> Dict[str, Dict[str, float]]:
    """mean / std across seeds, in the paper's `x +/- y` reporting style."""
    if not runs:
        return {}
    keys = keys or [k for k, v in runs[0].items() if isinstance(v, (int, float))]
    out = {}
    for k in keys:
        vals = np.asarray([r[k] for r in runs if k in r], dtype=np.float64)
        out[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0)),
                  "n": int(vals.size)}
    return out


def fmt(stat: Dict[str, float], scale: float = 100.0, digits: int = 2) -> str:
    return f"{stat['mean']*scale:.{digits}f} +/- {stat['std']*scale:.{digits}f}"
