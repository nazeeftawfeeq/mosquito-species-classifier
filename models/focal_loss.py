"""
Focal Loss for class-imbalanced mosquito classification.

Alpha is computed from the training split at runtime in each training script:
    alpha[c] = total_train / (NUM_CLASSES * count_train[c])

This gives anopheles (84 samples) ~109x higher weight than albopictus (9224).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha=None, reduction: str = "mean"):
        """
        Args:
            gamma:     focusing exponent. 0 = standard CE. 2.0 is standard default.
            alpha:     class weights. Either:
                         - None (no class weighting)
                         - 1-D tensor of shape (num_classes,)
                         - list/array — converted to tensor automatically
            reduction: 'mean' | 'sum' | 'none'
        """
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

        if alpha is not None:
            if not isinstance(alpha, torch.Tensor):
                alpha = torch.tensor(alpha, dtype=torch.float32)
            self.register_buffer("alpha", alpha)
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  (N, C) raw model outputs (before softmax)
            targets: (N,)   integer class indices
        Returns:
            scalar loss (or per-sample tensor if reduction='none')
        """
        # Per-sample CE loss (unreduced)
        ce_loss = F.cross_entropy(logits, targets, reduction="none")  # (N,)

        # pt = probability assigned to the correct class
        pt = torch.exp(-ce_loss)  # (N,)  in [0, 1]

        # Focal weight: easy examples (high pt) get downweighted
        focal_weight = (1.0 - pt) ** self.gamma  # (N,)

        # Class-balance weight from alpha
        if self.alpha is not None:
            alpha_t = self.alpha[targets]          # (N,)
            loss = alpha_t * focal_weight * ce_loss
        else:
            loss = focal_weight * ce_loss          # (N,)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss  # 'none'
