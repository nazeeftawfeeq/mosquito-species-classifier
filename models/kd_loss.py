"""
Knowledge Distillation loss.

  total = alpha * FocalLoss(student_logits, hard_labels)
        + beta  * KLDiv(log_softmax(student/T) || teacher_dist)

teacher_is_probs=True  → teacher already output probabilities (ensemble)
teacher_is_probs=False → teacher outputs raw logits (single model), scaled by T
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class KDLoss(nn.Module):
    def __init__(
        self,
        alpha: float = 0.3,
        beta: float = 0.7,
        temperature: float = 4.0,
        gamma: float = 2.0,
        teacher_is_probs: bool = False,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.T = temperature
        self.gamma = gamma
        self.teacher_is_probs = teacher_is_probs

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_out: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        # Hard loss: focal
        ce = F.cross_entropy(student_logits, labels, reduction="none")
        pt = torch.exp(-ce)
        hard = ((1 - pt) ** self.gamma * ce).mean()

        # Soft loss: KL divergence
        s_log = F.log_softmax(student_logits / self.T, dim=1)
        if self.teacher_is_probs:
            t_dist = teacher_out.clamp(min=1e-8)
        else:
            t_dist = F.softmax(teacher_out / self.T, dim=1)
        soft = F.kl_div(s_log, t_dist, reduction="batchmean") * (self.T ** 2)

        return self.alpha * hard + self.beta * soft
