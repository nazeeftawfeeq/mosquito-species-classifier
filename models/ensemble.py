"""
EnsembleModel – mean-softmax over a list of pretrained member models.
No learnable parameters; evaluation only.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EnsembleModel(nn.Module):
    def __init__(self, models: list):
        super().__init__()
        self.members = nn.ModuleList(models)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probs = [F.softmax(m(x), dim=1) for m in self.members]
        return torch.stack(probs, dim=0).mean(dim=0)
