"""PanDerm's ViT behind one classifier head.

- `model.arch: panderm_large` (models/panderm.py): PanDerm's ViT-L/16, `model.weights: dermfm_zero`
  for DermFM-Zero's weights, the base model (DECISIONS.md, section 4).
- `model.arch: panderm_tiny`: a 4-block ViT with random weights, for the tests.
"""
from __future__ import annotations

import torch.nn as nn

from .panderm import DERMFM_ZERO_WEIGHTS, PanDermViT

__all__ = ["Classifier", "DERMFM_ZERO_WEIGHTS", "PanDermViT"]

ARCHS = {"panderm_large": "large", "panderm_tiny": "tiny"}


class Classifier(nn.Module):
    """The ViT, dropout and one linear layer. pretrained loads DermFM-Zero's weights."""

    def __init__(self, num_classes: int, drop: float = 0.3, arch: str = "panderm_large", pretrained: bool = False,
                 img_size: int = 224, drop_path: float = 0.0):
        super().__init__()
        if arch not in ARCHS:
            raise ValueError(f"unknown model.arch {arch!r}")
        self.backbone = PanDermViT(pretrained, img_size=img_size, size=ARCHS[arch], drop_path=drop_path)
        self.dim = self.backbone.num_features
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(self.dim, num_classes))

    def forward(self, x, return_features: bool = False):
        f = self.backbone(x)
        logits = self.head(f)
        return (logits, f) if return_features else logits
