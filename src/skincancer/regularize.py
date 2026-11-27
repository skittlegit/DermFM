"""Mixup and CutMix with soft targets (Zhang et al. 2018; Yun et al. 2019), as in PanDerm's own
fine-tuning recipe (on hold; DECISIONS.md, section 11). Every random draw uses torch's generator, so
seeded runs repeat exactly.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def one_hot(y: torch.Tensor, n: int) -> torch.Tensor:
    return F.one_hot(y, n).float()


def mix_batch(x: torch.Tensor, y: torch.Tensor, n_classes: int, mixup: float = 0.0, cutmix: float = 0.0,
              prob: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """With probability `prob`, mixes the batch with a shuffled copy of itself: mixup (alpha
    `mixup`) or CutMix (alpha `cutmix`), half the time each when both are on. Returns the
    images and soft targets (rows sum to 1). With nothing applied the targets are one-hot."""
    target = one_hot(y, n_classes)
    use = [m for m, a in (("mixup", mixup), ("cutmix", cutmix)) if a > 0]
    if not use or torch.rand(1).item() >= prob:
        return x, target
    kind = use[0] if len(use) == 1 else use[int(torch.rand(1).item() < 0.5)]
    alpha = mixup if kind == "mixup" else cutmix
    lam = float(torch.distributions.Beta(alpha, alpha).sample())
    perm = torch.randperm(x.size(0), device=x.device)
    if kind == "mixup":
        x = lam * x + (1 - lam) * x[perm]
    else:
        h, w = x.shape[2:]
        ch, cw = int(h * (1 - lam) ** 0.5), int(w * (1 - lam) ** 0.5)
        cy, cx = int(torch.randint(h, (1,))), int(torch.randint(w, (1,)))
        y0, y1, x0, x1 = max(cy - ch // 2, 0), min(cy + ch // 2, h), max(cx - cw // 2, 0), min(cx + cw // 2, w)
        x = x.clone()
        x[:, :, y0:y1, x0:x1] = x[perm][:, :, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (h * w)        # the area actually pasted
    return x, lam * target + (1 - lam) * target[perm]


def soft_cross_entropy(logits: torch.Tensor, target: torch.Tensor, smoothing: float = 0.0) -> torch.Tensor:
    """Mean cross-entropy against soft targets; with one-hot targets this equals
    nn.CrossEntropyLoss(label_smoothing=smoothing)."""
    k = logits.size(1)
    target = target * (1 - smoothing) + smoothing / k
    return -(target * F.log_softmax(logits.float(), 1)).sum(1).mean()
