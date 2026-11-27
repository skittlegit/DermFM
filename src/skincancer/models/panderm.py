"""PanDerm's ViT encoder with DermFM-Zero's weights, the base model
(DECISIONS.md, section 4).

DermFM-Zero (Yan et al., arXiv 2602.10624, 2026; hf redlessone/DermFM-Zero, gated, CC BY-NC-ND 4.0)
is PanDerm's ViT-L/16 (Yan et al., Nature Medicine 2025) trained further on dermatology image-text
pairs. Its vision tower is saved as data/weights/dermfm_zero/dermfm_zero_visual.pth: the checkpoint's
`visual.trunk.` tensors, prefix removed and the text-projection head dropped. Never redistributed.
"""
from __future__ import annotations

import torch.nn as nn

DERMFM_ZERO_WEIGHTS = "data/weights/dermfm_zero/dermfm_zero_visual.pth"


class PanDermViT(nn.Module):
    """PanDerm's ViT built with timm's BEiT, whose layout DermFM-Zero's vision tower matches key for
    key: layer scale, q/v biases, fixed 2-D sin-cos position embedding (kept frozen), no relative
    position bias; the class token after the final norm is the embedding (1024-d for ViT-L).
    For another img_size the position embedding is resampled to the new grid of patches.
    pretrained=False builds it with random weights (used when a saved best.pt is loaded next).
    size "tiny" is a 4-block, 64-wide ViT with random weights, which the tests train in seconds."""

    def __init__(self, pretrained: bool = False, path: str | None = None, img_size: int = 224, size: str = "large",
                 drop_path: float = 0.0):
        """drop_path: stochastic depth, each block skipped at random in training with a rate rising
        to this at the last block (PanDerm's own fine-tuning uses 0.2)."""
        super().__init__()
        import timm
        import torch
        if size not in ("large", "tiny"):
            raise ValueError(f"unknown ViT size {size!r}")
        if pretrained and size != "large":
            raise ValueError("only the ViT-L has pretrained weights (DermFM-Zero)")
        shape = {} if size == "large" else {"embed_dim": 64, "depth": 4, "num_heads": 2}
        path = path or DERMFM_ZERO_WEIGHTS
        self.net = timm.create_model("beit_large_patch16_224", pretrained=False, num_classes=0, global_pool="token",
                                     use_abs_pos_emb=True, use_rel_pos_bias=False, use_shared_rel_pos_bias=False,
                                     init_values=0.1, img_size=img_size, drop_path_rate=drop_path, **shape)
        if pretrained:
            sd = torch.load(path, map_location="cpu", weights_only=True)
            if img_size != 224:
                from timm.layers import resample_abs_pos_embed
                sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], (img_size // 16, img_size // 16),
                                                         num_prefix_tokens=1)
            missing, unexpected = self.net.load_state_dict(sd, strict=False)
            if unexpected or [k for k in missing if not k.endswith("k_bias")]:
                raise ValueError(f"DermFM-Zero weights do not fit: missing {missing}, unexpected {unexpected}")
        self.net.pos_embed.requires_grad_(False)
        self.num_features = self.net.num_features

    def train_only_top(self, k: int) -> None:
        """Partial fine-tuning (DECISIONS.md, section 11): freeze the patch embedding, the class
        token and every block but the top k; those k blocks and the final norm stay trainable.
        No frozen tensor needs a gradient, so autograd keeps no activations below block depth - k."""
        depth = len(self.net.blocks)
        if not 0 <= k <= depth:
            raise ValueError(f"model.train_blocks must be 0 to {depth}, not {k}")
        for name, p in self.net.named_parameters():
            top = name.startswith("norm.") or (name.startswith("blocks.") and int(name.split(".")[1]) >= depth - k)
            if not top:
                p.requires_grad_(False)

    def forward(self, x):
        return self.net(x)
