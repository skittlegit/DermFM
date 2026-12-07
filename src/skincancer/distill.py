"""The teacher of SkinNet-KD (DECISIONS.md, section 19): PanDerm's seeds, frozen, their
probabilities averaged, scoring the very crop the student trains on (Beyer et al., "Knowledge
distillation: A good teacher is patient and consistent", CVPR 2022).

The student's images arrive normalised for the student; the teacher undoes that normalisation and
applies its own (DermFM-Zero's mean and std 0.5), so both see the same pixels.
"""
from __future__ import annotations

import copy
from pathlib import Path

import torch
import yaml

from . import runs
from .data.dataset import NORMS


class Teacher:
    """run_dirs: folders with config.yaml and best.pt (e.g. checkpoints/panderm/s0). Their classes
    and image size must match the student's. On the GPU the teacher runs in half precision."""

    def __init__(self, run_dirs: list[str], student_cfg: dict, dev: torch.device, temperature: float = 1.0):
        if not run_dirs:
            raise ValueError("train.kd.teacher lists no runs")
        self.temperature, self.half, self.models = float(temperature), dev.type == "cuda", []
        norms = set()
        for d in run_dirs:
            cfg = yaml.safe_load((Path(d) / "config.yaml").read_text(encoding="utf-8"))
            if runs.classes_of(cfg) != runs.classes_of(student_cfg):
                raise ValueError(f"teacher {d} has classes {runs.classes_of(cfg)}, the student {runs.classes_of(student_cfg)}")
            if cfg["data"]["img_size"] != student_cfg["data"]["img_size"]:
                raise ValueError(f"teacher {d} sees {cfg['data']['img_size']} px, the student {student_cfg['data']['img_size']}")
            cfg = copy.deepcopy(cfg)
            cfg["model"]["grad_checkpointing"] = False   # it only predicts: no gradients to save memory for
            m = runs.build_model(cfg, init_weights=False)
            m.load_state_dict(torch.load(Path(d) / "best.pt", map_location="cpu"))
            m.requires_grad_(False)
            m = m.to(dev).eval()
            self.models.append(m.half() if self.half else m)
            norms.add(cfg["data"].get("norm", "imagenet"))
        if len(norms) != 1:
            raise ValueError(f"the teacher's runs use different normalisations: {sorted(norms)}")
        (s_mean, s_std), (t_mean, t_std) = NORMS[student_cfg["data"].get("norm", "imagenet")], NORMS[norms.pop()]
        as_t = lambda v: torch.tensor(v, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
        # x_teacher = (x_student * s_std + s_mean - t_mean) / t_std
        self.scale = as_t(s_std) / as_t(t_std)
        self.shift = (as_t(s_mean) - as_t(t_mean)) / as_t(t_std)

    def to_teacher(self, x: torch.Tensor) -> torch.Tensor:
        return x.float() * self.scale + self.shift

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Averaged probabilities at the temperature, float32, one row per image."""
        xt = self.to_teacher(x)
        xt = xt.half() if self.half else xt
        return torch.stack([torch.softmax(m(xt).float() / self.temperature, 1) for m in self.models]).mean(0)
