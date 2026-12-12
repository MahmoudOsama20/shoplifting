"""Frozen pretrained video encoders: a batch of uint8 windows -> per-time-step tokens.

Both expect 16 RGB frames normalised with the ImageNet mean and std and use 2-frame
tubelets, so a window gives 8 time steps; the spatial tokens of each step are averaged.
"""

from __future__ import annotations

import numpy as np
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ENCODERS = {
    # name: (Hugging Face checkpoint, input size, feature width)
    "vjepa2": ("facebook/vjepa2-vitl-fpc64-256", 256, 1024),
    "videomae": ("MCG-NJU/videomae-base-finetuned-kinetics", 224, 768),
}


class FrozenVideoEncoder:
    def __init__(self, name: str, device: str = "cuda", model=None):
        self.name = name
        self.checkpoint, self.size, self.dim = ENCODERS[name]
        self.device = device
        if model is None:
            if name == "vjepa2":
                from transformers import AutoModel as cls
                kw = {"attn_implementation": "sdpa"}
            else:
                from transformers import VideoMAEModel as cls
                kw = {}
            try:
                model = cls.from_pretrained(self.checkpoint, dtype=torch.float16, **kw)
            except TypeError:                                   # transformers < 4.56
                model = cls.from_pretrained(self.checkpoint, torch_dtype=torch.float16, **kw)
        self.model = model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        dtype = next(self.model.parameters()).dtype
        self.mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=dtype).view(1, 1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device, dtype=dtype).view(1, 1, 3, 1, 1)
        self.dtype = dtype

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.name == "vjepa2":
            if hasattr(self.model, "get_vision_features"):
                return self.model.get_vision_features(pixel_values_videos=x)
            try:
                return self.model(pixel_values_videos=x, skip_predictor=True).last_hidden_state
            except TypeError:
                return self.model(pixel_values_videos=x).last_hidden_state
        return self.model(pixel_values=x).last_hidden_state

    @torch.no_grad()
    def __call__(self, clips: np.ndarray) -> np.ndarray:
        """clips (B, T, size, size, 3) uint8 -> (B, T // 2, dim) float16."""
        b, t = clips.shape[:2]
        x = torch.from_numpy(clips).to(self.device).permute(0, 1, 4, 2, 3).to(self.dtype) / 255
        x = (x - self.mean) / self.std
        tokens = self._forward(x)
        if isinstance(tokens, (tuple, list)):
            tokens = tokens[0]
        steps = t // 2
        n = tokens.shape[1]
        if n % steps:                                  # a CLS token, if any, is dropped
            tokens = tokens[:, n % steps:]
            n = tokens.shape[1]
        tokens = tokens.reshape(b, steps, n // steps, tokens.shape[-1]).float().mean(2)
        return tokens.half().cpu().numpy()
