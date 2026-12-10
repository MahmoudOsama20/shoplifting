"""Model definitions. Every model maps (B, 3, T, H, W) to one logit per clip (B,)."""

from __future__ import annotations

MODELS = ("r2plus1d", "cnn_rnn", "transformer")


def build_model(name: str, **kwargs):
    if name == "r2plus1d":
        from .r2plus1d import R2Plus1D
        return R2Plus1D(**kwargs)
    if name == "cnn_rnn":
        from .cnn_rnn import CNNRNN
        return CNNRNN(**kwargs)
    if name == "transformer":
        from .video_transformer import VideoTransformer
        return VideoTransformer(**kwargs)
    raise ValueError(f"unknown model {name!r}; choose from {MODELS}")


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
