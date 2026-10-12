"""Frozen COLIPRI Primus-M 3D CT encoder.

Returns DENSE projected patch tokens ``(B, N, D)`` for LLaVA-style downstream
report generation, per Wald et al. (COLIPRI, arXiv:2510.15042v2), Section 4.1.

Number of tokens N depends on input spatial size and Primus-M's 8x8x8 patch:
    * 160^3 input -> (160/8)^3 = 8000 tokens   (paper's training resolution)
    * 192^3 input -> (192/8)^3 = 13824 tokens  (shipped preprocessor default)

We bypass the encoder's built-in attention pooler entirely (which is trained
for contrastive matching, not generation) and expose the raw projected patch
tokens the LLM will attend over.
"""
from __future__ import annotations

import torch
from einops import rearrange
from torch import nn


class ColipriEncoder(nn.Module):
    """Frozen wrapper around ``microsoft/colipri``'s Primus-M ViT.

    Input:  (B, 1, X, Y, Z) float in [-1, 1] (colipri-native preprocessing).
    Output: (B, N, 768) dense projected patch tokens.
    """

    OUTPUT_DIM: int = 768

    def __init__(self, freeze: bool = True) -> None:
        super().__init__()
        from colipri import get_model
        model = get_model(pretrained=True, image_only=True)
        # Keep only what we need for dense-token extraction. Drops the
        # attention pooler and text encoder from memory.
        self._backbone = model.image_encoder.backbone
        self._projector = model.image_encoder.projector
        del model  # release the discarded modules

        if freeze:
            for p in self._backbone.parameters():
                p.requires_grad_(False)
            for p in self._projector.parameters():
                p.requires_grad_(False)
            self._backbone.eval()
            self._projector.eval()
        self._frozen = freeze

    @property
    def output_dim(self) -> int:
        return self.OUTPUT_DIM

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: (B, 1, X, Y, Z) in [-1, 1].  returns (B, N, 768)."""
        # Backbone: (B, 1, X, Y, Z) -> (B, C, X', Y', Z') with X'=X/8 etc.
        feats = self._backbone(images)
        # 1x1x1 Conv3D projector: (B, C, X', Y', Z') -> (B, 768, X', Y', Z')
        feats = self._projector(feats)
        # Flatten spatial dims into a token sequence.
        tokens = rearrange(feats, "b c x y z -> b (x y z) c")
        return tokens

    def train(self, mode: bool = True):
        super().train(mode)
        if self._frozen:
            # Keep the frozen backbone in eval mode regardless of the outer
            # module's train flag (matters if it contains BN / stochastic depth).
            self._backbone.eval()
            self._projector.eval()
        return self
