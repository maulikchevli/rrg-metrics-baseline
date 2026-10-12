"""3D port of Token-Shuffle (Ma et al. 2025, arXiv:2504.17789).

The paper's input-side operation, adapted from 2D (s x s) to 3D (s x s x s):

    1. Per-token squeeze MLP: (B, N, D) -> (B, N, D')  with D' ~= D / s^3.
    2. Spatial unshuffle: reshape N = gx * gy * gz to a 3D grid, then collapse
       each s x s x s neighbourhood into a single super-token by concatenating
       its s^3 tokens along the channel dim. Result: (B, N/s^3, s^3 * D').
    3. Optional linear projection back to D if s^3 * D' != D (only when D is
       not divisible by s^3).
    4. `n_mlp_blocks` residual MLP blocks at width D for feature fusion.

Only the INPUT side is implemented -- our downstream is text generation, so
Token-Unshuffle (which reconstructs the s x s x s block for image output)
isn't needed. Trainable end-to-end.
"""
from __future__ import annotations

import torch
from torch import nn
from einops import rearrange


class _ResidualMLP(nn.Module):
    """Two-linear GELU block with a residual add. Matches the paper's default
    "MLP block" (Sec 3.5: two linear projections with GELU activation)."""

    def __init__(self, dim: int, mult: int = 2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * mult)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * mult, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(x)))


class TokenShuffle3D(nn.Module):
    """Ma et al. 2025 Token-Shuffle, 3D variant.

    Reduces (B, N, D) with N = gx*gy*gz to (B, N/s^3, D) via a per-token
    channel squeeze + s^3-neighbourhood concat + optional projection + residual
    MLPs.

    Parameters
    ----------
    dim
        Feature dim of input tokens (and of output tokens; preserved).
    shuffle_size
        Cubic window `s`. Each of `grid[i]` must be divisible by `s`.
    grid
        Spatial layout the flat N-token sequence corresponds to. For COLIPRI
        192^3 with patch 8, this is (24, 24, 24). Token index in the input is
        assumed to be raster-scan gx-major / gz-minor (verified against
        `primus.py` rearrange order).
    num_mlp_blocks
        Number of residual MLP blocks applied after the shuffle. Paper default
        is 2 (Sec 3.5: "we use n = 2 MLP blocks").
    """

    def __init__(
        self,
        dim: int,
        shuffle_size: int,
        grid: tuple[int, int, int],
        num_mlp_blocks: int = 2,
    ) -> None:
        super().__init__()
        gx, gy, gz = grid
        if not all(g % shuffle_size == 0 for g in grid):
            raise ValueError(
                f"grid {grid} not divisible by shuffle_size {shuffle_size}"
            )
        self.dim = dim
        self.shuffle_size = shuffle_size
        self.grid = grid
        self.s3 = shuffle_size ** 3

        # Per-token squeeze: dim -> d_inter. Choose d_inter so s^3 * d_inter is
        # close to dim; final Linear cleans up the remainder if not exact.
        d_inter = max(1, dim // self.s3)
        self.d_inter = d_inter
        self.cat_dim = self.s3 * d_inter

        # 2-linear GELU MLP for the squeeze, matching the paper's "MLP" primitive.
        self.squeeze = nn.Sequential(
            nn.Linear(dim, d_inter),
            nn.GELU(),
            nn.Linear(d_inter, d_inter),
        )

        # Only used if the squeeze can't be sized to hit `dim` exactly after
        # concat. Identity when cat_dim == dim.
        self.post_cat: nn.Module
        if self.cat_dim == dim:
            self.post_cat = nn.Identity()
        else:
            self.post_cat = nn.Linear(self.cat_dim, dim)

        self.blocks = nn.ModuleList([
            _ResidualMLP(dim, mult=2) for _ in range(num_mlp_blocks)
        ])

        # Small-init the last squeeze linear and the post_cat (if present) so
        # early steps don't smash the projector's near-identity init. Mirrors
        # the `Projector.fc2` init trick at model.py:36-37.
        nn.init.normal_(self.squeeze[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.squeeze[-1].bias)
        if isinstance(self.post_cat, nn.Linear):
            nn.init.normal_(self.post_cat.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.post_cat.bias)

        # Precompute the einops pattern so it's a single self.pattern lookup at
        # forward time. Using named axes makes the intent explicit vs. a raw
        # .reshape().permute() dance.
        self._pattern = (
            "b (gx s1) (gy s2) (gz s3) d -> b (gx gy gz) (s1 s2 s3 d)"
        )
        gx_out, gy_out, gz_out = (g // shuffle_size for g in grid)
        self._pattern_kwargs = dict(
            gx=gx_out, gy=gy_out, gz=gz_out,
            s1=shuffle_size, s2=shuffle_size, s3=shuffle_size,
        )
        self._out_tokens = gx_out * gy_out * gz_out

    @property
    def out_tokens(self) -> int:
        return self._out_tokens

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, shuffle_size={self.shuffle_size}, "
            f"grid={self.grid}, out_tokens={self._out_tokens}, "
            f"d_inter={self.d_inter}, post_cat="
            f"{'Linear' if isinstance(self.post_cat, nn.Linear) else 'Identity'}"
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # (B, N, D) -> per-token squeeze (B, N, d_inter)
        B, N, D = tokens.shape
        gx, gy, gz = self.grid
        if N != gx * gy * gz:
            raise ValueError(
                f"got N={N}, expected {gx*gy*gz} for grid={self.grid}"
            )
        if D != self.dim:
            raise ValueError(f"got D={D}, expected {self.dim}")

        x = self.squeeze(tokens)
        # Reshape to spatial cube for the einops rearrange.
        x = x.reshape(B, gx, gy, gz, self.d_inter)
        # Unshuffle: (B, gx, gy, gz, d) -> (B, gx/s * gy/s * gz/s, s^3 * d)
        x = rearrange(x, self._pattern, **self._pattern_kwargs)
        # Reproject to D if cat_dim mismatched (e.g., D=768, s=3 -> cat=756).
        x = self.post_cat(x)
        for block in self.blocks:
            x = block(x)
        return x
