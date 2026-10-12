"""Perceiver Resampler for whole-scan 3D CT tokens.

Flamingo-style (Alayrac et al. 2022, App. B.1.1) + Perceiver-IO (Jaegle 2021):
    - L learnable latent queries, N(0, 0.02²) init.
    - Depth D layers of: cross-attn(Q=latents, KV=cat[vision, latents]) + FFN,
      each with residual.
    - No separate latent-only self-attn; the paper's "latent queries in KV"
      IS the SA — latents attend to themselves via being in their own KV.

Used to reproduce arXiv:2608.08713 (Suprijadi et al., 2026)
whole-scan Option A: L=1728, D=3 (or 6), maps (B, 13824, 768) -> (B, 1728, d_llm).
"""
from __future__ import annotations

import math

import torch
from torch import nn


class PerceiverResamplerLayer(nn.Module):
    """One block: LN -> CrossAttn(Q=latents, KV=cat[vision, latents]) -> +res
                   LN -> FFN -> +res."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} not divisible by num_heads {num_heads}"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

        self.ffn_norm = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, latents: torch.Tensor, vision: torch.Tensor) -> torch.Tensor:
        """latents: (B, L, D), vision: (B, N, D). Returns (B, L, D)."""
        B, L, D = latents.shape
        N = vision.shape[1]
        H = self.num_heads

        q_in = self.q_norm(latents)
        kv_in = self.kv_norm(torch.cat([vision, latents], dim=1))  # (B, N+L, D)

        q = self.q_proj(q_in).view(B, L, H, self.head_dim).transpose(1, 2)      # (B, H, L, hd)
        k = self.k_proj(kv_in).view(B, N + L, H, self.head_dim).transpose(1, 2)  # (B, H, N+L, hd)
        v = self.v_proj(kv_in).view(B, N + L, H, self.head_dim).transpose(1, 2)

        attn = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn = attn.transpose(1, 2).reshape(B, L, D)                              # (B, L, D)
        latents = latents + self.o_proj(attn)

        latents = latents + self.ffn(self.ffn_norm(latents))
        return latents


class PerceiverResampler(nn.Module):
    """Bridges (B, N, in_dim=768) COLIPRI patch tokens to (B, L, out_dim=d_llm) latents.

    Architecture:
        vision_proj: Linear(in_dim, out_dim)        # 768 -> d_llm
        latents:     nn.Parameter(L, out_dim), N(0, 0.02²)
        depth × PerceiverResamplerLayer(out_dim, num_heads)
        final_norm:  LayerNorm(out_dim)
    """

    def __init__(
        self,
        in_dim: int = 768,
        out_dim: int = 2048,
        num_latents: int = 1728,
        depth: int = 3,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_latents = num_latents
        self.depth = depth

        self.vision_proj = nn.Linear(in_dim, out_dim)
        self.latents = nn.Parameter(torch.randn(num_latents, out_dim) * 0.02)
        self.layers = nn.ModuleList(
            [PerceiverResamplerLayer(out_dim, num_heads, mlp_ratio) for _ in range(depth)]
        )
        self.final_norm = nn.LayerNorm(out_dim)

        # Small-init the output linears in each layer (o_proj + ffn last) so
        # early training doesn't blast the LLM's activations at vision positions.
        for layer in self.layers:
            nn.init.normal_(layer.o_proj.weight, mean=0.0, std=0.01)
            nn.init.normal_(layer.ffn[-1].weight, mean=0.0, std=0.01)
            nn.init.zeros_(layer.ffn[-1].bias)

    @property
    def out_tokens(self) -> int:
        return self.num_latents

    def forward(self, vision: torch.Tensor) -> torch.Tensor:
        """vision: (B, N, in_dim). Returns (B, L, out_dim).

        The whole resampler runs in its OWN weight dtype with autocast DISABLED.
        HF Trainer wraps every forward in bf16 autocast; without this guard that
        autocast silently downcasts these Linears -- and the N+L=15552-key
        attention softmax -- to bf16 even though the weights are fp32, defeating
        `projector_dtype: fp32`. During the projector warmup that produced an
        overflowing gradient (fp32 grad-norm -> inf), which HF's clip then turned
        into NaN weights and killed the run (the observed loss=0 / grad_norm=nan
        divergence). Running the resampler in fp32 removes that overflow at the
        source; the tiny throughput cost is recovered by TF32 (set in train.main).
        """
        compute_dtype = self.vision_proj.weight.dtype
        with torch.autocast(device_type=vision.device.type, enabled=False):
            vision = self.vision_proj(vision.to(compute_dtype))          # (B, N, D)
            B = vision.shape[0]
            latents = self.latents.unsqueeze(0).expand(B, -1, -1).contiguous()  # (B, L, D)
            for layer in self.layers:
                latents = layer(latents, vision)
            latents = self.final_norm(latents)
        return latents
