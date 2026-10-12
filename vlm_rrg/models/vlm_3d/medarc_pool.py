"""MedARC-inspired within-anatomy pool functions for the 3D VLM arm.

Two variants share the same VFM-centering saliency score (`s = 1 - cos(t_n,
centroid_k)` computed over each anatomy mask) but differ in output shape:

  * pool_anatomical_medarc_weighted(...)     -> (B, K, D)     same K as mean-pool
      Replaces mean_pool inside each anatomy with a saliency-weighted mean.
      Trivially interpretable: still one token per anatomy, but the token is
      biased toward atypical (outlier-in-anatomy) content instead of averaged.

  * pool_anatomical_medarc_selectmerge(...)  -> (B, L_max, D) variable L
      Full MedARC select+merge per anatomy: adaptive K_k primary tokens (top
      cumulative-mass), plus C_k merged context anchors. Total sequence length
      per sample depends on saliency structure of the input, capped by
      K_max_per_anatomy.

Both accept:
  tokens:  (B, N, D) bf16   -- cached whole-scan COLIPRI patch embeddings
  weights: (B, K, N) fp16   -- per-slot fractional patch occupancy (soft mask),
                               from image_route/scripts/extract_anatomical_token_labels.py.
                               Hard-thresholded at `weights_threshold` (default 0.5)
                               to obtain per-anatomy token sets.

Reference implementation (paper's official code):
  paper/MedARC/Qwen-VL-Series-Finetune/src/eval/eval_med_volume_dins_common.py
  _build_volume_dins_plan(): select via cumulative-mass tau + uniform-stride
    anchor sampling + nearest-anchor merge by cosine.
  _apply_volume_contextual_merge(): efficient scatter (index_add_ + bincount)
    residual mean-add pattern from Eq. 14 in the paper.

Deviations from the reference (documented, not accidents):
  1. Per-anatomy scope. MedARC scores tokens over the whole volume; we score
     within each anatomy mask. Rationale: preserves the anatomical arm's
     interpretability guarantee that each anatomy contributes >=1 token, and
     addresses the empirically-diagnosed bottleneck (mean-pool washes texture
     inside a lobe). `slot_overrides[k].dilate_patches` can additionally grow
     a slot's mask by `r` patches on the 24x24x24 patch grid before saliency
     scoring -- used by the lesion arm to widen the effective scope to
     "lesion + immediate peri-lesion context" so very small lesions (1-3
     patches) still contribute 8-15 tokens.
  2. VFM-only saliency. MedARC fuses vision-encoder attention + query-text
     similarity + 3DINO saliency. We have neither cached attention nor a query
     at report-generation inference time. We keep only the VFM-centering
     saliency (their strongest report-gen cue per Table 2 ablation) and use
     COLIPRI itself as the "VFM" -- its contrastively-pretrained token
     geometry is a reasonable local structural signal.
  3. Routing similarity uses token features (not attention keys) because
     COLIPRI attention keys are not persisted in the cache. Token features are
     from a contrastive encoder, so their cosine geometry is aligned with
     "what the encoder considers similar" -- a documented proxy.
  4. Merge in encoder space (pre-projector). MedARC does the residual-add
     after the projector; our pipeline is `pool -> projector`, so merging
     first is the natural placement. A linear-ish MLP projector approximately
     commutes with the residual add.
  5. K_max_per_anatomy cap on primary tokens. MedARC bounds K only through
     the cumulative-mass threshold tau; this port additionally caps at
     K_max_per_anatomy to prevent a single high-entropy anatomy (e.g. lung
     with diffuse disease) from consuming the whole output budget. Default
     K_max=8 is safety-valve territory; typical anatomies collect 1-4 primary
     tokens under tau=0.9. `slot_overrides[k].K_max` overrides per slot.
     Adaptive-K_max mode: with K_alpha > 0 and K_min_per_anatomy set, the cap
     becomes clip(ceil(K_alpha * n_k), K_min, K_max) per slot -- small
     anatomies keep the floor, large anatomies get proportionally more
     capacity. Old constant-cap behavior recovered by K_alpha=0.
  6. Per-anatomy softmax normalization. MedARC softmaxes each importance
     source over the whole-volume token grid; we softmax within each
     anatomy's token subset. This is the natural per-anatomy extension of the
     deviation in (1), not a separate choice, but formally it changes the
     probability normalization scope.
  7. Per-slot rho + C_max overrides via `slot_overrides`. Lesion slots use
     a larger rho (0.3 vs 0.05 default) so the anchor budget scales enough on
     the small masks typical of lesions; C_max caps that so a dilated
     lesion+context region can't emit more than ~16 tokens per slot.
  8. Anchor stride uses ceil(n_red / C_k) instead of floor. Under the paper's
     `n_red // C_k` formula, C_k > n_red / 2 collapses stride to 1, giving
     C_k adjacent anchors at the front of the redundant list -- opposite of
     the paper's uniform-stride intent. The ceil variant produces genuinely
     uniform strides across the redundant range. At the default rho=0.05 this
     is a no-op (C_k << n_red); the difference appears only for slots with
     high rho (lesion overrides).

Performance note: Variant B runs a Python B*K loop (~500 iterations at B=8,
K=63) with tensor ops inside. Not vectorized because per-anatomy token
counts are ragged. Adds ~0.1-0.3 s per forward on H100; acceptable next to
the LLM forward but worth revisiting if throughput becomes the bottleneck.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# 24x24x24 = 13824 patches per scan under the current COLIPRI 192^3 preprocess
# with 8-mm cubic patches. Must match medregion_preprocess.anatomical_pool.PATCH_GRID
# so the reshape used by _dilate_patch_mask lines up with the flatten order the
# extractor writes (numpy C-order `.reshape(-1)`).
_PATCH_GRID = 24


def _dilate_patch_mask(
    mask_1d: Tensor,          # (N=13824,) bool
    radius: int,
) -> Tensor:
    """Grow a bool patch mask by `radius` patches on the 24^3 patch grid.

    Reshapes the flattened mask back to (24, 24, 24) in C-order (matches the
    canonical flatten used by `medregion_preprocess.anatomical_pool.mask_to_patch_weights`
    which does `PATCH_GRID x PATCH_SIZE` nested numpy averaging then `.reshape(-1)`).
    Then a 3D max-pool with kernel=2r+1, stride=1, padding=r grows any True
    voxel by r patches in every direction (27 True voxels for a single hot
    voxel at r=1 away from boundary).

    Post-condition: output shape == input shape. HNC weight-roll invariance
    depends on this (`train.py` rolls weights alongside vision_embeds with
    `dims=0`; dilation lives inside the pool so the on-disk cache is untouched).
    """
    if radius <= 0:
        return mask_1d
    N = int(mask_1d.numel())
    assert N == _PATCH_GRID ** 3, \
        f"_dilate_patch_mask: expected {_PATCH_GRID**3} patches, got {N}"
    k = 2 * radius + 1
    grid = mask_1d.view(1, 1, _PATCH_GRID, _PATCH_GRID, _PATCH_GRID).float()
    dilated = F.max_pool3d(grid, kernel_size=k, stride=1, padding=radius) > 0.5
    out = dilated.view(-1)
    assert out.shape == mask_1d.shape, \
        f"_dilate_patch_mask: shape drift {tuple(out.shape)} != {tuple(mask_1d.shape)}"
    return out


def _weighted_centroids(
    tokens_normed: Tensor,   # (B, N, D) unit-normalized token features
    mask: Tensor,             # (B, K, N) bool -- per-anatomy hard membership
) -> Tensor:
    """Per-anatomy centroid = unit-norm of the mean of unit-norm tokens in mask.

    Returns (B, K, D). Empty masks yield a zero vector (F.normalize returns
    ~0 given all-zero input under eps>0), which the caller must guard against.
    """
    m_float = mask.to(tokens_normed.dtype)                     # (B, K, N)
    counts = m_float.sum(dim=-1).clamp_min(1.0)                # (B, K)
    weighted_sum = torch.einsum("bkn,bnd->bkd", m_float, tokens_normed)
    centroids = weighted_sum / counts.unsqueeze(-1)             # (B, K, D)
    return F.normalize(centroids, p=2, dim=-1, eps=1e-6)


def pool_anatomical_medarc_weighted(
    tokens: Tensor,                # (B, N, D)  bf16 (input dtype preserved on output)
    weights: Tensor,               # (B, K, N)  fp16
    T_vfm: float = 0.2,
    weights_threshold: float = 0.5,
    global_slot_ops: dict[int, str] | None = None,
    attn_pooler: nn.Module | None = None,
) -> tuple[Tensor, Tensor]:
    """Variant A: saliency-weighted mean, one token per anatomy.

    For each (b, k):
      mask_bk = weights[b, k] > weights_threshold
      centroid_bk = normalize(mean_{n in mask_bk} normalize(tokens[b, n]))
      s_n = 1 - cos(normalize(tokens[b, n]), centroid_bk)              # atypicality
      w_n = softmax(s_n / T_vfm) over n in mask_bk (rest set to -inf)
      pooled_bk = sum_n w_n * tokens[b, n]

    Empty anatomies get a zero pooled vector and presence=False.

    global_slot_ops: {slot_idx: op_name} for empty-ids slots. Overrides the
    per-slot output to match the Anat-63 arm's semantics:
      "mean"          -> arithmetic mean over all N patches
      "attn"          -> COLIPRI attn_pooler over all N patches (requires
                         `attn_pooler` arg to be non-None)
      "medarc_whole"  -> saliency-weighted mean over the whole volume
    See medregion_preprocess.anatomical_pool.classify_empty_ids_slots.

    Returns:
        pooled:   (B, K, D)  same dtype as input tokens
        presence: (B, K)     bool -- True iff the anatomy had any token above thr
    """
    B, N, D = tokens.shape
    K = weights.shape[1]
    assert weights.shape == (B, K, N), \
        f"weights shape {tuple(weights.shape)} != ({B}, {K}, {N})"

    ops: dict[int, str] = dict(global_slot_ops or {})
    if any(op == "attn" for op in ops.values()) and attn_pooler is None:
        raise ValueError(
            "global_slot_ops contains 'attn' but attn_pooler is None; "
            "load COLIPRI's AttentionPool1D and pass it in."
        )

    mask = weights > weights_threshold                                # (B, K, N) bool
    # "medarc_whole" slots: extend mask to cover the whole volume so the
    # saliency-weighted pool digests everything, not just the (empty) weights row.
    for k, op in ops.items():
        if op == "medarc_whole":
            mask[:, k, :] = True
    presence = mask.any(dim=-1)                                        # (B, K)

    # Do numerics in fp32; cast back at the end.
    t_f32 = tokens.float()
    t_normed = F.normalize(t_f32, p=2, dim=-1, eps=1e-6)              # (B, N, D)
    centroids = _weighted_centroids(t_normed, mask)                   # (B, K, D)

    cos_sim = torch.einsum("bkd,bnd->bkn", centroids, t_normed)       # (B, K, N)
    saliency = 1.0 - cos_sim                                          # (B, K, N)

    # Masked softmax over N.  Non-members go to -inf so they get 0 weight.
    logits = saliency / float(T_vfm)
    logits = logits.masked_fill(~mask, float("-inf"))
    softmax_w = torch.softmax(logits, dim=-1)                         # (B, K, N)
    # softmax of an all-(-inf) row produces NaN.  Zero those out so the einsum
    # does not propagate NaN into other rows of the pooled output.
    softmax_w = torch.where(
        presence.unsqueeze(-1),
        softmax_w,
        torch.zeros_like(softmax_w),
    )

    pooled = torch.einsum("bkn,bnd->bkd", softmax_w, t_f32)           # (B, K, D)

    # Override the pooled row for "mean" / "attn" slots to preserve the Anat-63
    # arm's traditional global tokens exactly (not the saliency-weighted version).
    # medarc_whole slots use the general path above; nothing extra needed here.
    for k, op in ops.items():
        if op == "mean":
            pooled[:, k, :] = t_f32.mean(dim=1)                        # (B, D)
            presence[:, k] = True
        elif op == "attn":
            with torch.no_grad():
                pool_dtype = next(attn_pooler.parameters()).dtype
                out = attn_pooler(tokens.to(pool_dtype))               # (B, D) or (B, 1, D)
            if out.dim() == 3:
                out = out.squeeze(1)
            pooled[:, k, :] = out.to(pooled.dtype)
            presence[:, k] = True

    return pooled.to(tokens.dtype), presence


def pool_anatomical_medarc_selectmerge(
    tokens: Tensor,                # (B, N, D)  bf16
    weights: Tensor,               # (B, K, N)  fp16
    tau: float = 0.9,
    rho: float = 0.05,
    T_vfm: float = 0.2,
    K_max_per_anatomy: int = 8,
    weights_threshold: float = 0.5,
    global_slot_ops: dict[int, str] | None = None,
    global_slot_C_max: int = 20,
    attn_pooler: nn.Module | None = None,
    include_whole_volume_digest: bool = True,
    slot_overrides: dict[int, dict[str, Any]] | None = None,
    K_min_per_anatomy: int | None = None,   # adaptive-K_max floor (defaults to K_max_per_anatomy = disabled)
    K_alpha: float = 0.0,                    # adaptive-K_max slope: K_max_eff = clip(ceil(K_alpha*n_k), K_min, K_max)
) -> tuple[Tensor, Tensor]:
    """Variant B: MedARC select+merge per anatomy, adaptive tokens per anatomy.

    Per anatomy k in each sample b:
      1. mask = weights[b, k] > weights_threshold  (n_k tokens)
         For k in global_slot_ops:
           op="mean" -> emit tokens.mean(0) as a single token (Anat-63 global_mean)
           op="attn" -> emit attn_pooler(tokens) as a single token (Anat-63 global_attn)
           op="medarc_whole" -> mask=True over all N patches, run MedARC below
         If `slot_overrides[k].dilate_patches > 0`, the bool mask (post-threshold)
         is grown by that many patches on the 24^3 patch grid BEFORE saliency
         scoring -- lets a small lesion (1-3 patches) claim its peri-lesion
         neighborhood so the pool budget lands at 8-16 tokens instead of 3-5.
      2. VFM-centering saliency -> importance P via softmax(s / T_vfm)
      3. Adaptive select: smallest K_k s.t. cumsum(sorted P) >= tau,
         capped at K_max_per_anatomy (or `slot_overrides[k].K_max`) and n_k
         -> primary tokens.
      4. Anchor selection: uniform-stride sample of C_k = max(rho * n_k, 1)
         from the redundant set (sorted by spatial index). Per-slot rho is
         `slot_overrides[k].rho` if set. For medarc_whole slots and the
         appended whole-volume digest, additionally capped at global_slot_C_max
         (default 20) -- else a whole-volume run with n_k=13824 would emit ~690
         anchors and drown the seq. `slot_overrides[k].C_max` further caps a
         specific slot (used by the lesion arm so a big dilated cyst can't emit
         more than ~16 tokens).
      5. Route each remaining redundant token to its nearest anchor via
         cosine similarity in the (COLIPRI) encoder feature space
      6. Residual mean-add merge:  merged_c = t_c + mean(t_i for i in S_c)
      7. Concat primary + merged, restore spatial order (within anatomy)

    If include_whole_volume_digest=True (default), additionally append a
    MedARC-selectmerge run over the WHOLE volume (K_max + global_slot_C_max
    tokens) at the end of every sample's sequence. This is a separate digest
    channel from the "mean"/"attn" slots and provides multi-token coverage of
    unlabeled anatomy (chest wall, subcutaneous fat, mediastinal soft tissue,
    breast findings, foreign bodies) that no VISTA slot captures individually.
    The lesion arm relies on this digest for encoder-driven detection when a
    lesion mask is empty -- there is intentionally NO per-lesion fallback here
    (would double-count with the parent anatomy slot's already-emitted tokens).

    Concatenate anatomies (in slot order) per sample, then right-pad to L_max
    across the batch.

    `slot_overrides`: optional {slot_idx: {"K_max": int, "rho": float,
    "dilate_patches": int, "C_max": int}} for per-slot MedARC knob overrides.
    All keys optional; unset keys fall back to the top-level values.

    Returns:
        padded:  (B, L_max, D)   same dtype as input tokens
        vmask:   (B, L_max)      bool -- True where a real token sits
    """
    B, N, D = tokens.shape
    K = weights.shape[1]
    assert weights.shape == (B, K, N), \
        f"weights shape {tuple(weights.shape)} != ({B}, {K}, {N})"

    device = tokens.device
    dtype = tokens.dtype
    ops: dict[int, str] = dict(global_slot_ops or {})
    if any(op == "attn" for op in ops.values()) and attn_pooler is None:
        raise ValueError(
            "global_slot_ops contains 'attn' but attn_pooler is None; "
            "load COLIPRI's AttentionPool1D and pass it in."
        )
    overrides: dict[int, dict[str, Any]] = dict(slot_overrides or {})

    # Optional appended digest: single MedARC-selectmerge pass over the whole
    # volume, shared across the batch. Computed AFTER the per-anatomy loop so
    # the per-scan primary_tokens don't dilute its output.
    _attn_out_by_b: dict[int, Tensor] = {}

    outputs: list[Tensor] = []
    for b in range(B):
        T_scan = tokens[b].float()                                     # (N, D)
        T_scan_normed = F.normalize(T_scan, p=2, dim=-1, eps=1e-6)     # (N, D)
        anatomy_pieces: list[Tensor] = []
        for k in range(K):
            op = ops.get(k)
            # --- direct-emit ops: no MedARC pipeline ---
            if op == "mean":
                anatomy_pieces.append(
                    T_scan.mean(dim=0, keepdim=True).to(dtype)          # (1, D)
                )
                continue
            if op == "attn":
                if b not in _attn_out_by_b:
                    with torch.no_grad():
                        pool_dtype = next(attn_pooler.parameters()).dtype
                        out = attn_pooler(tokens.to(pool_dtype))        # (B, D) or (B, 1, D)
                    if out.dim() == 3:
                        out = out.squeeze(1)
                    for bb in range(B):
                        _attn_out_by_b[bb] = out[bb].to(dtype)
                anatomy_pieces.append(_attn_out_by_b[b].unsqueeze(0))   # (1, D)
                continue

            # --- Per-slot overrides (lesion arm etc.); all keys optional
            ov = overrides.get(k, {})
            K_max_cap = int(ov.get("K_max", K_max_per_anatomy))
            K_min_floor = int(ov.get("K_min", K_min_per_anatomy)) \
                if K_min_per_anatomy is not None or "K_min" in ov \
                else K_max_cap
            K_alpha_slot = float(ov.get("K_alpha", K_alpha))
            rho_eff = float(ov.get("rho", rho))
            dilate_r = int(ov.get("dilate_patches", 0))
            C_max_slot = ov.get("C_max", None)

            # --- MedARC pipeline (per-anatomy or whole-volume when op=="medarc_whole") ---
            is_whole_volume = (op == "medarc_whole")
            if is_whole_volume:
                mask_k = torch.ones(N, dtype=torch.bool, device=device)
            else:
                mask_k = weights[b, k] > weights_threshold              # (N,) bool
                if dilate_r > 0:
                    mask_k = _dilate_patch_mask(mask_k, radius=dilate_r)
            n_k = int(mask_k.sum().item())
            if n_k == 0:
                continue

            # Adaptive K_max: clip(ceil(alpha * n_k), K_min, K_max). alpha=0
            # (default) disables adaptation -> K_max_eff = K_max_cap (old behavior).
            if K_alpha_slot > 0.0:
                import math as _math
                K_max_eff = max(K_min_floor,
                                min(K_max_cap,
                                    _math.ceil(K_alpha_slot * n_k)))
            else:
                K_max_eff = K_max_cap

            # Original spatial indices for this anatomy. `nonzero` returns
            # ascending indices, so we preserve spatial order by construction.
            orig_idx = torch.nonzero(mask_k, as_tuple=False).flatten()  # (n_k,)
            T_k = T_scan[orig_idx]                                      # (n_k, D)
            T_k_normed = T_scan_normed[orig_idx]                        # (n_k, D)

            # --- VFM-centering saliency (per-anatomy centroid)
            centroid = F.normalize(T_k_normed.mean(0), p=2, dim=-1, eps=1e-6)
            s_vfm = 1.0 - T_k_normed @ centroid                         # (n_k,)
            P = torch.softmax(s_vfm / float(T_vfm), dim=0)              # (n_k,)

            # --- Adaptive selection: smallest K_k such that cumsum(P) >= tau
            sortedP, order = P.sort(descending=True)                    # anatomy-local
            cum = sortedP.cumsum(0)
            reached = (cum >= tau).nonzero(as_tuple=False)
            K_k = int(reached[0].item()) + 1 if reached.numel() else n_k
            K_k = min(K_k, K_max_eff, n_k)
            primary_local = order[:K_k]                                 # anatomy-local idx
            redundant_local = order[K_k:]

            if redundant_local.numel() == 0:
                spatial_ord = orig_idx[primary_local].argsort()
                anatomy_pieces.append(T_k[primary_local][spatial_ord].to(dtype))
                continue

            # --- Anchor selection: uniform stride over redundant tokens sorted
            # by SPATIAL index (matches MedARC's `torch.nonzero(~primary_mask)`
            # ordering, which is ascending in the original flatten order).
            red_spatial = redundant_local[orig_idx[redundant_local].argsort()]
            n_red = int(red_spatial.numel())
            C_k = max(int(rho_eff * n_k), 1)
            C_k = min(C_k, n_red)
            if is_whole_volume:
                # Cap so a whole-volume run doesn't dump ~690 anchors.
                C_k = min(C_k, global_slot_C_max)
            if C_max_slot is not None:
                C_k = min(C_k, int(C_max_slot))
            # Stride = ceil(n_red / C_k), not floor. Paper's `n_red // C_k`
            # collapses to 1 when C_k > n_red/2, then `[:C_k]` slices out the
            # first C_k redundant tokens -- all adjacent, defeating uniform
            # stride. Ceil form gives genuine uniform spacing, but can produce
            # fewer than C_k positions when n_red is not a clean multiple of
            # step; we tighten C_k to the actual count so all downstream
            # accumulators (accum, bincount, means, merged) agree in shape.
            step = max(1, (n_red + C_k - 1) // C_k)
            anchor_positions = torch.arange(0, n_red, step, device=device)[:C_k]
            C_k = int(anchor_positions.numel())
            anchor_local = red_spatial[anchor_positions]                 # anatomy-local

            src_mask = torch.ones(n_red, dtype=torch.bool, device=device)
            src_mask[anchor_positions] = False
            source_local = red_spatial[src_mask]

            # --- Route sources to nearest anchor by cosine in encoder space
            if source_local.numel() > 0:
                sim = T_k_normed[source_local] @ T_k_normed[anchor_local].T
                assignments = sim.argmax(dim=-1)                         # (n_src,)

                # --- Residual mean-add merge (scatter pattern from the ref impl)
                accum = torch.zeros((C_k, D), dtype=torch.float32, device=device)
                accum.index_add_(0, assignments, T_k[source_local])
                counts = torch.bincount(assignments, minlength=C_k).float()
                counts_safe = counts.clamp_min(1.0)
                means = accum / counts_safe.unsqueeze(-1)                # (C_k, D)
                # Only add for anchors that actually received sources; keep the
                # rest identical to the raw anchor.
                nonempty = (counts > 0).unsqueeze(-1)
                merged = T_k[anchor_local] + torch.where(
                    nonempty, means, torch.zeros_like(means),
                )                                                        # (C_k, D)
            else:
                merged = T_k[anchor_local]

            # --- Concat primary + merged, restore spatial order within anatomy
            all_local = torch.cat([primary_local, anchor_local])          # (K_k + C_k,)
            all_feat = torch.cat([T_k[primary_local], merged])            # (K_k + C_k, D)
            spatial_ord = orig_idx[all_local].argsort()
            anatomy_pieces.append(all_feat[spatial_ord].to(dtype))

        # Optional whole-volume MedARC digest -- SEPARATE channel from any
        # op="medarc_whole" slot. Runs the same select+merge pipeline over all
        # 13824 patches with C_k capped at global_slot_C_max (default 20) so
        # the digest contributes at most K_max + global_slot_C_max tokens per
        # scan (28 with defaults). Provides multi-token coverage of unlabeled
        # tissue that the anatomy slots miss.
        if include_whole_volume_digest:
            # Whole volume: mask = all True, n_k = N. All indices are already
            # in spatial order so orig_idx = arange(N) and the spatial-sort
            # steps below reduce to identity operations.
            centroid = F.normalize(T_scan_normed.mean(0), p=2, dim=-1, eps=1e-6)
            s_vfm = 1.0 - T_scan_normed @ centroid                       # (N,)
            P = torch.softmax(s_vfm / float(T_vfm), dim=0)               # (N,)
            sortedP, order = P.sort(descending=True)
            cum = sortedP.cumsum(0)
            reached = (cum >= tau).nonzero(as_tuple=False)
            K_k = int(reached[0].item()) + 1 if reached.numel() else N
            K_k = min(K_k, K_max_per_anatomy, N)
            primary_local = order[:K_k]
            redundant_local = order[K_k:]

            if redundant_local.numel() == 0:
                spatial_ord = primary_local.argsort()                    # sort by original patch idx
                anatomy_pieces.append(T_scan[primary_local][spatial_ord].to(dtype))
            else:
                # For the digest, "spatial order" IS the original patch order.
                red_spatial = redundant_local.sort().values
                n_red = int(red_spatial.numel())
                C_k = max(int(rho * N), 1)
                C_k = min(C_k, n_red, global_slot_C_max)
                # ceil-stride + tighten C_k to actual count (see per-slot
                # loop comment). Digest defaults land right on a clean divisor
                # so this is a no-op today, but keeps the two anchor blocks
                # symmetric under future changes.
                step = max(1, (n_red + C_k - 1) // C_k)
                anchor_positions = torch.arange(0, n_red, step, device=device)[:C_k]
                C_k = int(anchor_positions.numel())
                anchor_local = red_spatial[anchor_positions]

                src_mask = torch.ones(n_red, dtype=torch.bool, device=device)
                src_mask[anchor_positions] = False
                source_local = red_spatial[src_mask]

                if source_local.numel() > 0:
                    sim = T_scan_normed[source_local] @ T_scan_normed[anchor_local].T
                    assignments = sim.argmax(dim=-1)
                    accum = torch.zeros((C_k, D), dtype=torch.float32, device=device)
                    accum.index_add_(0, assignments, T_scan[source_local])
                    counts = torch.bincount(assignments, minlength=C_k).float()
                    counts_safe = counts.clamp_min(1.0)
                    means = accum / counts_safe.unsqueeze(-1)
                    nonempty = (counts > 0).unsqueeze(-1)
                    merged = T_scan[anchor_local] + torch.where(
                        nonempty, means, torch.zeros_like(means),
                    )
                else:
                    merged = T_scan[anchor_local]

                all_local = torch.cat([primary_local, anchor_local])
                all_feat = torch.cat([T_scan[primary_local], merged])
                spatial_ord = all_local.argsort()
                anatomy_pieces.append(all_feat[spatial_ord].to(dtype))

        # Empty scan: no anatomy has ANY token above threshold. On CT-RATE
        # with VISTA-3D masks + K=63 (K=63 includes global slots that cover
        # everything) this cannot happen unless the mask file is corrupt. A
        # zero-vector fallback with vmask=True would (a) pass a bias-only
        # signal to the LLM (silently wrong) and (b) risk FA2 misbehaviour on
        # some backends when the vision block has exactly one masked-in token.
        # Fail loud instead so a corrupt mask is caught in dataloader, not in
        # the middle of training.
        if not anatomy_pieces:
            raise RuntimeError(
                f"pool_anatomical_medarc_selectmerge: sample {b} in the batch "
                f"has NO tokens above weights_threshold={weights_threshold} "
                f"for ANY of the {K} anatomies. This indicates a corrupt / "
                f"empty weights tensor. Check the scan's weights .pt file."
            )

        outputs.append(torch.cat(anatomy_pieces, 0))                     # (L_b, D)

    L_max = max(x.shape[0] for x in outputs)
    padded = torch.zeros((B, L_max, D), dtype=dtype, device=device)
    vmask = torch.zeros((B, L_max), dtype=torch.bool, device=device)
    for b, x in enumerate(outputs):
        L_b = x.shape[0]
        padded[b, :L_b] = x
        vmask[b, :L_b] = True
    return padded, vmask
