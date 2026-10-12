"""LLaVA-style ColipriQwenRRG: frozen Primus-M -> 2-layer MLP -> LoRA'd base LLM.

Faithful to Wald et al. (COLIPRI, arXiv:2510.15042v2, Section 4.1) plus the
LoRA + memory-fit engineering from ``paper/colipri_qwen_rrg_project_brief.md``.

Concretely:
  * COLIPRI encoder frozen, emits dense (B, N, 768) projected patch tokens
    (N = 8000 for 160^3 input, 13824 for 192^3).
  * 2-layer MLP projector (768 -> d_llm -> d_llm), fp/bf16, trainable.
  * Base LLM (e.g. Qwen2.5-32B), LoRA on q/k/v/o proj (r=16, alpha=32).
  * Forward: cat([projected_vision_embeds, text_embeds], dim=1); labels
    = -100 on the vision positions; standard causal LM loss on text.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from vlm_rrg.models.vlm_3d.medarc_pool import (
    pool_anatomical_medarc_selectmerge,
    pool_anatomical_medarc_weighted,
)
from vlm_rrg.models.vlm_3d.perceiver import PerceiverResampler
from vlm_rrg.models.vlm_3d.token_shuffle import TokenShuffle3D


def _llm_hidden_size(llm) -> int:
    """Return the decoder hidden size, handling Qwen3-VL's nested `text_config`."""
    if hasattr(llm.config, "hidden_size") and llm.config.hidden_size is not None:
        return int(llm.config.hidden_size)
    if hasattr(llm.config, "text_config") and hasattr(llm.config.text_config, "hidden_size"):
        return int(llm.config.text_config.hidden_size)
    raise AttributeError(
        f"cannot determine hidden_size from {type(llm.config).__name__}"
    )


class Projector(nn.Module):
    """2-layer MLP bridge: 768 -> hidden -> d_llm.

    Follows the brief exactly: Linear(768, d_llm) -> GELU -> Linear(d_llm, d_llm).
    Small-init on the OUTPUT layer so early training doesn't disrupt the frozen
    LLM's activations at the vision positions.
    """

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(out_dim, out_dim)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class ColipriQwenRRG(nn.Module):
    """Frozen COLIPRI encoder + trainable projector + LoRA'd LLM. LLaVA-style.

    Parameters
    ----------
    llm : PreTrainedModel
        Wrapped Qwen (already LoRA'd via peft.get_peft_model by the caller).
        The outer layer (train.py) manages device_map / dtype / peft config.
    tokenizer : PreTrainedTokenizerBase
        Used for pad_token_id and generation stop tokens.
    encoder : ColipriEncoder
        Frozen 3D vision encoder from vlm_rrg.models.vlm_3d.encoder.
    projector : Projector
        Trainable 2-layer MLP.
    encoder_dtype : torch.dtype
        Autocast dtype for the (fp32-native) COLIPRI forward.
    """

    # HF Trainer checks these to decide whether to wrap in nn.DataParallel/DDP
    # when multiple GPUs are visible.
    #
    # Single-GPU mode: `model_parallel = True` tells HF Trainer to skip DP/DDP
    #   wrapping (each device_map={"":0} places entire model on GPU 0; wrapping
    #   would cause OOM + StopIteration in projector-parameter iteration on
    #   replicated copies).
    #
    # DDP mode (torchrun --nproc_per_node=N): each rank loads a full replica
    #   via device_map={"":LOCAL_RANK}. Then we set `model_parallel = False`
    #   at instance-init time so HF Trainer WRAPS in DDP. See build_model in
    #   train.py — it flips the flag based on WORLD_SIZE.
    is_parallelizable = True
    model_parallel = True  # instance-level override in train.py:build_model
    supports_gradient_checkpointing = True

    def __init__(
        self,
        llm: nn.Module,
        tokenizer,
        encoder: nn.Module | None,
        projector: Projector | None,
        encoder_dtype: torch.dtype = torch.bfloat16,
        vision_pool_mode: str = "none",
        perceiver_kwargs: dict | None = None,
        use_vision_sentinels: bool = False,
        use_chat_template: bool = False,
        num_anatomies: int | None = None,
        medarc_kwargs: dict | None = None,
        global_slot_ops: dict[int, str] | None = None,
    ) -> None:
        """`encoder=None` means we won't run COLIPRI online; caller must feed
        precomputed vision_embeds into every forward()/generate() call.

        `vision_pool_mode` reduces the vision token sequence before projection.
        Maps to granularity levels in the original conditioning-design plan
        (Global / Anatomical / Lesion). Currently supported:
          - "none"             : keep all patch tokens (13824 for COLIPRI 192^3)
          - "mean_1token"      : plain arithmetic mean -> 1 token
          - "attn_pool_1token" : COLIPRI's pretrained AttentionPool1D
                                 (embed_dim=768, num_heads=12), FROZEN. This
                                 matches the paper's own Global head instead of
                                 a rough mean-pool approximation.
          - "token_shuffle_<s>" : 3D Token-Shuffle (Ma et al. 2025) with cubic
                                 window s in {2,3,4,6,8,12}. Reduces 13824
                                 tokens to (24/s)^3. Trainable pool.
          - "perceiver"        : Flamingo-style Perceiver Resampler
                                 (Suprijadi et al. arXiv:2608.08713, 2026).
                                 REPLACES the MLP projector: goes 768 -> d_llm
                                 AND compresses to L latents in one module.
                                 Init via `perceiver_kwargs` field on config.
          - "anatomical_medarc_weighted"    : MedARC-style saliency-weighted
                                 mean-pool within each anatomy mask. Same
                                 output shape as "anatomical" (K tokens) but
                                 replaces the arithmetic mean with a softmax
                                 over per-token VFM-centering saliency (1 -
                                 cos(token, anatomy_centroid)). Requires
                                 whole-scan (13824, 768) tokens + a (K, 13824)
                                 weights cache from
                                 image_route/scripts/extract_anatomical_token_labels.py.
                                 See vlm_rrg/models/vlm_3d/medarc_pool.py.
          - "anatomical_medarc_selectmerge" : MedARC select+merge per anatomy.
                                 Adaptive K_k primary tokens (cumulative-mass
                                 threshold tau) plus C_k merged context anchors,
                                 per anatomy. Output length is variable per
                                 sample; forward() pads to L_max and drives
                                 attention_mask off the pool's returned bool
                                 vmask instead of `presence`. Same weights cache
                                 requirement as _weighted.

        `use_vision_sentinels`: if True, embed <|vision_start|> and <|vision_end|>
          from the tokenizer around the vision block. Required when using a VLM-
          instruct LLM (e.g. Qwen3-VL-2B-Instruct) whose learned attention priors
          fire on these sentinels. No-op if the tokenizer doesn't have them.
        """
        super().__init__()
        self.llm = llm
        self.tokenizer = tokenizer
        self.encoder = encoder
        self.projector = projector
        self._encoder_dtype = encoder_dtype
        # For vision_pool_mode="anatomical" this is the expected/desired K.
        # The cache on disk may hold K_cache >= num_anatomies slots (superset
        # design); tokens and presence are sliced to :num_anatomies at forward.
        self.num_anatomies = num_anatomies
        self._pad_id: int = tokenizer.pad_token_id
        # Cache projector dtype at init so we don't rely on next(parameters())
        # inside forward -- DataParallel replicas can silently break that idiom,
        # and we want a hard, non-fragile reference. bf16 is set by train.py
        # after construction; refresh explicitly there if it changes.
        self._projector_dtype = torch.bfloat16
        _valid = (
            "none", "mean_1token", "attn_pool_1token", "perceiver", "anatomical",
            "anatomical_medarc_weighted", "anatomical_medarc_selectmerge",
        )
        if vision_pool_mode not in _valid and not vision_pool_mode.startswith("token_shuffle_"):
            raise ValueError(f"unknown vision_pool_mode: {vision_pool_mode!r}")
        self.vision_pool_mode = vision_pool_mode

        # All anatomical variants pool per-anatomy and rely on presence (or a
        # per-token vmask, for select+merge) -- sentinel wrapping and the
        # chat-template splice would misalign that mask. Hard-forbid both.
        self._is_anatomical_family = (
            vision_pool_mode == "anatomical"
            or vision_pool_mode.startswith("anatomical_medarc_")
        )
        if self._is_anatomical_family and use_vision_sentinels:
            raise ValueError(
                f"vision_pool_mode={vision_pool_mode!r} is incompatible with "
                f"use_vision_sentinels=True (presence bits would misalign)."
            )
        if self._is_anatomical_family and use_chat_template:
            raise ValueError(
                f"vision_pool_mode={vision_pool_mode!r} currently supports only "
                f"the concat path (use_chat_template=False)."
            )

        # MedARC pool hyperparameters (only consumed by the medarc variants).
        # Defaults follow the paper's official code
        # (paper/MedARC/.../src/eval/eval_med_volume_dins_common.py:build_parser).
        _default_medarc = {
            "T_vfm": 0.2,
            "tau": 0.9,
            "rho": 0.05,
            "K_max_per_anatomy": 8,
            "K_min_per_anatomy": None,           # adaptive K_max floor (defaults to K_max => disabled)
            "K_alpha": 0.0,                       # adaptive K_max slope: ceil(K_alpha * n_k)
            "weights_threshold": 0.5,
            "global_slot_C_max": 20,             # cap on anchors for whole-volume slots
            "include_whole_volume_digest": True,  # append MedARC digest over whole vol (Variant B only)
            "slot_overrides": None,               # {slot_idx: {"K_max","K_min","K_alpha","rho","dilate_patches","C_max"}}
        }
        _medarc = dict(_default_medarc)
        _medarc.update(medarc_kwargs or {})
        self.medarc_kwargs = _medarc
        # Empty-ids slot classification: {slot_idx: "mean"|"attn"|"medarc_whole"}.
        # Passed through from train.py's `build_model` after parsing the YAML.
        # "mean" and "attn" preserve the Anat-63 arm's traditional globals
        # exactly; "medarc_whole" fallback runs MedARC over the whole volume.
        self.global_slot_ops: dict[int, str] = dict(global_slot_ops or {})
        # Lazy-load COLIPRI's AttentionPool1D iff a slot is classified as "attn"
        # AND we're actually running a medarc pool mode. Otherwise skip -- the
        # existing `attn_pool_1token` branch handles that path separately.
        self._medarc_attn_pooler: nn.Module | None = None
        if (vision_pool_mode.startswith("anatomical_medarc_")
                and any(op == "attn" for op in self.global_slot_ops.values())):
            self._medarc_attn_pooler = self._build_pretrained_attn_pooler()
            for p in self._medarc_attn_pooler.parameters():
                p.requires_grad_(False)
            self._medarc_attn_pooler.eval()
            print(f"[model] loaded frozen COLIPRI AttentionPool1D for medarc "
                  f"'attn' slot(s)", flush=True)
        if vision_pool_mode.startswith("anatomical_medarc_"):
            print(f"[model] medarc pool hyperparameters: {self.medarc_kwargs}",
                  flush=True)
            print(f"[model] empty-ids slot ops (from labels YAML): "
                  f"{sorted(self.global_slot_ops.items())}", flush=True)

        # Perceiver Resampler: replaces the MLP projector entirely (goes
        # in_dim -> out_dim AND compresses to L latents in one module).
        # When active, self.projector is bypassed at forward time.
        self.perceiver: PerceiverResampler | None = None
        if vision_pool_mode == "perceiver":
            pk = dict(perceiver_kwargs or {})
            pk.setdefault("in_dim", 768)
            pk.setdefault("out_dim", _llm_hidden_size(llm))
            pk.setdefault("num_latents", 1728)
            pk.setdefault("depth", 3)
            pk.setdefault("num_heads", 16)
            self.perceiver = PerceiverResampler(**pk)
            print(f"[model] initialized PerceiverResampler({pk}) "
                  f"-> {self.perceiver.out_tokens} tokens", flush=True)

        # Vision sentinels (Qwen3-VL learned inductive bias on these tokens).
        # Under chat template mode, sentinels come from the template itself —
        # DO NOT double them via _wrap_with_sentinels. Force sentinels off
        # when chat template is on.
        self.use_chat_template = use_chat_template
        if use_chat_template and use_vision_sentinels:
            print("[model] chat template active -> disabling manual sentinel "
                  "wrapping (template supplies its own <|vision_start|/end|>)")
            use_vision_sentinels = False
        self.use_vision_sentinels = use_vision_sentinels
        self._vstart_id: int | None = None
        self._vend_id: int | None = None
        if use_vision_sentinels:
            for name, attr in (("<|vision_start|>", "_vstart_id"),
                               ("<|vision_end|>", "_vend_id")):
                tid = tokenizer.convert_tokens_to_ids(name)
                if tid is None or tid == tokenizer.unk_token_id:
                    print(f"[model] WARN: tokenizer has no {name}; "
                          f"sentinels disabled for this side")
                else:
                    setattr(self, attr, int(tid))
            if self._vstart_id is not None and self._vend_id is not None:
                print(f"[model] vision sentinels active: "
                      f"start={self._vstart_id} end={self._vend_id}")

        # Chat template mode requires <|image_pad|> for the splice location.
        self._image_pad_id: int | None = None
        if use_chat_template:
            tid = tokenizer.convert_tokens_to_ids("<|image_pad|>")
            if tid is None or tid == tokenizer.unk_token_id:
                raise ValueError(
                    "use_chat_template=True but tokenizer has no <|image_pad|>. "
                    "Use a Qwen3-VL-Instruct family tokenizer."
                )
            self._image_pad_id = int(tid)
            print(f"[model] chat template active: image_pad_id={self._image_pad_id}")

        # For attn_pool_1token, instantiate COLIPRI's AttentionPool1D and load
        # its pretrained weights from the released microsoft/colipri checkpoint.
        # Frozen (matches how COLIPRI's own encoder uses it downstream).
        self.attn_pooler: nn.Module | None = None
        if vision_pool_mode == "attn_pool_1token":
            self.attn_pooler = self._build_pretrained_attn_pooler()
            for p in self.attn_pooler.parameters():
                p.requires_grad_(False)
            self.attn_pooler.eval()
            print(f"[model] loaded frozen COLIPRI AttentionPool1D "
                  f"(embed_dim=768, num_heads=12)", flush=True)

        # For token_shuffle_<s>, build a trainable TokenShuffle3D. Grid is
        # (24,24,24) for the current COLIPRI 192^3 preprocess (Primus patch=8);
        # forward() asserts N matches so a mis-set image_size fails loud.
        self.token_shuffle: TokenShuffle3D | None = None
        if vision_pool_mode.startswith("token_shuffle_"):
            try:
                s = int(vision_pool_mode.split("_")[-1])
            except ValueError as e:
                raise ValueError(
                    f"token_shuffle_<s> requires integer s, got "
                    f"{vision_pool_mode!r}"
                ) from e
            self.token_shuffle = TokenShuffle3D(
                dim=768, shuffle_size=s, grid=(24, 24, 24),
            )
            print(f"[model] initialized TokenShuffle3D(s={s}, dim=768, "
                  f"grid=(24,24,24)) -> {self.token_shuffle.out_tokens} tokens",
                  flush=True)

    @staticmethod
    def _build_pretrained_attn_pooler() -> nn.Module:
        """Instantiate colipri.pooling.AttentionPool1D and load pretrained
        weights from the released microsoft/colipri image encoder. Bypasses
        loading the whole COLIPRI model into memory a second time by grabbing
        just the pooler submodule.

        Env-var hack (mirrors scripts/extract_anatomical_pooled_embeddings.py):
        huggingface_hub's httpx breaks on the SOCKS proxy env vars that other
        tools set on this box. Unset the SOCKS-family vars (keep the HTTP
        proxy) before the get_model call.
        """
        import os
        for _k in ("ftp_proxy", "FTP_PROXY", "all_proxy", "ALL_PROXY", "grpc_proxy"):
            os.environ.pop(_k, None)
        from colipri import get_model
        from colipri.pooling import AttentionPool1D
        pooler = AttentionPool1D(embed_dim=768, num_heads=12)
        # get_model with image_only=True loads the same image encoder we already
        # use for extraction; its .pooler carries the trained AttentionPool1D
        # weights we want. Doing this once at init is cheap (~1-2 s).
        src = get_model(pretrained=True, image_only=True)
        pooler.load_state_dict(src.image_encoder.pooler.state_dict())
        del src
        return pooler

    # ---------------------------------------------------------------- helpers

    def _pool_vision_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, N, D) -> (B, N', D). Applied before projector so pooling happens
        in the 768-dim COLIPRI space, not the LLM hidden space."""
        if self.vision_pool_mode == "none":
            return tokens
        if self.vision_pool_mode == "anatomical":
            # Pooling done offline by scripts/extract_anatomical_pooled_embeddings.py;
            # `tokens` arrives as (B, K, 768) already aggregated per anatomy slot.
            return tokens
        if self.vision_pool_mode == "mean_1token":
            return tokens.mean(dim=1, keepdim=True)  # (B, 1, D)
        if self.vision_pool_mode == "attn_pool_1token":
            # AttentionPool1D returns (B, D) after squeezing the query dim; add
            # it back so downstream projection stays consistent with (B, N', D).
            with torch.no_grad():
                pooled = self.attn_pooler(tokens.to(next(self.attn_pooler.parameters()).dtype))
            return pooled.unsqueeze(1).to(tokens.dtype)  # (B, 1, D)
        if self.token_shuffle is not None:
            # Trainable: keep gradients. Cast to the pool's dtype (bf16 after
            # train.py placement) so the linear layers run in the same precision
            # as the projector; result cast back to tokens' dtype for the
            # projector call downstream.
            pool_dtype = self.token_shuffle.squeeze[0].weight.dtype
            pooled = self.token_shuffle(tokens.to(pool_dtype))
            return pooled.to(tokens.dtype)
        raise ValueError(f"unknown vision_pool_mode: {self.vision_pool_mode!r}")

    def _project_vision(self, volumes: torch.Tensor) -> torch.Tensor:
        """volumes -> (B, N', d_llm) projected patch tokens. Autocast keeps
        the fp32 COLIPRI weights + bf16 inputs consistent (same behavior
        HF Trainer gives us during training; explicit here so infer works too).

        Online-encode path never uses the medarc modes (they require a
        precomputed (K, N) weights cache), so the second returned value is
        always None and can be discarded here.
        """
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=self._encoder_dtype):
            tokens = self.encoder(volumes.float())  # (B, N, 768)
        embeds, vmask = self._pool_and_project(tokens)
        assert vmask is None, (
            f"Online-encode path (_project_vision) returned a non-None vmask "
            f"from vision_pool_mode={self.vision_pool_mode!r}. Medarc modes "
            f"require a precomputed weights cache and must not be reached here."
        )
        return embeds

    def _project_cached_embeds(
        self, tokens: torch.Tensor, weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Fast path when the caller pre-computed COLIPRI patch tokens.
        Input: (B, N, 768) bf16 (from disk). Output: (embeds, vmask) where
        `vmask` is (B, L) bool for the medarc modes (per-token validity for
        select+merge, per-anatomy presence for weighted) and None otherwise.

        `weights` is only consumed by the medarc modes; must be None for others.
        """
        return self._pool_and_project(tokens, weights=weights)

    def _pool_and_project(
        self, tokens: torch.Tensor, weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(B, N, 768) -> ((B, N', d_llm), (B, N') bool | None).

        The second tuple element is a per-position validity mask for the medarc
        modes: `presence` (per-anatomy) for _weighted, and per-token vmask (with
        variable per-sample length + right-pad) for _selectmerge. None for all
        other modes; caller derives the vision-side attention mask from
        `presence` or falls back to all-ones.
        """
        # anatomical (offline pool): cache K may be a superset of num_anatomies.
        # Truncate tokens to num_anatomies so a single K_cache=63 cache serves
        # both num_anatomies=59 and num_anatomies=63 configs.
        if self.vision_pool_mode == "anatomical" and tokens.dim() == 3:
            n = self.num_anatomies
            if n is None:
                raise ValueError(
                    "vision_pool_mode='anatomical' requires num_anatomies to "
                    "be set at model construction (from config's num_anatomies)."
                )
            k_cache = tokens.shape[1]
            if k_cache < n:
                raise ValueError(
                    f"anatomical cache has only K={k_cache} slots but config "
                    f"num_anatomies={n}. Cache was built with a smaller labels "
                    f"YAML -- re-extract with the matching (or superset) YAML."
                )
            if k_cache > n:
                tokens = tokens[:, :n, :]

        # medarc: online per-anatomy pool over (13824, 768) whole-scan tokens
        # using a (B, K, 13824) weights tensor. Same K_cache >= num_anatomies
        # slicing rule as `anatomical`, but on the weights dim (K), not tokens.
        if self.vision_pool_mode.startswith("anatomical_medarc_"):
            if weights is None:
                raise ValueError(
                    f"vision_pool_mode={self.vision_pool_mode!r} requires a "
                    f"weights tensor (from anatomical_weights_v1 cache)."
                )
            n = self.num_anatomies
            if n is None:
                raise ValueError(
                    f"vision_pool_mode={self.vision_pool_mode!r} requires "
                    f"num_anatomies to be set at model construction."
                )
            k_cache = weights.shape[1]
            if k_cache < n:
                raise ValueError(
                    f"anatomical weights cache has only K={k_cache} slots but "
                    f"config num_anatomies={n}. Re-extract with matching YAML."
                )
            if k_cache > n:
                weights = weights[:, :n, :]

            # Clip empty-ids slot ops to the truncated K (num_anatomies). If an
            # empty-ids slot sits at index >= n, silently drop it -- consistent
            # with the truncation of the weights row above.
            active_ops: dict[int, str] = {
                k: op for k, op in self.global_slot_ops.items() if k < n
            }

            if self.vision_pool_mode == "anatomical_medarc_weighted":
                pooled, vmask = pool_anatomical_medarc_weighted(
                    tokens, weights,
                    T_vfm=float(self.medarc_kwargs["T_vfm"]),
                    weights_threshold=float(self.medarc_kwargs["weights_threshold"]),
                    global_slot_ops=active_ops,
                    attn_pooler=self._medarc_attn_pooler,
                )
            else:   # anatomical_medarc_selectmerge
                # slot_overrides: {slot_idx: {"K_max": int, "rho": float,
                # "dilate_patches": int, "C_max": int}} -- per-slot MedARC
                # knob overrides. Used by the lesion arm (K=63 slots 59-62)
                # to widen scope + increase anchor budget for small lesions.
                # Filtered to slots < n so a K=49 model with a K=63 override
                # dict doesn't reference dropped lesion slots.
                _raw_slot_ov = self.medarc_kwargs.get("slot_overrides") or {}
                active_slot_ov: dict[int, dict] = {
                    int(k): dict(v) for k, v in _raw_slot_ov.items() if int(k) < n
                }
                # Fail loud if any override was silently dropped by the k<n
                # filter -- otherwise a config with slot_overrides referencing
                # indices past `num_anatomies` (e.g. lesion slots 59-62 reused
                # with num_anatomies=49) runs as vanilla MedARC B and looks
                # correct until eval numbers match the baseline exactly.
                _dropped = [int(k) for k in _raw_slot_ov if int(k) >= n]
                if _dropped:
                    print(f"[model] WARN: slot_overrides entries dropped "
                          f"(slot >= num_anatomies={n}): {_dropped}. "
                          f"Pool will ignore these overrides.", flush=True)
                _k_min = self.medarc_kwargs.get("K_min_per_anatomy")
                pooled, vmask = pool_anatomical_medarc_selectmerge(
                    tokens, weights,
                    tau=float(self.medarc_kwargs["tau"]),
                    rho=float(self.medarc_kwargs["rho"]),
                    T_vfm=float(self.medarc_kwargs["T_vfm"]),
                    K_max_per_anatomy=int(self.medarc_kwargs["K_max_per_anatomy"]),
                    K_min_per_anatomy=int(_k_min) if _k_min is not None else None,
                    K_alpha=float(self.medarc_kwargs.get("K_alpha", 0.0)),
                    weights_threshold=float(self.medarc_kwargs["weights_threshold"]),
                    global_slot_ops=active_ops,
                    global_slot_C_max=int(self.medarc_kwargs["global_slot_C_max"]),
                    attn_pooler=self._medarc_attn_pooler,
                    include_whole_volume_digest=bool(
                        self.medarc_kwargs["include_whole_volume_digest"]
                    ),
                    slot_overrides=active_slot_ov,
                )
            assert self.projector is not None, \
                "medarc modes require an MLP projector (perceiver path is exclusive)"
            pooled = pooled.to(self.projector.fc1.weight.dtype)
            projected = self.projector(pooled)                   # (B, L, d_llm)
            return projected, vmask

        if self.perceiver is not None:
            # Perceiver does pool + project in one module (768 -> d_llm, N -> L)
            pdtype = self.perceiver.vision_proj.weight.dtype
            return self.perceiver(tokens.to(pdtype)), None
        assert self.projector is not None, "projector required when perceiver is not active"
        tokens = self._pool_vision_tokens(tokens)
        # Use fc1.weight.dtype -- concrete parameter, survives DataParallel
        # replication (unlike next(self.projector.parameters())).
        tokens = tokens.to(self.projector.fc1.weight.dtype)
        return self.projector(tokens), None

    def _embed_text(self, ids: torch.Tensor) -> torch.Tensor:
        # get_input_embeddings() delegates through PEFT wrappers correctly.
        return self.llm.get_input_embeddings()(ids)

    def _wrap_with_sentinels(self, vision_embeds: torch.Tensor) -> torch.Tensor:
        """Prepend <|vision_start|> emb and append <|vision_end|> emb to
        (B, N, d) vision. Returns (B, N+2, d). No-op if sentinels not set."""
        if self._vstart_id is None or self._vend_id is None:
            return vision_embeds
        B, _, D = vision_embeds.shape
        device = vision_embeds.device
        emb = self.llm.get_input_embeddings()
        start_id = torch.full((B, 1), self._vstart_id, dtype=torch.long, device=device)
        end_id = torch.full((B, 1), self._vend_id, dtype=torch.long, device=device)
        start_e = emb(start_id).to(vision_embeds.dtype)
        end_e = emb(end_id).to(vision_embeds.dtype)
        return torch.cat([start_e, vision_embeds, end_e], dim=1)

    def _splice_vision(
        self, input_ids: torch.Tensor, text_embeds: torch.Tensor,
        vision_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """LLaVA / Qwen3-VL native pattern: replace positions of <|image_pad|>
        in input_ids with vision_embeds. Each sample must have exactly L
        image_pad tokens (matched to vision_embeds seq len).

        Args:
            input_ids: (B, L_seq) long
            text_embeds: (B, L_seq, D) — already-embedded text
            vision_embeds: (B, L_vis, D) — projected vision features

        Returns: (B, L_seq, D) with the L_vis placeholder positions overwritten.
        """
        assert self._image_pad_id is not None, "splice requires _image_pad_id"
        B, L_seq, D = text_embeds.shape
        L_vis = vision_embeds.shape[1]
        mask = (input_ids == self._image_pad_id)  # (B, L_seq) bool
        counts = mask.sum(dim=1)
        if not torch.all(counts == L_vis):
            raise RuntimeError(
                f"chat-template splice: image_pad count per sample "
                f"{counts.tolist()} != expected L_vis={L_vis}. "
                f"Collator (num_vision_tokens) and model (perceiver.out_tokens) "
                f"must agree."
            )
        text_embeds = text_embeds.clone()
        # text_embeds[mask] is a (B*L_vis, D) tensor in row-major order;
        # vision_embeds.reshape(-1, D) matches that ordering exactly.
        text_embeds[mask] = vision_embeds.reshape(-1, D).to(text_embeds.dtype)
        return text_embeds

    # ---------------------------------------------------------------- forward

    def forward(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        volumes: torch.Tensor | None = None,
        vision_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        presence: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        **_: Any,
    ) -> dict:
        """Two input modes:
        (a) volumes=(B, 1, X, Y, Z): run COLIPRI encoder online.
        (b) vision_embeds=(B, N, 768): use precomputed patch tokens from disk,
            skip the encoder entirely (~2-3x faster training loop).
        Exactly one of `volumes` or `vision_embeds` must be provided.

        `weights` is only used by the medarc pool modes (fractional per-anatomy
        occupancy over the 13824 patch grid); silently ignored by other modes.
        """
        assert (volumes is None) ^ (vision_embeds is None), \
            "provide exactly one of `volumes` or `vision_embeds`"
        device = self.llm.get_input_embeddings().weight.device
        input_ids = input_ids.to(device)
        attn_mask = attn_mask.to(device)
        if labels is not None:
            labels = labels.to(device)

        vmask_override: torch.Tensor | None = None
        if vision_embeds is not None:
            vision_embeds = vision_embeds.to(device)
            if weights is not None:
                weights = weights.to(device)
            vision_embeds, vmask_override = self._project_cached_embeds(
                vision_embeds, weights=weights,
            )
        else:
            volumes = volumes.to(device)
            vision_embeds = self._project_vision(volumes)      # (B, N, d)

        text_embeds = self._embed_text(input_ids)              # (B, L, d)
        vision_embeds = vision_embeds.to(text_embeds.dtype)
        B = text_embeds.shape[0]

        if self.use_chat_template:
            # Splice-based fusion: input_ids already contain L <|image_pad|>
            # placeholders inside the chat-template scaffolding; collator
            # supplies labels + attn_mask matching that layout.
            combined_embeds = self._splice_vision(input_ids, text_embeds, vision_embeds)
            combined_mask = attn_mask
            combined_labels = labels
        else:
            # Legacy concat mode: prepend vision embeds (optionally sentinel-
            # wrapped) to text; mask + labels get vision-side scaffolding.
            vision_embeds = self._wrap_with_sentinels(vision_embeds)
            combined_embeds = torch.cat([vision_embeds, text_embeds], dim=1)
            N = vision_embeds.shape[1]
            # Vision-side attention mask, in priority order:
            #  (1) medarc modes produce their own vmask (per-token for
            #      select+merge, per-anatomy for weighted); overrides everything
            #      else and MUST match N by construction of the pool function.
            #  (2) Legacy anatomical mode carries a (K,) presence bit per scan.
            #  (3) All other modes: attend to every vision position.
            if vmask_override is not None:
                assert vmask_override.shape == (B, N), (
                    f"medarc vmask shape {tuple(vmask_override.shape)} != (B={B}, N={N})"
                )
                vision_mask = vmask_override.to(dtype=attn_mask.dtype, device=device)
            elif presence is not None:
                assert self.vision_pool_mode == "anatomical", (
                    "presence kwarg is only defined for vision_pool_mode='anatomical'"
                )
                if presence.shape[1] > N:
                    presence = presence[:, :N]
                assert presence.shape == (B, N), (
                    f"presence shape {tuple(presence.shape)} != (B={B}, N={N})"
                )
                vision_mask = presence.to(dtype=attn_mask.dtype, device=device)
            else:
                vision_mask = torch.ones((B, N), dtype=attn_mask.dtype, device=device)
            combined_mask = torch.cat([vision_mask, attn_mask], dim=1)
            if labels is not None:
                vision_labels = torch.full((B, N), -100, dtype=labels.dtype, device=device)
                combined_labels = torch.cat([vision_labels, labels], dim=1)
            else:
                combined_labels = None

        out = self.llm(
            inputs_embeds=combined_embeds,
            attention_mask=combined_mask,
            labels=combined_labels,
            use_cache=False,
            return_dict=True,
        )
        return {"loss": out.loss, "logits": out.logits}

    # ---------------------------------------------------------------- inference

    @torch.no_grad()
    def generate(
        self,
        volumes: torch.Tensor | None = None,
        vision_embeds: torch.Tensor | None = None,
        prompt_ids: torch.Tensor | None = None,
        prompt_mask: torch.Tensor | None = None,
        max_new_tokens: int = 512,
        presence: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        **generate_kwargs,
    ) -> torch.Tensor:
        """Generate Findings text. Provide either `volumes` (online encode) or
        `vision_embeds` (precomputed). Optional prompt_ids prepends a short
        text prefix after visual tokens. `weights` mirrors forward()."""
        assert (volumes is None) ^ (vision_embeds is None), \
            "provide exactly one of `volumes` or `vision_embeds`"
        device = self.llm.get_input_embeddings().weight.device
        vmask_override: torch.Tensor | None = None
        if vision_embeds is not None:
            vision_embeds = vision_embeds.to(device)
            if weights is not None:
                weights = weights.to(device)
            vision_embeds, vmask_override = self._project_cached_embeds(
                vision_embeds, weights=weights,
            )
        else:
            volumes = volumes.to(device)
            vision_embeds = self._project_vision(volumes)

        if self.use_chat_template:
            # prompt_ids MUST be provided and contain L <|image_pad|> slots;
            # normally comes from Qwen3VLChatCollator.build_inference_prompt_ids().
            if prompt_ids is None or prompt_ids.numel() == 0:
                raise ValueError(
                    "use_chat_template=True but no prompt_ids passed to "
                    "generate(); build via Qwen3VLChatCollator.build_inference_prompt_ids()"
                )
            prompt_ids = prompt_ids.to(device)
            text_embeds = self._embed_text(prompt_ids).to(vision_embeds.dtype)
            inputs_embeds = self._splice_vision(prompt_ids, text_embeds, vision_embeds)
            if prompt_mask is not None:
                attention_mask = prompt_mask.to(device)
            else:
                attention_mask = torch.ones(prompt_ids.shape,
                                            dtype=torch.long, device=device)
        else:
            vision_embeds = self._wrap_with_sentinels(vision_embeds)
            B = vision_embeds.shape[0]
            N = vision_embeds.shape[1]
            embeds_list = [vision_embeds]
            # Same three-tier priority as forward(): medarc vmask > presence >
            # all-ones.
            if vmask_override is not None:
                assert vmask_override.shape == (B, N), (
                    f"medarc vmask shape {tuple(vmask_override.shape)} != (B={B}, N={N})"
                )
                mask_parts = [vmask_override.to(dtype=torch.long, device=device)]
            elif presence is not None:
                assert self.vision_pool_mode == "anatomical", (
                    "presence kwarg is only defined for vision_pool_mode='anatomical'"
                )
                if presence.shape[1] > N:
                    presence = presence[:, :N]
                assert presence.shape == (B, N), (
                    f"presence shape {tuple(presence.shape)} != (B={B}, N={N})"
                )
                mask_parts = [presence.to(dtype=torch.long, device=device)]
            else:
                mask_parts = [torch.ones((B, N),
                                         dtype=torch.long, device=device)]
            if prompt_ids is not None and prompt_ids.numel() > 0:
                prompt_ids = prompt_ids.to(device)
                prompt_embeds = self._embed_text(prompt_ids).to(vision_embeds.dtype)
                embeds_list.append(prompt_embeds)
                if prompt_mask is not None:
                    mask_parts.append(prompt_mask.to(device))
                else:
                    mask_parts.append(torch.ones(prompt_ids.shape,
                                                 dtype=torch.long, device=device))
            inputs_embeds = torch.cat(embeds_list, dim=1)
            attention_mask = torch.cat(mask_parts, dim=1)

        # Let callers override pad/eos via generate_kwargs (e.g. infer.py sets
        # eos_token_id=<|im_end|> under chat template mode); .setdefault avoids
        # 'got multiple values for keyword argument' when they do.
        generate_kwargs.setdefault("pad_token_id", self._pad_id)
        generate_kwargs.setdefault("eos_token_id", self.tokenizer.eos_token_id)
        return self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            **generate_kwargs,
        )

    # ---------------------------------------------------------------- persistence

    def save_trainable(self, out_dir: str | Path) -> None:
        """Save projector.pt (+ token_shuffle if present) + LoRA adapter dir.
        Base LLM weights unchanged. Skips the `adapter/` dir when the LLM is
        not PEFT-wrapped (stage-1 alignment training with frozen LLM), so we
        don't accidentally dump the full 2B base weights."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {}
        if self.projector is not None:
            payload["projector"] = self.projector.state_dict()
        if self.token_shuffle is not None:
            payload["token_shuffle"] = self.token_shuffle.state_dict()
        if self.perceiver is not None:
            payload["perceiver"] = self.perceiver.state_dict()
        torch.save(payload, out_dir / "projector.pt")
        # Only save the adapter dir when LoRA is actually attached. Every HF
        # PreTrainedModel has .save_pretrained too, so a plain hasattr check
        # would dump the full base LLM (~4 GB) in the no-LoRA / stage-1 case.
        try:
            from peft import PeftModel
            is_peft = isinstance(self.llm, PeftModel)
        except ImportError:
            is_peft = False
        if is_peft:
            self.llm.save_pretrained(out_dir / "adapter")

    def load_trainable(self, out_dir: str | Path, map_location="cpu") -> None:
        out_dir = Path(out_dir)
        ck = torch.load(out_dir / "projector.pt", map_location=map_location, weights_only=True)
        if self.projector is not None:
            self.projector.load_state_dict(ck["projector"])
        if self.token_shuffle is not None:
            if "token_shuffle" not in ck:
                raise KeyError(
                    "token_shuffle expected in checkpoint but missing; "
                    "config likely mismatches the trained checkpoint"
                )
            self.token_shuffle.load_state_dict(ck["token_shuffle"])
        if self.perceiver is not None:
            if "perceiver" not in ck:
                raise KeyError(
                    "perceiver expected in checkpoint but missing; "
                    "config likely mismatches the trained checkpoint"
                )
            self.perceiver.load_state_dict(ck["perceiver"])
        # LoRA adapter must be loaded by train.py at model construction time
        # via PeftModel.from_pretrained; this method only handles the projector.

    # ---------------------------------------------------------------- mode

    def train(self, mode: bool = True):
        """Keep encoder frozen regardless of outer mode; projector + LoRA on LLM
        actually train."""
        super().train(mode)
        if self.encoder is not None:
            self.encoder.eval()
        return self
