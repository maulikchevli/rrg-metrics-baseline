"""Stage 1 training for LLaVA-style ColipriQwenRRG.

Trainable = LoRA adapters on q/k/v/o + projector MLP. Base LLM + COLIPRI encoder
frozen. Matches Wald et al. (COLIPRI, arXiv:2510.15042v2) Section 4.1 with the
LoRA + memory-fit engineering from paper/colipri_qwen_rrg_project_brief.md.

Usage:
    python -m vlm_rrg.models.vlm_3d.train --config image_route/configs/stage1_llava_qwen32b.yaml
    python -m vlm_rrg.models.vlm_3d.train --config image_route/configs/stage1_llava_qwen32b.yaml --max-samples 32
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import torch
import yaml
from peft import LoraConfig, get_peft_model
from torch.optim.lr_scheduler import LambdaLR
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from colipri_preprocess import PreprocessConfig
from vlm_rrg.attention_patches import install as install_vlm_flex_attention
from vlm_rrg.data.ct_rate import (
    CTRateDataset,
    Qwen3VLChatCollator,
    ReportCollator,
)
from vlm_rrg.models.vlm_3d.encoder import ColipriEncoder
from vlm_rrg.models.vlm_3d.model import ColipriQwenRRG, Projector

# Register the "vlm_flex" attention implementation at module import time so it
# is available before any HF `.from_pretrained(..., attn_implementation="vlm_flex")`
# call. Idempotent, safe if the config uses a different attn implementation.
install_vlm_flex_attention()


class SkipNonFiniteAdamW(torch.optim.AdamW):
    """AdamW that skips the parameter update whenever any gradient is non-finite.

    bf16 training has no GradScaler, and HF's gradient clipping cannot repair a
    non-finite gradient: with total_norm=inf the clip coefficient collapses to 0,
    which turns the offending grad into NaN (inf*0) and zeros the rest -- that NaN
    then poisons every weight on the next forward and the run is dead for good
    (observed: loss=0 / grad_norm=nan for ~12 epochs). This guard converts such a
    spike into a single skipped step + a log line. One device->host sync per
    step; negligible next to the LLM forward.

    `fused=True` is forwarded to torch.optim.AdamW: on CUDA torch>=2.1 this fuses
    the Adam update into one CUDA kernel per param group (dropping ~O(P) Python
    overhead per step). Numerically equivalent to the non-fused path.
    """

    def step(self, closure=None):  # type: ignore[override]
        finite = None
        for group in self.param_groups:
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                f = torch.isfinite(g).all()
                finite = f if finite is None else (finite & f)
        if finite is not None and not bool(finite):
            self._skips = getattr(self, "_skips", 0) + 1
            print(f"[trainer] non-finite gradient detected -> skipping "
                  f"optimizer step (total skips={self._skips})", flush=True)
            return None
        return super().step(closure)


class TrainableOnlyTrainer(Trainer):
    """Override HF Trainer's _save to serialize only the trainable weights
    (projector + LoRA adapter) via model.save_trainable().

    Also (optional) supports HARD-NEGATIVE CONTRASTIVE loss (HNC) — mirrors
    the original arm-3 `_ctr` recipe (configs/arm3/global_siglip2_k64_ctr.yaml,
    contrastive_lambda=1.0, contrastive_margin=0.2). Purpose: force the
    decoder to be scan-specific so the LM stops using vision as a mere
    modality gate (the original results_summary.md § 3 diagnosis).

    Loss:  L_total  =  L_CE(v_i, r_i)  +  lambda * max(0, margin + L_CE(v_i, r_i) - L_CE(v_j, r_i))
    where v_j is a hard negative (simplest: cyclic shift of vision within the batch).

    Avoids two problems with the default save:
      1. safetensors refuses to save Qwen's tied embed/lm_head weights, crashing
         at the first save_strategy tick.
      2. Even if that worked, it would re-serialize the 60 GB frozen base LLM
         at every checkpoint -- wasteful and unnecessary since only projector
         + LoRA change.
    """

    def __init__(self, *args,
                 contrastive_lambda: float = 0.0,
                 contrastive_margin: float = 0.2,
                 projector_lr: float | None = None,
                 llm_lr: float | None = None,
                 projector_weight_decay: float = 0.0,
                 two_stage_warmup: dict | None = None,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.contrastive_lambda = float(contrastive_lambda)
        self.contrastive_margin = float(contrastive_margin)
        self.projector_lr = projector_lr
        self.llm_lr = llm_lr
        self.projector_weight_decay = float(projector_weight_decay)
        self.two_stage_warmup = two_stage_warmup
        if self.contrastive_lambda > 0:
            print(f"[trainer] HNC enabled: lambda={self.contrastive_lambda}, "
                  f"margin={self.contrastive_margin} (2x forward per step)")
        if projector_lr is not None or llm_lr is not None:
            print(f"[trainer] param-group LRs: projector={projector_lr} llm={llm_lr}")
        if two_stage_warmup:
            print(f"[trainer] two-stage warmup: {two_stage_warmup}")

    # ---------- optimizer: split projector/perceiver vs LoRA into two groups ----------
    def create_optimizer(self):
        if self.projector_lr is None and self.llm_lr is None:
            return super().create_optimizer()
        projector_params, llm_params = [], []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            # Everything under our trainable connectors goes to the "projector"
            # group; anything else (LoRA adapters, embed grads via require_grad
            # hooks) goes to the "llm" group.
            if any(name.startswith(pfx) for pfx in
                   ("projector", "perceiver", "token_shuffle", "attn_pooler")):
                projector_params.append(p)
            else:
                llm_params.append(p)
        param_groups = []
        if projector_params:
            param_groups.append({
                "params": projector_params,
                "lr": float(self.projector_lr or self.args.learning_rate),
                "weight_decay": float(self.projector_weight_decay),
                "name": "projector",
            })
        if llm_params:
            param_groups.append({
                "params": llm_params,
                "lr": float(self.llm_lr or self.args.learning_rate),
                "name": "llm",
            })
        if not param_groups:
            raise RuntimeError("no trainable parameters found")
        # Fused AdamW (torch>=2.1 CUDA): one kernel per param group, drops
        # Python overhead of the per-param update loop. Numerically equivalent.
        # Falls back cleanly on older torch or non-CUDA params.
        try:
            self.optimizer = SkipNonFiniteAdamW(
                param_groups,
                betas=(self.args.adam_beta1, self.args.adam_beta2),
                eps=self.args.adam_epsilon,
                weight_decay=self.args.weight_decay,
                fused=True,
            )
            print("[trainer] AdamW fused=True")
        except (TypeError, RuntimeError) as exc:
            print(f"[trainer] fused AdamW unavailable ({exc}); falling back to unfused")
            self.optimizer = SkipNonFiniteAdamW(
                param_groups,
                betas=(self.args.adam_beta1, self.args.adam_beta2),
                eps=self.args.adam_epsilon,
                weight_decay=self.args.weight_decay,
            )
        n_proj = sum(p.numel() for p in projector_params)
        n_llm = sum(p.numel() for p in llm_params)
        print(f"[trainer] optimizer groups: projector={n_proj/1e6:.2f}M  "
              f"llm={n_llm/1e6:.2f}M")
        return self.optimizer

    # ---------- scheduler: two-stage warmup + cosine per param group ----------
    def create_scheduler(self, num_training_steps: int, optimizer=None):
        if not self.two_stage_warmup:
            return super().create_scheduler(num_training_steps, optimizer)
        opt = optimizer or self.optimizer
        s1 = float(self.two_stage_warmup.get("stage1_frac", 0.25))
        s2 = float(self.two_stage_warmup.get("stage2_frac", 0.0625))
        t1 = max(1, int(s1 * num_training_steps))
        t2 = max(t1 + 1, int((s1 + s2) * num_training_steps))
        T = num_training_steps
        tail = max(1, T - t2)
        print(f"[trainer] two-stage schedule: T={T} t1={t1} t2={t2} tail={tail}")

        def _proj_lambda(step: int) -> float:
            if step < t1:
                return step / t1                               # warmup 0 -> 1
            if step < t2:
                return 1.0
            frac = (step - t2) / tail
            return 0.5 * (1.0 + math.cos(math.pi * frac))      # cosine 1 -> 0

        def _llm_lambda(step: int) -> float:
            if step < t1:
                return 0.0                                     # LoRA frozen (LR=0)
            if step < t2:
                return (step - t1) / max(1, t2 - t1)           # warmup 0 -> 1
            frac = (step - t2) / tail
            return 0.5 * (1.0 + math.cos(math.pi * frac))

        lambdas = []
        for g in opt.param_groups:
            name = g.get("name", "")
            if name == "projector":
                lambdas.append(_proj_lambda)
            elif name == "llm":
                lambdas.append(_llm_lambda)
            else:
                lambdas.append(_proj_lambda)
        self.lr_scheduler = LambdaLR(opt, lr_lambda=lambdas)
        return self.lr_scheduler

    def _save(self, output_dir: str | None = None, state_dict=None) -> None:
        out = Path(output_dir or self.args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.model.save_trainable(out)
        # HF's resume-from-checkpoint expects a training_args.bin here.
        torch.save(self.args, out / "training_args.bin")

    def compute_loss(self, model, inputs, return_outputs=False,
                     num_items_in_batch=None):
        # Real forward pass (standard next-token CE on findings)
        outputs = model(**inputs)
        loss_real = outputs["loss"] if isinstance(outputs, dict) else outputs[0]

        if self.contrastive_lambda == 0.0:
            return (loss_real, outputs) if return_outputs else loss_real

        # Hard-negative: cyclic shift of vision within batch, keep same text.
        # If batch=1, no valid negative -> skip HNC for this step.
        v_key = "vision_embeds" if "vision_embeds" in inputs else "volumes"
        B = inputs[v_key].shape[0]
        if B < 2:
            return (loss_real, outputs) if return_outputs else loss_real

        neg_inputs = dict(inputs)
        neg_inputs[v_key] = inputs[v_key].roll(shifts=1, dims=0)
        # Medarc modes also carry a per-sample (K, N) weights tensor -- roll it
        # by the SAME shift so the (tokens, weights) pair for sample i in the
        # negative pass consistently points at scan (i-1). Not rolling it here
        # would pair sample i's mask with sample j's tokens -> nonsense centroid
        # -> trivially loose HNC margin. Silently wrong; dormant until any
        # config enables contrastive_lambda > 0 for a medarc arm.
        for aux_key in ("weights", "presence"):
            if aux_key in inputs:
                neg_inputs[aux_key] = inputs[aux_key].roll(shifts=1, dims=0)
        outputs_neg = model(**neg_inputs)
        loss_neg = outputs_neg["loss"] if isinstance(outputs_neg, dict) else outputs_neg[0]

        # HNC: penalize if real_loss isn't at least `margin` below neg_loss
        # (we-style contrastive margin objective)
        loss_hnc = torch.clamp(
            self.contrastive_margin + loss_real - loss_neg, min=0.0
        )
        total = loss_real + self.contrastive_lambda * loss_hnc

        # For logging visibility, stash the components on outputs
        if isinstance(outputs, dict):
            outputs["loss_real"] = loss_real.detach()
            outputs["loss_neg"] = loss_neg.detach()
            outputs["loss_hnc"] = loss_hnc.detach()

        return (total, outputs) if return_outputs else total


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--vision-pool-mode", type=str, default=None,
                   help="Override cfg's vision_pool_mode (e.g., 'none' to force full 13824 tokens).")
    p.add_argument("--per-device-batch-size", type=int, default=None,
                   help="Override cfg's per_device_batch_size (for diagnostics without touching config).")
    p.add_argument("--gradient-accumulation-steps", type=int, default=None,
                   help="Override cfg's gradient_accumulation_steps.")
    p.add_argument("--resume-from-checkpoint", nargs="?", const="auto", default=None,
                   help="Resume training from a checkpoint. Pass with no value "
                        "(or 'auto') to let HF pick the latest checkpoint-* under "
                        "output_dir. Pass a path to resume from a specific one.")
    return p.parse_args()


def _maybe_forbid_math_sdp() -> None:
    """Opt-in diagnostic: forbid SDPA's MATH backend so any layer that would
    have silently used it errors out instead, revealing WHICH constraint (mask
    dtype, head dim, is_causal, etc.) rules out FLASH/EFFICIENT/CUDNN.

    Turn on with:  FORBID_MATH_SDP=1 uv run python -m vlm_rrg.models.vlm_3d.train ...
    Off by default so normal training runs are unaffected.
    """
    import os
    if os.environ.get("FORBID_MATH_SDP") != "1":
        return
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(True)
    print("[sdpa-diag] FORBID_MATH_SDP=1 -> math backend disabled; "
          "flash/mem_efficient/cudnn enabled. Expect either a working forward "
          "or a 'no valid backend' error naming the ruling constraint.",
          flush=True)


def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _resolve_attn_impl(requested: str) -> str:
    """Fall back sdpa if flash-attn isn't installed. Brief prefers FA2 but our
    env may not always have it (build depends on CUDA / torch versions)."""
    if requested != "flash_attention_2":
        return requested
    try:
        import flash_attn  # noqa: F401
        return "flash_attention_2"
    except Exception:
        print("[env] flash-attn not installed; falling back to sdpa.")
        return "sdpa"


def _is_ddp() -> bool:
    """Detect DDP mode via WORLD_SIZE env var (set by torchrun/deepspeed)."""
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def _load_base_llm(cfg: dict, attn_impl: str):
    """Load the base decoder. Handles:
      - Plain CausalLM (Qwen2.5, Qwen3.5-Base, etc.) via AutoModelForCausalLM
      - Multimodal wrappers (Qwen3-VL, LLaVA, etc.) via AutoModelForImageTextToText.
        For those we return the FULL wrapper (Qwen3VLForConditionalGeneration)
        so `.generate`, `.lm_head`, and the standard `inputs_embeds`-only forward
        remain available. The wrapper's `forward` skips its visual encoder when
        `pixel_values` is None, so we can feed our own projected vision embeds
        through the text path. LoRA targeting on `q/k/v/o` still catches only
        the language_model attn projections because Qwen3-VL's visual encoder
        uses different names (verified 2026-09-15).

    Under DDP (WORLD_SIZE>1 via torchrun), each rank loads a full replica onto
    its own LOCAL_RANK device. Under single-GPU, uses device_map={"": 0}.
    """
    mid = cfg["qwen_model_id"]
    if _is_ddp():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        dev_map = {"": local_rank}
    else:
        dev_map = {"": 0}
    common_kwargs = dict(
        dtype=torch.bfloat16,
        device_map=dev_map,
        trust_remote_code=True,
        attn_implementation=attn_impl,
    )

    # Try CausalLM first (fastest; covers text-only models like Qwen3.5-Base).
    try:
        model = AutoModelForCausalLM.from_pretrained(mid, **common_kwargs)
        print(f"[model] {mid}: AutoModelForCausalLM ok")
        return model
    except (ValueError, KeyError) as exc_causal:
        print(f"[model] AutoModelForCausalLM rejected {mid}: {exc_causal}")

    # Fall back to ImageTextToText (Qwen3-VL family, LLaVA-Next, etc.).
    # transformers 5.16 renamed AutoModelForVision2Seq → AutoModelForImageTextToText.
    from transformers import AutoModelForImageTextToText
    model = AutoModelForImageTextToText.from_pretrained(mid, **common_kwargs)
    print(f"[model] {mid}: AutoModelForImageTextToText ok (full VLM wrapper; "
          f"forward skips visual when pixel_values=None)")
    return model


def _llm_hidden_size(llm) -> int:
    """Return the decoder hidden size, handling Qwen3-VL's nested config."""
    if hasattr(llm.config, "hidden_size") and llm.config.hidden_size is not None:
        return int(llm.config.hidden_size)
    if hasattr(llm.config, "text_config") and hasattr(llm.config.text_config, "hidden_size"):
        return int(llm.config.text_config.hidden_size)
    raise AttributeError(f"cannot determine hidden_size from {type(llm.config).__name__}")


def _set_use_cache(llm, value: bool) -> None:
    """Set use_cache on the correct config (root for text-only, text_config for VLM)."""
    if hasattr(llm.config, "use_cache"):
        llm.config.use_cache = value
    if hasattr(llm.config, "text_config") and hasattr(llm.config.text_config, "use_cache"):
        llm.config.text_config.use_cache = value


def _resolve_lora_targets(base_llm, cfg: dict) -> list[str] | str:
    """Return LoRA target_modules from config, or auto-discover.
    Prints available Linear-suffix names for the user's reference."""
    linear_suffixes = sorted({
        n.split(".")[-1] for n, mod in base_llm.named_modules()
        if type(mod).__name__ in {"Linear", "Linear4bit", "Linear8bit"}
    })
    print(f"[model] discovered Linear-layer suffixes: {linear_suffixes}")
    target = cfg.get("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])
    if isinstance(target, str) and target == "all-linear":
        return "all-linear"
    # Warn if configured targets don't hit anything.
    hit = [t for t in target if t in linear_suffixes]
    missing = [t for t in target if t not in linear_suffixes]
    print(f"[model] LoRA target_modules requested: {target}; found: {hit}; missing: {missing}")
    if not hit:
        raise RuntimeError(
            f"None of the configured LoRA targets {target} match any Linear layer. "
            f"Available suffixes: {linear_suffixes}. "
            f"Try target_modules='all-linear' or pick from the list above."
        )
    return target


def build_model(cfg: dict) -> ColipriQwenRRG:
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["qwen_model_id"], trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    attn_impl = _resolve_attn_impl(cfg.get("attn_implementation", "sdpa"))
    base_llm = _load_base_llm(cfg, attn_impl)
    _set_use_cache(base_llm, False)
    hidden_size = _llm_hidden_size(base_llm)
    # Required when combining gradient checkpointing with a trainable module
    # (our projector) that feeds into the frozen embed layer -- without this
    # the input embeddings don't require grad, and backward cannot flow from
    # LoRA outputs back to the projector.
    base_llm.enable_input_require_grads()

    # `train_llm` controls whether LoRA is attached. Default True (existing
    # single-stage or stage-2 behaviour). False = stage-1 alignment training:
    # freeze the whole LLM, train only the connector (projector + pool).
    train_llm = cfg.get("train_llm", True)
    if train_llm:
        # Warm-start LoRA from a prior checkpoint's adapter/ if init_from_ckpt
        # points at a dir with adapter/. Preserves the pretrained LoRA weights
        # so we can "train longer" without re-solving Stage-1 warmup from scratch.
        _init_dir = cfg.get("init_from_ckpt")
        _adapter_dir = Path(_init_dir) / "adapter" if _init_dir else None
        if _adapter_dir and _adapter_dir.is_dir():
            from peft import PeftModel
            llm = PeftModel.from_pretrained(base_llm, str(_adapter_dir),
                                            is_trainable=True)
            print(f"[model] LoRA warm-started from {_adapter_dir} (is_trainable=True)")
        else:
            lora_target_modules = _resolve_lora_targets(base_llm, cfg)
            lora_config = LoraConfig(
                r=cfg.get("lora_r", 16),
                lora_alpha=cfg.get("lora_alpha", 32),
                target_modules=lora_target_modules,
                lora_dropout=cfg.get("lora_dropout", 0.05),
                bias="none",
                task_type="CAUSAL_LM",
            )
            llm = get_peft_model(base_llm, lora_config)
        # Enable gradient checkpointing AFTER PEFT wrap, with use_reentrant=False.
        # PEFT wrapping can silently break gradient checkpointing if enabled
        # beforehand; this ordering + kwarg is the officially recommended pattern
        # (peft>=0.5, transformers>=4.30). Without it, activations from all LoRA
        # modules get retained for backward -- with all-linear LoRA on 24 layers
        # this can easily exceed VRAM.
        if cfg.get("gradient_checkpointing", True):
            llm.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        else:
            print("[model] gradient_checkpointing=False -> keeping activations "
                  "(faster; frozen stage-1 LLM gains most)")
    else:
        # Stage 1: no LoRA. Freeze every LLM parameter so the optimizer only
        # sees projector + pool. Grad checkpointing still helps VRAM even
        # though no LLM weights are trainable (still forward-active).
        for p in base_llm.parameters():
            p.requires_grad_(False)
        if cfg.get("gradient_checkpointing", True):
            base_llm.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        else:
            print("[model] gradient_checkpointing=False -> keeping activations "
                  "(faster; frozen stage-1 LLM gains most)")
        llm = base_llm
        print("[model] train_llm=False -> LLM frozen, no LoRA (stage-1 alignment)")

    # Skip encoder loading entirely if we're using cached embeddings mode
    # (saves ~1.4 GB VRAM and ~15s startup). Embedding dim is hardcoded to 768
    # -- matches ColipriEncoder.OUTPUT_DIM for the released colipri weights.
    use_cached = bool(cfg.get("embeddings_dir_train") or cfg.get("embeddings_dir_val"))
    if use_cached:
        encoder = None
        vision_dim = 768
        print("[model] embeddings_dir configured -> skipping ColipriEncoder load")
    else:
        encoder = ColipriEncoder(freeze=True)
        vision_dim = encoder.output_dim

    vision_pool_mode = cfg.get("vision_pool_mode", "none")
    # Perceiver mode replaces the MLP projector entirely (goes 768 -> d_llm
    # AND compresses to L latents in one module). Skip Projector construction.
    if vision_pool_mode == "perceiver":
        projector = None
    else:
        projector = Projector(in_dim=vision_dim, out_dim=hidden_size)

    # Empty-ids slot ops are derived from the labels YAML: slot name -> op:
    #   "global_mean" -> "mean"     (arithmetic mean over whole volume; Anat-63 parity)
    #   "global_attn" -> "attn"     (COLIPRI's frozen AttentionPool1D)
    #   any other empty-ids name -> "medarc_whole" (MedARC on whole volume)
    global_slot_ops: dict[int, str] | None = None
    if vision_pool_mode.startswith("anatomical_medarc_"):
        _labels_yaml = cfg.get("anatomical_labels_config")
        if _labels_yaml is not None:
            from medregion_preprocess.anatomical_pool import classify_empty_ids_slots
            global_slot_ops = classify_empty_ids_slots(Path(_labels_yaml))

    model = ColipriQwenRRG(
        llm=llm, tokenizer=tokenizer, encoder=encoder, projector=projector,
        encoder_dtype=torch.bfloat16,
        vision_pool_mode=vision_pool_mode,
        perceiver_kwargs=cfg.get("perceiver_kwargs"),
        use_vision_sentinels=bool(cfg.get("use_vision_sentinels", False)),
        use_chat_template=bool(cfg.get("use_chat_template", False)),
        num_anatomies=cfg.get("num_anatomies"),
        medarc_kwargs=cfg.get("medarc_kwargs"),
        global_slot_ops=global_slot_ops,
    )
    # DDP support — flip model_parallel off so HF Trainer wraps in DistributedDataParallel.
    # (Class-level default is True to preserve backward compat with single-GPU model_parallel setups.)
    if _is_ddp():
        model.model_parallel = False
        model.is_parallelizable = True
        print(f"[model] DDP mode: WORLD_SIZE={os.environ.get('WORLD_SIZE')} "
              f"LOCAL_RANK={os.environ.get('LOCAL_RANK')}; model_parallel flipped to False")

    qwen_device = next(llm.parameters()).device
    if model.encoder is not None:
        model.encoder.to(device=qwen_device)
    # Projector precision — the original flagged footgun. Default bf16 preserved for
    # backward compatibility with existing checkpoints; set `projector_dtype:
    # fp32` in config to use fp32 master weights (bf16 autocast still applies
    # to forward). Fp32 is the recommended setting for new runs (see
    # results_summary.md § 5). Cost: ~24 MB extra for 6M projector params.
    _proj_dtype_name = str(cfg.get("projector_dtype", "bf16")).lower()
    _proj_dtype = torch.float32 if _proj_dtype_name in ("fp32", "float32") else torch.bfloat16
    if model.projector is not None:
        model.projector.to(dtype=_proj_dtype, device=qwen_device)
    print(f"[model] projector dtype: {_proj_dtype}")
    if model.attn_pooler is not None:
        model.attn_pooler.to(dtype=torch.bfloat16, device=qwen_device)  # frozen, bf16 fine
    if getattr(model, "_medarc_attn_pooler", None) is not None:
        model._medarc_attn_pooler.to(dtype=torch.bfloat16, device=qwen_device)
    if model.token_shuffle is not None:
        # Trainable pool — use same dtype as projector for consistency
        model.token_shuffle.to(dtype=_proj_dtype, device=qwen_device)
    if model.perceiver is not None:
        # Perceiver is the projector for this run — same dtype policy.
        model.perceiver.to(dtype=_proj_dtype, device=qwen_device)

    # Optional stage-2 warm start: load projector + pool weights from a
    # completed stage-1 alignment run. LoRA weights are always fresh (no
    # adapter dir was written by stage 1). Config field: `init_from_ckpt: <dir>`.
    init_from = cfg.get("init_from_ckpt")
    if init_from:
        from pathlib import Path as _Path
        init_dir = _Path(init_from)
        if not (init_dir / "projector.pt").is_file():
            raise FileNotFoundError(
                f"init_from_ckpt set to {init_dir} but no projector.pt found there"
            )
        model.load_trainable(init_dir)
        print(f"[model] init_from_ckpt: loaded projector + pool weights from {init_dir}")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[model] trainable params: {trainable/1e6:.2f}M / total {total/1e9:.2f}B  "
          f"(attn={attn_impl}, hidden={hidden_size}, "
          f"cached_embeds={use_cached}, vision_pool={model.vision_pool_mode}, "
          f"train_llm={train_llm})")
    return model


def build_datasets(cfg: dict, max_samples: int) -> tuple:
    preprocess_config = PreprocessConfig(
        pipeline="colipri",
        input_size=cfg.get("image_size", 160),
        spacing=2.0,
    )
    # CLI --max-samples overrides config's train_max_samples (for smoke).
    effective_train_max = max_samples or cfg.get("train_max_samples")
    # Hybrid arm: fail loud early if worksheet jsonl paths are configured but
    # missing on disk. Prevents a wasted 13h run that trains without the
    # worksheet signal it's supposed to condition on.
    _ws_train = cfg.get("worksheet_jsonl_train")
    _ws_val = cfg.get("worksheet_jsonl_val")
    for _label, _p in [("worksheet_jsonl_train", _ws_train),
                       ("worksheet_jsonl_val", _ws_val)]:
        if _p is None:
            continue
        _paths = _p if isinstance(_p, list) else [_p]
        for _pp in _paths:
            if not Path(_pp).exists():
                raise FileNotFoundError(
                    f"[data] {_label} points at {_pp!r} which does not exist. "
                    f"Render it with scripts/build_symbolic_worksheet_val.py "
                    f"(val) or use the original train.jsonl+dev.jsonl (train)."
                )

    _ws_sys = bool(cfg.get("worksheet_include_system_prompt", False))
    _ws_clf = bool(cfg.get("worksheet_include_classifier", False))
    train_ds = CTRateDataset(
        root=cfg["ct_rate_root"], split="train",
        reports_csv=cfg["train_reports_csv"],
        cache_dir=cfg.get("preprocess_cache_train"),
        preprocess_config=preprocess_config,
        max_samples=effective_train_max,
        embeddings_dir=cfg.get("embeddings_dir_train"),
        weights_dir=cfg.get("weights_dir_train"),
        expected_labels_yaml=cfg.get("anatomical_labels_config"),
        worksheet_jsonl=_ws_train,
        worksheet_include_system_prompt=_ws_sys,
        worksheet_include_classifier=_ws_clf,
        train_subset_size=cfg.get("train_subset_size"),
        train_subset_seed=cfg.get("train_subset_seed", 0),
    )
    val_ds = CTRateDataset(
        root=cfg["ct_rate_root"], split="validation",
        reports_csv=cfg["val_reports_csv"],
        cache_dir=cfg.get("preprocess_cache_val"),
        preprocess_config=preprocess_config,
        max_samples=cfg.get("val_max_samples", 32) if not max_samples
                   else min(32, max_samples),
        embeddings_dir=cfg.get("embeddings_dir_val"),
        weights_dir=cfg.get("weights_dir_val"),
        expected_labels_yaml=cfg.get("anatomical_labels_config"),
        worksheet_jsonl=_ws_val,
        worksheet_include_system_prompt=_ws_sys,
        worksheet_include_classifier=_ws_clf,
    )
    print(f"[data] train={len(train_ds)}  val={len(val_ds)}  "
          f"(cached_embeds={bool(cfg.get('embeddings_dir_train'))})")

    # When a training-subset ablation is active, dump the chosen VolumeNames
    # to the output dir so results stay auditable (rank 0 only). Pool-growth
    # safety is handled inside the dataset; this is for provenance.
    if cfg.get("train_subset_size") and int(os.environ.get("LOCAL_RANK", "0")) == 0:
        try:
            _out = Path(cfg["output_dir"])
            _out.mkdir(parents=True, exist_ok=True)
            train_ds.df["VolumeName"].to_csv(_out / "train_subset_volumes.csv", index=False)
            print(f"[data] train_subset provenance -> {_out / 'train_subset_volumes.csv'}")
        except Exception as _e:
            print(f"[data] WARN: could not write train_subset_volumes.csv: {_e}")

    # Fail loud if the val split is empty (or shrunk to <10% of the requested
    # size) while eval is configured on. HF Trainer would silently disable
    # eval otherwise -- no eval curves, no early warning. Nearly always caused
    # by a stale/incomplete weights cache: the val CSV lists scans that don't
    # have a sidecar .pt on disk yet.
    _eval_wanted = cfg.get("eval_strategy", "steps") != "no"
    if _eval_wanted and len(val_ds) == 0:
        import pandas as _pd
        _requested = len(_pd.read_csv(cfg["val_reports_csv"]))
        raise RuntimeError(
            f"[data] val_ds is EMPTY after filtering (requested {_requested} scans "
            f"from {cfg['val_reports_csv']}). "
            f"eval_strategy={cfg.get('eval_strategy', 'steps')!r} would be "
            f"silently disabled. Most likely cause: the val cache at "
            f"weights_dir_val={cfg.get('weights_dir_val')!r} does not cover the "
            f"scans listed in val_reports_csv. Re-run the sidecar extractor with "
            f"--reports-csv pointing at {cfg['val_reports_csv']}, or set "
            f"eval_strategy: no in the config to intentionally skip eval."
        )
    if _eval_wanted and len(val_ds) > 0:
        import pandas as _pd
        _requested = len(_pd.read_csv(cfg["val_reports_csv"]))
        _cap = cfg.get("val_max_samples", 32) if not max_samples else min(32, max_samples)
        _target = min(_requested, _cap) if _cap else _requested
        if len(val_ds) < 0.9 * _target:
            print(f"[data] WARNING: val_ds={len(val_ds)} < 90%% of requested "
                  f"{_target}. Some val scans are missing from the weights cache "
                  f"(weights_dir_val={cfg.get('weights_dir_val')!r}). Eval will "
                  f"run on a partial cohort.")

    return train_ds, val_ds


def main() -> None:
    args = parse_args()
    _maybe_forbid_math_sdp()
    # TF32 tensor cores for every fp32 matmul (the resampler runs fp32 after the
    # autocast-disable NaN fix). Large H100 speedup, numerically safe.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # Canonical torch>=2.0 form of the same TF32 policy; also affects
    # torch.matmul paths that bypass the backend flags above.
    try:
        torch.set_float32_matmul_precision("high")
    except AttributeError:
        pass
    cfg = load_config(args.config)
    if args.output_dir:
        cfg["output_dir"] = str(args.output_dir)
    if args.run_name:
        cfg["run_name"] = args.run_name
    if args.vision_pool_mode is not None:
        cfg["vision_pool_mode"] = args.vision_pool_mode
        print(f"[cfg] CLI override: vision_pool_mode = {args.vision_pool_mode!r}")
    if args.per_device_batch_size is not None:
        cfg["per_device_batch_size"] = args.per_device_batch_size
        cfg["per_device_eval_batch_size"] = args.per_device_batch_size
        print(f"[cfg] CLI override: per_device_batch_size = {args.per_device_batch_size}")
    if args.gradient_accumulation_steps is not None:
        cfg["gradient_accumulation_steps"] = args.gradient_accumulation_steps
        print(f"[cfg] CLI override: gradient_accumulation_steps = {args.gradient_accumulation_steps}")

    model = build_model(cfg)
    train_ds, val_ds = build_datasets(cfg, max_samples=args.max_samples)

    if cfg.get("use_chat_template", False):
        # Number of vision tokens must equal what the projector/pool actually
        # emits. Perceiver: perceiver.num_latents; token_shuffle: out_tokens;
        # attn_pool / mean: 1; none: 13824 (raw COLIPRI grid).
        if model.perceiver is not None:
            n_vis = model.perceiver.out_tokens
        elif model.token_shuffle is not None:
            n_vis = model.token_shuffle.out_tokens
        elif model.vision_pool_mode in ("mean_1token", "attn_pool_1token"):
            n_vis = 1
        else:
            n_vis = 13824
        print(f"[data] Qwen3VLChatCollator with num_vision_tokens={n_vis}")
        collator = Qwen3VLChatCollator(
            tokenizer=model.tokenizer,
            num_vision_tokens=n_vis,
            max_findings_tokens=cfg.get("max_response_tokens", 640),
            prompt=cfg.get("chat_prompt",
                           "Write the Findings section of this chest CT report."),
            system_message=cfg.get("chat_system_message",
                                   "You are a helpful assistant."),
        )
    else:
        collator = ReportCollator(
            tokenizer=model.tokenizer,
            max_length=cfg.get("max_response_tokens", 640),
            worksheet_prefix_template=cfg.get("worksheet_prefix_template"),
        )

    report_to: list[str] = []
    if not args.no_wandb and cfg.get("wandb_project"):
        os.environ.setdefault("WANDB_PROJECT", cfg["wandb_project"])
        report_to = ["wandb"]

    training_args = TrainingArguments(
        output_dir=cfg["output_dir"],
        per_device_train_batch_size=cfg.get("per_device_batch_size", 1),
        per_device_eval_batch_size=cfg.get("per_device_eval_batch_size", 1),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 16),
        num_train_epochs=cfg.get("epochs", 1),
        learning_rate=float(cfg.get("learning_rate", 1e-4)),
        warmup_steps=cfg.get("warmup_steps", 100),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        weight_decay=cfg.get("weight_decay", 0.0),
        bf16=True,
        logging_steps=cfg.get("logging_steps", 10),
        eval_strategy=cfg.get("eval_strategy", "steps") if len(val_ds) > 0 else "no",
        eval_steps=cfg.get("eval_steps", 200),
        save_strategy=cfg.get("save_strategy", "steps"),
        save_steps=cfg.get("save_steps", 500),
        save_total_limit=cfg.get("save_total_limit", 2),
        report_to=report_to,
        run_name=cfg.get("run_name"),
        remove_unused_columns=False,
        dataloader_num_workers=cfg.get("num_workers", 4),
        dataloader_pin_memory=True,
        dataloader_persistent_workers=cfg.get("num_workers", 4) > 0,
        dataloader_prefetch_factor=(cfg.get("prefetch_factor", 4)
                                    if cfg.get("num_workers", 4) > 0 else None),
        gradient_checkpointing=False,   # gated inside build_model via cfg flag
        max_grad_norm=cfg.get("max_grad_norm", 1.0),
        adam_epsilon=float(cfg.get("adam_epsilon", 1e-8)),
        seed=cfg.get("seed", 0),
        # ---- DDP knobs (no effect for single-GPU runs) ----
        # find_unused_parameters=True is HF's auto default when gradient
        # checkpointing is on; the log emits a "did not find any unused
        # parameters" warning and pays an extra autograd traversal per step.
        # Our forward is deterministic (no HNC by default, no conditional
        # branches) so no params are ever unused -- turn it off.
        ddp_find_unused_parameters=cfg.get("ddp_find_unused_parameters", False),
        # Larger allreduce buckets = fewer NCCL calls = better throughput on
        # LoRA + Perceiver gradient counts (200 MB is a common H100 default).
        ddp_bucket_cap_mb=cfg.get("ddp_bucket_cap_mb", 200),
        # No BatchNorm buffers or other synced state -> skip per-step broadcast.
        ddp_broadcast_buffers=cfg.get("ddp_broadcast_buffers", False),
    )

    trainer = TrainableOnlyTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds if len(val_ds) > 0 else None,
        data_collator=collator,
        contrastive_lambda=float(cfg.get("contrastive_lambda", 0.0)),
        contrastive_margin=float(cfg.get("contrastive_margin", 0.2)),
        projector_lr=(float(cfg["projector_lr"]) if "projector_lr" in cfg else None),
        llm_lr=(float(cfg["llm_lr"]) if "llm_lr" in cfg else None),
        projector_weight_decay=float(cfg.get("projector_weight_decay", 0.0)),
        two_stage_warmup=cfg.get("two_stage_warmup"),
    )
    # Resume logic: "auto" → True (HF picks the latest checkpoint-* under
    # output_dir); any other string → treat as explicit path; None → fresh start.
    _resume = args.resume_from_checkpoint
    if _resume == "auto":
        _resume = True
    if _resume:
        print(f"[train] resume_from_checkpoint={_resume!r}")
    trainer.train(resume_from_checkpoint=_resume)

    model.save_trainable(cfg["output_dir"])
    print(f"[done] saved projector + adapter -> {cfg['output_dir']}")


if __name__ == "__main__":
    main()
