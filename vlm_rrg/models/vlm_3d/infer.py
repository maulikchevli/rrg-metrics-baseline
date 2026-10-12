"""Inference for LLaVA-style ColipriQwenRRG: load base LLM + LoRA adapter +
projector; generate Findings for CT-RATE validation samples; dump JSONL.

Usage:
    python -m vlm_rrg.models.vlm_3d.infer \\
        --config image_route/configs/stage1_llava_qwen32b.yaml \\
        --checkpoint <output_dir>          # dir with projector.pt + adapter/
        --output preds.jsonl \\
        --n 32
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from colipri_preprocess import PreprocessConfig
from vlm_rrg.attention_patches import install as install_vlm_flex_attention
from vlm_rrg.data.ct_rate import CTRateDataset, Qwen3VLChatCollator
from vlm_rrg.models.vlm_3d.encoder import ColipriEncoder
from vlm_rrg.models.vlm_3d.model import ColipriQwenRRG, Projector
from vlm_rrg.models.vlm_3d.train import _load_base_llm, _resolve_attn_impl, load_config

# See vlm_rrg/attention_patches.py: registers "vlm_flex" as an attn impl for
# models whose upstream flex_attention support isn't in place yet (Qwen3.5).
install_vlm_flex_attention()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="Directory containing projector.pt and adapter/")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--split", default="validation", choices=["validation", "train"])
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--do-sample", action="store_true")
    p.add_argument("--gen-prompt", type=str, default=None,
                   help="Optional text spliced between vision tokens and "
                        "generation start; e.g. 'Please report all lesion "
                        "sizes in mm.\\nFindings: '. Training format uses no "
                        "chat template and no user turn, so this is an OOD "
                        "cue — used to test whether the LLM can be nudged "
                        "to emit measurements at inference time.")
    p.add_argument("--batch-size", type=int, default=1,
                   help="Batch multiple samples through generation. "
                        "Autoregressive decoding is severely underutilized at "
                        "batch=1 (~10-25% GPU); batch=4-8 gives 3-6x speedup. "
                        "Requires cached_embeds mode (same vision-token length "
                        "across samples). Higher batches may OOM at ts2 seq len.")
    return p.parse_args()


def build_inference_model(cfg: dict, checkpoint_dir: Path) -> ColipriQwenRRG:
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["qwen_model_id"], trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Reuse train.py's loader — it handles both plain CausalLM (Qwen3.5-Base)
    # and Vision2Seq wrappers (Qwen3-VL-Instruct) by extracting .model.language_model.
    base_llm = _load_base_llm(cfg, _resolve_attn_impl(cfg.get("attn_implementation", "sdpa")))
    base_llm.config.use_cache = True  # inference wants cache

    adapter_dir = checkpoint_dir / "adapter"
    if adapter_dir.exists():
        llm = PeftModel.from_pretrained(base_llm, str(adapter_dir))
    else:
        print(f"[infer] WARN: no adapter dir at {adapter_dir}; using base LLM only.")
        llm = base_llm

    encoder = ColipriEncoder(freeze=True)

    # CRITICAL: vision_pool_mode MUST match what training used. Otherwise the
    # projector (trained on N pooled tokens) gets fed the wrong shape at
    # inference and the LLM sees a completely different structure than it was
    # trained on -> garbage generation. Learned the hard way 2026-09-06.
    vision_pool_mode = cfg.get("vision_pool_mode", "none")
    if vision_pool_mode == "perceiver":
        projector = None
    else:
        from vlm_rrg.models.vlm_3d.model import _llm_hidden_size
        projector = Projector(in_dim=encoder.output_dim, out_dim=_llm_hidden_size(llm))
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
    model.load_trainable(checkpoint_dir, map_location="cpu")

    qwen_device = next(llm.parameters()).device
    model.encoder.to(device=qwen_device)
    if model.projector is not None:
        model.projector.to(dtype=torch.bfloat16, device=qwen_device)
    if model.attn_pooler is not None:
        model.attn_pooler.to(dtype=torch.bfloat16, device=qwen_device)
    if getattr(model, "_medarc_attn_pooler", None) is not None:
        model._medarc_attn_pooler.to(dtype=torch.bfloat16, device=qwen_device)
    if model.token_shuffle is not None:
        model.token_shuffle.to(dtype=torch.bfloat16, device=qwen_device)
    if model.perceiver is not None:
        model.perceiver.to(dtype=torch.bfloat16, device=qwen_device)
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    model = build_inference_model(cfg, args.checkpoint)

    preprocess_config = PreprocessConfig(
        pipeline="colipri", input_size=cfg.get("image_size", 160), spacing=2.0,
    )
    csv = cfg["val_reports_csv"] if args.split == "validation" else cfg["train_reports_csv"]
    cache = cfg.get("preprocess_cache_val" if args.split == "validation"
                    else "preprocess_cache_train")
    # If config has embeddings_dir set, use cached COLIPRI outputs (skip encoder
    # forward per scan -> much faster inference). Must match how training loaded data.
    embeddings_dir = cfg.get("embeddings_dir_val" if args.split == "validation"
                             else "embeddings_dir_train")
    weights_dir = cfg.get("weights_dir_val" if args.split == "validation"
                          else "weights_dir_train")
    # Hybrid-arm worksheet plumbing: if the training config conditioned the
    # writer on a symbolic worksheet, the eval must do the same or we feed
    # the LLM a prompt distribution it never saw and get artefactual collapse.
    _ws_jsonl = cfg.get("worksheet_jsonl_val")
    _ws_sys = bool(cfg.get("worksheet_include_system_prompt", False))
    _ws_clf = bool(cfg.get("worksheet_include_classifier", False))
    _ws_prefix_tpl = cfg.get("worksheet_prefix_template")  # None disables hybrid

    ds = CTRateDataset(
        root=cfg["ct_rate_root"], split=args.split, reports_csv=csv,
        cache_dir=cache, preprocess_config=preprocess_config,
        max_samples=args.n,
        embeddings_dir=embeddings_dir,
        weights_dir=weights_dir,
        expected_labels_yaml=cfg.get("anatomical_labels_config"),
        worksheet_jsonl=_ws_jsonl,
        worksheet_include_system_prompt=_ws_sys,
        worksheet_include_classifier=_ws_clf,
    )
    _hybrid_mode = _ws_jsonl is not None and _ws_prefix_tpl is not None
    _hybrid_collator = None
    if _hybrid_mode:
        from vlm_rrg.data.ct_rate import ReportCollator  # local import
        _hybrid_collator = ReportCollator(
            tokenizer=model.tokenizer,
            max_length=cfg.get("max_response_tokens", 2500),
            worksheet_prefix_template=_ws_prefix_tpl,
        )
        print(f"[infer] hybrid mode ON: worksheet_jsonl={_ws_jsonl}  "
              f"include_system_prompt={_ws_sys}  include_classifier={_ws_clf}  "
              f"prefix_template={_ws_prefix_tpl!r}")
    use_cached_embeds = embeddings_dir is not None
    print(f"[infer] cached_embeds={use_cached_embeds} "
          f"vision_pool_mode={model.vision_pool_mode}  n={len(ds)}")

    gen_kwargs = dict(max_new_tokens=args.max_new_tokens)
    if args.do_sample:
        gen_kwargs.update(dict(
            do_sample=True,
            temperature=cfg.get("gen_temperature", 0.7),
            top_p=cfg.get("gen_top_p", 0.9),
        ))
    else:
        gen_kwargs.update(dict(do_sample=False, num_beams=1))

    prompt_ids = None
    if cfg.get("use_chat_template", False):
        # Template mode: build a fixed prompt with L <|image_pad|> placeholders
        # ending at <|im_start|>assistant\n. Vision splice happens in the model.
        if model.perceiver is not None:
            n_vis = model.perceiver.out_tokens
        elif model.token_shuffle is not None:
            n_vis = model.token_shuffle.out_tokens
        elif model.vision_pool_mode in ("mean_1token", "attn_pool_1token"):
            n_vis = 1
        else:
            n_vis = 13824
        collator = Qwen3VLChatCollator(
            tokenizer=model.tokenizer,
            num_vision_tokens=n_vis,
            prompt=cfg.get("chat_prompt",
                           "Write the Findings section of this chest CT report."),
            system_message=cfg.get("chat_system_message",
                                   "You are a helpful assistant."),
        )
        prompt_ids = collator.build_inference_prompt_ids()
        print(f"[infer] chat template prompt: {prompt_ids.shape[1]} tokens "
              f"(includes {n_vis} <|image_pad|> placeholders)")
        # Set eos to <|im_end|> so generation stops at end-of-assistant, not eos.
        _im_end = model.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if _im_end is not None and _im_end != model.tokenizer.unk_token_id:
            gen_kwargs["eos_token_id"] = _im_end
    elif args.gen_prompt:
        prompt_ids = model.tokenizer(
            args.gen_prompt, add_special_tokens=False, return_tensors="pt"
        ).input_ids
        print(f"[infer] gen_prompt tokenized to {prompt_ids.shape[1]} tokens: "
              f"{args.gen_prompt!r}")

    # Qwen3 Instruct models may stochastically emit <think>...</think> blocks even
    # without a chat template (thinking mode is baked into post-training). Strip
    # them so the eval metrics score the actual generated report.
    think_re = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

    bs = max(1, args.batch_size)
    if bs > 1 and not use_cached_embeds:
        raise ValueError(
            f"--batch-size {bs} requires cached_embeds mode (need same "
            f"vision-token length across samples). Set embeddings_dir_* in the "
            f"config or use --batch-size 1 with volumes."
        )
    if bs > 1:
        print(f"[infer] batched generation with batch_size={bs} "
              f"(auto-pads {'with' if args.gen_prompt else 'without'} prompt tokens)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    N = len(ds)
    with open(args.output, "w") as f:
        with tqdm(total=N, desc="generating") as pbar:
            for start in range(0, N, bs):
                end = min(start + bs, N)
                batch_items = [ds[i] for i in range(start, end)]
                actual_bs = len(batch_items)

                call_kwargs = dict(gen_kwargs)
                if _hybrid_mode:
                    # Hybrid eval: build per-sample worksheet-conditioned
                    # prompt (SYSTEM + "STRUCTURED FINDINGS:" + worksheet +
                    # separator). Prompts vary in length -> right-pad to
                    # batch max and build an explicit prompt_mask so the
                    # LLM ignores the pad positions.
                    budget = cfg.get("max_response_tokens", 2500) - args.max_new_tokens
                    budget = max(32, budget)   # safety floor
                    per_sample = [
                        _hybrid_collator.build_hybrid_prompt_ids(
                            it["worksheet"], prompt_budget=budget,
                        )
                        for it in batch_items
                    ]
                    maxL = max(t.numel() for t in per_sample)
                    pad_id = model.tokenizer.pad_token_id or model.tokenizer.eos_token_id
                    hybrid_prompt_ids = torch.full((actual_bs, maxL), pad_id, dtype=torch.long)
                    hybrid_prompt_mask = torch.zeros((actual_bs, maxL), dtype=torch.long)
                    for i, t in enumerate(per_sample):
                        n = t.numel()
                        hybrid_prompt_ids[i, :n] = t
                        hybrid_prompt_mask[i, :n] = 1
                    call_kwargs["prompt_ids"] = hybrid_prompt_ids
                    call_kwargs["prompt_mask"] = hybrid_prompt_mask
                elif prompt_ids is not None:
                    # Tile prompt to match this batch's size — model.generate cats
                    # prompt embeds with vision embeds; needs matching batch dim.
                    call_kwargs["prompt_ids"] = prompt_ids.expand(actual_bs, -1)

                if use_cached_embeds:
                    # Stack per-sample (N, 768) → (B, N, 768)
                    vision_embeds = torch.stack(
                        [it["vision_embeds"] for it in batch_items], dim=0
                    )
                    # Anatomical arm: stack per-slot presence flags and pass
                    # them through so absent-anatomy tokens get attn_mask=0 at
                    # generate time (matches training-time behaviour). No-op
                    # for other arms whose cache has no `presence` key.
                    if "presence" in batch_items[0]:
                        call_kwargs["presence"] = torch.stack(
                            [it["presence"] for it in batch_items], dim=0
                        )
                    # Medarc arm: stack per-scan (K, N) weights.
                    if "weights" in batch_items[0]:
                        call_kwargs["weights"] = torch.stack(
                            [it["weights"] for it in batch_items], dim=0
                        )
                    out_ids = model.generate(
                        vision_embeds=vision_embeds, **call_kwargs
                    )
                else:
                    volumes = torch.stack(
                        [it["volume"] for it in batch_items], dim=0
                    )
                    out_ids = model.generate(volumes=volumes, **call_kwargs)

                # out_ids shape: (B, T) — only newly-generated tokens (HF's
                # behavior with inputs_embeds). Decode each sample independently.
                for k, item in enumerate(batch_items):
                    raw = model.tokenizer.decode(
                        out_ids[k], skip_special_tokens=True
                    )
                    prediction = think_re.sub("", raw).strip()
                    record = {
                        "volume_name": item["volume_name"],
                        "prediction": prediction,
                        "raw_prediction": raw,
                        "findings_ref": item["findings"],
                    }
                    if args.gen_prompt:
                        record["gen_prompt"] = args.gen_prompt
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()  # so tail -f shows progress
                pbar.update(actual_bs)
    print(f"[done] wrote {N} predictions -> {args.output}")


if __name__ == "__main__":
    main()
