#!/usr/bin/env python3
"""LoRA SFT for the grounded CT report writer (Qwen3.5-9B).

Self-contained on evaluation/.venv (HF Trainer + peft; NO trl/datasets needed).
Trains on data/sft/{train,dev}.jsonl — each line {"messages":[system,user,assistant],...}.
Loss is masked to the ASSISTANT turn only (completion-only). Thinking is OFF (matches gen_vllm).

  python train_lora.py --model Qwen/Qwen3.5-9B \
      --train data/sft/train.jsonl --dev data/sft/dev.jsonl --out checkpoints/lora9b_v1

Design (Arm B / informed): real numbers in the input worksheet; number-safety is AUDITED at the
gate (writer.verify_numbers), not masked. target_modules="all-linear" so it adapts regardless of
the exact Qwen3.5 architecture (hybrid/MoE) — narrow later once the module names are confirmed.
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments)
from peft import LoraConfig, get_peft_model


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _templ(tok, msgs, add_gen):
    """Tokenize messages via the chat template, thinking OFF. Returns a list[int].

    transformers 5.x returns a BatchEncoding (dict with input_ids/attention_mask);
    older versions return a bare list. Normalize to a flat list[int]."""
    out = tok.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=add_gen, enable_thinking=False)
    return list(out["input_ids"]) if hasattr(out, "keys") else list(out)


def tokenize_example(ex, tok, max_len):
    msgs = ex["messages"]
    full = _templ(tok, msgs, add_gen=False)            # system+user+assistant
    prompt = _templ(tok, msgs[:-1], add_gen=True)      # up to the assistant generation prompt
    labels = list(full)
    for i in range(min(len(prompt), len(full))):       # mask the prompt -> assistant-only loss
        labels[i] = -100
    full, labels = full[:max_len], labels[:max_len]
    return {"input_ids": full, "labels": labels, "attention_mask": [1] * len(full)}


class JsonlSFT(torch.utils.data.Dataset):
    def __init__(self, rows, tok, max_len):
        self.data = [tokenize_example(r, tok, max_len) for r in rows]
        # drop examples with zero supervised tokens (all-masked) — nothing to learn
        self.data = [d for d in self.data if any(l != -100 for l in d["labels"])]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]


def make_collator(pad_id):
    def collate(batch):
        m = max(len(b["input_ids"]) for b in batch)
        ii, am, lb = [], [], []
        for b in batch:
            p = m - len(b["input_ids"])
            ii.append(b["input_ids"] + [pad_id] * p)
            am.append(b["attention_mask"] + [0] * p)
            lb.append(b["labels"] + [-100] * p)
        return {"input_ids": torch.tensor(ii), "attention_mask": torch.tensor(am),
                "labels": torch.tensor(lb)}
    return collate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--train", default="data/sft/train.jsonl")
    ap.add_argument("--dev", default="data/sft/dev.jsonl")
    ap.add_argument("--out", default="checkpoints/lora9b_v1")
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--bs", type=int, default=2, help="per-device train batch size")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--target-modules", default="all-linear",
                    help="'all-linear' (default, arch-agnostic) or a comma list e.g. q_proj,k_proj,...")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    train_rows, dev_rows = load_jsonl(a.train), load_jsonl(a.dev)
    train_ds = JsonlSFT(train_rows, tok, a.max_len)
    dev_ds = JsonlSFT(dev_rows, tok, a.max_len)
    print(f"[data] train {len(train_ds)}/{len(train_rows)} | dev {len(dev_ds)}/{len(dev_rows)} "
          f"(dropped = all-masked/empty)", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()          # required for grad-checkpointing + LoRA

    tgt = a.target_modules if a.target_modules == "all-linear" else \
        [s.strip() for s in a.target_modules.split(",")]
    model = get_peft_model(model, LoraConfig(
        r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout,
        target_modules=tgt, bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=a.out,
        per_device_train_batch_size=a.bs,
        per_device_eval_batch_size=a.bs,
        gradient_accumulation_steps=a.grad_accum,
        num_train_epochs=a.epochs,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        report_to="tensorboard",
        dataloader_num_workers=4,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=dev_ds,
                      data_collator=make_collator(tok.pad_token_id))
    trainer.train()
    model.save_pretrained(a.out)                # LoRA adapter
    tok.save_pretrained(a.out)
    print(f"[done] adapter -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
