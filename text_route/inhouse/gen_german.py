#!/usr/bin/env python3
"""Generate GERMAN reports from grounded records (base Qwen3.5-2B, optional LoRA adapter).

In-process HF generation (mirrors report_writer/eval_lora_gate.py) with the German
system/directive. One backend for BOTH conditions:
  --adapter none         -> no-fine-tune "prompt" writer (the English winner, in German)
  --adapter <ckpt_dir>   -> the fine-tuned LoRA writer

Writes one JSON per accnr {VolumeName, stem, report} into --out. Resumable (--skip-existing).
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time

RW = "/workspace/code/text_route/report_writer"
MB = "/workspace/code/shared/segmentation_toolbox"
sys.path.insert(0, MB); sys.path.insert(0, RW)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch                                               # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
import writer as W                                         # noqa: E402
from german import GERMAN_SYSTEM, GERMAN_DIRECTIVE, GERMAN_DIRECTIVE_CHECKLIST  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3.5-2B-Base")
    ap.add_argument("--adapter", default="none", help="'none' or a LoRA checkpoint dir")
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--sample", action="store_true", help="do_sample (else greedy)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--rep-penalty", type=float, default=1.1)
    ap.add_argument("--no-repeat-ngram", type=int, default=0,
                    help="hard-block repeating n-grams (>0 kills the greedy 'Thorax: - Thorax:' loop)")
    ap.add_argument("--checklist", action="store_true",
                    help="use the enumerate-every-✓present directive (lifts prompt recall)")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0, help="this shard index (0-based)")
    ap.add_argument("--num-shards", type=int, default=1, help="total shards (multi-GPU split)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    recs = sorted(glob.glob(os.path.join(a.records, "*.json")))
    if a.limit:
        recs = recs[:a.limit]
    if a.num_shards > 1:
        recs = recs[a.shard::a.num_shards]     # disjoint stride split across GPUs
    if a.skip_existing:
        recs = [p for p in recs if not os.path.isfile(
            os.path.join(a.out, os.path.basename(p)))]
    if not recs:
        print("[gen] nothing to do (all outputs exist)", flush=True); return 0
    print(f"[gen] {len(recs)} records | adapter={a.adapter} | "
          f"decode={'sample' if a.sample else 'greedy'}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype="auto", device_map="cuda")
    if a.adapter and a.adapter.lower() != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
        model = model.merge_and_unload()
    model.eval()

    gen_kw = dict(max_new_tokens=a.max_new, pad_token_id=tok.pad_token_id)
    if a.sample:
        gen_kw.update(do_sample=True, temperature=a.temperature, top_p=a.top_p,
                      repetition_penalty=a.rep_penalty)
    else:
        gen_kw.update(do_sample=False)
    if a.no_repeat_ngram > 0:
        gen_kw.update(no_repeat_ngram_size=a.no_repeat_ngram)

    t0 = time.time(); done = 0
    for i in range(0, len(recs), a.batch_size):
        batch = recs[i:i + a.batch_size]
        prompts, stems = [], []
        for p in batch:
            rec = json.load(open(p))
            ws = W.build_informed_worksheet(rec)
            msgs = W.build_messages(ws, exemplar=None,
                                    directive=GERMAN_DIRECTIVE_CHECKLIST if a.checklist else GERMAN_DIRECTIVE,
                                    system=GERMAN_SYSTEM)
            prompts.append(tok.apply_chat_template(msgs, tokenize=False,
                                                   add_generation_prompt=True))
            stems.append(os.path.basename(p)[:-5])
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=8192).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, **gen_kw)
        gen = out[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for stem, text in zip(stems, texts):
            json.dump({"VolumeName": stem + ".nii.gz", "stem": stem,
                       "report": text.strip()},
                      open(os.path.join(a.out, stem + ".json"), "w"), ensure_ascii=False)
        done += len(batch)
        if done % (a.batch_size * 8) == 0 or done == len(recs):
            print(f"[gen] {done}/{len(recs)}  ({(time.time()-t0)/done:.2f}s/rep)", flush=True)
    print(f"[gen] DONE {done} reports in {(time.time()-t0)/60:.1f} min -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
