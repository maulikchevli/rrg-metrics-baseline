#!/usr/bin/env python3
"""Gate eval for the LoRA-9B writer (Arm B) on the 50 held-out DEV grounded records.

Generates a report per dev record with the informed input (same serialization as training),
then audits NUMBER-FAITHFULNESS via writer.verify_numbers — the core question behind the
train-as-is decision: did the model learn to emit measurements it can't derive from its input?

Prints: reports, measurements emitted, fabricated (unverified) measurements, fabrication rate,
and the fraction of reports with ANY fabrication. Per-report JSONs + a _summary.json are written.
(CT-FineBench fidelity vs the 30B is a separate step that needs the judge server.)
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys

import torch

RG = "/workspace/code/runs/legacy_eval"
RW, MB = "/workspace/code/text_route/report_writer", "/workspace/code/shared/segmentation_toolbox"
sys.path.insert(0, MB)
sys.path.insert(0, RW)
import writer as W  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from peft import PeftModel  # noqa: E402


def generate(model, tok, messages, max_new):
    enc = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                  enable_thinking=False, return_tensors="pt")
    if hasattr(enc, "keys"):
        input_ids = enc["input_ids"].to(model.device)
        attn = enc["attention_mask"].to(model.device)
    else:
        input_ids = enc.to(model.device)
        attn = torch.ones_like(input_ids)
    with torch.no_grad():
        out = model.generate(input_ids, attention_mask=attn, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True).strip()


def generate_batch(model, tok, msgs_list, max_new):
    """Batched greedy generation, LEFT-padded (decoder-only) so it fills the GPU. Returns list[str]
    aligned to msgs_list. ~10x faster than 1-at-a-time on an H100."""
    tok.padding_side = "left"
    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
               for m in msgs_list]
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
    gen = out[:, enc["input_ids"].shape[1]:]
    return [tok.decode(g, skip_special_tokens=True).strip() for g in gen]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--adapter", default="checkpoints/lora9b_v1")
    ap.add_argument("--records", default="records_train_grounded")
    ap.add_argument("--dev-ids", default="data/cohorts/dev_ids.csv")
    ap.add_argument("--out", default="gate_lora9b")
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--all-records", action="store_true",
                    help="generate on ALL records in --records (skip the dev filter) — e.g. the 1564 "
                         "val records for the CT-FineBench comparison.")
    ap.add_argument("--cage", action="store_true",
                    help="on any unverified measurement, fall back to the deterministic template "
                         "report (0 fabrication by construction). Reports the fallback rate.")
    ap.add_argument("--batch-size", type=int, default=16,
                    help="reports per forward pass (fills the GPU; ~10x faster than 1-at-a-time).")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip records whose output JSON already exists (resumable restart).")
    a = ap.parse_args()

    # select files first (cheap) so we can skip the model load entirely when there's nothing to do
    if a.all_records:
        files = sorted(glob.glob(a.records + "/*.json"))
    else:
        dev_stems = {r["VolumeName"][:-7] for r in csv.DictReader(open(a.dev_ids))}
        files = sorted(p for p in glob.glob(a.records + "/*.json")
                       if os.path.basename(p)[:-5] in dev_stems)
    if a.limit:
        files = files[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    if a.skip_existing:
        before = len(files)
        files = [p for p in files
                 if not os.path.exists(os.path.join(a.out, os.path.basename(p)[:-5] + ".json"))]
        print(f"[skip-existing] {before - len(files)}/{before} already done; {len(files)} remaining", flush=True)
    if not files:
        print("[gate] nothing to generate — all reports already exist; skipping model load.", flush=True)
        return
    print(f"[gate] {len(files)} records | batch_size={a.batch_size}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    use_adapter = bool(a.adapter) and a.adapter.lower() != "none"
    print(f"[load] base {a.base}" + (f" + adapter {a.adapter}" if use_adapter
                                     else " (NO adapter — UNTUNED baseline)"), flush=True)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, device_map="cuda")
    if use_adapter:
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    tot_meas = tot_fab = n_fab_reports = n_empty = n_caged = done = 0
    for bstart in range(0, len(files), a.batch_size):
        batch = files[bstart:bstart + a.batch_size]
        recs = [json.load(open(p)) for p in batch]
        stems = [os.path.basename(p)[:-5] for p in batch]
        msgs_list = [W.build_messages(
            W.build_informed_worksheet(rec), exemplar=None,
            directive=W.INFORMED_DIRECTIVE + "\n\n" + W.synthesis_directive(rec),
            system=W.INFORMED_SYSTEM) for rec in recs]
        reps = generate_batch(model, tok, msgs_list, a.max_new)
        for rec, stem, rep in zip(recs, stems, reps):
            issues = W.verify_numbers(rep, rec)
            if a.cage and issues:                   # neutralize unverified measurements -> 0 fabrication
                try:
                    rep = W.RT.render(rec)["report"]
                except Exception:                    # template render bug -> strip orphan numbers
                    for iss in issues:
                        m = re.search(r"unverified measurement '([^']+)'", iss)
                        if m:
                            rep = re.sub(r"\s{2,}", " ", rep.replace(m.group(1), ""))
                issues = W.verify_numbers(rep, rec)
                n_caged += 1
            n_meas = len(W._NUM_UNIT.findall(rep))
            tot_meas += n_meas
            tot_fab += len(issues)
            n_fab_reports += 1 if issues else 0
            n_empty += 1 if not rep.strip() else 0
            json.dump({"VolumeName": stem + ".nii.gz", "stem": stem, "report": rep,
                       "n_measurements": n_meas, "n_fabricated": len(issues), "issues": issues},
                      open(os.path.join(a.out, stem + ".json"), "w"), indent=2)
            done += 1
        print(f"  {done}/{len(files)}  meas={tot_meas} fab={tot_fab}", flush=True)

    n = len(files)
    summary = {
        "n_reports": n, "n_empty": n_empty,
        "measurements_emitted": tot_meas, "fabricated_measurements": tot_fab,
        "fabrication_rate_per_measurement": round(tot_fab / tot_meas, 4) if tot_meas else None,
        "reports_with_any_fabrication": n_fab_reports,
        "pct_reports_with_fabrication": round(100 * n_fab_reports / n, 1) if n else None,
        "caged": a.cage, "n_template_fallbacks": n_caged,
        "base": a.base, "adapter": a.adapter,
    }
    json.dump(summary, open(os.path.join(a.out, "_summary.json"), "w"), indent=2)
    print("\n=== GATE — number-faithfulness (Arm B) ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
