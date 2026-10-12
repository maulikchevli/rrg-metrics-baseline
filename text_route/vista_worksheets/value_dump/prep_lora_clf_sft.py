#!/usr/bin/env python3
"""Fix the LoRA train side: patch the MISSING 18-label classifier block into the
train worksheets (from train_colipri_shim.npz — the build bug: 01 omitted --colipri-npz),
then rebuild the SFT. Two outputs, both writable, no report_generation edit:
  sft_clf/        = classifier block populated (fixes the build bug)          [GPU2 control]
  sft_clf_scoped/ = + ungroundable-number targets dropped (de-collapse)       [GPU1 full fix]
Reuses build_sft_pairs (input/target/index) + build_scoped_sft (scoping) verbatim."""
import sys, os, json, glob, time
RW = "/workspace/code/text_route/report_writer"
sys.path.insert(0, os.path.join(RW, "..", "..", "shared", "segmentation_toolbox"))
sys.path.insert(0, RW)
import numpy as np
import build_sft_pairs as B
import build_scoped_sft as S            # provides scope_target(target, rec)
import writer as W

VD = "/workspace/code/text_route/vista_worksheets/value_dump"
BASE18 = [str(x) for x in np.load(f"{RW}/data/cohorts/train_colipri_shim.npz", allow_pickle=True)["labels"]]
z = np.load(f"{RW}/data/cohorts/train_colipri_shim.npz", allow_pickle=True)
shim = {str(v): z["probs"][i] for i, v in enumerate(z["ids"])}

report_index = B.load_report_index()
dev_stems = B.load_dev_stems()
print(f"shim ids {len(shim)} | report_index {len(report_index)} | dev_stems {len(dev_stems)}")

def patch(rec):
    """populate the 18-label classifier block from the (binary) shim — the intended
    `record.py --colipri-npz train_colipri_shim.npz` result that 01 skipped."""
    vn = rec["VolumeName"]
    if vn not in shim:
        return None
    p = shim[vn]
    rec["findings_classifier"] = {BASE18[j]: float(p[j]) for j in range(18)}
    sp = rec.setdefault("sections_present", {})
    for j, L in enumerate(BASE18):
        e = sp.get(L, {}); e.update({"prob": float(p[j]), "reportable": bool(p[j] >= 0.5), "reason": "shim"})
        sp[L] = e
    return rec

paths = sorted(glob.glob(f"{RW}/records_train_grounded/*.json"))
os.makedirs(f"{VD}/sft_clf", exist_ok=True); os.makedirs(f"{VD}/sft_clf_scoped", exist_ok=True)
fh = {s: {"clf": open(f"{VD}/sft_clf/{s}.jsonl", "w"), "scoped": open(f"{VD}/sft_clf_scoped/{s}.jsonl", "w")}
      for s in ("train", "dev")}
n = skip_noshim = skip_norep = n_scoped = 0
t0 = time.time()
for path in paths:
    stem = os.path.basename(path)[:-5]
    if not stem.startswith("train_"):
        continue
    row = report_index.get(stem)
    if row is None:
        skip_norep += 1; continue
    target = B.build_target(row.get("Findings_EN", ""), row.get("Impressions_EN", ""))
    if target is None:
        skip_norep += 1; continue
    rec = json.load(open(path))
    if patch(rec) is None:
        skip_noshim += 1; continue
    msgs_in = B.build_input_messages(rec)
    split = "dev" if stem in dev_stems else "train"
    base_obj = {"messages": msgs_in + [{"role": "assistant", "content": target}], "stem": stem, "split": split}
    fh[split]["clf"].write(json.dumps(base_obj) + "\n")
    scoped_t, dropped = S.scope_target(target, rec)
    if dropped: n_scoped += 1
    sc_obj = {"messages": msgs_in + [{"role": "assistant", "content": scoped_t}], "stem": stem, "split": split}
    fh[split]["scoped"].write(json.dumps(sc_obj) + "\n")
    n += 1
    if n % 4000 == 0:
        print(f"  {n} done ({time.time()-t0:.0f}s)")
for s in fh.values():
    for f in s.values(): f.close()
print(f"\nwrote {n} SFT pairs (skip: no-shim {skip_noshim}, no-report {skip_norep}); scoped {n_scoped} had drops")
for s in ("train", "dev"):
    for k in ("clf", "clf_scoped"):
        d = f"{VD}/sft_{k}" if k == "clf" else f"{VD}/sft_clf_scoped"
    print(f"  {s}: sft_clf={sum(1 for _ in open(f'{VD}/sft_clf/{s}.jsonl'))} "
          f"sft_clf_scoped={sum(1 for _ in open(f'{VD}/sft_clf_scoped/{s}.jsonl'))}")
