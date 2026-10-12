"""CT-RATE SFT pairs from the orientation-fixed train records, same studies as the original runs.

    <eval venv python> prep_sft_ofix.py <fixed train records dir> <out dir>
Writes <out>/sft_clf, sft_clf_scoped (value_dump/prep_lora_clf_sft.py, only its two paths swapped), the original 736-pair
subsets (sft_clf_small, sft_clf_scoped_small: same stems as value_dump/), the original seeded sweep order
(sweep_shuffled.jsonl) and nested sweep_n{2884,6000,12000,22914}/{train,dev}.jsonl.
"""
import json
import os
import runpy
import sys

VD_OLD = "/workspace/code/text_route/vista_worksheets/value_dump"
RW = "/workspace/code/text_route/report_writer"
recs, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
if not os.path.exists(f"{out}/sft_clf/train.jsonl"):
    s = open(f"{VD_OLD}/prep_lora_clf_sft.py").read()
    a = 'paths = sorted(glob.glob(f"{RW}/records_train_grounded/*.json"))'
    b = 'VD = "/workspace/code/text_route/vista_worksheets/value_dump"'
    assert s.count(a) == 1 and s.count(b) == 1, "prep_lora_clf_sft.py changed"
    patched = f"{out}/_prep_lora_clf_sft_ofix.py"
    open(patched, "w").write(s.replace(a, f'paths = sorted(glob.glob("{recs}/*.json"))').replace(b, f'VD = "{out}"'))
    os.chdir(RW)
    runpy.run_path(patched, run_name="__main__")


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


for kind in ("clf", "clf_scoped"):
    for split in ("train", "dev"):
        full = {r["stem"]: r for r in load(f"{out}/sft_{kind}/{split}.jsonl")}
        keep = [r["stem"] for r in load(f"{VD_OLD}/sft_{kind}_small/{split}.jsonl")]
        os.makedirs(f"{out}/sft_{kind}_small", exist_ok=True)
        got = [full[s] for s in keep if s in full]
        with open(f"{out}/sft_{kind}_small/{split}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in got)
        print(f"sft_{kind}_small/{split}: {len(got)}/{len(keep)} original stems")
full = {r["stem"]: r for r in load(f"{out}/sft_clf/train.jsonl")}
order = [r["stem"] for r in load(f"{VD_OLD}/sweep_shuffled.jsonl")]
seen = set(order)
ordered = [full[s] for s in order if s in full] + [r for s, r in full.items() if s not in seen]
with open(f"{out}/sweep_shuffled.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in ordered)
print(f"sweep order: {sum(1 for s in order if s in full)}/{len(order)} original stems, {len(ordered)} pairs")
dev = open(f"{out}/sft_clf/dev.jsonl").read()
for n in (2884, 6000, 12000, 22914):
    os.makedirs(f"{out}/sweep_n{n}", exist_ok=True)
    with open(f"{out}/sweep_n{n}/train.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in ordered[:n])
    open(f"{out}/sweep_n{n}/dev.jsonl", "w").write(dev)
print("done")
