"""In-house symbolic prep on orientation-fixed records.

  fixed <records_test> <out>   = text_route/inhouse/value_dump/build_prompt_records.py with only SRC/OUT swapped
                                 (probe-populated 87-label classifier block + per-class thresholds)
  raw <new_fixed_test> <out_dir> <arms_csv>
      raw-fixed arm: the original rate_de/arms/symbolic_raw_fixed.csv reports (87-label 'There is ...' sentences +
      worksheet item block), with the mask-derived sentences that the fix changed (pulmonary nodule/mass, pleural
      effusion, pericardial effusion: its thickness moved ~6% because the TS mask is now resampled onto the CT grid)
      re-rendered from the fixed worksheet. Old sentences are located EXACTLY by rendering them from
      the old fixed record with the same renderer, so nothing else in the report changes.
"""
import csv
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_raw_loc import NEG, _item_sentence  # noqa: E402  (verbatim build_fixed_raw item renderer)

MS = "/workspace/code/shared/segmentation_inhouse"
csv.field_size_limit(10 ** 9)


def fixed(src, out):
    s = open(f"/workspace/code/text_route/inhouse/value_dump/build_prompt_records.py").read()
    a, b = 'SRC = f"/workspace/code/text_route/inhouse/data/records_inhouse_test"', 'OUT = f"/workspace/code/text_route/inhouse/data/records_inhouse_test_fixed"'
    assert s.count(a) == 1 and s.count(b) == 1, "build_prompt_records.py changed"
    p = os.path.join(os.path.dirname(out.rstrip("/")), "_build_prompt_records_ofix.py")
    open(p, "w").write(s.replace(a, f'SRC = "{src}"').replace(b, f'OUT = "{out}"'))
    runpy.run_path(p, run_name="__main__")


def blocks(rec):
    items = rec.get("items", [])
    rep = [i for i in items if i.get("reportable")]
    nod = [_item_sentence(i) for i in rep if i["finding_type"] in ("nodule", "mass")]
    eff = [_item_sentence(i) for i in rep if i["finding_type"] == "pleural_effusion"]
    if not eff and any(i["finding_type"] == "pleural_effusion" for i in items):
        eff = [NEG["pleural_effusion"]]
    per = [_item_sentence(i) for i in rep if i["finding_type"] == "pericardial_effusion"]
    if not per and any(i["finding_type"] == "pericardial_effusion" for i in items):
        per = [NEG["pericardial_effusion"]]
    return nod, eff, per


def splice(text, old, new):
    """replace the run of old sentences (each found verbatim) by the new ones; returns (text, ok)"""
    if old == new:
        return text, True
    if not old:
        return text, False
    pos = [text.find(s) for s in old]
    if min(pos) < 0:
        return text, False
    a, b = min(pos), max(p + len(s) for p, s in zip(pos, old))
    if not new and a > 0 and text[a - 1] == " ":     # dropping the run: drop its separating space too
        a -= 1
    return text[:a] + " ".join(new) + text[b:], True


def raw(new_dir, out_dir, arms_csv):
    os.makedirs(out_dir, exist_ok=True)
    rows = list(csv.DictReader(open(f"/workspace/code/evaluation/inhouse_rate/arms/symbolic_raw_fixed.csv", newline="")))
    n_ok = n_fail = n_changed = 0
    out = []
    for r in rows:
        acc, text = r["accnr"], r["generated_report"]
        po, pn = f"/workspace/code/text_route/inhouse/data/records_inhouse_test_fixed/{acc}.json", f"{new_dir}/{acc}.json"
        if os.path.exists(po) and os.path.exists(pn):
            (on, oe, op), (nn, ne, npe) = blocks(json.load(open(po))), blocks(json.load(open(pn)))
            t1, ok1 = splice(text, on, nn)
            if not on and nn:                      # nodules newly present: put them before the effusion block
                anchor = oe[0] if oe else None
                t1 = t1.replace(anchor, " ".join(nn) + " " + anchor, 1) if anchor and anchor in t1 else t1.rstrip() + " " + " ".join(nn)
                ok1 = True
            t2, ok2 = splice(t1, oe, ne)
            t3, ok3 = splice(t2, op, npe)
            if not op and npe:                     # newly present: the renderer puts pericardial effusion last
                t3, ok3 = t2.rstrip() + " " + " ".join(npe), True
            if ok1 and ok2 and ok3:
                n_ok += 1; n_changed += t3 != text; text = t3
            else:
                n_fail += 1
        out.append((acc, text))
        open(f"{out_dir}/{acc}.txt", "w").write(text)
    with open(arms_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["accnr", "generated_report"]); w.writerows(out)
    print(f"[raw] {len(out)} reports: re-rendered {n_ok} ({n_changed} changed), kept as-is {n_fail} (old sentences not found)")


if __name__ == "__main__":
    {"fixed": fixed, "raw": raw}[sys.argv[1]](*sys.argv[2:])
