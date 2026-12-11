"""Template arm (symbolic_raw_zfix): the stored Template recipe re-rendered in full from the new records.

Provenance of the stored row symbolic_raw_fixed_ofix (runs/symbolic_ofix/reports/inhouse/symbolic_raw_fixed_ofix.csv):
  * 2026-09-30 15:32 our rendered inhouse_seg/rate_de/arms/symbolic_raw_fixed.csv from inhouse_seg/symbolic/data/
    records_inhouse_test_fixed. The producing script was not kept; this module reconstructs it EXACTLY (tests: 2,953/2,953
    reports byte-identical from those records):
        "FINDINGS:\n" + " ".join(S + N + P + E + A + K) + "\n"
      S  build_valuedump.statement(label) for every label of the 87 present at the OOF operating point (the labels
         build_prompt_records.py marks 'probe-oof' in sections_present), in pool label order; "No significant
         abnormality." if none (= build_valuedump.py's body)
      N  build_raw_loc._item_sentence of every reportable nodule / mass item, in item order
      P  "The lung parenchyma is clear." if N is empty
      E  reportable pleural-effusion item sentences, else "No pleural effusion." if any effusion item exists
      A  reportable aorta / pulmonary-artery item sentences, else "The thoracic aorta is normal in caliber." if any
         aorta item exists
      K  reportable pericardial-effusion item sentences, else "No pericardial effusion." if any such item exists
    (build_raw_loc.py's _item_sentence / NEG are the verbatim build_fixed_raw.py renderer; imported unchanged.)
  * 2026-10-11 the ofix run (orchestrate_ofix.py ih_raw -> ih_prep_ofix.py raw) did NOT re-render: it spliced the
    nodule / pleural / pericardial sentences of the old CSV with ones rendered from records_test_fixed (ofix) and kept
    the 87-label sentences and the aorta sentence. The splice left 32 reports that differ from a full render of the ofix
    records (28 with a duplicated leftover nodule sentence, 4 with reordered nodule sentences; tests).
  zfix: every report is re-rendered from the new records_test_fixed with the reconstructed renderer, so all six parts
  come from the corrected worksheets and the corrected pool.

    <eval venv python> template.py regress [--records DIR --csv CSV]    full-render regression vs a stored CSV
    <eval venv python> template.py render [--records DIR] [--out DIR]   per-volume <acc>.txt + parts/render.prov.tsv
    python3 template.py done                                           every current record rendered
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

csv.field_size_limit(10 ** 9)
STEM = "symbolic_raw_zfix"
QTL = C.RG / "evaluation/results/experiment_inhouse/inhouse_hospital_chest_ct_question_to_label.json"
STORED_PRE = C.MS / "rate_de/arms/symbolic_raw_fixed.csv"
STORED_PRE_RECORDS = C.SYM / "data/records_inhouse_test_fixed"


def _renderer():
    sys.path.insert(0, str(C.LOC))
    from build_raw_loc import NEG, _item_sentence             # verbatim build_fixed_raw item renderer
    q_by_label = {v: k for k, v in json.load(open(QTL)).items()}

    def statement(label):                                     # verbatim build_valuedump.statement
        q = q_by_label.get(label, "").strip().rstrip("?").strip()
        for pre, repl in (("Is there any ", "There is "), ("Is there ", "There is "), ("Are there ", "There are ")):
            if q.lower().startswith(pre.lower()):
                return repl + q[len(pre):] + "."
        read = label.split("__")[-1].replace("_", " ")
        return read[0].upper() + read[1:] + " is present."

    def render(rec, labels):
        sp = rec.get("sections_present", {})
        st = [statement(l) for l in labels if isinstance(sp.get(l), dict) and sp[l].get("reason") == "probe-oof"]
        items = rec.get("items", [])
        rep = [i for i in items if i.get("reportable")]
        nod = [_item_sentence(i) for i in rep if i["finding_type"] in ("nodule", "mass")]
        par = [] if nod else [NEG["parenchyma"]]
        eff = [_item_sentence(i) for i in rep if i["finding_type"] == "pleural_effusion"]
        if not eff and any(i["finding_type"] == "pleural_effusion" for i in items):
            eff = [NEG["pleural_effusion"]]
        ao = [_item_sentence(i) for i in rep if i["finding_type"] in ("aorta", "pulmonary_artery")]
        if not ao and any(i["finding_type"] == "aorta" for i in items):
            ao = [NEG["aorta"]]
        per = [_item_sentence(i) for i in rep if i["finding_type"] == "pericardial_effusion"]
        if not per and any(i["finding_type"] == "pericardial_effusion" for i in items):
            per = [NEG["pericardial_effusion"]]
        return "FINDINGS:\n" + " ".join((st or ["No significant abnormality."]) + nod + par + eff + ao + per) + "\n"
    return render


def labels_of(pool: Path) -> list:
    import numpy as np
    return [str(x) for x in np.load(pool, allow_pickle=True)["label_columns"]]


def cmd_regress(a):
    render = _renderer()
    labs = labels_of(Path(a.pool))
    rows = list(csv.DictReader(open(a.csv, newline="", encoding="utf-8")))
    same, diff = 0, []
    for r in rows:
        p = Path(a.records) / f"{r['accnr']}.json"
        t = render(json.load(open(p)), labs) if p.is_file() else None
        if t == r["generated_report"]:
            same += 1
        else:
            diff.append(r["accnr"])
    print(f"[template] regress: {same}/{len(rows)} byte-identical to {a.csv}" + (f"; differ: {diff[:8]}" if diff else ""))
    return 0 if same == len(rows) or (a.allow_diff is not None and len(diff) <= a.allow_diff) else 1


def cmd_render(a):
    os.umask(0o007)
    C.require_recipe(["build_raw_loc.py", "inhouse_hospital_chest_ct_question_to_label.json"])
    if cmd_regress(argparse.Namespace(records=str(STORED_PRE_RECORDS), csv=str(STORED_PRE), pool=str(C.STORED_POOL),
                                      allow_diff=None)) != 0:
        print("[template] the reconstructed renderer no longer reproduces the stored render: refusing", file=sys.stderr)
        return 1
    render = _renderer()
    labs = labels_of(Path(a.pool))
    if labs != labels_of(C.STORED_POOL):
        raise SystemExit("pool label order differs from the stored pool")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd = C.parts_dir(STEM) if out == C.out_dir(STEM) else out / "parts"
    pd.mkdir(exist_ok=True)
    recs = sorted(Path(a.records).glob("*.json"))
    zt = C.zfix_table()
    rows = []
    for p in recs:
        acc = p.name[:-5]
        rec = json.loads(p.read_text())
        txt = render(rec, labs)
        (out / f"{acc}.txt").write_text(txt, encoding="utf-8")
        rows.append((acc, C.sha256_file(p), zt.get(acc, ""), C.sha256_text(txt)))
    keep = {r[0] for r in rows}
    for q in out.glob("*.txt"):                                # a volume whose record vanished must not keep a report
        if q.name[:-4] not in keep:
            q.unlink()
    with open(pd / "render.prov.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["accnr", "record_sha256", "flip_z", "report_sha256"])
        w.writerows(rows)
    C.say(f"template: rendered {len(rows)} reports -> {out}")
    return cmd_done(argparse.Namespace(quiet=False))


def cmd_done(a):
    out = C.out_dir(STEM)
    try:
        _, shas = C.records_fingerprint(C.RECORDS_FIXED)
        prov = {}
        with open(C.parts_dir(STEM) / "render.prov.tsv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                prov[r["accnr"]] = r["record_sha256"]
    except OSError:
        return 1
    bad = [a_ for a_, s in shas.items() if prov.get(a_) != s or not (out / f"{a_}.txt").is_file()]
    if not getattr(a, "quiet", False):
        print(f"{len(shas) - len(bad)}/{len(shas)} rendered from the current records")
    return 0 if shas and not bad else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("regress")
    g.add_argument("--records", default=str(STORED_PRE_RECORDS)); g.add_argument("--csv", default=str(STORED_PRE))
    g.add_argument("--pool", default=str(C.STORED_POOL)); g.add_argument("--allow-diff", type=int, default=None)
    r = sp.add_parser("render")
    r.add_argument("--records", default=str(C.RECORDS_FIXED)); r.add_argument("--out", default=str(C.out_dir(STEM)))
    r.add_argument("--pool", default=str(C.POOL))
    d = sp.add_parser("done"); d.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    return {"regress": cmd_regress, "render": cmd_render, "done": cmd_done}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
