#!/usr/bin/env python3
"""Patient-level CIs for the parts of the *_devprobe rows that the scorers stored with study-level CIs.

Already patient-level (paper_metrics results.json, scored 2026-12-07/08 with common.boot_weights): findings
(truncated), CRG (truncated), side / lobe / segment, linked sizes, Bin, size breakdown. Computed here, with the
paper's own functions (B = 1000, seed 20261007, patients drawn with replacement):
  ct_ctfb   CT-RATE CT-FineBench micro with the per-system null and gain (inhouse_rerun/scoring/tools.c3_entry,
            as rebootstrap.py do_c3 for ClinFusion-8B / FORA)
  ih_ctfb   in-house CT-FineBench micro (rebootstrap.ctfb_micro_macro flavor 'inhouse')
  ct_chunk  CT-RATE chunk-union labels of the two writers (A2.run_system on per_scan_chunk, as the lead table):
            macro-F1 and CRG with own chance and gain
check: the same chunk-union path on the stored writers (sym_prompt_2b_ofix, sym_lora2b_clf_n22914_ofix) must give
t2's values. -> text_route/dev_split_probes/patient_level.json

    OMP_NUM_THREADS=1 PYTHONPATH=<repo> python3 patient_level_devprobe.py
"""
import importlib.util
import json
import sys
from pathlib import Path

R = Path("/workspace/code"); EB = R / "runs/external_baselines"; SC = EB / "ci/scores"
SCK = R / "evaluation/story_checks"
sys.path[:0] = [str(SCK), str(SCK / "A2_label_floors"), str(R / "evaluation/patient_level")]
import common as C  # noqa: E402
import run_a2 as A2  # noqa: E402
import rebootstrap as RB  # noqa: E402

spec = importlib.util.spec_from_file_location("im_tools", R / "baselines/inhouse_rerun/scoring/tools.py")
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)

CT = ["sym_raw_devprobe", "sym_prompt_2b_devprobe", "sym_lora2b_clf_n22914_devprobe"]
CT_CHUNK = ["sym_prompt_2b_devprobe", "sym_lora2b_clf_n22914_devprobe"]
IH = ["symbolic_raw_devprobe", "symbolic_prompt_devprobe", "symbolic_ctrate_noft_devprobe", "symbolic_lora_trainprobe"]
CTRL = EB / "ci/ctfb_null_fix1012/per_scan/control__chance_ctfb.json"


def a2(key):
    _, st, yp, yt = C.labels("ctrate", key)
    r = A2.run_system(yp, yt, st)
    return {k: r[k] for k in ("macro_f1", "crg") if k in r}, len(st)


def main():
    out = {"_meta": {"bootstrap": "patient level, common.boot_weights (B 1000, seed 20261007)"}, "ct_ctfb": {}, "ih_ctfb": {},
           "ct_chunk": {}, "check_stored_chunk": {}}
    for s in CT:
        d = EB / f"ci/ctfb_missing_{s}/per_scan"
        out["ct_ctfb"][s] = T.c3_entry(d / f"{s}_ctfb.json", d / f"{s}__null_ctfb.json", CTRL)
    for s in IH:
        p = SC / f"inhouse_missing_{s}/per_scan/inhouse_{s}_inhouse_ctfb.json"
        if p.exists():
            out["ih_ctfb"][s] = RB.ctfb_micro_macro(json.loads(p.read_text())["per_study"], "inhouse")
    for s in CT_CHUNK:
        C.CT_LABEL_FILES[f"chunk_{s}"] = SC / f"ci_ctrate_missing_{s}/per_scan_chunk/{s}_radbert.json"
        out["ct_chunk"][s], n = a2(f"chunk_{s}")
    for s in ("sym_prompt_2b_ofix", "sym_lora2b_clf_n22914_ofix"):
        out["check_stored_chunk"][s], _ = a2(s)
    (Path(__file__).resolve().parent / "patient_level.json").write_text(json.dumps(out, indent=1, default=float))
    f = lambda d, m=1: f"{d['score'] * m:.1f} [{d['score_ci'][0] * m:.1f}, {d['score_ci'][1] * m:.1f}] gain {d['net_norm'] * (100 if m == 100 else 1):.1f}"
    for s, e in out["ct_ctfb"].items():
        print(f"CT-FB  {s:34s} {f(e)}")
    for s, e in out["ih_ctfb"].items():
        m = e["micro"]; print(f"CT-FB  {s:34s} {m['point']:.1f} [{m['ci_lo']:.1f}, {m['ci_hi']:.1f}]  ({m['n_patients']} patients)")
    for blk in ("ct_chunk", "check_stored_chunk"):
        for s, e in out[blk].items():
            print(f"{blk:18s} {s:34s} macro {f(e['macro_f1'], 100)}   crg {f(e['crg'], 100) if 'crg' in e else '-'}")


if __name__ == "__main__":
    main()
