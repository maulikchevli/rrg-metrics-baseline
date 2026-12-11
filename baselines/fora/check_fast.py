#!/usr/bin/env python3
"""Gate before the fast dual-mode launch. It re-runs the smoke studies through run_fora_fast.py and checks:

measurements off vs the smoke run (run_fora.py, one process) on the same studies
  - FORA's 1,028 probabilities: max |difference| <= 0.05, and the plan (confident + possible findings) nearly the same
    (Jaccard >= 0.8);
  - the CADS-derived aorta voxel count within 1%.
  This catches wrong masks or a mixed-up setting; it does not demand bit-identity. GPU kernels picked by timing
  (cuDNN benchmark in nnU-Net) can move a few edge voxels. Exact matches are counted and reported.
measurements on
  - a report (Findings: opener, >= 200 characters) and a measurement output for every study;
  - lesion calipers or CADS anatomy measurements in at least one study, and the study measurement line reaching the
    writer. Anatomy records exist only when a planned finding needs one, so they are not required per study;
  - no OOM token cap.
Writer speed: ms per generated token, fast run vs smoke (the vectorised ban check).

    python check_fast.py OUT.json  SMOKE_RESULTS  OFF_RESULTS  ON_RESULTS  [SMOKE_RESULTS OFF_RESULTS ON_RESULTS ...]
Each triple is one cohort. Prints no report text (in-house).
"""
import json
import sys
from pathlib import Path


def load(d):
    return {p.stem: json.loads(p.read_text()) for p in Path(d).glob("*.json")}


def main():
    out = Path(sys.argv[1])
    args = sys.argv[2:]
    rows, problems = [], []
    for i in range(0, len(args), 3):
        smoke, off, on = (load(x) for x in args[i:i + 3])
        for sid in sorted(set(smoke) | set(off) | set(on)):
            s, f, n = smoke.get(sid), off.get(sid), on.get(sid)
            r = dict(study=sid)
            if f is None or n is None:
                problems.append(f"{sid}: missing fast result (off {f is not None}, on {n is not None})")
                rows.append(r)
                continue
            if s is not None:
                ps = [x["probability"] for x in s["findings"]]
                pf = [x["probability"] for x in f["findings"]]
                r["max_dp"] = max(abs(a - b) for a, b in zip(ps, pf))
                A = set(s["plan"]["confident"]) | set(s["plan"]["possible"])
                B = set(f["plan"]["confident"]) | set(f["plan"]["possible"])
                r["plan_jaccard"] = len(A & B) / max(len(A | B), 1)
                av = [x["aorta_voxels"] for x in s["orientation"]["series"]]
                bv = [x["aorta_voxels"] for x in f["orientation"]["series"]]
                r["aorta_voxels_rel"] = max(abs(a - b) / max(a, 1) for a, b in zip(av, bv)) if av else 0.0
                r["probs_identical"] = ps == pf
                r["off_text_identical"] = s["report"]["text"] == f["report"]["text"]
                if r["max_dp"] > 0.05:
                    problems.append(f"{sid}: probabilities differ from the smoke run (max {r['max_dp']:.3f})")
                if r["plan_jaccard"] < 0.8:
                    problems.append(f"{sid}: plan differs from the smoke run (Jaccard {r['plan_jaccard']:.2f})")
                if r["aorta_voxels_rel"] > 0.01:
                    problems.append(f"{sid}: CADS aorta voxels differ by {100 * r['aorta_voxels_rel']:.1f}%")
                r["smoke_ms_per_token"] = round(1000 * s["seconds_b"] / max(s["report"]["new_tokens"], 1))
            r["off_ms_per_token"] = round(1000 * f["seconds_b"] / max(f["report"]["new_tokens"], 1))
            r["on_ms_per_token"] = round(1000 * n["seconds_b"] / max(n["report"]["new_tokens"], 1))
            t = n["report"]["text"]
            mo = n.get("measurements_output") or {}
            r["on_anatomy_records"] = len(mo.get("records", []))
            r["on_lesions"] = len(mo.get("lesions", []))
            r["on_study_line_chars"] = len(n["report"].get("study_measurements") or "")
            r["on_token_cap"] = n["report"]["token_cap"]
            if not (t.startswith("Findings:") and len(t) >= 200):
                problems.append(f"{sid}: measurements-on report missing or short")
            if n.get("measurements_output") is None:      # anatomy records exist only when a planned finding needs one
                problems.append(f"{sid}: the measurements-on run produced no measurement output")
            if n["report"]["token_cap"]:
                problems.append(f"{sid}: measurements-on writer needed the OOM token cap")
            if f.get("measurements") != "off" or n.get("measurements") != "on":
                problems.append(f"{sid}: result files carry the wrong setting")
            rows.append(r)
    if not any(r.get("on_study_line_chars") for r in rows):
        problems.append("no study reached the writer with a measurement line")
    if not any(r.get("on_lesions") or r.get("on_anatomy_records") for r in rows):
        problems.append("no lesion caliper or CADS anatomy measurement in any study")
    verdict = dict(passed=not problems, problems=problems, rows=rows)
    out.write_text(json.dumps(verdict, indent=1))
    for r in rows:
        print("  " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    print("FAST CHECK " + ("PASSED" if not problems else "FAILED:\n  " + "\n  ".join(problems)))
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
