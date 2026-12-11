"""CI width ratio (patient-level / study-level) per cohort over every re-computed result file vs its study-level
original (backup or untouched original). Intervals with zero old width are skipped; only intervals that the
patient-level run recomputed count (identical old/new intervals of still-pending in-house families are excluded and
counted separately).

    python3 widening.py   -> widening.json + printout
"""
import json
from pathlib import Path

import numpy as np

import compare_points as CP

REPO = Path("/workspace/code")
BK = REPO / "combine_out/ci/_backup_studylevel_20261202"
PL = REPO / "evaluation/patient_level"
SCK = "evaluation/story_checks"
EB = REPO / "runs/external_baselines"


def files():
    for rel in ("A2_label_floors/a2_label_floors.json", "A3_system_floors/a3_loc.json", "A3_system_floors/a3_meas.json",
                "B1_linked_sizes/b1_linked_sizes.json", "A1_collapse/a1_collapse.json", "C3_ctfb_null/c3_ctfb_null.json",
                "A6_paired/a6_paired.json", "C1_template_noclf/c1_template_noclf.json", "B2_injected/b2_injected.json"):
        yield f"story:{rel}", BK / SCK / rel, REPO / SCK / rel, None
    for rel in ("spread.json", "size_breakdown.json"):
        yield f"paper:{rel}", BK / "combine_out/paper/data" / rel, REPO / "combine_out/paper/data" / rel, None
    for d in sorted((EB / "inhouse_rerun/paper_metrics_patient").glob("*_*")):
        yield f"paper_metrics:{d.name}", EB / "inhouse_rerun/paper_metrics" / d.name / "results.json", d / "results.json", \
            "ctrate" if d.name.startswith("ct_") else "inhouse"
    for p in sorted((PL / "ctfb").rglob("*.json")):
        rel = p.relative_to(PL / "ctfb")
        orig = Path("/workspace/code") / rel.relative_to("_src") if rel.parts[0] == "_src" else REPO / rel
        yield f"ctfb:{rel}", orig, p, "inhouse" if p.name.startswith("inhouse_") or "inhouse_missing" in str(rel) else "ctrate"
    yield "loc_ci", EB / "ci/scores/loc/bootstrap/loc_ci.json", PL / "loc/loc_ci.json", None
    yield "paired_zfix", EB / "inhouse_rerun/zfix2_paired/a6_paired_inhouse_zfix.json", PL / "paired_zfix/a6_paired_inhouse_zfix.json", "inhouse"
    yield "paired_mirror", EB / "inhouse_rerun/zfix2_mirror/paired/misalign_paired.json", PL / "paired_mirror/misalign_paired.json", "inhouse"
    yield "nv_ct", REPO / "runs/nvreason_ct_paper_metrics/results.json", PL / "nv_encoder/ct/results.json", "ctrate"
    yield "nv_ct_ctfb", REPO / "runs/nvreason_ct_paper_metrics/ctfb_results.json", PL / "nv_encoder/ct/ctfb_results.json", "ctrate"
    yield "nv_ih", EB / "inhouse_rerun/zfix3_nv/compare/compare.json", PL / "nv_encoder/ih/compare.json", "inhouse"


def intervals(J):
    out = {}
    for p, v in CP.walk(J):
        if CP.is_ci(p) and isinstance(p[-1], int) and p[-1] in (0, 1):
            out.setdefault(p[:-1], [None, None])[p[-1]] = v
        elif p and p[-1] in ("ci_lo", "lo", "slo"):
            out.setdefault(p[:-1] + ({"lo": "hi", "ci_lo": "ci_hi", "slo": "shi"}[p[-1]],), [None, None])[0] = v
        elif p and p[-1] in ("ci_hi", "hi", "shi"):
            out.setdefault(p, [None, None])[1] = v
    return out


def cohort(path, default):
    s = [x for x in path if isinstance(x, str)]
    if "ctrate" in s:
        return "ctrate"
    if "inhouse" in s or any(x.startswith("inhouse_") for x in s):
        return "inhouse"
    return default


def main():
    R = {"ctrate": [], "inhouse": []}
    same = {"ctrate": 0, "inhouse": 0}
    for name, old, new, default in files():
        if not (old.exists() and new.exists()):
            continue
        io, inew = intervals(json.loads(old.read_text())), intervals(json.loads(new.read_text()))
        for k, (lo, hi) in io.items():
            if k not in inew or None in (lo, hi) or None in inew[k] or not hi - lo > 1e-9:
                continue
            c = cohort(k, default or ("ctrate" if name.startswith(("story", "paper:")) else None))
            if c not in R:
                continue
            nlo, nhi = inew[k]
            if abs(nlo - lo) < 1e-12 and abs(nhi - hi) < 1e-12:
                same[c] += 1
                continue
            R[c].append(((nhi - nlo) / (hi - lo), name, ".".join(map(str, k))))
    out = {}
    for c, v in R.items():
        r = np.array([x[0] for x in v])
        mx = max(v)
        out[c] = {"n_intervals": len(v), "median": float(np.median(r)), "p10": float(np.percentile(r, 10)),
                  "p90": float(np.percentile(r, 90)), "max": float(mx[0]), "max_at": f"{mx[1]}: {mx[2]}",
                  "share_wider": float((r > 1).mean()), "unchanged_intervals_skipped": same[c]}
        print(c, json.dumps(out[c]))
    (PL / "widening.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
