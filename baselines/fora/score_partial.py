#!/usr/bin/env python3
"""Location and size metrics of FORA (measurements on and off) against selected systems, on the studies FORA has
finished so far. Uses the paper's own scorers (evaluation/story_checks):
  - location: loc_extract.extract + score_loc.study_counts -> side / lobe / segment F1 (finding-aware);
  - sizes: size_extract + run_b1.study_vec -> lesion-linked size P/R/F1 @2 mm, nodule size bin, sizes written.
Study bootstrap (B=1000, seed 20261007) for 95% CIs and the paired difference to FORA (measurements on).
Labels (CT-RATE RadBERT-18 / in-house RATE-87 judge) are not computed here.

Prints numbers only (no report text), so it can be run on the in-house cohort:
    .venv/bin/python baselines/fora/score_partial.py --ds inhouse        (in-house; run from your own shell)
    .venv/bin/python baselines/fora/score_partial.py --ds ctrate
Writes runs/external_baselines/fora_launch/scores_partial_<ds>.{json,md}.
"""
import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
STORY = REPO / "evaluation/story_checks"
sys.path[:0] = [str(STORY), str(STORY / "B1_linked_sizes"), str(REPO)]
import common as C  # noqa: E402
import run_b1 as B1  # noqa: E402
from loc_extract import extract  # noqa: E402
from score_loc import study_counts  # noqa: E402

LOCM = {"side F1": "aware_side", "lobe F1": "aware_lobe", "seg F1": "aware_seg"}
SYSTEMS = {
    "inhouse": [("inhouse_nvreason", "NV-Reason-CT"), ("inhouse_ker_vljepa", "Ker-VLJEPA-3B"),
            ("symbolic_ctrate_noft_full_ofix", "Symbolic lora (CT-RATE LoRA, no-FT)"), ("inhouse_lesion_noft", "E2E VLM (lesion v3, no-FT)")],
    "ctrate": [("nvreason_ct", "NV-Reason-CT"), ("ker_vljepa_3b", "Ker-VLJEPA-3B"),
               ("sym_lora2b_clf_n22914_ofix", "Symbolic lora2b"), ("medarc_lesion_v3", "E2E VLM (lesion v3)")],
}
FORA_DIR = {"inhouse": "inhouse", "ctrate": "ctrate"}


def f1(c):
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100 * 2 * c[..., 0] / (2 * c[..., 0] + c[..., 1] + c[..., 2])


def fora_reports(d):
    out = {}
    for p in sorted(glob.glob(str(d / "parts" / "*.csv"))):
        for r in csv.DictReader(open(p, newline="")):
            out[C.study_key(r["VolumeName"])] = r["generated_report"] or ""
    return out


def size_metrics(s):
    m = B1.metrics(B1.pooled(s)["lesion"])
    n = B1.metrics(B1.pooled(s)["NOD"])
    return {"size P@2": m["P2"], "size R@2": m["R2"], "size F1@2": m["F2"], "nod. bin": n["bin"],
            "sizes written": m["emitted"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", choices=["inhouse", "ctrate"], default="inhouse")
    a = ap.parse_args()
    eb = REPO / "runs/external_baselines"
    ref, sy = C.reports(a.ds)
    systems = {"FORA (meas. on)": fora_reports(eb / FORA_DIR[a.ds] / "fora_meas"),
               "FORA (meas. off)": fora_reports(eb / FORA_DIR[a.ds] / "fora")}
    for k, d in SYSTEMS[a.ds]:
        systems[d] = sy[k]
    on, off = systems["FORA (meas. on)"], systems["FORA (meas. off)"]
    keys = sorted(s for s in on if s in off and s in ref and all(s in r for r in systems.values()))
    print(f"{a.ds}: {len(on)} FORA studies with measurements on, {len(off)} off; {len(keys)} scored "
          f"(both settings, a reference and a report from every compared system)")
    if not keys:
        sys.exit("nothing to score yet")
    gold = [extract(ref[s]) for s in keys]
    refsz = [B1._extract(ref[s]) for s in keys]
    W = C.boot_weights(keys)                              # patient level
    res, boots = {}, {}
    for name, rep in systems.items():
        preds = [extract(rep.get(s, "")) for s in keys]
        lc = np.stack([[study_counts(g, p)[k] for k in LOCM.values()] for g, p in zip(gold, preds)]).astype(float)
        so = np.stack([B1.study_vec(B1._extract(rep.get(s, "")), r) for s, r in zip(keys, refsz)])
        res[name] = {**{k: float(v) for k, v in zip(LOCM, f1(lc.sum(0)))},
                     **{k: float(v) for k, v in size_metrics(so.sum(0)).items()}}
        bl = f1(np.einsum("bn,nmk->bmk", W, lc))
        boots[name] = {**{k: bl[:, i] for i, k in enumerate(LOCM)}, **size_metrics(np.einsum("bn,ncf->bcf", W, so))}
    names, cols = list(systems), list(res["FORA (meas. on)"])
    lines = [f"{a.ds}: {len(keys)} studies", "", "| metric | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    sig = []
    for c in cols:
        cells = []
        for n in names:
            v = res[n][c]
            if c == "sizes written":
                cells.append(f"{v:.0f}")
                continue
            lo, hi = C.ci(boots[n][c])
            cells.append("–" if v != v else f"{v:.1f} [{lo:.1f}, {hi:.1f}]")
            if n != "FORA (meas. on)" and v == v and res["FORA (meas. on)"][c] == res["FORA (meas. on)"][c]:
                dlo, dhi = C.ci(boots["FORA (meas. on)"][c] - boots[n][c])
                if dlo > 0 or dhi < 0:
                    sig.append(f"{c}: FORA on − {n} = {res['FORA (meas. on)'][c] - v:+.1f} [{dlo:+.1f}, {dhi:+.1f}]")
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    lines += ["", "paired differences whose 95% CI excludes 0:"] + ["  " + x for x in sig]
    text = "\n".join(lines)
    print(text)
    out = eb / "fora_launch" / f"scores_partial_{a.ds}"
    out.with_suffix(".md").write_text(text + "\n")
    out.with_suffix(".json").write_text(json.dumps(dict(ds=a.ds, n=len(keys), scores=res, significant=sig), indent=1))
    print(f"\nwritten: {out}.md / .json")


if __name__ == "__main__":
    main()
