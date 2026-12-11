"""A6 in-house: claim 4 on the second cohort with the re-run (correctly oriented) image arms (*_imgfix).

Mask pooling (Lesion v3, Anatomical) minus Global (Perceiver), no-FT and FT: side / lobe / segment F1 and lobe F1 given
detection (unchanged loc scorer, split-form-fixed extractor, computed here from the *_imgfix reports) and CTFB-mic
(the re-run's cached per-study judge scores). Paired patient-level bootstrap (B=1000, seed 20261007; common.boot_weights,
the same patient draws for both arms) on common studies. Reads the in-house report texts.

    python3 run_a6_inhouse.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402
from loc_extract import extract  # noqa: E402
from score_loc import study_counts  # noqa: E402

assert C.USE_IMGFIX, "the re-run image arms are not complete yet"
LOCM = {"side F1": "aware_side", "lobe F1": "aware_lobe", "segment F1": "aware_seg", "lobe F1|det": "det_lobe"}
PAIRS = [(a, b) for a, b in (("inhouse_lesion_noft", "inhouse_global_noft"), ("inhouse_lesion_ft", "inhouse_global_ft"),
                             ("inhouse_anat_noft", "inhouse_global_noft"), ("inhouse_anat_ft", "inhouse_global_ft"))
         if a in C.IMGFIX and b in C.IMGFIX]          # FT pairs only once the 12-epoch FT re-run is final


def f1(c):
    return 100 * 2 * c[..., 0] / (2 * c[..., 0] + c[..., 1] + c[..., 2])


def main():
    ref, sy = C.reports("inhouse")
    keys = sorted(ref)
    gold = {s: extract(ref[s]) for s in keys}
    loc = {}
    for k in {x for p in PAIRS for x in p}:
        loc[k] = np.array([[study_counts(gold[s], extract(sy[k].get(s, "")))[m] for m in LOCM.values()] for s in keys], float)
    idx = C.boot_weights(keys)
    res = {}
    for a, b in PAIRS:
        out = []
        A, B_ = loc[a], loc[b]
        for i, name in enumerate(LOCM):
            pa, pb = f1(A[:, i].sum(0)), f1(B_[:, i].sum(0))
            d = f1(C.bsum(idx, A[:, i])) - f1(C.bsum(idx, B_[:, i]))
            lo, hi = C.ci(d)
            out.append({"metric": name, "a": float(pa), "b": float(pb), "diff": float(pa - pb), "ci": [lo, hi]})
        fa = json.loads((C.IMGFIX_CI / C.IMGFIX[a] / f"per_scan/inhouse_{C.IMGFIX[a]}_inhouse_ctfb.json").read_text())["per_study"]
        fb = json.loads((C.IMGFIX_CI / C.IMGFIX[b] / f"per_scan/inhouse_{C.IMGFIX[b]}_inhouse_ctfb.json").read_text())["per_study"]
        st = sorted(s for s in set(fa) & set(fb) if fa[s] and fb[s])
        sa, na = np.array([sum(fa[s]) for s in st]), np.array([len(fa[s]) for s in st])
        sb, nb = np.array([sum(fb[s]) for s in st]), np.array([len(fb[s]) for s in st])
        ix = C.boot_weights(st)
        d = 100 * C.bsum(ix, sa) / C.bsum(ix, na) - 100 * C.bsum(ix, sb) / C.bsum(ix, nb)
        out.append({"metric": "CTFB-mic", "a": float(100 * sa.sum() / na.sum()), "b": float(100 * sb.sum() / nb.sum()),
                    "diff": float(100 * sa.sum() / na.sum() - 100 * sb.sum() / nb.sum()), "ci": list(C.ci(d)),
                    "n_common_studies": len(st)})
        ga = json.loads((C.IMGFIX_CI / C.IMGFIX[a] / f"per_scan/inhouse_{C.IMGFIX[a]}_inhouse_ctfb.json").read_text())["per_study_by_attr"]
        gb = json.loads((C.IMGFIX_CI / C.IMGFIX[b] / f"per_scan/inhouse_{C.IMGFIX[b]}_inhouse_ctfb.json").read_text())["per_study_by_attr"]
        st = sorted(s for s in set(ga) & set(gb) if ga[s].get("Location") and gb[s].get("Location"))
        sa, na = np.array([sum(ga[s]["Location"]) for s in st]), np.array([len(ga[s]["Location"]) for s in st])
        sb, nb = np.array([sum(gb[s]["Location"]) for s in st]), np.array([len(gb[s]["Location"]) for s in st])
        ix = C.boot_weights(st)
        d = 100 * C.bsum(ix, sa) / C.bsum(ix, na) - 100 * C.bsum(ix, sb) / C.bsum(ix, nb)
        out.append({"metric": "CTFB Location", "a": float(100 * sa.sum() / na.sum()), "b": float(100 * sb.sum() / nb.sum()),
                    "diff": float(100 * sa.sum() / na.sum() - 100 * sb.sum() / nb.sum()), "ci": list(C.ci(d)),
                    "n_common_studies": len(st)})
        res[f"{a}-{b}"] = out
        print(f"{C.display('inhouse', a)} - {C.display('inhouse', b)}")
        for r in out:
            print(f"   {r['metric']:12s} {r['a']:5.1f} - {r['b']:5.1f} = {r['diff']:+5.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]")
    # misalignment control: the original runs had CT tokens mirrored against the masks
    import score_loc as SL
    pre = {n: p for n, _, _, p in SL.inhouse_arms()}
    lobe = lambda texts: np.array([study_counts(gold[s], extract(texts.get(s, "")))["aware_lobe"] for s in keys], float)  # noqa: E731
    lp, gp = lobe(pre["inhouse_lesion_noft"]), lobe(pre["inhouse_global_noft"])
    la, ga_ = loc["inhouse_lesion_noft"][:, 1], loc["inhouse_global_noft"][:, 1]
    mc = []
    for name, A, B_ in (("lesion v3 - Global, mirrored tokens (original runs)", lp, gp),
                        ("lesion v3 - Global, aligned tokens (re-run)", la, ga_),
                        ("Global aligned - mirrored (pooling-free control)", ga_, gp),
                        ("lesion v3 aligned - mirrored", la, lp)):
        pa, pb = f1(A.sum(0)), f1(B_.sum(0))
        lo_, hi_ = C.ci(f1(C.bsum(idx, A)) - f1(C.bsum(idx, B_)))
        mc.append({"metric": f"lobe F1: {name}", "a": float(pa), "b": float(pb), "diff": float(pa - pb), "ci": [lo_, hi_]})
        print(f"   {name:52s} {pa:5.1f} - {pb:5.1f} = {pa - pb:+5.1f} [{lo_:+.1f}, {hi_:+.1f}]")
    res["misalignment_control"] = mc
    (HERE / "a6_paired_inhouse.json").write_text(json.dumps(res, indent=1))
    rows = []
    for (a, b) in PAIRS:
        rows.append(("group", f"{C.display('inhouse', a)} $-$ {C.display('inhouse', b)}"))
        for r in res[f"{a}-{b}"]:
            rows.append(" & ".join([r["metric"].replace("|", r"$|$"), f"{r['a']:.1f}", f"{r['b']:.1f}",
                                    C.cell(r["diff"], *r["ci"])]) + r" \\")
    rows.append(("group", "Misalignment control (no-FT): tokens mirrored against the masks vs.\\ aligned"))
    for r in res["misalignment_control"]:
        rows.append(" & ".join([r["metric"].replace("lobe F1: ", ""), f"{r['a']:.1f}", f"{r['b']:.1f}",
                                C.cell(r["diff"], *r["ci"])]) + r" \\")
    note = (r"In-house image arms re-run on correctly oriented tokens (runs/imaging\_ofix, *\_imgfix); "
            + ("" if C.FT12_FINAL else r"no-FT only (the FT arms are being retrained). ") +
            r"Localization from the "
            r"loc scorer with the split-form-fixed extractor (E1) on the re-run reports; CTFB-mic from the re-run's cached "
            r"judge scores (studies with questions in both). Paired patient-level bootstrap ($B{=}1000$, seed 20261007); [95\% CI].")
    C.write_frame("A6_paired", C.frame(r"A6 --- mask pooling vs.\ Perceiver on the in-house cohort (re-run image arms)",
                                       ["comparison / metric", "A", "B", r"A$-$B [95\% CI]"], rows, note, height="7.2cm"),
                  "frame2.tex")


if __name__ == "__main__":
    main()
