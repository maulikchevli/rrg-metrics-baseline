"""A6 paired patient-level bootstrap differences (common.boot_weights: the same patient draws for both systems) (B=1000, seed 20261007) from existing per-study outputs, CT-RATE.

  1. mask pooling (MedARC lesion v3) - Perceiver: lobe F1, lobe F1|det, segment F1, side F1, CT-FineBench micro
  2. text-route LoRA (lora2b +clf full SFT, _ofix) - lesion v3: macro-F1, side/lobe/segment F1, measurement recall, NET
  3. template (raw, _ofix) - each published system: macro-F1, CRG

    PYTHONPATH=<repo> .venv/bin/python run_a6.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "A3_system_floors"))
sys.path.insert(0, str(HERE.parent / "A2_label_floors"))
import common as C  # noqa: E402

LOCPS = C.SCORES / "loc/per_scan"
LOCM = {"side F1": "aware_side", "lobe F1": "aware_lobe", "segment F1": "aware_seg", "lobe F1|det": "det_lobe"}
CTFB = {"medarc_lesion_v3": C.SRC_PS / "medarc_lesion_v3_ctfb.json", "perceiver": C.SRC_PS / "perceiver_ctfb.json"}


def summarize(name, a_b, diff_b, pa, pb):
    lo, hi = C.ci(diff_b)
    return {"metric": name, "a": float(pa), "b": float(pb), "diff": float(pa - pb), "ci": [lo, hi],
            "excludes_zero": bool(lo > 0 or hi < 0)}


def loc_pair(a, b):
    ra = {r["study"]: r for r in json.loads((LOCPS / f"ctrate_{a}.json").read_text())["records"]}
    rb = {r["study"]: r for r in json.loads((LOCPS / f"ctrate_{b}.json").read_text())["records"]}
    st = sorted(set(ra) & set(rb))
    W = C.boot_weights(st)
    out = []
    for name, k in LOCM.items():
        A = np.array([ra[s][k] for s in st], float); Bm = np.array([rb[s][k] for s in st], float)
        f = lambda c: 100 * 2 * c[..., 0] / (2 * c[..., 0] + c[..., 1] + c[..., 2])  # noqa: E731
        out.append(summarize(name, None, f(C.bsum(W, A)) - f(C.bsum(W, Bm)), f(A.sum(0)), f(Bm.sum(0))))
    return out


def ctfb_pair(a, b):
    pa = json.loads(CTFB[a].read_text())["per_study"]; pb = json.loads(CTFB[b].read_text())["per_study"]
    st = sorted(s for s in set(pa) & set(pb) if pa[s] and pb[s])
    sa = np.array([sum(pa[s]) for s in st]); na = np.array([len(pa[s]) for s in st])
    sb = np.array([sum(pb[s]) for s in st]); nb = np.array([len(pb[s]) for s in st])
    W = C.boot_weights(st)
    d = 100 * C.bsum(W, sa) / C.bsum(W, na) - 100 * C.bsum(W, sb) / C.bsum(W, nb)
    r = summarize("CT-FineBench micro", None, d, 100 * sa.sum() / na.sum(), 100 * sb.sum() / nb.sum())
    r["n_common_studies"] = len(st)
    return r


def ctfb_attr_pair(a, b, attr="Location"):
    pa = json.loads(CTFB[a].read_text())["per_study_by_attr"]; pb = json.loads(CTFB[b].read_text())["per_study_by_attr"]
    st = sorted(s for s in set(pa) & set(pb) if pa[s].get(attr) and pb[s].get(attr))
    sa, na = np.array([sum(pa[s][attr]) for s in st]), np.array([len(pa[s][attr]) for s in st])
    sb, nb = np.array([sum(pb[s][attr]) for s in st]), np.array([len(pb[s][attr]) for s in st])
    W = C.boot_weights(st)
    d = 100 * C.bsum(W, sa) / C.bsum(W, na) - 100 * C.bsum(W, sb) / C.bsum(W, nb)
    r = summarize(f"CT-FineBench {attr}", None, d, 100 * sa.sum() / na.sum(), 100 * sb.sum() / nb.sum())
    r["n_common_studies"] = len(st)
    return r


def label_pair(a, b, metrics=("macro_f1",)):
    from run_a2 import boot, score
    la, lb = C.labels("ctrate", a), C.labels("ctrate", b)
    common = sorted(set(la[1]) & set(lb[1]))
    ia = [la[1].index(s) for s in common]; ib = [lb[1].index(s) for s in common]
    ypa, yta, ypb, ytb = la[2][ia], la[3][ia], lb[2][ib], lb[3][ib]
    assert (yta == ytb).all()
    W = C.boot_weights(common)
    ba, bb = boot(ypa, yta, W), boot(ypb, ytb, W)
    sa, sb = score(ypa, yta), score(ypb, ytb)
    out = []
    for m in metrics:
        s = 1 if m == "crg" else 100
        r = summarize({"macro_f1": "macro-F1", "crg": "CRG"}[m], None, s * (ba[m] - bb[m]), s * sa[m], s * sb[m])
        r["n_common_studies"] = len(common)
        out.append(r)
    return out


def meas_pair(a, b):
    import a3_meas as A3
    ka, ha, ga, hna, gna, _, _ = A3.ct_arrays(a)
    kb, hb, gb, hnb, gnb, _, _ = A3.ct_arrays(b)
    assert ka == kb
    W = C.boot_weights(ka)
    S = lambda x: C.bsum(W, x)  # noqa: E731
    ra, rb = 100 * S(ha) / S(ga), 100 * S(hb) / S(gb)
    na, nb = 100 * S(hna) / S(gna), 100 * S(hnb) / S(gnb)
    pa, pb = 100 * ha.sum() / ga.sum(), 100 * hb.sum() / gb.sum()
    pna, pnb = 100 * hna.sum() / gna.sum(), 100 * hnb.sum() / gnb.sum()
    return [summarize("measurement recall", None, ra - rb, pa, pb),
            summarize("measurement NET", None, (ra - na) - (rb - nb), pa - pna, pb - pnb)]


def main():
    res = {}
    v3, perc, lora, tmpl = "medarc_lesion_v3", "perceiver", "sym_lora2b_clf_n22914_ofix", "sym_raw_ofix"
    res["mask_pool_minus_perceiver"] = loc_pair(v3, perc) + [ctfb_pair(v3, perc), ctfb_attr_pair(v3, perc)]
    res["lora_minus_lesion_v3"] = (label_pair(lora, v3) + [x for x in loc_pair(lora, v3) if x["metric"] != "lobe F1|det"]
                                   + meas_pair(lora, v3))
    res["template_minus_published"] = {k: label_pair(tmpl, k, ("macro_f1", "crg"))
                                       for k, _, g in C.systems("ctrate", ("baseline",))}
    (HERE / "a6_paired.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k)
        rows = v if isinstance(v, list) else [dict(r, metric=f"{s}: {r['metric']}") for s, rr in v.items() for r in rr]
        for r in rows:
            print(f"   {r['metric']:32s} {r['a']:7.3f} - {r['b']:7.3f} = {r['diff']:+7.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]"
                  f"{'' if r['excludes_zero'] else '   (CI includes 0)'}")
    frame(res)


def frame(res):
    def line(label, r, nd=1):
        return " & ".join([label, f"{r['a']:.{nd}f}", f"{r['b']:.{nd}f}", C.cell(r["diff"], *r["ci"], nd=nd)]) + r" \\"
    rows = [("group", r"MedARC lesion v3 (mask pooling) $-$ Perceiver")]
    rows += [line(r["metric"].replace("|", r"$|$"), r) for r in res["mask_pool_minus_perceiver"]]
    rows += [("group", r"Text-route LoRA (lora2b $+$clf, full SFT) $-$ lesion v3")]
    rows += [line(r["metric"], r) for r in res["lora_minus_lesion_v3"]]
    rows += [("group", r"Template (raw) $-$ published system: macro-F1 / CRG")]
    for k, rr in res["template_minus_published"].items():
        m, c = rr
        rows.append(" & ".join([C.display("ctrate", k) + (" (conc.)" if k in C.CONCURRENT else ""),
                                f"{m['a']:.1f} / {c['a']:.3f}", f"{m['b']:.1f} / {c['b']:.3f}",
                                C.cell(m["diff"], *m["ci"]) + " / " + C.cell(c["diff"], *c["ci"], nd=3)]) + r" \\")
    note = (r"Paired patient-level bootstrap ($B{=}1000$, seed 20261007) on the studies both systems cover; [95\% CI]. "
            r"Localization from the loc per-study counts (ci/scores/loc/per\_scan), CT-FineBench micro from the cached "
            r"judge per-study scores (studies with questions in both), macro-F1/CRG from the per-study RadBERT-18 labels "
            r"(LoRA: chunk-union as in the lead table), measurement recall/NET from the A3 per-study permutation null ($K{=}500$).")
    tex = C.frame(r"A6 --- paired differences for the headline comparisons (CT-RATE)", ["comparison / metric", "A", "B",
                                                                                        r"A$-$B [95\% CI]"], rows, note,
                  height="7.4cm")
    C.write_frame("A6_paired", tex)


if __name__ == "__main__":
    main()
