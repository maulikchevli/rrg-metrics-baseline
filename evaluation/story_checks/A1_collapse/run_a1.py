"""A1 template-collapse diagnostics: template concentration, lexical diversity, rare-vs-common label recall.

    python3 run_a1.py [--datasets ctrate inhouse]       (CPU, ~1 min; reads the report texts)
CIs: patient-level bootstrap (common.boot_weights). A run on a subset of cohorts keeps the other cohort's entries.
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402

WS = re.compile(r"\s+")


def norm(t):
    return WS.sub(" ", (t or "").lower()).strip()


def concentration(texts):
    c = Counter(texts)
    n = len(texts)
    freq = sorted(c.values(), reverse=True)
    cum = np.cumsum(freq)
    return {"unique": len(c) / n, "top1": freq[0] / n, "top5": sum(freq[:5]) / n,
            "t80": int(np.searchsorted(cum, 0.8 * n) + 1)}


def diversity(texts):
    out = {}
    for n in (1, 2):
        c = Counter()
        for t in texts:
            w = t.split()
            c.update(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
        tot = sum(c.values())
        p = np.array(list(c.values()), float) / tot
        out[f"distinct{n}"] = len(c) / tot if tot else float("nan")
        out[f"effV{n}"] = float(2 ** (-(p * np.log2(p)).sum())) if tot else float("nan")
    return out


def rare_common(ds, key, prev_order, k_list):
    """per-label recall; mean over the k rarest / k most common labels (prevalence from the reference labels)."""
    lab = C.labels(ds, key)
    if lab is not None:
        names, studies, yp, yt = lab
        tp, fp, fn = C.prf_counts(yp, yt)
        src = "per-study labels"
    elif key.startswith("img_n"):          # image scaling rows: aggregate per-class counts from the eval metrics
        pc = json.loads(Path(str(C.IMG_SCALE_METRICS).format(key[5:])).read_text())["radbert_ct"]["per_class"]
        names = list(pc)
        tp = np.array([pc[x]["tp"] for x in names]); fn = np.array([pc[x]["fn"] for x in names])
        src = "aggregate per-class counts (eval metrics json)"
        yp = yt = None
    else:
        return None
    rec = {n: (tp[i] / (tp[i] + fn[i]) if tp[i] + fn[i] else float("nan")) for i, n in enumerate(names)}
    out = {"source": src, "per_label_recall": rec}
    for k in k_list:
        rare, common = prev_order[:k], prev_order[-k:]
        r = float(np.nanmean([rec[x] for x in rare])); c = float(np.nanmean([rec[x] for x in common]))
        d = {"rare": r, "common": c, "delta": c - r}
        if yp is not None:                       # patient-level bootstrap of the three numbers
            W = C.boot_weights(studies)
            ri = [names.index(x) for x in rare]; ci_ = [names.index(x) for x in common]
            tpb = C.bsum(W, (yp == 1) & (yt == 1))
            pos = C.bsum(W, yt == 1)
            with np.errstate(invalid="ignore", divide="ignore"):
                rb = tpb / pos
            R, Cm = np.nanmean(rb[:, ri], 1), np.nanmean(rb[:, ci_], 1)
            d.update({"rare_ci": C.ci(R), "common_ci": C.ci(Cm), "delta_ci": C.ci(Cm - R)})
        out[f"k{k}"] = d
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ctrate", "inhouse"], choices=["ctrate", "inhouse"])
    dss = ap.parse_args().datasets
    old = json.loads((HERE / "a1_collapse.json").read_text()) if (HERE / "a1_collapse.json").exists() else {}
    res = {ds: old[ds] for ds in ("ctrate", "inhouse") if ds not in dss and ds in old}
    for ds in dss:
        ref, sy = C.reports(ds)
        keys = sorted(ref)
        # prevalence order from the reference labels (any system's y_true; all share the cohort GT)
        k0 = "medarc_lesion_v3" if ds == "ctrate" else "symbolic_lora_fixed_ofix"
        names, _, _, yt = C.labels(ds, k0)
        prev = yt.mean(0)
        order = [names[i] for i in np.argsort(prev, kind="stable") if prev[i] > 0]
        q = len(order) // 4
        k_list = (5, 4) if ds == "ctrate" else (q,)
        rows = {}
        texts = {"reference": [norm(ref[k]) for k in keys]}
        texts.update({k: [norm(sy[k].get(s, "")) for s in keys] for k, _, _ in C.systems(ds)})
        for k, t in texts.items():
            r = {"display": "reference" if k == "reference" else C.display(ds, k), **concentration(t), **diversity(t),
                 "mean_words": float(np.mean([len(x.split()) for x in t]))}
            if k != "reference":
                rc = rare_common(ds, k, order, k_list)
                if rc:
                    r["rare_common"] = rc
            rows[k] = r
        res[ds] = {"n": len(keys), "label_prevalence_order": order, "k_list": list(k_list), "rows": rows}
        print(f"[{ds}] n={len(keys)}  labels used for rare/common: {len(order)} (k={k_list})")
        for k, r in rows.items():
            rc = r.get("rare_common", {}).get(f"k{k_list[0]}", {})
            print(f"  {k:30s} uniq {r['unique']:.3f} top1 {r['top1']:.3f} top5 {r['top5']:.3f} T80 {r['t80']:5d} "
                  f"d1 {r['distinct1']:.4f} d2 {r['distinct2']:.4f} effV1 {r['effV1']:7.1f} effV2 {r['effV2']:8.1f}"
                  + (f"  rare {rc['rare']:.3f} common {rc['common']:.3f} delta {rc['delta']:.3f}" if rc else ""))
    (HERE / "a1_collapse.json").write_text(json.dumps(res, indent=1))
    frame(res)


def frame(res):
    groups = {"baseline": r"Baselines", "image": "Imaging-token arms (this work)", "symbolic": "Symbolic arms (this work)",
              "img_scale": "Training-size series: image arm (v3 lesion)", "sym_scale": "Training-size series: symbolic LoRA"}
    note = (r"Reports lower-cased, whitespace collapsed. Unique $=$ distinct/all reports; Top-1/Top-5 $=$ share of outputs "
            r"covered by the 1/5 most frequent reports; T80 $=$ distinct reports needed to cover 80\% of outputs. "
            r"Dist-2 $=$ distinct/total bigrams; effV$_2$ $=2^{H_2}$ (corpus bigram entropy, bits). Rare/common R $=$ mean "
            r"per-label recall over the @K@ rarest/most common labels by reference prevalence; $\Delta=$ common$-$rare "
            r"[95\% CI, patient bootstrap $B{=}1000$; none for rows without per-study labels]. @EXTRA@")
    for i, (ds, title, k, extra) in enumerate((
            ("ctrate", r"A1 --- template collapse on CT-RATE ($n{=}1{,}564$; RadBERT-18)", "5",
             r"Image training-size rows: aggregate per-class counts. Symbolic training-size rows: truncated labels (as the "
             r"scaling slide); the lead LoRA row: chunk-union labels."),
            ("inhouse", r"A1 --- template collapse on the in-house cohort ($n{=}2{,}951$; RATE-87)", "21 (quartile)",
             C.INHOUSE_IMG_NOTE.strip()))):
        R = res[ds]["rows"]
        kk = f"k{res[ds]['k_list'][0]}"
        rows = []

        def line(key, disp):
            r = R[key]
            rc = r.get("rare_common", {}).get(kk)
            f = lambda x: f"{100 * x:.1f}"  # noqa: E731
            if rc:
                lo, hi = (100 * np.array(rc["delta_ci"])) if "delta_ci" in rc else (None, None)
                rc_cells = [f(rc["rare"]), f(rc["common"]), C.cell(100 * rc["delta"], lo, hi)]
            else:
                rc_cells = ["-"] * 3
            return " & ".join([C.tex_escape(disp), f(r["unique"]), f(r["top1"]), f(r["top5"]), f"{r['t80']}",
                               f"{r['distinct2']:.3f}", f"{r['effV2']:.0f}", *rc_cells]) + r" \\"
        rows.append(line("reference", r"\itshape reference reports"))
        cur = None
        for key, disp, g in C.systems(ds):
            if g != cur:
                rows.append(("group", groups[g])); cur = g
            rows.append(line(key, disp + (" (concurrent)" if key in C.CONCURRENT else "")))
        tex = C.frame(title, ["system", "Unique\\%", "Top-1\\%", "Top-5\\%", "T80", "Dist-2", "effV$_2$", "rare R",
                              "common R", "$\\Delta$"], rows, note.replace("@K@", k).replace("@EXTRA@", extra), height="7.4cm")
        C.write_frame("A1_collapse", tex, f"frame{i + 1}.tex")


if __name__ == "__main__":
    main()
