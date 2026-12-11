"""A2 floors for the label metrics (macro-F1, micro-P/R/F1, CRG).

control row     : another study's reference labels as the prediction (score_loc.py chance pairing), one per cohort
per-system null : the system's own per-study labels scored against other studies' reference labels, K=100 derangements

    python3 run_a2.py       (CPU, ~1 min)

NET = score - null. The null point is the mean over the K derangements; the NET interval is a patient-level bootstrap
(common.boot_weights) of
score(b) - null(b), with null(b) from the K-averaged per-study counts (linear in the reference labels, so exact for
micro counts; for macro-F1/CRG the averaged-count null differs from the per-derangement mean by `null_avgcount_gap`).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402

K = 100


def metrics_from_counts(tp, fp, fn, T=None, A=None):
    """tp/fp/fn: (..., Cls) -> dict of arrays (...)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        f1c = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        TP, FP, FN = tp.sum(-1), fp.sum(-1), fn.sum(-1)
        out = {"macro_f1": f1c.mean(-1), "micro_p": TP / (TP + FP), "micro_r": TP / (TP + FN),
               "micro_f1": 2 * TP / (2 * TP + FP + FN)}
        if T is not None:
            w = (T - A) / (2.0 * A)
            s = TP * w - FN * w - FP
            smax = A * w
            out["crg"] = smax / (2 * smax - s)
    return out


def counts(yp, yt):
    yp, yt = yp.astype(float), yt.astype(float)
    return yp * yt, yp * (1 - yt), (1 - yp) * yt          # per study, per class


def score(yp, yt):
    tp, fp, fn = (x.sum(0) for x in counts(yp, yt))
    return {k: float(v) for k, v in metrics_from_counts(tp, fp, fn, yt.size, yt.sum()).items()}


def boot(yp, yt, W):
    """W: (B, n) patient-level resample weights (common.boot_weights of the studies' keys)"""
    tp, fp, fn = counts(yp, yt)
    tpb, fpb, fnb = C.bsum(W, tp), C.bsum(W, fp), C.bsum(W, fn)
    T = W.sum(1) * yt.shape[1]                                # label slots in the resample (n x C for the full set)
    A = C.bsum(W, yt.astype(float)).sum(-1)
    return metrics_from_counts(tpb, fpb, fnb, T, A)


def run_system(yp, yt, keys):
    """keys: the studies of the rows of yp / yt (patient-level bootstrap)"""
    n = len(yp)
    D = C.derangements(n, K)
    null = {k: [] for k in ("macro_f1", "micro_p", "micro_r", "micro_f1", "crg")}
    for d in D:
        for k, v in score(yp, yt[d]).items():
            null[k].append(v)
    ybar = yt[D].astype(float).mean(0)                      # (n, C): K-averaged reference labels paired with study i
    W = C.boot_weights(keys)
    ob = boot(yp, yt, W)
    # averaged-count null per bootstrap draw (A = number of positive reference slots, same under the derangement)
    yp_f = yp.astype(float)
    tp, fp, fn = yp_f * ybar, yp_f * (1 - ybar), (1 - yp_f) * ybar
    T = W.sum(1) * yt.shape[1]
    A = C.bsum(W, ybar).sum(-1)
    nb = metrics_from_counts(C.bsum(W, tp), C.bsum(W, fp), C.bsum(W, fn), T, A)
    n_avg = metrics_from_counts(tp.sum(0), fp.sum(0), fn.sum(0), float(yt.size), ybar.sum())
    obs = score(yp, yt)
    out = {}
    for k in null:
        nm = float(np.mean(null[k]))
        out[k] = {"score": obs[k], "score_ci": C.ci(ob[k]), "null": nm, "null_range": C.ci(null[k]),
                  "net": obs[k] - nm, "net_ci": C.ci(ob[k] - nb[k]), "null_avgcount_gap": float(n_avg[k]) - nm,
                  "net_norm": (obs[k] - nm) / (1 - nm), "net_norm_ci": C.ci((ob[k] - nb[k]) / (1 - nb[k]))}
    return out


def control(yt, studies):
    pair = C.chance_pairing(studies)
    pos = {s: i for i, s in enumerate(studies)}
    yp = yt[[pos[pair[s]] for s in studies]]
    obs = score(yp, yt)
    b = boot(yp, yt, C.boot_weights(studies))
    return {k: {"score": v, "score_ci": C.ci(b[k])} for k, v in obs.items()}


def main():
    res = {}
    for ds in ("ctrate", "inhouse"):
        res[ds] = {"control": None, "systems": {}}
        gt_key = "medarc_lesion_v3" if ds == "ctrate" else "symbolic_lora_fixed_ofix"
        names, studies, _, yt = C.labels(ds, gt_key)
        res[ds]["control"] = {"n": len(studies), **control(yt, studies)}
        c = res[ds]["control"]
        print(f"[{ds}] {C.CONTROL} n={len(studies)}: " + "  ".join(f"{k} {100 * v['score']:.1f}" if k != 'crg' else
                                                                   f"crg {v['score']:.3f}" for k, v in c.items() if k != "n"))
        for key, disp, g in C.systems(ds):
            lab = C.labels(ds, key)
            if lab is None:
                res[ds]["systems"][key] = {"display": disp, "missing": "no per-study labels"}
                print(f"  {key:32s} no per-study labels"); continue
            _, st, yp, yt_s = lab
            r = run_system(yp, yt_s, st)
            res[ds]["systems"][key] = {"display": disp, "group": g, "n": len(st), **r}
            m, cr = r["macro_f1"], r["crg"]
            print(f"  {key:32s} n={len(st)} macF1 {100 * m['score']:.1f} null {100 * m['null']:.1f} NET {100 * m['net']:.1f} "
                  f"[{100 * m['net_ci'][0]:.1f},{100 * m['net_ci'][1]:.1f}]  CRG {cr['score']:.3f} null {cr['null']:.3f} "
                  f"NET {cr['net']:.3f}  gap {100 * m['null_avgcount_gap']:.2f}/{cr['null_avgcount_gap']:.4f}", flush=True)
    (HERE / "a2_label_floors.json").write_text(json.dumps(res, indent=1))
    make_frames(res)


def make_frames(res):
    groups = {"baseline": "Baselines", "image": "Imaging-token arms (this work)", "symbolic": "Symbolic arms (this work)",
              "img_scale": "Training-size series: image arm", "sym_scale": "Training-size series: symbolic LoRA"}
    for i, (ds, title, lab) in enumerate((("ctrate", r"A2 --- label-metric floors, CT-RATE (RadBERT-18, $n{=}1{,}564$)", "RadBERT-18"),
                                          ("inhouse", r"A2 --- label-metric floors, in-house (RATE-87, $n{\approx}2{,}953$)", "RATE-87"))):
        R = res[ds]
        rows = []
        f = lambda v, s=100, nd=1: C.cell(s * v["score"], *(s * np.array(v["score_ci"])), nd=nd)  # noqa: E731
        cur = None
        for key, disp, g in C.systems(ds):
            r = R["systems"][key]
            if "missing" in r or g in ("img_scale",):
                continue
            if g != cur:
                rows.append(("group", groups[g])); cur = g
            m, cr = r["macro_f1"], r["crg"]
            net = lambda v, s=None, nd=None: C.cell(100 * v["net_norm"], *(100 * np.array(v["net_norm_ci"])))  # noqa: E731
            rows.append(" & ".join([C.tex_escape(disp) + (" (conc.)" if key in C.CONCURRENT else ""), f(m),
                                    f"{100 * m['null']:.1f}", net(m), f(r["micro_f1"]), f"{100 * r['micro_f1']['null']:.1f}",
                                    net(r["micro_f1"]), f(cr, 1, 3), f"{cr['null']:.3f}", net(cr, 1, 3)]) + r" \\")
        c = R["control"]
        rows.append(("control", "Control"))
        rows.append(" & ".join([r"\quad{\itshape control row: another study's reference}", f(c["macro_f1"]), "", "",
                                f(c["micro_f1"]), "", "", f(c["crg"], 1, 3), "", ""]) + r" \\")
        note = (rf"{lab} labels. Score [95\% CI, patient bootstrap $B{{=}}1000$]; null $=$ per-system null: the system's own "
                r"labels scored against other studies' reference labels (mean of $K{=}100$ random derangements); " + C.NET_DEF + r" [95\% CI]. Control row: another study's reference labels as the prediction (the pairing of "
                r"the localization table's chance row). Micro-P/R in a2\_label\_floors.json. "
                + (r"Symbolic training-size rows: truncated labels; image training-size rows have no per-study labels." if ds == "ctrate"
                   else C.INHOUSE_IMG_NOTE.strip() + r" Each system on its own RATE-87 study set."))
        tex = C.frame(title, ["system", "mac-F1", "null", "NET\\%", "mic-F1", "null", "NET\\%", "CRG", "null", "NET\\%"], rows, note,
                      height="7.4cm")
        C.write_frame("A2_label_floors", tex, f"frame{i + 1}.tex")


if __name__ == "__main__":
    main()
