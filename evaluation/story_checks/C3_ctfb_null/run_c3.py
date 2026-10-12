"""C3: chance-corrected CT-FineBench on CT-RATE (the per-system null of A2/A3/B1, for CTFB).

score: the observed CTFB micro (the tables' value), recomputed from each run's per-study QA scores.
null:  the same system's reports judged against other studies' questions (one derangement, build_null_inputs.py;
       judged by baselines/rerun_fix/ctfb_null.sh with the observed runs' scorer and judge).
NET = score - null; NET% = 100 (score - null) / (100 - null) (common.NET_DEF). CIs: study bootstrap (B=1000, seed
20261007) over the studies with CTFB questions, drawing the same studies for score and null.
Control row: another study's reference judged as the report (score_loc chance pairing).
    python3 run_c3.py        (CPU, seconds)  -> c3_ctfb_null.json, frame.tex
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402

RUN = C.REPO / "runs/external_baselines/ci/ctfb_null_fix1012"


def per_study(path):
    d = json.loads(Path(path).read_text())["per_study"]
    return {s: (float(np.sum(v)), len(v)) for s, v in d.items()}


def pct(num, den):
    return 100.0 * num / den


def main():
    man = json.loads((RUN / "manifest.json").read_text())
    ctrl = per_study(RUN / "per_scan/control__chance_ctfb.json")
    studies = sorted(ctrl)
    n = np.array([ctrl[s][1] for s in studies], float)
    idx = C.boot_idx(len(studies))
    cs = np.array([ctrl[s][0] for s in studies])
    res = {"ctrate": {"n_studies": len(studies), "n_qa": int(n.sum()), "systems": {},
                      "control": {"score": pct(cs.sum(), n.sum()),
                                  "score_ci": C.ci([pct(cs[b].sum(), n[b].sum()) for b in idx])}}}
    rows, cur = [], None
    groups = {"baseline": "Baselines", "image": "Imaging-token arms (this work)", "symbolic": "Symbolic arms (this work)"}
    for key, disp, g in C.systems("ctrate", ("baseline", "image", "symbolic")):
        obs = per_study(man["systems"][key]["observed"])
        nul = per_study(RUN / f"per_scan/{key}__null_ctfb.json")
        assert set(obs) == set(nul) == set(ctrl), key
        assert all(obs[s][1] == nul[s][1] == ctrl[s][1] for s in studies), key
        o = np.array([obs[s][0] for s in studies])
        u = np.array([nul[s][0] for s in studies])
        sc, nu = pct(o.sum(), n.sum()), pct(u.sum(), n.sum())
        bo = np.array([pct(o[b].sum(), n[b].sum()) for b in idx])
        bu = np.array([pct(u[b].sum(), n[b].sum()) for b in idx])
        e = {"display": disp, "score": sc, "score_ci": C.ci(bo), "null": nu, "null_ci": C.ci(bu),
             "net": sc - nu, "net_ci": C.ci(bo - bu), "net_norm": 100 * (sc - nu) / (100 - nu),
             "net_norm_ci": C.ci(100 * (bo - bu) / (100 - bu))}
        res["ctrate"]["systems"][key] = e
        if g != cur:
            rows.append(("group", groups[g])); cur = g
        rows.append(" & ".join([C.tex_escape(disp) + (r" $^{c}$" if key in C.CONCURRENT else ""),
                                C.cell(sc, *e["score_ci"]), C.cell(nu, *e["null_ci"]), C.cell(e["net"], *e["net_ci"]),
                                C.cell(e["net_norm"], *e["net_norm_ci"])]) + r" \\")
        print(f"  {key:28s} CTFB {sc:5.1f} null {nu:5.1f} NET {e['net']:5.1f} [{e['net_ci'][0]:.1f},{e['net_ci'][1]:.1f}]"
              f"  NET% {e['net_norm']:5.1f}", flush=True)
    c = res["ctrate"]["control"]
    rows += [("control", "Control"),
             r"\quad{\itshape control row: another study's reference} & " + C.cell(c["score"], *c["score_ci"])
             + r" & - & - & - \\"]
    print(f"  control row CTFB {c['score']:.1f} [{c['score_ci'][0]:.1f},{c['score_ci'][1]:.1f}]")
    (HERE / "c3_ctfb_null.json").write_text(json.dumps(res, indent=1))
    note = (r"CT-FineBench micro [95\% CI]. null $=$ the system's own reports judged against other studies' CT-FineBench "
            r"questions (one random derangement, the first of the A2/B1 nulls; same scorer, Qwen3-30B-A3B-FP8 judge at "
            r"temperature 0). NET $=$ score $-$ null; " + C.NET_DEF + r". CIs: study bootstrap ($B{=}1000$) over the "
            rf"{len(studies):,} studies with questions, score and null on the same draws. Control row: another study's "
            r"reference judged as the report. $^{c}$ concurrent work.")
    C.write_frame("C3_ctfb_null", C.frame(r"C3 --- CT-FineBench chance level, CT-RATE (per-system null)",
                                          ["config", "CTFB", "null", "NET", r"NET\%"], rows, note))
    print("frame written")


if __name__ == "__main__":
    main()
