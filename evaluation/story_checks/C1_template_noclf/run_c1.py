"""C1 template without the classifier block (CT-RATE).

Renders the template from the same worksheets the lead-table template used (runs/symbolic_ofix/ctrate/records_val) with
the same renderer (text_route/pipeline/build_raw_loc.render, i.e. build_fixed_raw verbatim, --no-lobes), once unchanged
(must reproduce runs/symbolic_ofix/reports/ctrate/sym_raw_ofix.csv) and once with the classifier-probe block removed
(findings_classifier = {} -> no probe-driven sentence; the mask-geometry items and their reportable flags unchanged).
Scores both with RadBERT-18 label metrics (labels by our own CPU RadBERT run, same text, lowest-recon GT), location and
linked sizes, each with the per-system null (K=100 derangements) and NET, plus paired differences.

    HF_HOME=/workspace/data/hf_cache HF_HUB_OFFLINE=1 PYTHONPATH=<repo> .venv/bin/python run_c1.py     (CPU, ~6 min)
"""
import csv
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "B1_linked_sizes", HERE.parent / "A2_label_floors", HERE.parent / "A3_system_floors",
          Path("/workspace/code/runs/symbolic_loc")):
    sys.path.insert(0, str(p))
import common as C  # noqa: E402
from build_raw_loc import render  # noqa: E402
from loc_extract import extract  # noqa: E402
from a3_loc import METRICS as LOCM, counts_matrix, f1  # noqa: E402
from run_a2 import boot as lboot, run_system as label_system, score as lscore  # noqa: E402
from run_b1 import boot_weights, by_class, study_vec, summarize  # noqa: E402
from size_extract import extract_sizes  # noqa: E402

RECORDS = C.OFIX / "ctrate/records_val"
WEIGHTS = "/workspace/checkpoints/RadBertClassifier.pth"
K = 100


def main():
    t0 = time.time()
    rendered = {"template": {}, "template_noclf": {}}
    for p in sorted(glob.glob(str(RECORDS / "*.json"))):
        rec = json.load(open(p))
        v = os.path.basename(p)[:-5]
        rendered["template"][v] = render(rec, lambda l: [])
        rendered["template_noclf"][v] = render(dict(rec, findings_classifier={}), lambda l: [])
    pub = {r["VolumeName"][:-7]: r["generated_report"] for r in csv.DictReader(open(C.OFIX / "reports/ctrate/sym_raw_ofix.csv", newline=""))}
    same = sum(pub.get(v) == t for v, t in rendered["template"].items())
    print(f"re-rendered template identical to sym_raw_ofix.csv: {same}/{len(pub)}", flush=True)
    for name, d in rendered.items():
        with open(HERE / f"reports_{name}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["VolumeName", "generated_report"])
            w.writerows((f"{v}.nii.gz", t) for v, t in sorted(d.items()))

    ref, _ = C.reports("ctrate")
    keys = sorted(ref)
    texts = {name: {C.study_key(v): t for v, t in d.items()} for name, d in rendered.items()}
    names_l, st_l, _, yt_all = C.labels("ctrate", "sym_raw_ofix")
    gt = dict(zip(st_l, yt_all))
    res = {"identical_rerender": same, "n": len(keys), "systems": {}}
    # ---- labels (RadBERT-18, CPU)
    import torch
    torch.set_num_threads(64)
    from vlm_rrg.eval.radbert_ct import load_classifier, predict_labels
    model, tok = load_classifier(WEIGHTS, device="cpu")
    lst = [s for s in keys if s in gt]
    yt = np.stack([gt[s] for s in lst])
    Y = {}
    for name in texts:
        Y[name] = predict_labels([texts[name].get(s, "") for s in lst], model, tok, device="cpu", batch_size=32)
        print(f"labeled {name} ({time.time() - t0:.0f}s)", flush=True)
    # ---- location + linked sizes, with per-system null
    gold = [extract(ref[s]) for s in keys]
    gsz = [by_class(extract_sizes(ref[s])) for s in keys]
    D = C.derangements(len(keys), K)
    W = boot_weights(keys)            # patient-level resample weights (common.boot_weights)
    idx = W
    for name in texts:
        out = {"labels": label_system(Y[name], yt, lst)}
        preds = [extract(texts[name].get(s, "")) for s in keys]
        obs = counts_matrix(gold, preds)
        avg = np.zeros_like(obs); nulls = []
        for d in D:
            c = counts_matrix([gold[j] for j in d], preds)
            avg += c; nulls.append(f1(c.sum(0)))
        avg /= K; nulls = np.array(nulls)
        ob, nb, sc = f1(C.bsum(W, obs)), f1(C.bsum(W, avg)), f1(obs.sum(0))
        out["location"] = {m: {"score": float(sc[i]), "ci": C.ci(ob[:, i]), "null": float(nulls[:, i].mean()),
                               "net": float(sc[i] - nulls[:, i].mean()), "net_ci": C.ci(ob[:, i] - nb[:, i]),
                               "net_norm": float(100 * (sc[i] - nulls[:, i].mean()) / (100 - nulls[:, i].mean())),
                               "net_norm_ci": C.ci(100 * (ob[:, i] - nb[:, i]) / (100 - nb[:, i]))}
                           for i, m in enumerate(LOCM)}
        psz = [by_class(extract_sizes(texts[name].get(s, ""))) for s in keys]
        sobs = np.stack([study_vec(psz[i], gsz[i]) for i in range(len(keys))])
        sacc, sper = np.zeros_like(sobs), np.zeros((K, *sobs.shape[1:]))
        for k, d in enumerate(D):
            v = np.stack([study_vec(psz[i], gsz[d[i]]) for i in range(len(keys))])
            sacc += v; sper[k] = v.sum(0)
        out["sizes"] = summarize(sobs, sacc / K, sper, W)
        out["_obs_loc"], out["_obs_sz"] = obs, sobs
        res["systems"][name] = out
        L = out["labels"]
        print(f"  {name:15s} macF1 {100 * L['macro_f1']['score']:.1f} (NET {100 * L['macro_f1']['net']:.1f})  CRG "
              f"{L['crg']['score']:.3f}  side {out['location']['side']['score']:.1f} lobe {out['location']['lobe']['score']:.1f} "
              f"(NET {out['location']['lobe']['net']:.1f})  size F1@2 lesion {out['sizes']['lesion']['F2']['score']:.1f}", flush=True)
    # ---- paired differences: template (with classifier block) - without
    A, Bn = res["systems"]["template"], res["systems"]["template_noclf"]
    Wl = C.boot_weights(lst)
    ia, ib = lboot(Y["template"], yt, Wl), lboot(Y["template_noclf"], yt, Wl)
    sa, sb = lscore(Y["template"], yt), lscore(Y["template_noclf"], yt)
    diff = {f"labels {k}": {"diff": (sa[k] - sb[k]) * (1 if k == "crg" else 100),
                            "ci": C.ci((ia[k] - ib[k]) * (1 if k == "crg" else 100))} for k in ("macro_f1", "micro_f1", "crg")}
    for i, m in enumerate(LOCM):
        da = f1(C.bsum(W, A["_obs_loc"]))[:, i] - f1(C.bsum(W, Bn["_obs_loc"]))[:, i]
        diff[f"location {m}"] = {"diff": A["location"][m]["score"] - Bn["location"][m]["score"], "ci": C.ci(da)}
    res["paired_template_minus_noclf"] = diff
    for s in res["systems"].values():
        s.pop("_obs_loc"); s.pop("_obs_sz")
    (HERE / "c1_template_noclf.json").write_text(json.dumps(res, indent=1))
    for k, v in diff.items():
        print(f"  template - noclf  {k:22s} {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
