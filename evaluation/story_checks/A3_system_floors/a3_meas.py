"""A3 (measurements): per-system permutation null of measurement recall, K=500.

CT-RATE: the reviewer_controls.py `permutation` code path unchanged (same GT csv, same extractor, same seed and
permutations: rng = default_rng(20261007); perms = [rng.permutation(n_gt_studies)] x K), applied to every lead-table
system and both training-size series. In-house: the same permutation scheme around the in-house lead-table recall
(ci_inhouse_measurement.py mask recall against the fixed worksheets runs/symbolic_ofix/inhouse/records_test_v2, the same
matching loop: GT size matched by the nearest predicted number within max(4 mm, 25%)).

NET = observed - mean null. NET interval: patient-level bootstrap (B=1000) of the per-GT-study decomposition
sum(hit_i - mean_k hit_i^(k)) / sum(gt_i) (exact for the point: the GT total is permutation invariant).

    .venv/bin/python a3_meas.py [--datasets ctrate inhouse]     (CPU; in-house reads the report texts)
A run on a subset of cohorts keeps the other cohort's entries of a3_meas.json as they are.
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402

sys.path.insert(0, str(C.REPO))
from vlm_rrg.eval.measurement_metrics import _import_extractor_helpers, build_predictions, load_gt, score  # noqa: E402
from ci_arms import MEASUREMENT_GT_CSV, NORMALIZED_DIR  # noqa: E402
import ci_inhouse_measurement as M  # noqa: E402

K = 500
NORM = HERE / "normalized"          # jsonl copies of CSV-only systems (volume_name, prediction), for build_predictions
REPO = C.REPO
EXT = REPO / "runs/external_baselines/ctrate"
CT_SOURCES = {
    "medgemma15_4b": EXT / "medgemma15_4b/reports.csv", "astra": EXT / "astra/reports.csv",
    "clinfusion_8b": EXT / "clinfusion_8b/reports.csv", "medarc": EXT / "medarc/reports.csv",
    "reg2rg_authors": EXT / "reg2rg_authors/reports.csv", "adaragct_8b": EXT / "adaragct_8b/reports.csv",
}


def ct_jsonl(key):
    k = C.ALIAS.get(key, key)
    if k in C.FIXED_CT:                  # 2026-10-12 re-runs (common.FIXED_CT): the corrected reports, not the copies
        k = C.FIXED_CT[k]
        CT_SOURCES.setdefault(k, EXT / k / "reports.csv")
    if (NORMALIZED_DIR / f"{k}.jsonl").exists():
        return NORMALIZED_DIR / f"{k}.jsonl"
    if k.endswith("_ofix"):
        return C.OFIX / f"ci/{k}/normalized/{k}.jsonl"
    if k.startswith("img_n"):
        return Path(str(C.IMG_SCALE).format(k[5:]))
    out = NORM / f"{k}.jsonl"
    if not out.exists():
        import csv
        NORM.mkdir(exist_ok=True)
        with open(out, "w") as f:
            for r in csv.DictReader(open(CT_SOURCES[k], newline="")):
                f.write(json.dumps({"volume_name": r.get("VolumeName") or r.get("volume_name"),
                                    "prediction": r.get("generated_report") or ""}) + "\n")
    return out


def _net(hit, gt, hit_null, W):
    obs = 100 * C.bsum(W, hit) / C.bsum(W, gt)
    nul = 100 * C.bsum(W, hit_null) / C.bsum(W, gt)
    return C.ci(obs - nul), C.ci(obs)


def ct_arrays(key):
    """-> (GT study keys, hit, gt, K-mean null hit, K-mean null gt, null recall per permutation, score dict)"""
    extract_findings, lri = _import_extractor_helpers()
    gt_union, _, _ = load_gt(MEASUREMENT_GT_CSV)
    keys = list(gt_union.keys())
    n = len(keys)
    rng = np.random.default_rng(C.SEED)
    perms = [rng.permutation(n) for _ in range(K)]
    mf, *_ = build_predictions(ct_jsonl(key), extract_findings, lri)
    r = score(mf, gt_union, return_per_study=True)
    pos = {s: i for i, s in enumerate(keys)}
    hit, gt = np.zeros(n), np.zeros(n)
    for p in r["per_study"]:
        hit[pos[p["study"]]], gt[pos[p["study"]]] = p["pt_rec"], p["pt_gt"]
    null_rec, hit_null = np.empty(K), np.zeros(n)
    for b, p in enumerate(perms):
        gt_perm = {keys[i]: gt_union[keys[p[i]]] for i in range(n)}
        rr = score(mf, gt_perm, return_per_study=True)
        null_rec[b] = rr["recall"]
        for q in rr["per_study"]:
            hit_null[pos[q["study"]]] += q["pt_rec"]
    hit_null /= K
    gtn = np.zeros(n)        # mean GT count paired with prediction study i under the permutations
    for p in perms:
        gtn += gt[p]
    gtn /= K
    return keys, hit, gt, hit_null, gtn, null_rec, r


def ct_system(key):
    keys, hit, gt, hit_null, gtn, null_rec, r = ct_arrays(key)
    W = C.boot_weights(keys)
    obs_b = 100 * C.bsum(W, hit) / C.bsum(W, gt)
    nul_b = 100 * C.bsum(W, hit_null) / C.bsum(W, gtn)
    return key, {"emit": int(r["emit"]), "obs_recall": r["recall"], "obs_ci": C.ci(obs_b),
                 "null_recall_mean": float(null_rec.mean()), "null_range": C.ci(null_rec),
                 "net": r["recall"] - float(null_rec.mean()), "net_ci": C.ci(obs_b - nul_b),
                 "net_norm": 100 * (r["recall"] - float(null_rec.mean())) / (100 - float(null_rec.mean())),
                 "net_norm_ci": C.ci(100 * (obs_b - nul_b) / (100 - nul_b)),
                 "p_emp": float((null_rec >= r["recall"]).mean()), "obs_w2mm": r["w2"], "n_gt_studies": len(keys)}


# ------------------------------------------------------------------ in-house
def _mask_hits(ps, gts):
    """ci_inhouse_measurement.score_arm_per_study mask-recall loop, verbatim logic."""
    matched = 0
    for gg in gts:
        best, bd = -1, 1e9
        for j, p in enumerate(ps):
            diff = abs(p - gg)
            if diff <= M._FIND(gg) and diff < bd:
                bd, best = diff, j
        if best >= 0:
            matched += 1
    return matched


def inhouse_system(key):
    M.INHOUSE_RECORDS_DIR = C.OFIX / "inhouse/records_test_v2"
    _, sy = C.reports("inhouse")
    preds = sy[key]
    keys = sorted(s for s in preds if M._gt_mm(s) is not None)
    gts = [M._gt_mm(s) for s in keys]
    ps = [M._nums_mm(preds[s]) for s in keys]
    n = len(keys)
    gt = np.array([len(g) for g in gts], float)
    hit = np.array([_mask_hits(ps[i], gts[i]) for i in range(n)], float)
    rng = np.random.default_rng(C.SEED)
    perms = [rng.permutation(n) for _ in range(K)]
    null_rec, hit_null, gtn = np.empty(K), np.zeros(n), np.zeros(n)
    for b, p in enumerate(perms):
        h = np.array([_mask_hits(ps[i], gts[p[i]]) for i in range(n)], float)
        null_rec[b] = 100 * h.sum() / gt.sum()
        hit_null += h
        gtn += gt[p]
    hit_null /= K; gtn /= K
    W = C.boot_weights(keys)
    obs_b = 100 * C.bsum(W, hit) / C.bsum(W, gt)
    nul_b = 100 * C.bsum(W, hit_null) / C.bsum(W, gtn)
    obs = 100 * hit.sum() / gt.sum()
    return key, {"emit": int(sum(len(x) for x in ps)), "obs_recall": obs, "obs_ci": C.ci(obs_b),
                 "null_recall_mean": float(null_rec.mean()), "null_range": C.ci(null_rec),
                 "net": obs - float(null_rec.mean()), "net_ci": C.ci(obs_b - nul_b),
                 "net_norm": 100 * (obs - float(null_rec.mean())) / (100 - float(null_rec.mean())),
                 "net_norm_ci": C.ci(100 * (obs_b - nul_b) / (100 - nul_b)),
                 "p_emp": float((null_rec >= obs).mean()), "n_gt_studies": n}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ctrate", "inhouse"], choices=["ctrate", "inhouse"])
    dss = ap.parse_args().datasets
    jobs = [(ds, k) for ds in dss for k, _, _ in C.systems(ds)]
    old = json.loads((HERE / "a3_meas.json").read_text()) if (HERE / "a3_meas.json").exists() else {}
    res = {ds: ({} if ds in dss else old.get(ds, {})) for ds in ("ctrate", "inhouse")}
    with Pool(min(len(jobs), 48)) as pool:
        for (ds, _), (key, r) in zip(jobs, pool.imap(_run, jobs)):
            res[ds][key] = {"display": C.display(ds, key), **r}
            print(f"  {ds:6s} {key:32s} emit {r['emit']:6d} rec {r['obs_recall']:5.1f} null {r['null_recall_mean']:5.1f} "
                  f"NET {r['net']:5.1f} [{r['net_ci'][0]:.1f},{r['net_ci'][1]:.1f}] p {r['p_emp']:.3f}", flush=True)
    (HERE / "a3_meas.json").write_text(json.dumps(res, indent=1))


def _run(job):
    ds, key = job
    return ct_system(key) if ds == "ctrate" else inhouse_system(key)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
