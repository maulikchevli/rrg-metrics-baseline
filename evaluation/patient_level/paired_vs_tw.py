"""Paired patient-level differences against the Trained writer (text route, LoRA), for the forest plots.

For every cell: system minus Trained writer, the same patient draws for both (common.boot_weights over the studies both
have: B = 1000, seed 20261007), point difference, 95% percentile CI, two-sided paired-bootstrap p (share of resamples
whose difference has the other sign than the point difference, ties counted, times 2, capped at 1; 0 means < 1/B), the
number of studies, and both point scores (on those studies) to check against the tables.

  (A) every published / concurrent system and the report of another patient minus the Trained writer
      CT-RATE: macro-F1, CT-FineBench, lobe F1, size F1, Bin;  in-house: macro-F1, lobe F1, size F1, Bin
  (B) each image-route variant (Global (Perceiver), Anatomy pool, Lesion pool) minus the Trained writer
      CT-RATE and in-house: macro-F1, side F1, lobe F1, segment F1, size F1
  (C) the other text-route rows, Template and Prompted writer, minus the Trained writer (CT-RATE; in-house against the
      FT = no row): macro-F1, side / lobe / segment F1, size F1, Bin
  side and segment F1 are also given for the (A) rows
Reference: CT-RATE sym_lora2b_clf_n22914_ofix (chunk-union labels, as the tables); in-house 'inhouse' = the FT = no row
(symbolic_ctrate_noft_zfix), 'inhouse_ft' = the FT = yes row (symbolic_lora_zfix; the image rows there are FT = yes).
Rows as in t2 / t3 (zfix re-runs, seed-per-volume ClinFusion-8B, FORA with measurements on = its default; the
measurement-off run as 'FORA (meas. off)').

Sources: labels = RadBERT-18 / RATE-87 per-study labels; CT-FineBench = per-study judge scores (studies with questions
in both); CT-RATE location / linked sizes = the paper's scorers (loc_extract + score_loc.study_counts, B1 study_vec)
on the report texts; in-house location = score_loc's stored per-study counts. In-house linked sizes need the in-house
report texts: without --inhouse-sizes those cells are {"pending": ...}; run with --inhouse-sizes only in a shell that
may read them (it then also fills the in-house size cells).

    OMP_NUM_THREADS=1 PYTHONPATH=<repo> python3 paired_vs_tw.py [--inhouse-sizes]
    -> evaluation/patient_level/paired_vs_trained_writer.json  (cohort -> metric -> system -> cell)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path("/workspace/code")
SCK = REPO / "evaluation/story_checks"
sys.path[:0] = [str(SCK), str(SCK / "A2_label_floors"), str(SCK / "B1_linked_sizes")]
import common as C  # noqa: E402
import run_a2 as A2  # noqa: E402
import run_b1 as B1  # noqa: E402

csv.field_size_limit(10 ** 9)
OUT = REPO / "evaluation/patient_level/paired_vs_trained_writer.json"
EB = REPO / "runs/external_baselines"
SC = EB / "ci/scores"
CTFB_MAN = EB / "ci/ctfb_null_fix1012/manifest.json"
CONTROL = "Report of another patient"
LOCK = {"side F1": "aware_side", "lobe F1": "aware_lobe", "segment F1": "aware_seg"}

# (paper name, key, how): how = stored (common.py key) | ct_new / ih_new (inhouse_rerun stem)
CT_PUB = [("CT-CHAT", "ct_chat", "stored"), ("RadAgent", "radagent", "stored"), ("MedGemma 1.5 4B", "medgemma15_4b", "stored"),
          ("ClinFusion-8B", "clinfusion_8b_pvseed", "ct_new"), ("MedARC (4B)", "medarc", "stored"),
          ("Reg2RG", "reg2rg_authors", "stored"), ("AdaRAG-CT (8B)", "adaragct_8b", "stored"),
          ("Ker-VLJEPA-3B", "ker_vljepa_3b", "stored"), ("Astra", "astra", "stored"), ("NV-Reason-CT", "nvreason_ct", "stored"),
          ("FORA", "fora_meas", "ct_new"), ("FORA (meas. off)", "fora", "ct_new")]
CT_IMG = [("Global (Perceiver)", "perceiver", "stored"), ("Anatomy pool", "medarc_anatomical", "stored"),
          ("Lesion pool", "medarc_lesion_v3", "stored")]
CT_TW = ("Trained writer", "sym_lora2b_clf_n22914_ofix", "stored")
# the other two text-route rows (labels as in the lead table: template truncated, prompted writer chunk-union)
CT_TXT = [("Template", "sym_raw_ofix", "stored"), ("Prompted writer", "sym_prompt_2b_ofix", "stored")]
IH_PUB = [("CT-CHAT", "ct_chat_zfix", "ih_new"), ("MedGemma 1.5 4B", "medgemma15_4b", "ih_new"),
          ("ClinFusion-8B", "clinfusion_8b_pvseed", "ih_new"), ("MedARC (4B)", "inhouse_medarc", "stored"),
          ("Reg2RG", "reg2rg_vistamask", "ih_new"), ("AdaRAG-CT (8B)", "adaragct_8b", "ih_new"),
          ("Ker-VLJEPA-3B", "ker_vljepa_3b_zfix", "ih_new"), ("Astra", "astra_zfix", "ih_new"),
          ("NV-Reason-CT", "nvreason_ct_zfix", "ih_new"), ("FORA", "fora_meas", "ih_new"), ("FORA (meas. off)", "fora", "ih_new")]
IH_IMG = {"noft": [("Global (Perceiver)", "global_noft_zfix", "ih_new"), ("Anatomy pool", "anat_noft_zfix", "ih_new"),
                   ("Lesion pool", "lesion_noft_zfix", "ih_new")],
          "ft": [("Global (Perceiver)", "global_ft_zfix", "ih_new"), ("Anatomy pool", "anat_ft_zfix", "ih_new"),
                 ("Lesion pool", "lesion_ft_zfix", "ih_new")]}
IH_TW = {"noft": ("Trained writer", "symbolic_ctrate_noft_zfix", "ih_new"), "ft": ("Trained writer (FT)", "symbolic_lora_zfix", "ih_new")}
IH_TXT = [("Template", "symbolic_raw_zfix", "ih_new"), ("Prompted writer", "symbolic_prompt_zfix", "ih_new")]   # t3 rows, no FT variant
NO_SIZES = {"NV-Reason-CT"}


# ------------------------------------------------------------------ statistics
def cell(keys, a_fun, b_fun, a_pt, b_pt):
    """a_fun / b_fun: W (B, n) -> (B,) metric per resample; a_pt / b_pt: the point metrics on `keys`"""
    W = C.boot_weights(keys)
    d = np.asarray(a_fun(W), float) - np.asarray(b_fun(W), float)
    diff = float(a_pt - b_pt)
    d = d[~np.isnan(d)]
    lo, hi = C.ci(d)
    if diff > 0:
        p = 2 * float(np.mean(d <= 0))
    elif diff < 0:
        p = 2 * float(np.mean(d >= 0))
    else:
        p = 1.0
    return {"diff": diff, "lo": lo, "hi": hi, "p": min(1.0, p), "n": len(keys), "n_patients": C.n_patients(keys),
            "score": float(a_pt), "tw_score": float(b_pt)}


def f1(c):
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100 * 2 * c[..., 0] / (2 * c[..., 0] + c[..., 1] + c[..., 2])


# ------------------------------------------------------------------ per-study inputs
def ct_labels(key, how):
    if how == "ct_new":
        C.CT_LABEL_FILES[f"new_{key}"] = SC / f"ci_ctrate_missing_{key}/per_scan/{key}_radbert.json"
        key = f"new_{key}"
    _, st, yp, yt = C.labels("ctrate", key)
    return dict(zip(st, yp)), dict(zip(st, yt))


def ih_labels(key, how):
    p = SC / f"inhouse_missing_{key}/per_scan/inhouse_{key}_rate87.json" if how == "ih_new" else C.INHOUSE_LABEL_FILES[key]
    d = json.loads(Path(p).read_text())
    return dict(zip(d["accnrs"], np.array(d["y_pred"], np.int8))), dict(zip(d["accnrs"], np.array(d["y_true"], np.int8)))


def control_labels(ds):
    gt = "medarc_lesion_v3" if ds == "ctrate" else "symbolic_lora_fixed_ofix"
    _, st, _, yt = C.labels(ds, gt)
    pair, pos = C.chance_pairing(st), {s: i for i, s in enumerate(st)}
    return {s: yt[pos[pair[s]]] for s in st}, dict(zip(st, yt))


def label_cell(a, tw):
    (pa, ta), (pb, tb) = a, tw
    keys = sorted(set(pa) & set(pb))
    ya, yb, yt = (np.stack([d[s] for s in keys]) for d in (pa, pb, ta))
    assert (yt == np.stack([tb[s] for s in keys])).all(), "reference labels differ"
    sa, sb = A2.score(ya, yt)["macro_f1"], A2.score(yb, yt)["macro_f1"]
    return cell(keys, lambda W: 100 * A2.boot(ya, yt, W)["macro_f1"], lambda W: 100 * A2.boot(yb, yt, W)["macro_f1"],
                100 * sa, 100 * sb)


def ctfb_per_study(key, how):
    if key is None:                     # the report of another patient (C3's control row)
        p = EB / "ci/ctfb_null_fix1012/per_scan/control__chance_ctfb.json"
    elif how == "ct_new":
        p = EB / f"ci/ctfb_missing_{key}/per_scan/{key}_ctfb.json"
    else:
        p = json.loads(CTFB_MAN.read_text())["systems"][key]["observed"]
    return json.loads(Path(p).read_text())["per_study"]


def ctfb_cell(pa, pb):
    keys = sorted(s for s in set(pa) & set(pb) if pa[s] and pb[s])
    sa, na = np.array([sum(pa[s]) for s in keys]), np.array([len(pa[s]) for s in keys], float)
    sb, nb = np.array([sum(pb[s]) for s in keys]), np.array([len(pb[s]) for s in keys], float)
    return cell(keys, lambda W: 100 * C.bsum(W, sa) / C.bsum(W, na), lambda W: 100 * C.bsum(W, sb) / C.bsum(W, nb),
                100 * sa.sum() / na.sum(), 100 * sb.sum() / nb.sum())


def loc_cell(ca, cb, keys, k):
    i = list(LOCK.values()).index(k)
    A, Bm = ca[:, i], cb[:, i]
    return cell(keys, lambda W: f1(C.bsum(W, A)), lambda W: f1(C.bsum(W, Bm)), f1(A.sum(0)), f1(Bm.sum(0)))


def size_cell(va, vb, keys, metric):
    scope, m = ("lesion", "F2") if metric == "size F1" else ("NOD", "bin")
    get = lambda v, W: B1.metrics(B1.pooled(np.einsum("bn,ncf->bcf", W, v))[scope])[m]  # noqa: E731
    pt = lambda v: float(B1.metrics(B1.pooled(v.sum(0))[scope])[m])  # noqa: E731
    return cell(keys, lambda W: get(va, W), lambda W: get(vb, W), pt(va), pt(vb))


# ------------------------------------------------------------------ texts (CT-RATE; in-house only with --inhouse-sizes)
def ct_new_texts(stem):
    out = {}
    with open(EB / f"inhouse_rerun/scoring/ct_{stem}/reports.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(C.study_key(r.get("VolumeName") or r.get("volume_name") or ""), r.get("generated_report") or "")
    return out


def ih_new_texts(stem):
    with open(C.INHOUSE_ROOT / f"rate_de/arms/{stem}.csv", newline="", encoding="utf-8") as f:
        return {C.study_key(r["accnr"]): r["generated_report"] or "" for r in csv.DictReader(f)}


def texts_of(ds, key, how, sy):
    if how == "stored":
        return sy[key]
    return ct_new_texts(key) if ds == "ctrate" else ih_new_texts(key)


def size_vectors(ds, systems, need_loc):
    """{name: (n, CL, F) B1 vectors} (+ loc counts (n, 3, 3) if need_loc) on sorted(reference) keys, control included"""
    from loc_extract import extract
    from score_loc import study_counts
    ref, sy = C.reports(ds)
    keys = sorted(ref)
    texts = {name: texts_of(ds, key, how, sy) for name, key, how in systems}
    pair, pos = C.chance_pairing(keys), {s: i for i, s in enumerate(keys)}
    with Pool(64) as pool:
        ref_sz = pool.map(B1._extract, [ref[s] for s in keys], chunksize=32)
        gen_sz = {n: pool.map(B1._extract, [t.get(s, "") for s in keys], chunksize=32) for n, t in texts.items()}
        if need_loc:
            gold = pool.map(extract, [ref[s] for s in keys], chunksize=32)
            gen_loc = {n: pool.map(extract, [t.get(s, "") for s in keys], chunksize=32) for n, t in texts.items()}
    V = {n: np.stack([B1.study_vec(g[i], ref_sz[i]) for i in range(len(keys))]) for n, g in gen_sz.items()}
    V[CONTROL] = np.stack([B1.study_vec(ref_sz[pos[pair[s]]], ref_sz[i]) for i, s in enumerate(keys)])
    L = None
    if need_loc:
        cnt = lambda g, p: [study_counts(g, p)[k] for k in LOCK.values()]  # noqa: E731
        L = {n: np.array([cnt(gold[i], g[i]) for i in range(len(keys))], float) for n, g in gen_loc.items()}
        L[CONTROL] = np.array([cnt(gold[i], gold[pos[pair[s]]]) for i, s in enumerate(keys)], float)
    return keys, V, L


def ih_loc(key, how):
    p = SC / f"loc_inhouse_missing_{key}/per_scan/inhouse_{key}.json" if how == "ih_new" else (
        SC / (f"loc/per_scan/inhouse_{key}.json" if key else "loc/per_scan/inhouse_chance.json"))
    recs = json.loads(Path(p).read_text())["records"]
    return [r["study"] for r in recs], np.array([[r[k] for k in LOCK.values()] for r in recs], float)


# ------------------------------------------------------------------ cohorts
def ctrate():
    res = {m: {} for m in ("macro-F1", "CT-FineBench", "side F1", "lobe F1", "segment F1", "size F1", "Bin")}
    systems = CT_PUB + CT_IMG + CT_TXT + [CT_TW]
    keys, V, L = size_vectors("ctrate", systems, need_loc=True)
    twn = CT_TW[0]
    lab_tw = ct_labels(CT_TW[1], CT_TW[2])
    ctfb_tw = ctfb_per_study(CT_TW[1], CT_TW[2])
    for name, key, how in CT_PUB + CT_IMG + CT_TXT + [(CONTROL, None, "control")]:
        part_b = (name, key, how) in CT_IMG
        lab = control_labels("ctrate") if how == "control" else ct_labels(key, how)
        res["macro-F1"][name] = label_cell(lab, lab_tw)
        if not part_b and (name, key, how) not in CT_TXT:
            res["CT-FineBench"][name] = ctfb_cell(ctfb_per_study(key, how), ctfb_tw)
        for m, k in LOCK.items():                  # side / segment F1 for every row (published: low-priority extra)
            res[m][name] = loc_cell(L[name], L[twn], keys, k)
        for m in ("size F1",) + (() if part_b else ("Bin",)):
            res[m][name] = ({"note": "no sizes"} if name in NO_SIZES else size_cell(V[name], V[twn], keys, m))
    return res


def inhouse(ft: str, with_sizes: bool):
    tw = IH_TW[ft]
    res = {m: {} for m in ("macro-F1", "side F1", "lobe F1", "segment F1", "size F1", "Bin")}
    rows = IH_PUB + IH_IMG[ft] + (IH_TXT if ft == "noft" else []) + [(CONTROL, None, "control")]
    lab_tw = ih_labels(tw[1], tw[2])
    kt, lt = ih_loc(tw[1], tw[2])
    if with_sizes:
        keys, V, _ = size_vectors("inhouse", [r for r in rows if r[2] != "control"] + [tw], need_loc=False)
    for name, key, how in rows:
        part_b = (name, key, how) in IH_IMG[ft]
        lab = control_labels("inhouse") if how == "control" else ih_labels(key, how)
        res["macro-F1"][name] = label_cell(lab, lab_tw)
        ka, la = ih_loc(key, how if how != "control" else "stored")
        assert ka == kt, f"{name}: location study keys differ from the Trained writer's"
        for m, k in LOCK.items():                  # side / segment F1 for every row (published: low-priority extra)
            res[m][name] = loc_cell(la, lt, kt, k)
        for m in ("size F1",) + (() if part_b else ("Bin",)):
            if name in NO_SIZES:
                res[m][name] = {"note": "no sizes"}
            elif with_sizes:
                res[m][name] = size_cell(V[name], V[tw[0]], keys, m)
            else:
                res[m][name] = {"pending": "needs the in-house report texts: run paired_vs_tw.py --inhouse-sizes"}
    return {m: v for m, v in res.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inhouse-sizes", action="store_true", help="also the in-house size cells (reads in-house reports)")
    a = ap.parse_args()
    t0 = time.time()
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    res = {"_meta": {"what": "system minus Trained writer, paired patient-level bootstrap", "B": C.B, "seed": C.SEED,
                     "p": "two-sided: 2 x share of resamples with the other sign than the point difference (ties "
                          "counted), capped at 1; 0 = below 1/B",
                     "reference": {"ctrate": CT_TW[1], "inhouse": IH_TW["noft"][1], "inhouse_ft": IH_TW["ft"][1]},
                     "scores": "score / tw_score: the two systems' points on the studies of the cell (macro-F1: "
                               "studies with labels for both; CT-FineBench: studies with questions in both)",
                     "time": time.strftime("%F %T")},
           "ctrate": ctrate(), "inhouse": inhouse("noft", a.inhouse_sizes), "inhouse_ft": inhouse("ft", a.inhouse_sizes)}
    if not a.inhouse_sizes:      # keep in-house size cells of an earlier --inhouse-sizes run
        for c in ("inhouse", "inhouse_ft"):
            for m in ("size F1", "Bin"):
                for s, v in old.get(c, {}).get(m, {}).items():
                    if "diff" in v:
                        res[c][m][s] = v
    OUT.write_text(json.dumps(res, indent=1))
    print(f"wrote {OUT} ({time.time() - t0:.0f}s)")
    for c in ("ctrate", "inhouse", "inhouse_ft"):
        for m, d in res[c].items():
            for s, v in d.items():
                if "diff" in v:
                    print(f"  {c:10s} {m:12s} {s:26s} {v['score']:6.1f} - {v['tw_score']:6.1f} = {v['diff']:+6.1f} "
                          f"[{v['lo']:+6.1f}, {v['hi']:+6.1f}] p {v['p']:.3f} n {v['n']}")


if __name__ == "__main__":
    main()
