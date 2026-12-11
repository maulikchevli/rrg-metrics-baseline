"""Paired patient-level tests behind main.tex's two explicit significance claims (Results, 'The Blind Spot of Standard
Metrics' and 'The Image Route and Comparison'):

  1. FORA, measurement modules on minus off: "its macro-F1, CT-FineBench and lobe F1 change by at most 1.1 points on
     either cohort, but its size F1 drops from 22.7 to 17.8 on CT-RATE and from 16.8 to 13.5 on the in-house cohort
     (paired bootstrap, p<0.01 on both cohorts)"
  2. in-house, no in-house fine-tuning: mask-pooled image route minus FORA, lobe F1 ("does not differ significantly")

No script for either test was found in the repository (the claims carry no source), so both are computed here with
paired_vs_tw.py's cell (same patient draws for both systems, B = 1000, seed 20261007; p = 2 x share of resamples with
the other sign, capped at 1). In-house linked sizes need the in-house report texts: run with --inhouse-sizes only in a
shell that may read them.

    OMP_NUM_THREADS=1 PYTHONPATH=<repo> python3 significance.py [--inhouse-sizes]  -> significance.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired_vs_tw as P  # noqa: E402

C = P.C
OUT = HERE / "significance.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inhouse-sizes", action="store_true")
    a = ap.parse_args()
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    res = {"_meta": {"B": C.B, "seed": C.SEED, "bootstrap": "paired, patient level"}}
    on, off = ("FORA", "fora_meas", "ct_new"), ("FORA (meas. off)", "fora", "ct_new")
    # ---- 1. FORA on - off, CT-RATE
    keys, V, L = P.size_vectors("ctrate", [on, off], need_loc=True)
    ct = {"macro-F1": P.label_cell(P.ct_labels("fora_meas", "ct_new"), P.ct_labels("fora", "ct_new")),
          "CT-FineBench": P.ctfb_cell(P.ctfb_per_study("fora_meas", "ct_new"), P.ctfb_per_study("fora", "ct_new")),
          "lobe F1": P.loc_cell(L["FORA"], L["FORA (meas. off)"], keys, "aware_lobe"),
          "size F1": P.size_cell(V["FORA"], V["FORA (meas. off)"], keys, "size F1")}
    # ---- 1. FORA on - off, in-house
    ion, ioff = ("FORA", "fora_meas", "ih_new"), ("FORA (meas. off)", "fora", "ih_new")
    k1, l1 = P.ih_loc("fora_meas", "ih_new")
    k2, l2 = P.ih_loc("fora", "ih_new")
    assert k1 == k2

    def ih_ctfb(stem):
        return json.loads((P.SC / f"inhouse_missing_{stem}/per_scan/inhouse_{stem}_inhouse_ctfb.json").read_text())["per_study"]
    ih = {"macro-F1": P.label_cell(P.ih_labels("fora_meas", "ih_new"), P.ih_labels("fora", "ih_new")),
          "CT-FineBench": P.ctfb_cell(ih_ctfb("fora_meas"), ih_ctfb("fora")),
          "lobe F1": P.loc_cell(l1, l2, k1, "aware_lobe")}
    if a.inhouse_sizes:
        kk, VV, _ = P.size_vectors("inhouse", [ion, ioff], need_loc=False)
        ih["size F1"] = P.size_cell(VV["FORA"], VV["FORA (meas. off)"], kk, "size F1")
    else:
        ih["size F1"] = (old.get("fora_on_minus_off", {}).get("inhouse", {}).get("size F1")
                         or {"pending": "needs the in-house report texts: run significance.py --inhouse-sizes"})
    res["fora_on_minus_off"] = {"ctrate": ct, "inhouse": ih}
    # ---- 2. in-house, no-FT mask-pooled image route - FORA (lobe F1; size F1 with --inhouse-sizes)
    kf, lf = P.ih_loc("fora_meas", "ih_new")
    blk = {}
    for name, stem in (("Lesion pool", "lesion_noft_zfix"), ("Anatomy pool", "anat_noft_zfix"),
                       ("Global (Perceiver)", "global_noft_zfix")):
        k, l = P.ih_loc(stem, "ih_new")
        assert k == kf
        blk[f"{name} - FORA, lobe F1"] = P.loc_cell(l, lf, k, "aware_lobe")
    if a.inhouse_sizes:
        rows = [("Lesion pool", "lesion_noft_zfix", "ih_new"), ("Anatomy pool", "anat_noft_zfix", "ih_new"), ion]
        kk, VV, _ = P.size_vectors("inhouse", rows, need_loc=False)
        for n in ("Lesion pool", "Anatomy pool"):
            blk[f"{n} - FORA, size F1"] = P.size_cell(VV[n], VV["FORA"], kk, "size F1")
    res["inhouse_maskpool_minus_fora"] = {"inhouse": blk}
    # ---- 3. every row minus the report of another patient ("no better than the wrong-patient report")
    systems = P.CT_PUB + P.CT_IMG + [P.CT_TW, ("Template", "sym_raw_ofix", "stored"), ("Prompted writer", "sym_prompt_2b_ofix", "stored")]
    keys, V, L = P.size_vectors("ctrate", systems, need_loc=True)
    ctl_lab = P.control_labels("ctrate")
    vc = {"macro-F1": {}, "lobe F1": {}, "size F1": {}}
    for name, key, how in systems:
        vc["macro-F1"][name] = P.label_cell(P.ct_labels(key, how), ctl_lab)
        vc["lobe F1"][name] = P.loc_cell(L[name], L[P.CONTROL], keys, "aware_lobe")
        vc["size F1"][name] = {"note": "no sizes"} if name in P.NO_SIZES else P.size_cell(V[name], V[P.CONTROL], keys, "size F1")
    ih_rows = P.IH_PUB + P.IH_IMG["noft"] + P.IH_IMG["ft"] + [P.IH_TW["noft"], P.IH_TW["ft"],
                                                                ("Template", "symbolic_raw_zfix", "ih_new"),
                                                                ("Prompted writer", "symbolic_prompt_zfix", "ih_new")]
    kc, lc = P.ih_loc(None, "stored")
    ih_ctl = P.control_labels("inhouse")
    vi = {"macro-F1": {}, "lobe F1": {}}
    for name, key, how in ih_rows:
        nm = name + (" (FT)" if key.endswith("_ft_zfix") and "(FT)" not in name else "")
        vi["macro-F1"][nm] = P.label_cell(P.ih_labels(key, how), ih_ctl)
        k, l = P.ih_loc(key, how)
        assert k == kc
        vi["lobe F1"][nm] = P.loc_cell(l, lc, k, "aware_lobe")
    res["minus_wrong_patient_report"] = {"ctrate": vc, "inhouse": vi}
    # ---- 4. "NV-Reason-CT and Astra identify lobes more accurately than our mask-pooled route"
    cmp4 = {}
    for name in ("NV-Reason-CT", "Astra", "FORA"):
        cmp4[f"{name} - Lesion pool, lobe F1"] = P.loc_cell(L[name], L["Lesion pool"], keys, "aware_lobe")
    res["published_minus_lesion_pool"] = {"ctrate": cmp4}
    OUT.write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if k.startswith("_"):
            continue
        for kk_, vv in v.items():
            for m, c in vv.items():
                if "diff" in c:
                    print(f"{k:28s} {kk_:34s} {m:13s} {c['score']:6.1f} - {c['tw_score']:6.1f} = {c['diff']:+5.1f} "
                          f"[{c['lo']:+5.1f}, {c['hi']:+5.1f}] p {c['p']:.3f} n {c['n']}")
                else:
                    print(f"{k:28s} {kk_:34s} {m:13s} {c}")


if __name__ == "__main__":
    main()
