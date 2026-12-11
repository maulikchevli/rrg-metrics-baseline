"""Does the in-house NIfTI affine's z direction match the image content? (CPU, ~10 min; run by the launcher job
orientation.check, arms/orientation.py, or from a normal shell; the in-house data is not readable from the development sandbox.)
Not a gate: nothing waits on it (the gate is vista_zfix.sanity). It confirms or contradicts orientation/zfix.tsv.

Background: VISTA labels of in-house volumes whose header says L,P,I put the liver at low raw k and the trachea at high raw
k (as in the L,P,S volumes), but label the lung slices next to the liver as UPPER lobe and give tiny hearts. That fits raw
data that actually runs inferior -> superior under a header that says inferior. This script checks it three ways:

  1. axcode counts over all 2,953 test NIfTI headers (and whether they equal the 'header' column of
     vista_content_table.tsv next to the zfix table)
  2. a sample (default 18 L,P,I + 6 L,P,S + all odd codes up to 4): raw-array coronal mid-slices with raw k upwards
     (coronal_sheet.png), VISTA label grid == image grid, VISTA organ centroids in raw k; plus the organ-order vote of the
     whole cohort from vista_content_table.tsv, per header code
  3. a few volumes (default 6) against their DICOM series: which DICOM slice (lowest or highest ImagePositionPatient z)
     the NIfTI's raw slice k=0 equals pixel-for-pixel (best of the 4 in-plane flips; the series with the NIfTI's slice
     count), versus where the NIfTI header puts k=0. dicom_agrees_with_zfix = header_matches_pixels == (flip_z == 0).
     A DICOM read problem is recorded per volume and never fails the run.

    umask 007; MPLCONFIGDIR=<derived>/tmp/orientation_mpl /workspace/.venvs/lexpert/bin/python orientation_check.py \
        [--n-lpi 18 --n-lps 6 --dicom 6] [--zfix TSV] [--out-dir DIR] [--png-dir DIR]

Outputs (text) in --out-dir (default runs/external_baselines/inhouse_rerun/orientation): summary.json (complete,
verdict, passed [only when a DICOM comparison succeeded], header counts, VISTA-content agreement per header code, DICOM
results with dicom_agrees_with_zfix per checked volume, read errors), summary.txt, summary.tsv, axcodes.json.
coronal_sheet.png shows CT pixels: in-house image data, so it goes to --png-dir (default <derived>/orientation, mode
0770), which must lie inside the derived root (env IM_DERIVED, else /workspace/data/inhouse/derived_inhouse_rerun).
Exit 1 (summary.json with complete=false) only if the headers cannot be read at all; the launcher's done check wants
complete=true and summary.json newer than the zfix table.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "runs/external_baselines/inhouse_rerun/orientation"
DERIVED = Path(os.environ.get("IM_DERIVED", "/workspace/data/inhouse/derived_inhouse_rerun"))
MANIFEST = Path("/workspace/code/text_route/report_writer/data/cohorts/inhouse_seg_manifest.csv")
VISTA = Path("/workspace/data/vista_multilabels/inhouse_test")
PARQUET = Path("/workspace/data/inhouse/explore/cohort_test.parquet")
LAB = {"liver": [1], "heart": [115], "trachea": [57], "lungs": [28, 29, 30, 31, 32], "upper_lobes": [28, 30],
       "lower_lobes": [29, 32]}
AMBIGUOUS_RATIO = 0.7      # k=0 vs the two DICOM end slices: min / max MAD above this -> no decision


def axcodes(img):
    return "".join(nib.aff2axcodes(img.affine))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_tsv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def vista_stats(acc, img, vista_dir):
    p = vista_dir / acc / f"{acc}_trans.nii.gz"
    if not p.exists():
        return {"vista": "missing"}
    lab = nib.load(str(p))
    r = {"vista_same_grid": lab.shape == img.shape and np.allclose(lab.affine, img.affine, atol=1e-3),
         "vista_mtime_after_nifti": p.stat().st_mtime >= Path(img.get_filename()).stat().st_mtime}
    a = np.asarray(lab.dataobj)
    vox_ml = float(np.prod(lab.header.get_zooms()[:3])) / 1000
    for name, ids in LAB.items():
        m = np.isin(a, ids)
        n = int(m.sum())
        r[f"{name}_ml"] = round(n * vox_ml, 1)
        r[f"{name}_k"] = round(float(np.nonzero(m)[2].mean()), 1) if n else None
    if r["liver_k"] is not None and r["trachea_k"] is not None:   # organs follow tissue -> content says k runs this way
        r["content_k_toward"] = "S" if r["trachea_k"] > r["liver_k"] else "I"
    if r["upper_lobes_k"] is not None and r["lower_lobes_k"] is not None:   # lobes follow what VISTA believed
        r["vista_upper_lobe_toward"] = "S" if r["upper_lobes_k"] > r["lower_lobes_k"] else "I"
    return r


def _mad(px, k0):
    """mean |DICOM - NIfTI k=0| over the 4 in-plane flips (and the transpose if the shapes are swapped); None if no
    orientation of k0 has the DICOM slice's shape"""
    cands = [k0, k0[::-1], k0[:, ::-1], k0[::-1, ::-1]]
    cands += [c.T for c in cands]
    m = [float(np.abs(px - c).mean()) for c in cands if c.shape == px.shape]
    return round(min(m), 2) if m else None


def dicom_check(acc, img, dicom_dir):
    import pydicom
    files = [p for p in Path(dicom_dir).rglob("*") if p.is_file()]
    hdr = []
    for p in files:
        try:
            d = pydicom.dcmread(str(p), stop_before_pixels=True)
            hdr.append((float(d.ImagePositionPatient[2]), int(getattr(d, "InstanceNumber", 0) or 0), str(p),
                        str(getattr(d, "SeriesInstanceUID", ""))))
        except Exception:  # noqa: BLE001  (not a DICOM image file)
            continue
    arr = np.asarray(img.dataobj)
    nk = arr.shape[2]
    series = Counter(s for *_, s in hdr)
    if not series:
        return {"dicom": f"no readable DICOM image files under {dicom_dir} ({len(files)} files)"}
    uid = min(series, key=lambda s: (abs(series[s] - nk), -series[s]))   # the series with the NIfTI's slice count
    hdr = sorted(h for h in hdr if h[3] == uid)
    if len(hdr) < 3:
        return {"dicom": f"only {len(hdr)} readable files in the best series ({len(series)} series)"}
    k0 = arr[:, :, 0].T.astype(np.float32)          # [y, x] like a DICOM pixel_array (rows = y, cols = x)
    res = {"dicom_files": len(hdr), "dicom_series": len(series), "nifti_slices": nk, "dicom_zmin": hdr[0][0],
           "dicom_zmax": hdr[-1][0], "instance_at_zmin": hdr[0][1], "instance_at_zmax": hdr[-1][1]}
    for tag, (z, inst, p, _) in (("zmin", hdr[0]), ("zmax", hdr[-1])):
        d = pydicom.dcmread(p)
        px = d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1)) + float(getattr(d, "RescaleIntercept", 0))
        mad = _mad(px, k0)
        res[f"k0_vs_{tag}_mad"] = mad if mad is not None else f"shape {px.shape} vs {k0.shape}"
    world_k0 = (img.affine @ [0, 0, 0, 1])[2]       # RAS z == LPS z (S positive in both)
    world_kn = (img.affine @ [0, 0, nk - 1, 1])[2]
    res["header_z_k0"], res["header_z_klast"] = round(float(world_k0), 1), round(float(world_kn), 1)
    m = {t: res[f"k0_vs_{t}_mad"] for t in ("zmin", "zmax") if isinstance(res[f"k0_vs_{t}_mad"], float)}
    if len(m) < 2:
        res["dicom"] = "pixel shapes differ from the NIfTI slice"
        return res
    ratio = min(m.values()) / max(max(m.values()), 1e-6)
    res["mad_ratio"] = round(ratio, 3)
    if ratio > AMBIGUOUS_RATIO:
        res["dicom"] = f"ambiguous: k=0 is about as close to both end slices (MAD ratio {ratio:.2f})"
        return res
    res["k0_is_dicom"] = min(m, key=m.get)
    res["header_puts_k0_at"] = "zmin" if world_k0 < world_kn else "zmax"
    res["header_matches_pixels"] = res["k0_is_dicom"] == res["header_puts_k0_at"]
    return res


def dicom_dirs_of(index):
    """accnr -> DICOM series dir from the cohort parquet (accnr, path) or a TSV with those columns (tests)"""
    if str(index).endswith(".tsv"):
        return {r["accnr"]: r["path"] for r in read_tsv(index)}
    import pandas as pd
    df = pd.read_parquet(index, columns=["accnr", "path"])
    return dict(zip(df["accnr"].astype(str), df["path"].astype(str)))


def content_table_votes(path):
    """whole-cohort organ-order vote per header code from vista_content_table.tsv (what make_zfix.py decided from)"""
    out = {}
    for r in read_tsv(path):
        e = out.setdefault(r.get("header", "?"), {"n": 0, "with_vote": 0, "content_agrees_with_header": 0})
        e["n"] += 1
        h, c = r.get("header_k_toward", ""), r.get("content_k_toward", "")
        if h in ("S", "I") and c in ("S", "I"):
            e["with_vote"] += 1
            e["content_agrees_with_header"] += int(h == c)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["n"]))


def verdict_of(checked, errors, zinfo):
    """-> (verdict line, passed or None)"""
    agree = [r for r in checked if r["dicom_agrees_with_zfix"]]
    bad = [r for r in checked if not r["dicom_agrees_with_zfix"]]
    f1 = sum(r["flip_z"] == 1 for r in checked)
    if bad:
        return (f"zfix.tsv CONTRADICTED by DICOM pixels in {len(bad)}/{len(checked)} checked volumes "
                f"({', '.join(r['accnr'] + ' ' + r['header'] + ' flip_z=' + str(r['flip_z']) for r in bad[:4])}): "
                "stop and review before generation (make_zfix.py --rule none if the headers are right; README "
                "'orientation table changed')"), False
    if checked:
        return (f"zfix.tsv CONFIRMED by DICOM pixels: {len(agree)}/{len(checked)} checked volumes agree ({f1} with "
                f"flip_z=1, {len(checked) - f1} with flip_z=0; {len(errors)} not comparable)"), True
    return (f"INCONCLUSIVE: no DICOM pixel comparison succeeded ({len(errors)} recorded problem(s)); zfix.tsv "
            f"({zinfo.get('flip_z_1')} of {zinfo.get('n')} flipped) rests on the VISTA organ order alone"), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-lpi", type=int, default=18)
    ap.add_argument("--n-lps", type=int, default=6)
    ap.add_argument("--dicom", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--zfix", default=os.environ.get("INHOUSE_ZFIX_TABLE") or str(OUT / "zfix.tsv"))
    ap.add_argument("--out-dir", default=str(OUT), help="text outputs (summary.json, ...)")
    ap.add_argument("--png-dir", default=str(DERIVED / "orientation"), help="coronal_sheet.png (CT pixels)")
    ap.add_argument("--derived-root", default=str(DERIVED), help="--png-dir must lie inside it")
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--vista-dir", default=str(VISTA))
    ap.add_argument("--dicom-index", default=str(PARQUET), help="parquet (accnr, path) or TSV with those columns")
    a = ap.parse_args()
    out_dir, png_dir = Path(a.out_dir), Path(a.png_dir).resolve()
    root = Path(a.derived_root).resolve()
    if png_dir != root and root not in png_dir.parents:
        raise SystemExit(f"--png-dir {png_dir} is outside the derived root {root}: the coronal sheet shows CT pixels "
                         "(in-house image data stays in the restricted tree)")
    os.umask(0o007)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    zrows = read_tsv(a.zfix)
    flip = {r["accnr"]: int(r["flip_z"]) for r in zrows}
    zinfo = {"path": str(a.zfix), "sha256": sha256(a.zfix), "n": len(zrows), "flip_z_1": sum(flip.values()),
             "source_counts": dict(Counter(r.get("source", "") for r in zrows).most_common())}
    ctab = Path(a.zfix).with_name("vista_content_table.tsv")
    tab_hdr = {r["accnr"]: r.get("header", "") for r in read_tsv(ctab)} if ctab.is_file() else {}

    rows = list(csv.DictReader(open(a.manifest, newline="", encoding="utf-8")))
    print(f"{len(rows)} manifest rows; reading headers", flush=True)
    codes = {}
    for r in rows:
        try:
            codes[r["VolumeName"]] = axcodes(nib.load(r["nifti_path"]))
        except Exception as e:  # noqa: BLE001
            codes[r["VolumeName"]] = f"ERR {type(e).__name__}"
    cnt = Counter(codes.values())
    n_err = sum(v.startswith("ERR") for v in codes.values())
    json.dump({"counts": cnt, "per_volume": codes}, open(out_dir / "axcodes.json", "w"), indent=1)
    print("axcodes:", dict(cnt.most_common()), flush=True)
    acc_of = {v: (v[:-7] if v.endswith(".nii.gz") else v) for v in codes}
    hv = [(acc_of[v], c) for v, c in codes.items() if not c.startswith("ERR") and acc_of[v] in tab_hdr]
    hdr_vs_tab = {"n": len(hv), "agree": sum(tab_hdr[x] == c for x, c in hv),
                  "differ": [f"{x}: header {c}, table {tab_hdr[x]}" for x, c in hv if tab_hdr[x] != c][:10]}
    base = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "zfix": zinfo, "manifest": str(a.manifest),
            "header_counts": dict(cnt.most_common()), "header_unreadable": n_err, "header_vs_content_table": hdr_vs_tab}
    if not rows or n_err == len(rows):
        why = f"{n_err}/{len(rows)} NIfTI headers unreadable from this shell"
        json.dump({**base, "complete": False, "verdict": f"FAILED: {why}", "reasons": [why]},
                  open(out_dir / "summary.json", "w"), indent=1)
        print(f"FAILED: {why}", flush=True)
        return 1

    rnd = random.Random(a.seed)
    by = {}
    for v, c in codes.items():
        by.setdefault(c, []).append(v)
    pick = rnd.sample(by.get("LPI", []), min(a.n_lpi, len(by.get("LPI", [])))) + \
        rnd.sample(by.get("LPS", []), min(a.n_lps, len(by.get("LPS", []))))
    pick += [v for c, vs in by.items() if c not in ("LPI", "LPS") and not c.startswith("ERR") for v in vs][:4]
    path = {r["VolumeName"]: r["nifti_path"] for r in rows}

    dicom_dirs, dicom_errors = {}, []
    if a.dicom:
        try:
            dicom_dirs = dicom_dirs_of(a.dicom_index)
        except Exception as e:  # noqa: BLE001  (recorded, never fatal)
            dicom_errors.append({"accnr": "*", "error": f"DICOM index {a.dicom_index}: {type(e).__name__}: {e}"})
    dicom_pick = set([v for v in pick if codes[v] == "LPI"][: (a.dicom + 1) // 2] +
                     [v for v in pick if codes[v] == "LPS"][: a.dicom // 2])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ncol = 6
    nrow = max(1, (len(pick) + ncol - 1) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 4.2 * nrow))
    axs = np.atleast_1d(axs).ravel()
    out, checked = [], []
    for i, v in enumerate(pick):
        acc = acc_of[v]
        r = {"accnr": acc, "header": codes[v], "flip_z": flip.get(acc)}
        try:
            img = nib.load(path[v])
            arr = np.asarray(img.dataobj)
            zx, zy, zz = img.header.get_zooms()[:3]
            cor = arr[:, arr.shape[1] // 2, :].T                       # rows = raw k, cols = raw x
            axs[i].imshow(cor, cmap="gray", vmin=-1000, vmax=400, origin="lower", aspect=zz / zx)
            r.update(shape="x".join(map(str, arr.shape)), zooms=",".join(f"{z:.2f}" for z in (zx, zy, zz)))
        except Exception as e:  # noqa: BLE001
            r["error"] = f"ERR {type(e).__name__}: {e}"
            img = None
        axs[i].set_title(f"{acc}\nheader {codes[v]} flip_z={r['flip_z']} (raw k up)", fontsize=8)
        axs[i].axis("off")
        if img is not None:
            try:
                r.update(vista_stats(acc, img, Path(a.vista_dir)))
            except Exception as e:  # noqa: BLE001
                r["vista"] = f"ERR {type(e).__name__}: {e}"
            if v in dicom_pick:
                if acc not in dicom_dirs:
                    r["dicom"] = "no DICOM dir in the index"
                else:
                    try:
                        r.update(dicom_check(acc, img, dicom_dirs[acc]))
                    except Exception as e:  # noqa: BLE001  (recorded, never fatal)
                        r["dicom"] = f"ERR {type(e).__name__}: {e}"
                if "header_matches_pixels" in r and r["flip_z"] is not None:
                    r["dicom_agrees_with_zfix"] = r["header_matches_pixels"] == (r["flip_z"] == 0)
                    checked.append({k: r.get(k) for k in ("accnr", "header", "flip_z", "k0_is_dicom", "header_puts_k0_at",
                                                          "header_matches_pixels", "dicom_agrees_with_zfix",
                                                          "k0_vs_zmin_mad", "k0_vs_zmax_mad", "mad_ratio")})
                else:
                    dicom_errors.append({"accnr": acc, "error": r.get("dicom") or r.get("error") or
                                         ("not in zfix.tsv" if r["flip_z"] is None else "no decision")})
        elif v in dicom_pick:
            dicom_errors.append({"accnr": acc, "error": r["error"]})
        hdr_toward = codes[v][2] if len(codes[v]) == 3 else "?"
        r["header_k_toward"] = hdr_toward
        r["header_agrees_with_content"] = r.get("content_k_toward") == hdr_toward if r.get("content_k_toward") else None
        out.append(r)
        print(json.dumps(r), flush=True)
    for j in range(len(pick), len(axs)):
        axs[j].axis("off")
    fig.tight_layout()
    sheet = None
    try:
        png_dir.mkdir(parents=True, exist_ok=True, mode=0o770)
        sheet = png_dir / "coronal_sheet.png"
        fig.savefig(sheet, dpi=70)
    except OSError as e:
        print(f"WARNING: coronal sheet not written to {png_dir}: {e}", flush=True)
        sheet = None

    keys = sorted({k for r in out for k in r})
    with open(out_dir / "summary.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, delimiter="\t")
        w.writeheader()
        w.writerows(out)
    lines, sample, reasons = [f"axcodes over {len(codes)} headers: {dict(cnt.most_common())}", ""], {}, []
    cohort = content_table_votes(ctab) if ctab.is_file() else {}
    for c in sorted({r["header"] for r in out}):
        rs = [r for r in out if r["header"] == c]
        agree = [r["header_agrees_with_content"] for r in rs if r["header_agrees_with_content"] is not None]
        hm = [r["heart_ml"] for r in rs if r.get("heart_ml") is not None]
        dc = [r["header_matches_pixels"] for r in rs if "header_matches_pixels" in r]
        dz = [r["dicom_agrees_with_zfix"] for r in rs if "dicom_agrees_with_zfix" in r]
        sample[c] = {"n": len(rs), "with_vote": len(agree), "content_agrees_with_header": sum(agree),
                     "median_heart_ml": float(np.median(hm)) if hm else None,
                     "vista_same_grid": sum(bool(r.get("vista_same_grid")) for r in rs),
                     "dicom_checked": len(dc), "dicom_header_right": sum(dc), "dicom_agrees_with_zfix": sum(dz)}
        lines.append(f"header {c}: n={len(rs)}; VISTA organs say header z is right in {sum(agree)}/{len(agree)}; "
                     f"median VISTA heart {np.median(hm) if hm else float('nan'):.0f} mL; "
                     f"DICOM pixel match says header right in {sum(dc)}/{len(dc)} (agrees with zfix.tsv "
                     f"{sum(dz)}/{len(dz)}); VISTA grid == NIfTI grid in "
                     f"{sum(bool(r.get('vista_same_grid')) for r in rs)}/{len(rs)}")
        co = cohort.get(c) or {}
        reasons.append(f"{c}: VISTA organ order agrees with the header in {sum(agree)}/{len(agree)} sampled"
                       + (f", {co['content_agrees_with_header']}/{co['with_vote']} of the cohort" if co else "")
                       + (f"; DICOM header right {sum(dc)}/{len(dc)}, agrees with zfix.tsv {sum(dz)}/{len(dz)}" if dc else ""))
    verdict, passed = verdict_of(checked, dicom_errors, zinfo)
    lines += ["", f"verdict: {verdict}"]
    if dicom_errors:
        lines.append("DICOM problems (recorded, not fatal): " + "; ".join(f"{e['accnr']}: {e['error']}"
                                                                         for e in dicom_errors[:6]))
    lines += ["", f"coronal_sheet.png ({sheet or 'not written'}): raw k runs UP in every panel. If the neck is at the "
              "top and the liver at the bottom, raw k runs toward the head (S), whatever the header says."]
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    s = {**base, "complete": True, "verdict": verdict, "reasons": reasons,
         "vista_content": {"sample": sample, "cohort_table": cohort},
         "dicom": {"n_picked": len(dicom_pick), "n_checked": len(checked),
                   "n_agree_with_zfix": sum(r["dicom_agrees_with_zfix"] for r in checked),
                   "checked": checked, "errors": dicom_errors},
         "dicom_agrees_with_zfix": {r["accnr"]: r["dicom_agrees_with_zfix"] for r in checked},
         "coronal_sheet": str(sheet) if sheet else None, "secs": round(time.time() - t0)}
    if passed is not None:
        s["passed"] = passed
    tmp = out_dir / f".summary.json.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(s, indent=1, default=str) + "\n")
    os.replace(tmp, out_dir / "summary.json")
    print("\n".join(lines))
    print(f"\nwrote {out_dir} (text) and {sheet or 'no coronal sheet'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
