"""In-house TEST worksheets (records_test_v2) on orientation-corrected inputs: the stored recipe
(text_route/pipeline/rebuild_records.py = report_writer/record.py main() with every mask and the CT reoriented to closest
canonical on one grid; orchestrate_ofix.py job ih_records_test, run with record.py's default --colipri-npz/--ext-npz),
imported UNCHANGED, with exactly one change, the orientation of the inputs:

  * CT: rebuild_records reads the in-house NIfTI with nibabel.load at two places (the reference grid in build_record and
    load_ct_hu for the nodule HU). Here both go through inhouse_rerun/orient.load (corrected affine for flip_z=1), via a
    module-local nibabel shim in rebuild_records' namespace (nibabel.load itself is never patched: orient.load calls it).
  * masks: VISTA organs (the 25 TS_TO_VISTA names) come from ZP.split_dir(acc) (split_vista.py: corrected labels);
    effusion + nodule masks from ZP.lung_mask_dir(acc) (zfix seg component, made on corrected input, corrected affine),
    i.e. the manifest's mask_dir is ZP.lung_mask_dir(acc) and mio.ts_mask_path routes organ names to split_dir.
  * guard: every mask's canonical grid must equal the canonical grid of the CORRECTED CT. A mask that instead sits on the
    canonical grid of the UNCORRECTED header (flip_z=1) is stale (made on upside-down input) and fails the volume. Any
    other grid is resampled exactly as the stored recipe did (rebuild_records._to_ref) and counted in the provenance.

    <eval venv python> worksheets.py manifest                       runs/symbolic_zfix/inhouse/manifest_test_zfix.csv
    <eval venv python> worksheets.py run [--workers 64] [--volumes a,b]   records_test_v2 (+ .prov/ per record)
    <eval venv python> worksheets.py gate [--stored-control DIR]    anatomical gate -> worksheets_check.json (exit 1 = fail)
    python3 worksheets.py done [--quiet]                            records complete + current (resume / done check)
    python3 worksheets.py gate-ok                                   worksheets_check.json passed for the current records
    python3 worksheets.py progress                                  <current records>/<total>

Provenance (records_test_v2.prov/<acc>.json): flip_z, zfix sha256, CT path + raw/corrected axcodes, every mask read
(path, canonical grid == corrected CT grid, resampled), the split stamp and the effusion/nodule file stats; a record is
current only if the record exists and its provenance equals what the current inputs give (inputs_key).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

PROV_VERSION = 1
FAIL_DIR = C.ih("records_test_v2.fail")
SEG_FILES = ("pleural_effusion.nii.gz", "pericardial_effusion.nii.gz", "lung_nodules.nii.gz")


class StaleMask(RuntimeError):
    pass


def _zp():
    from inhouse_rerun.zfix.seg import paths as ZP
    return ZP


# ====================================================================================================================
# inputs key (what a current record must have been built from)
# ====================================================================================================================
def inputs_key(acc: str, nifti: str, zsha: str) -> dict:
    from inhouse_rerun import orient
    ZP = _zp()
    sd, ld = ZP.split_dir(acc), ZP.lung_mask_dir(acc)
    split = C.read_json(sd / "_split.json")
    seg = {}
    if ld.is_dir():
        for n in sorted(x for x in os.listdir(ld) if x.endswith(".nii.gz")):
            st = os.stat(ld / n)
            seg[n] = [st.st_size, st.st_mtime_ns]
    st = os.stat(nifti)
    return {"version": PROV_VERSION, "accnr": acc, "flip_z": int(orient.flip_z(acc)), "zfix_sha256": zsha,
            "nifti": str(nifti), "nifti_stat": [st.st_size, st.st_mtime_ns], "split_dir": str(sd), "split_stamp": split,
            "lung_mask_dir": str(ld), "lung_mask_files": seg}


# ====================================================================================================================
# the zfix patch of rebuild_records (installed in the parent before record.main forks its pool)
# ====================================================================================================================
_CTX: dict = {}


def _canon_grid(img):
    import nibabel as nib
    ornt = nib.orientations.io_orientation(img.affine)
    shape = tuple(int(img.shape[int(i)]) for i in ornt[:, 0])
    aff = img.affine @ nib.orientations.inv_ornt_aff(ornt, img.shape[:3])
    return shape, aff


def _same(g1, g2) -> bool:
    import numpy as np
    return g1[0] == g2[0] and np.allclose(g1[1], g2[1], atol=1e-3)


class _NibShim:
    """stands in for the name `nib` inside rebuild_records only: .load dispatches the CT to orient.load and guards masks;
    every other attribute is nibabel's own"""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, k):
        return getattr(self._real, k)

    def load(self, path, *a, **kw):
        from inhouse_rerun import orient
        p = os.path.realpath(str(path))
        if _CTX and p == _CTX["ct_real"]:
            _CTX["n_ct_loads"] += 1
            return orient.load(str(path), _CTX["acc"])
        img = self._real.load(str(path), *a, **kw)
        if _CTX:
            g = _canon_grid(img)
            on_ref = _same(g, _CTX["ref_grid"])
            on_raw = _same(g, _CTX["raw_grid"])
            if _CTX["flip_z"] and on_raw and not on_ref:
                raise StaleMask(f"stale mask on the UNCORRECTED header grid (made on upside-down input): "
                                f"{os.path.basename(str(path))} in {os.path.dirname(str(path))}")
            _CTX["masks"].append({"path": str(path), "on_corrected_grid": bool(on_ref),
                                  "axcodes": "".join(self._real.aff2axcodes(img.affine))})
        return img


def install(RR):
    """patch an imported rebuild_records module (RR) for the zfix inputs; returns RR"""
    import nibabel as nib
    import measurect_io as mio
    import record
    from inhouse_rerun import orient
    ZP = _zp()
    sys.path.insert(0, str(C.MB))
    from vista_adapter import TS_TO_VISTA
    organs = set(TS_TO_VISTA)
    if isinstance(RR.nib, _NibShim):
        return RR
    RR.nib = _NibShim(nib)

    rr_path = RR.ts_mask_path                                  # rebuild_records' own (VISTA ML fallback for CT-RATE)

    def ts_mask_path(mask_dir, roi):
        if roi in organs:
            if _CTX:
                return rr_path(str(_CTX["split_dir"]), roi)
            return rr_path(str(ZP.split_dir(os.path.basename(os.path.normpath(mask_dir)))), roi)
        return rr_path(mask_dir, roi)

    mio.ts_mask_path = ts_mask_path
    rr_build = record.build_record                             # = rebuild_records.build_record (sets the CT ref grid)

    def build_record(volume, mask_dir, colipri, *, ct_path=None, **kw):
        acc = C.accnr_of(volume)
        if not ct_path or not os.path.exists(ct_path):
            raise FileNotFoundError(f"{acc}: CT {ct_path} missing (the zfix worksheets need the CT reference grid)")
        if os.path.realpath(mask_dir) != os.path.realpath(ZP.lung_mask_dir(acc)):
            raise RuntimeError(f"{acc}: mask_dir {mask_dir} is not ZP.lung_mask_dir")
        raw = nib.load(ct_path)
        cor = orient.load(ct_path, acc)
        _CTX.clear()
        _CTX.update(acc=acc, flip_z=int(orient.flip_z(acc)), ct_real=os.path.realpath(ct_path),
                    raw_grid=_canon_grid(raw), ref_grid=_canon_grid(cor), split_dir=ZP.split_dir(acc), masks=[],
                    n_ct_loads=0, raw_axcodes="".join(nib.aff2axcodes(raw.affine)),
                    cor_axcodes="".join(nib.aff2axcodes(cor.affine)))
        rec = rr_build(volume, mask_dir, colipri, ct_path=ct_path, **kw)
        if _CTX["n_ct_loads"] < 1:
            raise RuntimeError(f"{acc}: the CT reference grid was not read through orient.load")
        prov = {"flip_z": _CTX["flip_z"], "raw_axcodes": _CTX["raw_axcodes"], "corrected_axcodes": _CTX["cor_axcodes"],
                "n_ct_loads": _CTX["n_ct_loads"], "n_resampled": int(RR._REF.get("n_resampled", 0)),
                "masks": _CTX["masks"], "n_items": len(rec.get("items", []))}
        _CTX["prov"] = prov
        return rec

    record.build_record = build_record
    if record._build_one is not _wrapped_build_one:
        _B1[0] = record._build_one
        record._build_one = _wrapped_build_one             # module level: Pool.imap_unordered pickles it by name
    return RR


_B1 = [None]
_ZSHA = [""]


def _wrapped_build_one(row):
    """record._build_one + provenance (records_test_v2.prov/<acc>.json) or a failure record (records_test_v2.fail/)"""
    acc = C.accnr_of(row["VolumeName"])
    _CTX.clear()
    try:
        key = inputs_key(acc, row["nifti_path"], _ZSHA[0])
        out = _B1[0](row)
    except Exception as e:  # noqa: BLE001  (inputs unreadable: one volume fails, the pool goes on)
        key, out = None, (row["VolumeName"], None, f"{type(e).__name__}: {e}"[:300])                                          # record.py: build_record + json.dump, or (v, None, why)
    prov = _CTX.get("prov")
    pp, fp = C.RECORDS_PROV / f"{acc}.json", FAIL_DIR / f"{acc}.json"
    if out[1] is not None and prov is not None:
        prov["inputs"] = key
        C.write_json(pp, prov)
        fp.unlink(missing_ok=True)
    else:
        pp.unlink(missing_ok=True)
        C.write_json(fp, {"accnr": acc, "error": str(out[2]), "time": C.now()})
    _CTX.clear()
    return out


def import_rr():
    sys.path[:0] = [str(C.LOC)]
    import rebuild_records as RR                               # patches measurect_io + record (stored recipe)
    return RR


# ====================================================================================================================
# commands
# ====================================================================================================================
def cmd_manifest(a):
    ZP = _zp()
    rows = C.manifest_rows()
    out = C.MANIFEST_ZFIX
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            r = dict(r)
            r["mask_dir"] = str(ZP.lung_mask_dir(C.accnr_of(r["VolumeName"])))
            w.writerow(r)
    C.say(f"manifest: {len(rows)} volumes -> {out} (mask_dir = ZP.lung_mask_dir; organs routed to ZP.split_dir)")
    return 0


def current_set(vols=None) -> tuple[dict, dict]:
    """({acc: True/False current}, {acc: reason}) for the cohort"""
    zsha = C.zfix_sha()
    nif = C.manifest_nifti()
    cur, why = {}, {}
    for acc in vols or C.cohort():
        rp, pp = C.RECORDS_V2 / f"{acc}.json", C.RECORDS_PROV / f"{acc}.json"
        if not rp.is_file() or not pp.is_file():
            cur[acc], why[acc] = False, "missing"
            continue
        prov = C.read_json(pp) or {}
        try:
            key = inputs_key(acc, nif[acc], zsha)
        except Exception as e:  # noqa: BLE001
            cur[acc], why[acc] = False, f"inputs: {type(e).__name__}: {e}"
            continue
        if prov.get("inputs") != key:
            cur[acc], why[acc] = False, "stale (inputs changed)"
        elif any(not m["on_corrected_grid"] for m in prov.get("masks", [])) and prov.get("n_resampled", 0) == 0:
            cur[acc], why[acc] = False, "mask off grid without resampling"
        else:
            cur[acc], why[acc] = True, "ok"
    return cur, why


def cmd_run(a):
    os.umask(0o007)
    C.require_recipe(["rebuild_records.py", "record.py"])
    os.environ.setdefault("OMP_NUM_THREADS", "2")              # stored: OMP_NUM_THREADS=2
    vols = [C.accnr_of(v) for v in a.volumes.split(",") if v.strip()] if a.volumes else C.cohort()
    if not C.MANIFEST_ZFIX.is_file():
        cmd_manifest(a)
    cur, why = current_set(vols)
    todo = [v for v in vols if not cur[v]]
    C.say(f"worksheets: {len(vols) - len(todo)}/{len(vols)} current, building {len(todo)}")
    if not todo:
        return cmd_done(argparse.Namespace(quiet=False, volumes=a.volumes))
    for v in todo:                                             # stale records never survive a partial rebuild
        for p in (C.RECORDS_V2 / f"{v}.json", C.RECORDS_PROV / f"{v}.json", FAIL_DIR / f"{v}.json"):
            if p.exists():
                p.unlink()
    rows = [r for r in C.manifest_rows(C.MANIFEST_ZFIX) if C.accnr_of(r["VolumeName"]) in set(todo)]
    sub = C.ih(f".manifest_todo_{os.getpid()}.csv")
    with open(sub, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    missing_dirs = [C.accnr_of(r["VolumeName"]) for r in rows if not os.path.isdir(r["mask_dir"])]
    if missing_dirs:
        C.say(f"WARNING: {len(missing_dirs)} volumes have no ZP.lung_mask_dir (record.py skips them): {missing_dirs[:5]}")
        for v in missing_dirs:
            C.write_json(FAIL_DIR / f"{v}.json", {"accnr": v, "error": "no ZP.lung_mask_dir (seg component output)",
                                                 "time": C.now()})
    C.RECORDS_V2.mkdir(parents=True, exist_ok=True)
    C.RECORDS_PROV.mkdir(parents=True, exist_ok=True)
    _ZSHA[0] = C.zfix_sha()
    RR = import_rr()
    install(RR)
    import record
    sys.argv = ["record.py", "--manifest", str(sub), "--out", str(C.RECORDS_V2), "--workers", str(a.workers)]
    try:
        record.main()
    finally:
        sub.unlink(missing_ok=True)
    return cmd_done(argparse.Namespace(quiet=False, volumes=a.volumes))


def cmd_done(a):
    vols = [C.accnr_of(v) for v in a.volumes.split(",") if v.strip()] if getattr(a, "volumes", "") else C.cohort()
    try:
        cur, why = current_set(vols)
    except Exception as e:  # noqa: BLE001
        if not a.quiet:
            print(f"done check failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    bad = [v for v in vols if not cur[v]]
    allowed = C.merge_tolerance(len(vols)) if len(vols) > 10 else 0
    # a missing worksheet is tolerated only as a RECORDED failure of a completed attempt (records_test_v2.fail/<acc>.json;
    # cmd_run clears those of the volumes it rebuilds, so a killed run leaves them unrecorded = not done), and never
    # when the failure is a stale mask (a seg/VISTA product on the uncorrected header: fix the inputs, do not skip them)
    fails = {v: (C.read_json(FAIL_DIR / f"{v}.json") or {}) for v in bad}
    unrec = [v for v in bad if not fails[v]]
    stale = [v for v in bad if "stale mask" in str(fails[v].get("error", ""))]
    ok = (len(bad) <= allowed and not any(why[v] != "missing" for v in bad) and not unrec and not stale)
    if not a.quiet:
        print(f"{len(vols) - len(bad)}/{len(vols)} worksheets current; not current {len(bad)} (allowed {allowed} "
              f"recorded failures; unrecorded {len(unrec)}, stale-mask failures {len(stale)}): "
              + ", ".join(f"{v} ({why[v]}{': ' + str(fails[v].get('error', ''))[:80] if fails[v] else ''})"
                          for v in bad[:5]))
    return 0 if ok else 1


def cmd_progress(a):
    try:
        cur, _ = current_set()
        print(f"{sum(cur.values())}/{len(cur)}")
    except Exception:  # noqa: BLE001
        print(f"?/{len(C.cohort())}")
    return 0


# ---------------------------------------------------------------- anatomical gate
GATE = {"lobe_third_min": 0.85, "arch_minus_desc_min_mm": 1.5, "min_nodules": 30, "min_aorta": 30}


def anat_stats(rec_dir: Path, zt: dict) -> dict:
    """per flip_z stratum: share of upper-lobe nodules in the upper (vs lower) third, of lower-lobe nodules in the lower
    third, and the aorta station medians (the arch is the top 20 mm by the header's S: an upside-down worksheet puts it
    at the diaphragm). Upright references (stored flip_z=0 worksheets): 0.94 / 0.93; arch 30.6 vs descending 26.1 mm."""
    import statistics
    S = {}
    for p in sorted(Path(rec_dir).glob("*.json")):
        acc = p.name[:-5]
        if acc not in zt:
            continue
        s = S.setdefault(str(zt[acc]), {"uu": 0, "ul": 0, "ll": 0, "lu": 0, "arch": [], "descending": [],
                                        "ascending": [], "n_records": 0})
        s["n_records"] += 1
        for it in json.loads(p.read_text()).get("items", []):
            if it.get("finding_type") == "nodule" and it.get("location") and it.get("third") in ("upper", "lower"):
                up = it["location"] in ("RUL", "LUL")
                lo = it["location"] in ("RLL", "LLL")
                th = it["third"]
                if up:
                    s["uu" if th == "upper" else "ul"] += 1
                if lo:
                    s["ll" if th == "lower" else "lu"] += 1
            if it.get("finding_type") == "aorta" and it.get("location") in ("arch", "descending", "ascending"):
                s[it["location"]].append(float(it["size_mm"]))
    out = {}
    for f, s in S.items():
        nu, nl = s["uu"] + s["ul"], s["ll"] + s["lu"]
        med = {k: (statistics.median(s[k]) if s[k] else None) for k in ("arch", "descending", "ascending")}
        out[f] = {"n_records": s["n_records"], "upper_lobe_upper_third": s["uu"] / nu if nu else None, "n_upper": nu,
                  "lower_lobe_lower_third": s["ll"] / nl if nl else None, "n_lower": nl,
                  "aorta_median_mm": med, "n_arch": len(s["arch"]), "n_descending": len(s["descending"]),
                  "arch_minus_descending_mm": (med["arch"] - med["descending"])
                  if med["arch"] is not None and med["descending"] is not None else None}
    return out


def judge(st: dict) -> tuple[bool, list]:
    reasons, ok = [], True
    for f, s in sorted(st.items()):
        for k, n in (("upper_lobe_upper_third", "n_upper"), ("lower_lobe_lower_third", "n_lower")):
            v = s[k]
            if s[n] < GATE["min_nodules"] or v is None:
                reasons.append(f"flip_z={f} {k}: only {s[n]} nodules (not judged)")
                continue
            good = v >= GATE["lobe_third_min"]
            ok &= good
            reasons.append(f"{'ok' if good else 'FAIL'} flip_z={f} {k}: {v:.3f} (need >= {GATE['lobe_third_min']}, "
                           f"n={s[n]})")
        d = s["arch_minus_descending_mm"]
        if d is None or min(s["n_arch"], s["n_descending"]) < GATE["min_aorta"]:
            reasons.append(f"flip_z={f} arch-descending: too few stations (not judged)")
        else:
            good = d >= GATE["arch_minus_desc_min_mm"]
            ok &= good
            reasons.append(f"{'ok' if good else 'FAIL'} flip_z={f} aorta median arch - descending: {d:+.1f} mm "
                           f"(need >= {GATE['arch_minus_desc_min_mm']:+.1f}; arch n={s['n_arch']})")
    return ok, reasons


def cmd_gate(a):
    zt = C.zfix_table()
    rc_done = cmd_done(argparse.Namespace(quiet=True, volumes=""))
    st = anat_stats(C.RECORDS_V2, zt)
    ok, reasons = judge(st)
    for f in ("0", "1"):                                       # both strata must be present and judged
        if f not in st:
            ok = False
            reasons.append(f"FAIL flip_z={f}: no records")
    prov = [C.read_json(p) or {} for p in sorted(C.RECORDS_PROV.glob("*.json"))]
    off_grid = sum(1 for p in prov if any(not m.get("on_corrected_grid") for m in p.get("masks", [])))
    n_res = sum(int(p.get("n_resampled", 0) > 0) for p in prov)
    flip_mismatch = sum(1 for p in prov if p.get("inputs", {}).get("flip_z") != p.get("flip_z"))
    if rc_done != 0:
        ok = False
        reasons.append("FAIL worksheets not complete/current (worksheets.py done)")
    if flip_mismatch:
        ok = False
        reasons.append(f"FAIL {flip_mismatch} records with inconsistent flip_z provenance")
    ctrl = {}
    if a.stored_control and Path(a.stored_control).is_dir():      # positive control: the stored (upside-down) worksheets
        cst = anat_stats(Path(a.stored_control), zt)
        cok, creasons = judge({k: v for k, v in cst.items() if k == "1"})
        ctrl = {"dir": a.stored_control, "stats": cst, "flip_z1_passes": cok, "reasons": creasons}
        if cok:
            ok = False
            reasons.append("FAIL positive control: the stored upside-down worksheets pass the gate (no power)")
        else:
            reasons.append("ok positive control: the stored flip_z=1 worksheets fail the gate")
    fp, _ = C.records_fingerprint(C.RECORDS_V2)
    rec = {"time": C.now(), "passed": bool(ok), "reasons": reasons, "thresholds": GATE, "stats": st,
           "records_fingerprint": fp, "n_records": len(list(C.RECORDS_V2.glob("*.json"))),
           "n_with_masks_off_corrected_grid": off_grid, "n_with_resampled_masks": n_res, "positive_control": ctrl,
           "zfix_sha256": C.zfix_sha()}
    C.write_json(C.WS_CHECK, rec)
    for r in reasons:
        print("  " + r)
    print(f"[zfix_sym.ws_gate] {'PASSED' if ok else 'FAILED'}: {sum(1 for r in reasons if r.startswith('FAIL'))} "
          f"failing criteria; record {C.WS_CHECK}")
    return 0 if ok else 1


def cmd_gate_ok(a):
    rec = C.read_json(C.WS_CHECK)
    if not rec or not rec.get("passed"):
        return 1
    fp, _ = C.records_fingerprint(C.RECORDS_V2)
    return 0 if fp == rec.get("records_fingerprint") and rec.get("zfix_sha256") == C.zfix_sha() else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("manifest")
    r = sp.add_parser("run"); r.add_argument("--workers", type=int, default=64); r.add_argument("--volumes", default="")
    d = sp.add_parser("done"); d.add_argument("--quiet", action="store_true"); d.add_argument("--volumes", default="")
    g = sp.add_parser("gate"); g.add_argument("--stored-control", default=str(C.OFIX / "inhouse/records_test_v2"))
    sp.add_parser("gate-ok")
    sp.add_parser("progress")
    a = ap.parse_args(argv)
    return {"manifest": cmd_manifest, "run": cmd_run, "done": cmd_done, "gate": cmd_gate, "gate-ok": cmd_gate_ok,
            "progress": cmd_progress}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
