"""Gate on the zfix mask sidecars v2 / v3 (jobs zfix_img.gate_v2 / gate_v3; --smoke inside zfix_img.smoke_anat / _lesion).

  * coverage: a sidecar for every volume that has an ok token, except recorded failures (<= max(1, 0.5%) of the cohort);
  * organ z-order (NEW, catches a header z error shared by tokens and sidecars): the lung occupancy z-centroid lies above
    the liver's on the RAS 24^3 grid (z = S) in >= 0.97 of each flip_z stratum (>= 20 scans), the strata differ by
    <= 0.03, and the liver lies right of the spleen in >= 0.95 of all scans (x/y). Calibration: stored emb/inhouse_weights_v2
    (and v3) test sidecars: L,P,S 99.8% upright, L,P,I 0.08% (built from upside-down labels through the same header);
    vista_zfix.sanity passed (re-segmented labels: organ order 99.96%);
  * the existing imgfix gate, unchanged: image_route/inhouse/check_align.py --tok-dir <zfix tokens> --weights-dir <these
    sidecars> --n 120 (CT-RATE organ probes scored against the sidecars under all 8 axis flips: >= 90% of scans peak
    unflipped, mean AUC >= 0.93). It needs tokens and sidecars to agree with each other; the z-order check above and
    gate_tokens.py tie both to the CT-RATE layout. (Its --require-like is not used: the 48 non-manifest volumes of the
    old cache are dropped on purpose; coverage is checked here against the 2,953 cohort instead.)
  * v3 only, recorded (not gated): share of scans with non-empty lesion slots 61-63 and the lesion masks' world-box IoU
    with the corrected scan (build_sidecars.py fails a volume whose lesion mask is not on the corrected frame).
Writes <work>/zfix_img/gates/<version>.json (or smoke/smoke_sidecars_<version>.json).

    <.venv python> gate_sidecars.py --work W --derived D --version v2|v3 [--smoke]
"""
from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zimg as Z  # noqa: E402

MIN_Z, MAX_GAP, MIN_X, MIN_STRATUM = 0.97, 0.03, 0.95, 20


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--derived", required=True)
    ap.add_argument("--version", required=True, choices=["v2", "v3"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--zfix", default=os.environ.get("INHOUSE_ZFIX_TABLE"))
    ap.add_argument("--n-align", type=int, default=120)
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args(argv)
    t0 = time.time()
    table, zsha = Z.zfix_table(a.zfix), Z.sha256(a.zfix)
    vols = Z.smoke_volumes(a.work) if a.smoke else [c[0] for c in Z.cohort(a.work)]
    accs = [Z.accnr_of(v) for v in vols]
    trec, srec = Z.tok_rec_dir(a.work, a.smoke), Z.sc_rec_dir(a.work, a.version, a.smoke)
    tdir, sdir = Z.tokens_dir(a.derived, a.smoke), Z.sidecar_dir(a.derived, a.version, a.smoke)
    tok_ok, _, _ = Z.items_state(accs, tdir, trec, table, zsha, Z.TOKEN_MIN_BYTES)
    sc_ok, sc_left, sc_rf = Z.items_state(accs, sdir, srec, table, zsha)
    st = Z.read_status(srec)
    reasons, margins = [], {}
    need = set(tok_ok)
    miss = sorted(need - set(sc_ok))
    unrec = [x for x in miss if x not in sc_rf]
    allowed = 0 if a.smoke else Z.merge_allowed()
    margins["coverage"] = dict(value=len(sc_ok), tokens_ok=len(tok_ok), missing_vs_tokens=len(miss), allowed=allowed)
    if (a.smoke and sc_left) or unrec or len(miss) > allowed:
        reasons.append(f"sidecars missing for {len(miss)} volumes with tokens ({len(unrec)} without a recorded failure), "
                       f"e.g. {miss[:3]}")
    # organ order from the builder's per-volume signature (lung - liver z, liver - spleen x)
    per = []
    for acc in sc_ok:
        r = st[acc]
        try:
            dz, dx = float(r["input_r_up"]), float(r["input_r_flip"])
        except ValueError:
            continue
        per.append((acc, table[acc], dz, dx))
    shares = {}
    for s in (0, 1):
        v = [dz > 0 for _, fz, dz, _ in per if fz == s and not math.isnan(dz)]
        shares[s] = (sum(v) / len(v)) if v else None
        if v:
            margins[f"flip_z={s} lungs above liver"] = dict(value=round(shares[s], 4), threshold=MIN_Z,
                                                            margin=round(shares[s] - MIN_Z, 4), n=len(v))
        if len(v) >= MIN_STRATUM and shares[s] < MIN_Z:
            reasons.append(f"flip_z={s}: lungs above liver in only {shares[s]:.1%} of {len(v)} sidecars (z order)")
        if a.smoke and v and not all(v):
            reasons.append(f"smoke flip_z={s}: a sidecar has the liver above the lungs: "
                           f"{[(x, round(dz, 2)) for x, fz, dz, _ in per if fz == s and dz <= 0]}")
    n0 = sum(1 for _, fz, dz, _ in per if fz == 0 and not math.isnan(dz))
    n1 = sum(1 for _, fz, dz, _ in per if fz == 1 and not math.isnan(dz))
    if shares[0] is not None and shares[1] is not None and min(n0, n1) >= MIN_STRATUM:
        gap = abs(shares[1] - shares[0])
        margins["gap z order"] = dict(value=round(gap, 4), threshold=MAX_GAP, margin=round(MAX_GAP - gap, 4))
        if gap > MAX_GAP:
            reasons.append(f"z order differs between flip_z strata by {gap:.1%}")
    xs = [dx > 0 for _, _, _, dx in per if not math.isnan(dx)]
    if xs:
        lat = sum(xs) / len(xs)
        margins["liver right of spleen"] = dict(value=round(lat, 4), threshold=MIN_X, margin=round(lat - MIN_X, 4),
                                                n=len(xs))
        if (len(xs) >= MIN_STRATUM and lat < MIN_X) or (a.smoke and not all(xs)):
            reasons.append(f"laterality: liver right of spleen in {lat:.1%} of sidecars")
    out = {"time": time.strftime("%F %T"), "version": a.version, "smoke": a.smoke, "zfix_sha256": zsha,
           "thresholds": dict(min_z=MIN_Z, max_gap=MAX_GAP, min_x=MIN_X, min_stratum=MIN_STRATUM)}
    if a.smoke:
        out["volumes"] = [dict(accnr=x, flip_z=fz, lung_minus_liver_z=round(dz, 3), liver_minus_spleen_x=round(dx, 3),
                               provenance=st[x].get("error", "")) for x, fz, dz, dx in per]
    # the existing token <-> sidecar alignment gate (unchanged script, read only)
    if not a.smoke:
        cmd = [a.python, str(Z.CHECK_ALIGN), "--tok-dir", str(tdir), "--weights-dir", str(sdir), "--n", str(a.n_align)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        txt = (p.stdout + p.stderr).strip()
        mm = re.search(r"unflipped (\d+)%, AUC ([0-9.]+)", txt)
        out["check_align"] = dict(cmd=" ".join(cmd), rc=p.returncode, output=txt[-2000:],
                                  unflipped_share=(int(mm.group(1)) / 100 if mm else None),
                                  auc=(float(mm.group(2)) if mm else None))
        print(txt, flush=True)
        if p.returncode != 0:
            reasons.append(f"check_align.py failed (rc {p.returncode}): {txt.splitlines()[-1] if txt else ''}")
    if a.version == "v3":
        prov = [st[x].get("error", "") for x in sc_ok]
        ious = [float(m.group(1)) for s in prov for m in re.finditer(r"=iou ([0-9.]+)/", s)]
        out["lesion"] = dict(n_mask_files_checked=len(ious), iou_corrected_min=(min(ious) if ious else None),
                             absent=dict((f, sum(1 for s in prov if f"{f}=absent" in s))
                                         for f in ("lung_nodules.nii.gz", "pleural_effusion.nii.gz",
                                                   "pericardial_effusion.nii.gz")))
    out["passed"] = not reasons
    out["reasons"] = reasons
    out["margins"] = margins
    ins = [trec / "status", srec / "status"]
    out["inputs"] = {str(p): Z.sha256(p) for d in ins if d.is_dir() for p in sorted(d.glob("*.tsv"))}
    out["seconds"] = round(time.time() - t0, 1)
    dest = (Z.wdir(a.work) / "smoke" / f"smoke_sidecars_{a.version}.json") if a.smoke else Z.gate_json(a.work, a.version)
    Z.write_json(dest, out)
    print(f"[zfix_img.gate_{a.version}{'.smoke' if a.smoke else ''}] {'PASS' if out['passed'] else 'FAIL'}: "
          + ("; ".join(reasons) if reasons else ", ".join(f"{k} {v.get('value')}" for k, v in margins.items()))
          + f"  -> {dest}", flush=True)
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
