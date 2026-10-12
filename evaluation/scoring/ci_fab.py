"""Per-scan inv-num% (fabrication proxy): fraction of emitted mm/cm numbers
in the prediction that have no close match in the reference text.

Rule — matches the original convention from tables_only.tex Frame 3 caption
    ("inv-num% for our arms uses the reference report as 'worksheet'"):
  * Extract numeric sizes from prediction (<float> <mm|cm>)
  * Extract numeric sizes from reference (findings_ref + impressions_ref)
  * A predicted value is matched if ANY ref value is within tolerance
    (default |delta| <= 2 mm after cm→mm conversion)
  * inv-num% = 100 * unmatched / total_emitted  (per-scan rate)

Then bootstrap at the study level (B=1000, 95% percentile CIs).

Writes:
  PERSCAN_DIR/<arm>_fab.json         per-scan rates
  BOOTSTRAP_DIR/fab_ci.json          rolled-up CIs
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci_arms import ARMS, PERSCAN_DIR, BOOTSTRAP_DIR  # noqa: E402


NUM = re.compile(r"(\d+(?:[.,]\d+)?)\s*(mm|cm)", re.I)


def _numbers_mm(text: str) -> list[float]:
    out: list[float] = []
    for v, u in NUM.findall(text or ""):
        try:
            x = float(v.replace(",", "."))
        except ValueError:
            continue
        if u.lower() == "cm":
            x *= 10.0
        out.append(x)
    return out


def _study_of(volume_name: str) -> str:
    return re.sub(r"_\d+$", "", re.sub(r"\.nii\.gz$", "", volume_name))


def _per_scan_rates(path: Path, tol_mm: float = 2.0) -> dict:
    """Returns {volume_names, n_emit, n_fab, inv_num_pct}."""
    rows: list[dict] = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    vnames: list[str] = []
    n_emit: list[int] = []
    n_fab: list[int] = []
    rates: list[float] = []
    for r in rows:
        vn = r.get("volume_name") or r.get("VolumeName")
        pred_nums = _numbers_mm(r.get("prediction", ""))
        ref_text = (r.get("findings_ref", "") or "") + " " + (r.get("impressions_ref", "") or "")
        ref_nums = _numbers_mm(ref_text)
        emit = len(pred_nums)
        fab = 0
        for pv in pred_nums:
            if not any(abs(pv - rv) <= tol_mm for rv in ref_nums):
                fab += 1
        rate = (fab / emit * 100.0) if emit else float("nan")
        vnames.append(vn); n_emit.append(emit); n_fab.append(fab); rates.append(rate)
    return {
        "volume_names": vnames,
        "n_emit": n_emit,
        "n_fab": n_fab,
        "inv_num_pct_per_scan": rates,
        "tol_mm": tol_mm,
    }


def _bootstrap(ps: dict, B: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    vnames = ps["volume_names"]
    emit = np.array(ps["n_emit"], dtype=np.int64)
    fab = np.array(ps["n_fab"], dtype=np.int64)
    # Group indices by study; a study contributes ALL its scans' emit/fab sums per draw.
    from collections import defaultdict
    s2i: dict[str, list[int]] = defaultdict(list)
    for i, vn in enumerate(vnames):
        s2i[_study_of(vn)].append(i)
    studies = list(s2i.keys())
    S = len(studies)
    boots = np.empty(B)
    for b in range(B):
        picks = rng.integers(0, S, size=S)
        tot_emit = 0; tot_fab = 0
        for pi in picks:
            for i in s2i[studies[pi]]:
                tot_emit += int(emit[i]); tot_fab += int(fab[i])
        boots[b] = (100.0 * tot_fab / tot_emit) if tot_emit else float("nan")
    point_tot_emit = int(emit.sum()); point_tot_fab = int(fab.sum())
    point = (100.0 * point_tot_fab / point_tot_emit) if point_tot_emit else float("nan")
    boots_clean = boots[~np.isnan(boots)]
    if boots_clean.size == 0:
        lo = hi = float("nan")
    else:
        lo = float(np.percentile(boots_clean, 2.5))
        hi = float(np.percentile(boots_clean, 97.5))
    return {
        "point": point, "ci_lo": lo, "ci_hi": hi,
        "n_studies": S, "n_scans": len(vnames),
        "total_emit": point_tot_emit, "total_fab": point_tot_fab,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--tol-mm", type=float, default=2.0)
    ap.add_argument("--bootstrap-B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261007)
    args = ap.parse_args()

    PERSCAN_DIR.mkdir(parents=True, exist_ok=True)
    BOOTSTRAP_DIR.mkdir(parents=True, exist_ok=True)

    target = set(args.arms) if args.arms else None
    results: dict[str, dict] = {}
    for arm in ARMS:
        if arm.dataset != "ct_rate":
            continue
        if target and arm.name not in target:
            continue
        norm = arm.normalized_path
        if not norm.exists():
            print(f"[fab] {arm.name}: MISSING {norm}")
            continue
        ps = _per_scan_rates(norm, tol_mm=args.tol_mm)
        (PERSCAN_DIR / f"{arm.name}_fab.json").write_text(json.dumps(ps, indent=2))
        ci = _bootstrap(ps, args.bootstrap_B, args.seed)
        results[arm.name] = {"display": arm.display, "group": arm.group, **ci}
        print(f"[fab] {arm.name:30s} inv_num% {ci['point']:5.2f} [{ci['ci_lo']:5.2f}, {ci['ci_hi']:5.2f}]  "
              f"(emit={ci['total_emit']}, fab={ci['total_fab']}, S={ci['n_studies']})")

    out = BOOTSTRAP_DIR / "fab_ci.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\n[fab] wrote -> {out}  ({len(results)} arms)")


if __name__ == "__main__":
    main()
