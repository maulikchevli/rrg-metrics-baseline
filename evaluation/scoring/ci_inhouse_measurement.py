"""in-house measurement + fabrication CIs (dual-tolerance).

Ports the original ``rate_de/score_measurements_full.py`` scoring verbatim for the
numerical panel used in the in-house table (Frame 2 of tables_only.tex), then
bootstraps at the scan (accnr) grain for CI95.

Measurement is scored against TWO references:
  A) mask-GT (``records_inhouse_test/<accnr>.json`` items size_mm) with loose
     ``FIND = max(4 mm, 25%)`` window → mask-recall / w2mm / MAE
  B) reference radiologist befund numbers with tight
     ``NUMT = max(1 mm, 10%)`` window → report precision / recall / F1
Fabrication (FAB%) = emitted numbers matching NEITHER (truly invented).

Writes:
  PERSCAN_DIR/<arm>_inhouse_meas.json       per-accnr counters
  BOOTSTRAP_DIR/inhouse_measurement_ci.json  CIs per arm
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci_arms import INHOUSE_ARMS, INHOUSE_RECORDS_DIR, PERSCAN_DIR, BOOTSTRAP_DIR  # noqa: E402

INHOUSE_ROOT = Path("/workspace/code/shared/segmentation_inhouse")
TARGETS_CSV = INHOUSE_ROOT / "symbolic" / "data" / "targets_test.csv"
SYM_DATA_DIR = INHOUSE_ROOT / "symbolic" / "data"

NUM = re.compile(r"(\d+(?:[.,]\d+)?)\s*(mm|cm)", re.I)


# the original rate_de symbolic-arm name → his symbolic-report dir (where the .json
# per-accnr prediction files live). This is where we reads the symbolic in-house
# predictions from in score_measurements_full.py.
SYM_ARM_DIR = {
    "inhouse_sym_raw":        SYM_DATA_DIR / "reports_raw",
    "inhouse_sym_lora_ctrate": SYM_DATA_DIR / "reports_ctrate_noft_full",
    "inhouse_sym_prompt":     SYM_DATA_DIR / "reports_de_prompt_fixed_s",
    "inhouse_sym_lora":       SYM_DATA_DIR / "reports_de_lora_fixed",
}


def _nums_mm(text: str) -> list[float]:
    return [float(v.replace(",", ".")) * (10 if u.lower() == "cm" else 1)
            for v, u in NUM.findall(text or "")]


def _gt_mm(accnr: str) -> list[float] | None:
    p = INHOUSE_RECORDS_DIR / f"{accnr}.json"
    if not p.is_file():
        return None
    return [float(it["size_mm"]) for it in json.loads(p.read_text()).get("items", [])
            if it.get("size_mm") not in (None, 0)]


def _hit(p: float, refs: list[float], tolf) -> bool:
    return any(abs(p - r) <= tolf(r) for r in refs)


def _one_to_one(preds: list[float], refs: list[float], tolf) -> int:
    """Max bipartite match on (|p-r| <= tolf(r)); greedy by increasing abs diff."""
    pairs = sorted((abs(p - r), i, j) for i, p in enumerate(preds) for j, r in enumerate(refs)
                   if abs(p - r) <= tolf(r))
    up: set[int] = set(); ur: set[int] = set(); m = 0
    for _, i, j in pairs:
        if i not in up and j not in ur:
            up.add(i); ur.add(j); m += 1
    return m


def _FIND(x: float) -> float: return max(4.0, 0.25 * x)
def _NUMT(x: float) -> float: return max(1.0, 0.10 * x)


def _arm_rows(arm):
    """Yield (accnr, prediction) for a InhouseArm. Image arms = jsonl; baselines =
    rate_de/arms/<arm>.csv (accnr,generated_report); symbolic = per-file dir."""
    if arm.group == "image_ours":
        with open(arm.jsonl_source) as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                accnr = d["volume_name"].replace(".nii.gz", "")
                yield accnr, d.get("prediction", "")
    elif arm.group == "baseline":
        if not arm.jsonl_source.exists():
            return
        with open(arm.jsonl_source) as f:
            for r in csv.DictReader(f):
                accnr = (r.get("accnr") or r.get("VolumeName") or "").replace(".nii.gz", "")
                if accnr:
                    yield accnr, r.get("generated_report", "")
    else:
        d = SYM_ARM_DIR.get(arm.name)
        if d is None or not d.exists():
            return
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".json"):
                accnr = fn[:-5]
                yield accnr, json.loads((d / fn).read_text()).get("report", "")


def score_arm_per_study(arm, befunds: dict[str, str]) -> list[dict]:
    """Per-accnr counters sufficient to re-aggregate at bootstrap time."""
    rows: list[dict] = []
    for accnr, pred in _arm_rows(arm):
        ps = _nums_mm(pred)
        gts = _gt_mm(accnr)
        rns = _nums_mm(befunds.get(accnr, ""))
        emit = len(ps)
        # Mask recall (loose) — iterate GT, greedy pick nearest pred.
        # NOTE: match the original score_measurements_full.py:112-122 verbatim —
        # the `used` tracking there is write-only; the same pred value is
        # allowed to match multiple GT values. Reproduces his point estimates.
        matched = w2 = 0
        abserr: list[float] = []
        gt_tot = len(gts) if gts is not None else 0
        if gts is not None:
            for gg in gts:
                best = -1; bd = 1e9
                for j, p in enumerate(ps):
                    diff = abs(p - gg)
                    if diff <= _FIND(gg) and diff < bd:
                        bd, best = diff, j
                if best >= 0:
                    matched += 1
                    abserr.append(bd)
                    w2 += int(bd <= 2.0)
        # Report P/R (tight) + fabrication
        rep_m = _one_to_one(ps, rns, _NUMT) if rns else 0
        rep_pred = len(ps)
        rep_gt = len(rns)
        fab = sum(1 for p in ps
                  if not _hit(p, rns, _NUMT) and not _hit(p, gts or [], _NUMT))
        rows.append({
            "accnr": accnr,
            "emit": emit, "gt_tot": gt_tot, "matched": matched, "w2": w2,
            "abserr_sum": sum(abserr), "abserr_n": len(abserr),
            "rep_m": rep_m, "rep_pred": rep_pred, "rep_gt": rep_gt, "fab": fab,
        })
    return rows


def _point(records: list[dict]) -> dict[str, float]:
    emit = sum(r["emit"] for r in records)
    gt_tot = sum(r["gt_tot"] for r in records)
    matched = sum(r["matched"] for r in records)
    w2 = sum(r["w2"] for r in records)
    ae_sum = sum(r["abserr_sum"] for r in records)
    ae_n = sum(r["abserr_n"] for r in records)
    rep_m = sum(r["rep_m"] for r in records)
    rep_pred = sum(r["rep_pred"] for r in records)
    rep_gt = sum(r["rep_gt"] for r in records)
    fab = sum(r["fab"] for r in records)
    mask_rec = 100 * matched / gt_tot if gt_tot else float("nan")
    w2mm = 100 * w2 / matched if matched else float("nan")
    mae = ae_sum / ae_n if ae_n else float("nan")
    P = 100 * rep_m / rep_pred if rep_pred else float("nan")
    R = 100 * rep_m / rep_gt if rep_gt else float("nan")
    F1 = 2 * P * R / (P + R) if (P and R and (P + R) > 0) else float("nan")
    fabric = 100 * fab / emit if emit else float("nan")
    return {
        "emit": float(emit),
        "mask_rec": mask_rec, "w2mm": w2mm, "MAE": mae,
        "mP": P, "mR": R, "mF1": F1, "fab_pct": fabric,
    }


def bootstrap_arm(records: list[dict], B: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    N = len(records)
    keys = ("mask_rec", "w2mm", "MAE", "mP", "mR", "mF1", "fab_pct", "emit")
    boots = {k: np.empty(B) for k in keys}
    for b in range(B):
        idx = rng.integers(0, N, size=N)
        m = _point([records[i] for i in idx])
        for k in keys:
            boots[k][b] = m[k]
    point = _point(records)
    out = {}
    for k in keys:
        arr = boots[k][~np.isnan(boots[k])]
        if arr.size == 0:
            lo = hi = float("nan")
        else:
            lo = float(np.percentile(arr, 2.5))
            hi = float(np.percentile(arr, 97.5))
        out[k] = {"point": float(point[k]), "ci_lo": lo, "ci_hi": hi, "n_studies": N}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--bootstrap-B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261007)
    args = ap.parse_args()

    PERSCAN_DIR.mkdir(parents=True, exist_ok=True)
    BOOTSTRAP_DIR.mkdir(parents=True, exist_ok=True)

    befunds = {r["accnr"]: r["befund"] for r in csv.DictReader(open(TARGETS_CSV))}
    print(f"[inhouse-meas] befunds loaded: {len(befunds)} accnrs")

    target = set(args.arms) if args.arms else None
    results: dict[str, dict] = {}
    for arm in INHOUSE_ARMS:
        if target and arm.name not in target:
            continue
        if arm.group == "symbolic" and arm.name not in SYM_ARM_DIR:
            # some symbolic arms have no per-file predictions (template, checklist)
            print(f"[inhouse-meas] {arm.name}: SKIP (no symbolic report dir mapped)")
            continue
        if arm.group == "image_ours" and not arm.jsonl_source.exists():
            print(f"[inhouse-meas] {arm.name}: MISSING {arm.jsonl_source}")
            continue
        records = score_arm_per_study(arm, befunds)
        if not records:
            print(f"[inhouse-meas] {arm.name}: no records produced")
            continue
        (PERSCAN_DIR / f"{arm.name}_inhouse_meas.json").write_text(json.dumps({"records": records}, indent=2))
        ci = bootstrap_arm(records, args.bootstrap_B, args.seed)
        results[arm.name] = {"display": arm.display, "group": arm.group, "ft": arm.ft, **ci}
        print(f"  {arm.name:25s} (ft={arm.ft:>3s}) "
              f"mRec {ci['mask_rec']['point']:5.2f} [{ci['mask_rec']['ci_lo']:5.2f}, {ci['mask_rec']['ci_hi']:5.2f}]  "
              f"MAE {ci['MAE']['point']:5.2f} [{ci['MAE']['ci_lo']:5.2f}, {ci['MAE']['ci_hi']:5.2f}]  "
              f"FAB {ci['fab_pct']['point']:5.2f} [{ci['fab_pct']['ci_lo']:5.2f}, {ci['fab_pct']['ci_hi']:5.2f}]")

    out = BOOTSTRAP_DIR / "inhouse_measurement_ci.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\n[inhouse-meas] wrote -> {out}  ({len(results)} arms)")


if __name__ == "__main__":
    main()
