"""Measurement-first eval metrics (the original measurement_benchmark) applied to
our prediction JSONLs.

Usage:
    python -m vlm_rrg.eval.measurement_metrics \\
        --predictions runs/eval_stage3_qwen3_5_2b_tokenshuffle6.jsonl \\
        --output      runs/eval_stage3_qwen3_5_2b_tokenshuffle6_measurement_metrics.json

Predictions JSONL schema (one row per volume):
    {"volume_name", "prediction", "findings_ref", "impressions_ref"}

Output JSON:
    {
      "n_studies_scored": 841,        # denominator is the original GT coverage, NOT 1564
      "n_predictions_input": <N>,     # rows in JSONL BEFORE dedup
      "n_predictions_deduped": <M>,   # after lowest-recon-index dedup
      "emission": {
        "total": <int>, "by_finding_type": {"nodule": ..., "aorta": ..., ...}
      },
      "union":  {"pt_gt": ..., "recall": ..., "MAE": ..., "w2": ..., "band": ..., "emit": ...},
      "strict": {"pt_gt": ..., "recall": ..., "MAE": ..., "w2": ..., "band": ..., "emit": ...},
      "by_type": { finding_type: {"union": {...}, "strict": {...}}, ... }
    }

Design notes (from the 2026-09-11 audit — see project memory):
  * Denominator is 841 studies (only those with measurable findings in the GT),
    NOT 1564 val samples. Reported alongside every metric.
  * `study()` regex is copied VERBATIM from the original `score_merged_arms.py:18`.
    Do NOT reuse ctfinebench_eval.py's `stem()` (different convention).
  * `score()` is copied VERBATIM from `score_merged_arms.py:27-46` — same
    finding-type matching, size selection (nearest), w2mm tolerance, and
    handling of `op={exact,max,lt}` from the GT csv.
  * `extract_findings` and `lowest_recon_indices` are imported via
    sys.path.insert (small deps, no HERE-relative hardcoding inside them).
  * CRIMSON-CT is NOT here — needs 18-label GT + more scaffolding; will land
    as a separate subprocess-invocation of the original `crimson_metric.py`.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


SRC_EVAL_ROOT = Path("/workspace/code")
MERGED_SIZE_REF_CSV = SRC_EVAL_ROOT / "shared" / "segmentation_toolbox" / "merged_size_reference.csv"


def _import_extractor_helpers():
    """Import the original extract_findings + lowest_recon_indices. Kept in a
    function so this file can be imported without hitting a hard import if the
    we tree ever moves."""
    for sub in ("shared/segmentation_toolbox", "evaluation/scoring/ctfb"):
        p = str(SRC_EVAL_ROOT / sub)
        if p not in sys.path:
            sys.path.insert(0, p)
    from extract import extract_findings  # noqa: E402
    from ctrate_recon_dedup import lowest_recon_indices  # noqa: E402
    return extract_findings, lowest_recon_indices


# ------------------------------------------------------------------------- gt


def study(v: str) -> str:
    """Volume_name -> study id. Copied verbatim from the original
    score_merged_arms.py:18.

        valid_1252_a_1.nii.gz -> valid_1252_a
    """
    return re.sub(r"_\d+$", "", re.sub(r"\.nii\.gz$", "", str(v)))


def load_gt(csv_path: Path):
    """Return (gt_union, gt_strict, n_distinct_studies).

    Copied verbatim from the original score_merged_arms.py:20-25 — same skip on
    empty finding_type, same value casting, same `source == 'both'` filter.
    """
    gt_union: dict[str, list[dict]] = defaultdict(list)
    gt_strict: dict[str, list[dict]] = defaultdict(list)
    all_studies: set[str] = set()
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            if not r["finding_type"]:
                continue
            all_studies.add(r["study"])
            rec = {"type": r["finding_type"], "val": float(r["value_mm"]), "op": r["op"]}
            gt_union[r["study"]].append(rec)
            if r["source"] == "both":
                gt_strict[r["study"]].append(rec)
    return gt_union, gt_strict, len(all_studies)


# ---------------------------------------------------------------------- score


def score(
    mf: dict[str, list[dict]],
    gt: dict[str, list[dict]],
    return_per_study: bool = False,
) -> dict:
    """Pooled score against a GT dict. Copied verbatim from
    score_merged_arms.py:27-46.

    If ``return_per_study=True``, the result also contains a ``per_study``
    list of per-study records with pt_gt / pt_rec / ae[] / w2 / b_gt / b_ok /
    emit — enough to bootstrap recall / MAE / w2mm / band / mP / mR / mF1 at
    the scan level.
    """
    pt_gt = pt_rec = w2 = b_gt = b_ok = emit = 0
    ae: list[float] = []
    per_study: list[dict] = []
    for s in gt:
        gen: dict[str, list[float]] = defaultdict(list)
        s_emit = 0
        for f in mf.get(s, []):
            if f.get("size_mm") is not None:
                gen[f["finding_type"]].append(f["size_mm"])
                emit += 1
                s_emit += 1
        s_pt_gt = s_pt_rec = s_w2 = s_b_gt = s_b_ok = 0
        s_ae: list[float] = []
        for g in gt[s]:
            cand = gen.get(g["type"], [])
            if g["op"] == "lt":
                b_gt += 1
                s_b_gt += 1
                if cand and min(cand) < g["val"]:
                    b_ok += 1
                    s_b_ok += 1
            else:
                pt_gt += 1
                s_pt_gt += 1
                if cand:
                    sg = min(cand, key=lambda x: abs(x - g["val"]))
                    a = abs(sg - g["val"])
                    pt_rec += 1
                    s_pt_rec += 1
                    ae.append(a)
                    s_ae.append(a)
                    w2 += a <= 2
                    s_w2 += int(a <= 2)
        if return_per_study:
            per_study.append({
                "study": s,
                "pt_gt": s_pt_gt,
                "pt_rec": s_pt_rec,
                "ae": s_ae,
                "w2": s_w2,
                "b_gt": s_b_gt,
                "b_ok": s_b_ok,
                "emit": s_emit,
            })
    out = {
        "pt_gt": pt_gt,
        "recall": 100 * pt_rec / (pt_gt or 1),
        "MAE": float(np.mean(ae)) if ae else None,
        "w2": (100 * w2 / (pt_rec or 1)) if ae else None,
        "band": 100 * b_ok / (b_gt or 1),
        "b_gt": b_gt,
        "emit": emit,
    }
    if return_per_study:
        out["per_study"] = per_study
    return out


def score_by_finding_type(
    mf: dict[str, list[dict]], gt: dict[str, list[dict]]
) -> dict[str, dict]:
    """Per-type breakdown by filtering `mf` and `gt` to one finding_type at a
    time and calling score(). the original pooled `score()` returns only aggregate
    numbers; this loop gives us per-type visibility for the ablation table."""
    all_types: set[str] = set()
    for records in gt.values():
        for r in records:
            all_types.add(r["type"])
    out: dict[str, dict] = {}
    for t in sorted(all_types):
        mf_t = {s: [f for f in fs if f.get("finding_type") == t] for s, fs in mf.items()}
        gt_t = {s: [r for r in rs if r["type"] == t] for s, rs in gt.items() if any(r["type"] == t for r in rs)}
        out[t] = score(mf_t, gt_t)
    return out


# ------------------------------------------------------------------- pipeline


def build_predictions(
    jsonl_path: Path,
    extract_findings,
    lowest_recon_indices,
) -> tuple[dict[str, list[dict]], int, int]:
    """Read the JSONL, dedup by lowest recon index, extract findings per study.

    Returns (mf, n_in, n_kept). `mf[study_id]` is a list of finding dicts as
    returned by extract_findings.

    JSONL is expected in our house schema:
        {"volume_name", "prediction", ...}

    We extract only from `prediction` (Findings text). The audit noted the original
    own GT builder concatenates Findings + Impressions; our predictions have
    no impressions output, so this is a lossless choice for us — flag if we
    ever change the prompt to emit an impressions section.
    """
    rows: list[tuple[str, str]] = []
    with open(jsonl_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            vname = r.get("volume_name") or r.get("VolumeName")
            pred = r.get("prediction") or r.get("report") or ""
            rows.append((vname, pred))
    n_in = len(rows)
    if not rows:
        return defaultdict(list), 0, 0
    keep = set(lowest_recon_indices([v for v, _ in rows]))
    mf: dict[str, list[dict]] = defaultdict(list)
    for i, (vname, txt) in enumerate(rows):
        if i not in keep:
            continue
        mf[study(vname)] += extract_findings(txt)
    n_kept = len(keep)
    return mf, n_in, n_kept


def emission_summary(mf: dict[str, list[dict]]) -> dict:
    total = 0
    per_type: dict[str, int] = defaultdict(int)
    for findings in mf.values():
        for f in findings:
            if f.get("size_mm") is None:
                continue
            total += 1
            per_type[f.get("finding_type", "other")] += 1
    return {"total": total, "by_finding_type": dict(sorted(per_type.items()))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--predictions", type=Path, required=True,
                    help="Path to the eval JSONL produced by infer.py.")
    ap.add_argument("--output", type=Path, required=True,
                    help="Path to write the measurement-metrics JSON.")
    ap.add_argument("--ref-csv", type=Path, default=MERGED_SIZE_REF_CSV,
                    help="Merged size reference CSV (the original ground truth).")
    ap.add_argument("--per-scan", action="store_true",
                    help="Also emit per-study match records (enables scan-level "
                         "bootstrap of recall/MAE/w2mm/band). Writes alongside the "
                         "aggregate output as *_per_study.json.")
    args = ap.parse_args()

    extract_findings, lowest_recon_indices = _import_extractor_helpers()

    if not args.predictions.exists():
        raise SystemExit(f"predictions JSONL not found: {args.predictions}")
    if not args.ref_csv.exists():
        raise SystemExit(f"reference CSV not found: {args.ref_csv}")

    print(f"[measurement] loading GT: {args.ref_csv}", flush=True)
    gt_union, gt_strict, n_gt_studies = load_gt(args.ref_csv)
    n_union = sum(len(v) for v in gt_union.values())
    n_strict = sum(len(v) for v in gt_strict.values())
    print(f"[measurement] GT: {n_gt_studies} studies, "
          f"{n_union} union rows, {n_strict} strict rows", flush=True)

    print(f"[measurement] loading predictions: {args.predictions}", flush=True)
    mf, n_in, n_kept = build_predictions(args.predictions, extract_findings, lowest_recon_indices)
    n_studies_pred = len(mf)
    print(f"[measurement] predictions: {n_in} rows in, {n_kept} kept after "
          f"lowest-recon-index dedup, {n_studies_pred} distinct studies",
          flush=True)

    print(f"[measurement] scoring (union)...", flush=True)
    u = score(mf, gt_union, return_per_study=args.per_scan)
    print(f"[measurement] scoring (strict)...", flush=True)
    s = score(mf, gt_strict, return_per_study=args.per_scan)
    print(f"[measurement] per-type breakdown (union+strict)...", flush=True)
    by_type_union = score_by_finding_type(mf, gt_union)
    by_type_strict = score_by_finding_type(mf, gt_strict)
    by_type = {
        t: {"union": by_type_union.get(t), "strict": by_type_strict.get(t)}
        for t in sorted(set(by_type_union) | set(by_type_strict))
    }

    em = emission_summary(mf)

    # Split per-study blocks into a sibling file so the aggregate JSON stays
    # cheap to load / diff and the per-scan file stays compact.
    per_study_union = u.pop("per_study", None) if args.per_scan else None
    per_study_strict = s.pop("per_study", None) if args.per_scan else None
    out = {
        "n_studies_scored": n_gt_studies,
        "n_predictions_input": n_in,
        "n_predictions_deduped": n_kept,
        "n_studies_predicted": n_studies_pred,
        "emission": em,
        "union": u,
        "strict": s,
        "by_finding_type": by_type,
        "_meta": {
            "predictions": str(args.predictions),
            "ref_csv": str(args.ref_csv),
            "score_source": "we score_merged_arms.py:27-46 (verbatim)",
            "study_id_regex": r"re.sub(r'_\d+$', '', re.sub(r'\.nii\.gz$', '', v))",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    if args.per_scan:
        ps_out = args.output.with_name(args.output.stem + "_per_study.json")
        with open(ps_out, "w") as f:
            json.dump({"union": per_study_union, "strict": per_study_strict}, f, indent=2)
        print(f"[measurement] per-study -> {ps_out}")

    # Human-readable summary line
    print("")
    print(f"[measurement] RESULTS -- {args.predictions.name}")
    print(f"  n_studies_scored = {n_gt_studies}  (denominator; NOT 1564)")
    print(f"  emission total   = {em['total']}")
    print(f"  UNION  : recall={u['recall']:6.2f}%  w2mm={(u['w2'] or 0):6.2f}%  "
          f"MAE={(u['MAE'] or 0):5.2f}mm  band={u['band']:5.2f}%  (pt_gt={u['pt_gt']}, emit={u['emit']})")
    print(f"  STRICT : recall={s['recall']:6.2f}%  w2mm={(s['w2'] or 0):6.2f}%  "
          f"MAE={(s['MAE'] or 0):5.2f}mm  band={s['band']:5.2f}%  (pt_gt={s['pt_gt']}, emit={s['emit']})")
    print(f"[measurement] wrote -> {args.output}")


if __name__ == "__main__":
    main()
