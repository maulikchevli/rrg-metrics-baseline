"""Score every normalized arm JSONL on CT-FineBench and emit per-study QA
scores for scan-level CI bootstrap.

Judge calls use the original merged cache
(``runs/ctfb_cache_merged/qwen.jsonl``). If every lookup hits cache the
scorer never touches the judge server — pure CPU work.

Writes:
  PERSCAN_DIR/<arm>_ctfb.json           per-study scores + aggregate numbers
  BOOTSTRAP_DIR/ctfb_ci.json            arm → {micro, macro, per_attribute}
                                        each with point / ci_lo / ci_hi
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "ctfb"))
from ci_arms import ARMS, PERSCAN_DIR, BOOTSTRAP_DIR  # noqa: E402

# Override CTFB cache dir to the merged location BEFORE importing the scorer.
MERGED_CACHE_DIR = str(Path(__file__).resolve().parent.parent / "runs" / "ctfb_cache_merged")
os.environ["CTFB_CACHE_DIR"] = MERGED_CACHE_DIR

import ctfinebench_eval as ctfb  # noqa: E402


def _stem_full(volume_name: str) -> str:
    """valid_123_a_1.nii.gz -> valid_123_a_1 (recon kept)."""
    return re.sub(r"\.nii\.gz$", "", volume_name)


def _study(volume_name: str) -> str:
    """valid_123_a_1.nii.gz -> valid_123_a (recon stripped). Matches the original QA keys."""
    return re.sub(r"_\d+$", "", _stem_full(volume_name))


def _build_ctfb_normalized(arm) -> None:
    """Produce a sidecar JSONL for an arm with a CTFB source override.

    Uses the main normalize helpers so format handling stays consistent.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ci_normalize import (  # noqa: E402
        _load_ct_rate_refs, _normalize_csv_baseline,
        _normalize_per_file_json, _normalize_per_file_txt,
    )
    from ci_arms import CT_RATE_REFERENCE_CSV, NORMALIZED_DIR  # noqa: E402

    refs = _load_ct_rate_refs(CT_RATE_REFERENCE_CSV)
    fmt = arm.ctfb_format
    src = arm.ctfb_source
    if fmt == "csv_baseline":
        rows = _normalize_csv_baseline(src, refs)
    elif fmt == "per_file_json":
        rows = _normalize_per_file_json(src, refs)
    elif fmt == "per_file_txt":
        rows = _normalize_per_file_txt(src, refs)
    else:
        raise ValueError(f"unknown ctfb_format {fmt!r} for arm {arm.name}")
    NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)
    with open(arm.ctfb_normalized_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[ctfb-ci] built sidecar normalized: {arm.ctfb_normalized_path.name} ({len(rows)} rows)")


def load_reports(jsonl_path: Path, qa_keys: set[str]) -> dict[str, str]:
    """Normalized JSONL → {study_stem: prediction}, deduped to lowest recon.

    QA keys are study stems (``valid_123_a``), so we strip the recon suffix
    and keep the lowest-recon prediction per study (the original convention).
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent / "ctfb"))
    from ctrate_recon_dedup import lowest_recon_indices  # noqa: E402

    vnames: list[str] = []
    preds: list[str] = []
    with open(jsonl_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            vn = r.get("volume_name") or r.get("VolumeName")
            if not vn:
                continue
            vnames.append(vn)
            preds.append(str(r.get("prediction", "") or ""))
    keep = set(lowest_recon_indices(vnames))
    reports: dict[str, str] = {}
    for i, (vn, p) in enumerate(zip(vnames, preds)):
        if i not in keep:
            continue
        study_stem = _study(vn)
        if study_stem in qa_keys:
            reports[study_stem] = p
    return reports


def _bootstrap_metric(per_study: dict[str, list[float]], B: int, seed: int) -> dict[str, dict[str, float]]:
    """Resample studies. Return micro / macro CIs."""
    studies = list(per_study.keys())
    S = len(studies)
    rng = np.random.default_rng(seed)
    micro = np.empty(B); macro = np.empty(B)
    for b in range(B):
        picks = rng.integers(0, S, size=S)
        tot_sum = 0.0; tot_n = 0
        study_sum = 0.0; study_n = 0
        for pi in picks:
            s_scores = per_study[studies[pi]]
            if not s_scores:
                continue
            tot_sum += sum(s_scores); tot_n += len(s_scores)
            study_sum += sum(s_scores) / len(s_scores); study_n += 1
        micro[b] = 100.0 * tot_sum / tot_n if tot_n else float("nan")
        macro[b] = 100.0 * study_sum / study_n if study_n else float("nan")
    # Point from full data (not boot)
    tot_sum = sum(sum(s) for s in per_study.values())
    tot_n = sum(len(s) for s in per_study.values())
    micro_point = 100.0 * tot_sum / tot_n if tot_n else float("nan")
    non_empty = [s for s in per_study.values() if s]
    macro_point = 100.0 * sum(sum(s) / len(s) for s in non_empty) / len(non_empty) if non_empty else float("nan")
    return {
        "micro": {
            "point": float(micro_point),
            "ci_lo": float(np.percentile(micro, 2.5)),
            "ci_hi": float(np.percentile(micro, 97.5)),
            "n_studies": S,
        },
        "macro": {
            "point": float(macro_point),
            "ci_lo": float(np.percentile(macro, 2.5)),
            "ci_hi": float(np.percentile(macro, 97.5)),
            "n_studies": S,
        },
    }


def _bootstrap_per_attr(per_study_by_attr: dict, B: int, seed: int) -> dict[str, dict]:
    """Study-level bootstrap of each attribute's micro score (0-100).
    per_study_by_attr: {study: {attr: [scores]}}. One resample of studies per
    draw, shared across attributes."""
    studies = list(per_study_by_attr.keys())
    S = len(studies)
    attrs = sorted({a for d in per_study_by_attr.values() for a in d})
    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, S, size=(B, S))
    out: dict[str, dict] = {}
    for a in attrs:
        sums = np.array([sum(per_study_by_attr[s].get(a, [])) for s in studies], dtype=float)
        ns = np.array([len(per_study_by_attr[s].get(a, [])) for s in studies], dtype=float)
        tot_n = ns.sum()
        if tot_n == 0:
            continue
        point = 100.0 * sums.sum() / tot_n
        boots = np.empty(B)
        for b in range(B):
            ix = idx_mat[b]
            n = ns[ix].sum()
            boots[b] = 100.0 * sums[ix].sum() / n if n else np.nan
        arr = boots[~np.isnan(boots)]
        out[a] = {
            "point": float(point),
            "ci_lo": float(np.percentile(arr, 2.5)) if arr.size else float("nan"),
            "ci_hi": float(np.percentile(arr, 97.5)) if arr.size else float("nan"),
            "n_studies": S,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--bootstrap-B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261007)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    PERSCAN_DIR.mkdir(parents=True, exist_ok=True)
    BOOTSTRAP_DIR.mkdir(parents=True, exist_ok=True)

    qa = ctfb.load_qa()
    info = ctfb.load_attr_info()
    qa_keys = set(qa.keys())
    vols = sorted(qa_keys)
    print(f"[ctfb-ci] QA: {len(qa_keys)} studies, {sum(len(v) for v in qa.values())} QA pairs")

    cache = ctfb.Cache(os.path.join(MERGED_CACHE_DIR, "qwen.jsonl"))
    print(f"[ctfb-ci] merged cache: {len(cache.d)} entries")
    # raise_on_miss=True: makes cache misses fail loudly (via Judge.chat()
    # raising RuntimeError) instead of silently fallback-scoring 0.
    judge = ctfb.Judge("http://localhost:0", "qwen", raise_on_miss=True)

    target = set(args.arms) if args.arms else None
    results: dict[str, dict] = {}
    perattr_results: dict[str, dict] = {}

    for arm in ARMS:
        if arm.dataset != "ct_rate":
            continue
        if target and arm.name not in target:
            continue
        if arm.ctfb_skip:
            print(f"[ctfb-ci] {arm.name}: SKIP (ctfb_skip=True in manifest)")
            continue
        # Pick which prediction file to score. If the manifest overrides CTFB
        # with the original cached-against source, use that; otherwise the normalized
        # jsonl we already built for the other metrics.
        if arm.ctfb_source is not None:
            # Build (or reuse) a side-car normalized jsonl pointing at
            # the original prediction source.
            if not arm.ctfb_normalized_path.exists() or args.force:
                _build_ctfb_normalized(arm)
            norm = arm.ctfb_normalized_path
        else:
            norm = arm.normalized_path
        if not norm.exists():
            print(f"[ctfb-ci] {arm.name}: MISSING {norm}")
            continue
        per_scan_out = PERSCAN_DIR / f"{arm.name}_ctfb.json"
        if per_scan_out.exists() and not args.force:
            print(f"[ctfb-ci] {arm.name}: cache hit; using existing per-scan")
            doc = json.loads(per_scan_out.read_text())
        else:
            reports = load_reports(norm, qa_keys)
            n_cov = sum(1 for v in vols if reports.get(v, "").strip())
            print(f"[ctfb-ci] {arm.name}: {n_cov}/{len(vols)} studies with reports; scoring...")
            r = ctfb.run_config(arm.name, reports, qa, vols, info, judge, cache, args.workers,
                                return_per_study=True)
            per_scan_out.write_text(json.dumps(r, indent=2))
            doc = r

        ps = doc.get("per_study", {})
        ci = _bootstrap_metric(ps, args.bootstrap_B, args.seed)
        results[arm.name] = {"display": arm.display, "group": arm.group, **ci}
        print(f"  {arm.name:30s} micro {ci['micro']['point']:5.2f} [{ci['micro']['ci_lo']:5.2f}, {ci['micro']['ci_hi']:5.2f}]  "
              f"macro {ci['macro']['point']:5.2f} [{ci['macro']['ci_lo']:5.2f}, {ci['macro']['ci_hi']:5.2f}]")

        # per-attribute CIs (Frames 9/10). Needs per_study_by_attr, which the
        # refactored run_config emits; older cached per_scan jsons may lack it
        # (re-run with --force to populate).
        psa = doc.get("per_study_by_attr")
        if psa:
            perattr_results[arm.name] = {
                "display": arm.display, "group": arm.group,
                **_bootstrap_per_attr(psa, args.bootstrap_B, args.seed),
            }

    out = BOOTSTRAP_DIR / "ctfb_ci.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\n[ctfb-ci] wrote -> {out}  ({len(results)} arms)")
    out_pa = BOOTSTRAP_DIR / "ctfb_perattr_ci.json"
    out_pa.write_text(json.dumps(perattr_results, indent=2))
    print(f"[ctfb-ci] wrote -> {out_pa}  ({len(perattr_results)} arms)")


if __name__ == "__main__":
    main()
