"""Convert every arm's prediction file to a canonical JSONL
``{volume_name, prediction, findings_ref, impressions_ref}`` so downstream
scorers can be called uniformly.

Reads findings_ref / impressions_ref from CT-RATE's validation_reports.csv
when the source predictions don't carry them (the original baseline CSVs, per-file
JSONs). Our own jsonls already have findings_ref embedded.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci_arms import ARMS, NORMALIZED_DIR, CT_RATE_REFERENCE_CSV, Arm


def _load_ct_rate_refs(path: Path) -> dict[str, dict]:
    refs: dict[str, dict] = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            refs[r["VolumeName"]] = {
                "findings_ref": r.get("Findings_EN", "") or "",
                "impressions_ref": r.get("Impressions_EN", "") or "",
            }
    return refs


def _normalize_jsonl_ours(src: Path, refs: dict[str, dict]) -> list[dict]:
    out: list[dict] = []
    with open(src) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            vname = r.get("volume_name") or r.get("VolumeName")
            if vname is None:
                continue
            rec = {
                "volume_name": vname,
                "prediction": str(r.get("prediction", "")),
                "findings_ref": r.get("findings_ref") or refs.get(vname, {}).get("findings_ref", ""),
                "impressions_ref": r.get("impressions_ref") or refs.get(vname, {}).get("impressions_ref", ""),
            }
            out.append(rec)
    return out


def _normalize_csv_baseline(src: Path, refs: dict[str, dict]) -> list[dict]:
    out: list[dict] = []
    with open(src) as f:
        for r in csv.DictReader(f):
            vname = r.get("VolumeName")
            if not vname:
                continue
            ref = refs.get(vname, {})
            out.append({
                "volume_name": vname,
                "prediction": str(r.get("generated_report", "")),
                "findings_ref": ref.get("findings_ref", ""),
                "impressions_ref": ref.get("impressions_ref", ""),
            })
    return out


def _normalize_csv_baseline_list(srcs: list[Path], refs: dict[str, dict]) -> list[dict]:
    """Union multiple CSVs, dropping duplicates on VolumeName (keep first)."""
    seen: set[str] = set()
    out: list[dict] = []
    for src in srcs:
        for rec in _normalize_csv_baseline(src, refs):
            if rec["volume_name"] in seen:
                continue
            seen.add(rec["volume_name"])
            out.append(rec)
    return out


def _normalize_per_file_json(src: Path, refs: dict[str, dict]) -> list[dict]:
    """the original reports_* dirs: one JSON file per volume. Fields vary slightly
    across dirs — fall back to likely keys."""
    out: list[dict] = []
    for p in sorted(src.glob("valid_*.json")):
        try:
            r = json.loads(p.read_text())
        except Exception:
            continue
        vname = r.get("VolumeName") or r.get("volume_name")
        if not vname:
            # Reconstruct from file stem; expected stems look like 'valid_123_a_1'.
            vname = p.stem + ".nii.gz"
        pred = r.get("report") or r.get("prediction") or r.get("generated_report") or ""
        ref = refs.get(vname, {})
        out.append({
            "volume_name": vname,
            "prediction": str(pred),
            "findings_ref": ref.get("findings_ref", ""),
            "impressions_ref": ref.get("impressions_ref", ""),
        })
    return out


def _normalize_per_file_txt(src: Path, refs: dict[str, dict]) -> list[dict]:
    """the original reports_fixed_raw_full etc.: one .txt per volume, no sidecar JSON."""
    out: list[dict] = []
    for p in sorted(src.glob("valid_*.txt")):
        text = p.read_text()
        vname = p.stem + ".nii.gz"
        ref = refs.get(vname, {})
        out.append({
            "volume_name": vname,
            "prediction": text,
            "findings_ref": ref.get("findings_ref", ""),
            "impressions_ref": ref.get("impressions_ref", ""),
        })
    return out


def normalize_arm(arm: Arm, refs: dict[str, dict]) -> int:
    NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = arm.normalized_path
    if arm.format == "jsonl_ours":
        rows = _normalize_jsonl_ours(arm.source, refs)
    elif arm.format == "csv_baseline":
        rows = _normalize_csv_baseline(arm.source, refs)
    elif arm.format == "csv_baseline_list":
        rows = _normalize_csv_baseline_list(arm.source, refs)
    elif arm.format == "per_file_json":
        rows = _normalize_per_file_json(arm.source, refs)
    elif arm.format == "per_file_txt":
        rows = _normalize_per_file_txt(arm.source, refs)
    else:
        raise ValueError(f"unknown format {arm.format!r} for arm {arm.name}")
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return len(rows)


def main() -> None:
    refs = _load_ct_rate_refs(CT_RATE_REFERENCE_CSV)
    print(f"[ci-normalize] loaded {len(refs)} CT-RATE reference rows")
    for arm in ARMS:
        if arm.dataset != "ct_rate":
            continue
        srcs = arm.source if isinstance(arm.source, list) else [arm.source]
        missing = [s for s in srcs if not s.exists()]
        if missing:
            print(f"  {arm.name:30s} MISSING: {missing}")
            continue
        n = normalize_arm(arm, refs)
        print(f"  {arm.name:30s} -> {arm.normalized_path.name}  ({n} rows)")


if __name__ == "__main__":
    main()
