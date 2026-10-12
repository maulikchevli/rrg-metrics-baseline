#!/usr/bin/env python3
"""
Convert RadAgent minimal_inference batch output -> reports.csv
(columns: VolumeName, generated_report) matching the format used by
CT-CHAT / Merlin so it drops straight into the measurement benchmark.

RadAgent batch writes one JSON per case under <out>/trajectory/<stem>_trajectory<task_id>.json.
Each file is a list of chat messages followed by a metadata dict carrying image_path/task_id/status.
The final report is the assistant message whose content is a JSON object with
{"action": "final_answer", "answer": "<report>"}.

Usage:
    python convert_radagent_output.py --trajectory-dir <out>/trajectory --out radagent_reports.csv
"""
import argparse, json, re
from pathlib import Path
import pandas as pd
from ctrate_recon_dedup import lowest_recon_indices  # same dir; on sys.path[0]

def extract_answer(payload):
    """payload = list[messages..., meta]. Return the final_answer 'answer' string."""
    msgs = [m for m in payload if isinstance(m, dict) and "role" in m]
    for m in reversed(msgs):
        if m.get("role") != "assistant":
            continue
        content = m.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content)
        # try strict JSON, then a lenient regex for the "answer" field
        try:
            obj = json.loads(content)
            if isinstance(obj, dict) and obj.get("action") == "final_answer" and obj.get("answer"):
                return obj["answer"].strip()
        except Exception:
            pass
        mm = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', content)
        if mm:
            return bytes(mm.group(1), "utf-8").decode("unicode_escape").strip()
    # fallback: last assistant content verbatim
    for m in reversed(msgs):
        if m.get("role") == "assistant" and isinstance(m.get("content"), str):
            return m["content"].strip()
    return ""

def volume_name(payload, path):
    meta = payload[-1] if payload and isinstance(payload[-1], dict) else {}
    img = meta.get("image_path")
    if img:
        return Path(str(img)).name
    # reconstruct from filename: <VolumeStem>_trajectory<id>.json -> <VolumeStem>.nii.gz
    stem = re.sub(r"_trajectory\d*$", "", path.stem)
    return stem + ".nii.gz"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectory-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    rows, bad = [], 0
    for p in sorted(a.trajectory_dir.glob("*.json")):
        try:
            payload = json.load(open(p, encoding="utf-8"))
            rows.append({"VolumeName": volume_name(payload, p),
                         "generated_report": extract_answer(payload)})
        except Exception as e:
            bad += 1; print(f"[warn] {p.name}: {e}")
    df = pd.DataFrame(rows).drop_duplicates("VolumeName").reset_index(drop=True)
    # Enforce one reconstruction per (patient, study) -- the eval unit (matches
    # probe_bench's ctrate_dedup_keep). Defensive: the trajectory dir is globbed, so a
    # pre-dedup run may have left out-of-set reconstructions on disk; collapse them
    # to the lowest-recon volume per study so the scored set stays one-per-study.
    n_before = len(df)
    df = df.iloc[lowest_recon_indices(df["VolumeName"].tolist())].reset_index(drop=True)
    if len(df) != n_before:
        print(f"[dedup] one-recon-per-study: {n_before} -> {len(df)} reports")
    df.to_csv(a.out, index=False)
    print(f"wrote {a.out} : {len(df)} reports ({bad} unreadable, "
          f"{(df.generated_report.str.len()==0).sum()} empty)")

if __name__ == "__main__":
    main()
