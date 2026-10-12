#!/usr/bin/env python3
"""Build SFT training pairs for the informed / Arm-B (real-number) Qwen3.5 LoRA writer.

Each pair:
  INPUT  = the grounded record's INFORMED worksheet (REAL measurement values + 18-label
           classifier + ext presence signals), serialized EXACTLY as inference feeds it
           (writer.build_informed_worksheet + INFORMED_DIRECTIVE + synthesis_directive +
           build_messages with system=INFORMED_SYSTEM, exemplar=None).
  TARGET = the volume's REAL CT-RATE report text (Findings_EN + Impressions_EN), lightly
           cleaned, wrapped in the FINDINGS:/IMPRESSION: shape INFORMED_SYSTEM mandates.

Design: real numbers shown to the model (no masking on the input side); number-safety is
AUDITED at inference by writer.verify_numbers, not caged here. Reversible to a masked/grounded
design by swapping build_informed_worksheet -> mask_record + SYSTEM/GUIDED_DIRECTIVE.

Split: by data/cohorts/dev_ids.csv (dev volume -> dev.jsonl, else train.jsonl). The record
FILENAMES are all train_*; the split is by JOIN, not by prefix.

Leakage / integrity: hard-fail on any valid_* target; assert every stem is train_*; assert no
patient straddles train/dev. Skip (and count) records whose report row is missing/empty-findings.
"""
from __future__ import annotations
import sys, os, csv, json, glob, re

# --- paths ---------------------------------------------------------------------------------
RW = "/workspace/code/text_route/report_writer"
MB = "/workspace/code/shared/segmentation_toolbox"
RECORDS_DIR = os.path.join(RW, "records_train_grounded")
REPORTS_CSV = "/workspace/data/ct_rate/reports/train_reports.csv"
DEV_IDS_CSV = os.path.join(RW, "data/cohorts/dev_ids.csv")
OUT_DIR = os.path.join(RW, "data/sft")
TRAIN_OUT = os.path.join(OUT_DIR, "train.jsonl")
DEV_OUT = os.path.join(OUT_DIR, "dev.jsonl")

# writer.py imports reportability/render_template/retrieval by BARE name -> RW must be on path.
sys.path.insert(0, MB)   # only needed if record.py is imported; harmless otherwise
sys.path.insert(0, RW)
import writer as W  # noqa: E402


# --- text cleaning -------------------------------------------------------------------------
_EMPTY = {"", "nan", "none"}


def clean_field(x) -> str:
    """Clean one report cell. Treat nan/none/blank as empty; collapse whitespace runs;
    do not otherwise rewrite the clinical text."""
    s = str(x) if x is not None else ""
    if s.strip().lower() in _EMPTY:
        return ""
    s = s.strip()
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def build_target(findings: str, impressions: str) -> str | None:
    """Assemble the assistant target in the FINDINGS:/IMPRESSION: shape INFORMED_SYSTEM mandates.
    Returns None if Findings is empty (unusable target -> skip the pair)."""
    f = clean_field(findings)
    if not f:
        return None
    imp = clean_field(impressions)
    if imp:
        return f"FINDINGS:\n{f}\n\nIMPRESSION:\n{imp}"
    return f"FINDINGS:\n{f}"


def patient_of(stem: str) -> str:
    """Patient key = first two underscore fields of the VolumeName stem (e.g. train_10030)."""
    return "_".join(stem.split("_")[:2])


# --- loaders -------------------------------------------------------------------------------
def load_dev_stems() -> set[str]:
    stems = set()
    with open(DEV_IDS_CSV, newline="") as fh:
        for row in csv.DictReader(fh):
            vn = row["VolumeName"].strip()
            stems.add(vn[:-7] if vn.endswith(".nii.gz") else vn)
    return stems


def load_report_index() -> dict[str, dict]:
    """VolumeName-without-.nii.gz -> report row."""
    idx = {}
    with open(REPORTS_CSV, newline="") as fh:
        for row in csv.DictReader(fh):
            vn = row["VolumeName"].strip()
            key = vn[:-7] if vn.endswith(".nii.gz") else vn
            idx[key] = row
    return idx


# --- input serialization (REUSE writer.py, informed mode) ----------------------------------
def build_input_messages(rec: dict) -> list[dict]:
    serialized = W.build_informed_worksheet(rec)                             # writer.py:578
    directive = W.INFORMED_DIRECTIVE + "\n\n" + W.synthesis_directive(rec)   # :528 + :488
    return W.build_messages(serialized, exemplar=None,                       # :642
                            directive=directive, system=W.INFORMED_SYSTEM)   # :546


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    dev_stems = load_dev_stems()
    report_index = load_report_index()

    record_paths = sorted(glob.glob(os.path.join(RECORDS_DIR, "*.json")))
    assert record_paths, f"no records in {RECORDS_DIR}"

    train_rows, dev_rows = [], []
    n_skipped_no_report = 0
    example_pair = None

    for path in record_paths:
        stem = os.path.basename(path)[:-5]  # strip ".json"

        # --- leakage: record filenames must all be train_* (no valid_/dev_ prefix) ---------
        assert stem.startswith("train_"), f"record stem is not train_*: {stem}"

        # --- join to the real report ------------------------------------------------------
        row = report_index.get(stem)
        if row is None:
            n_skipped_no_report += 1
            continue
        target = build_target(row.get("Findings_EN", ""), row.get("Impressions_EN", ""))
        if target is None:            # empty findings -> unusable target
            n_skipped_no_report += 1
            continue

        # --- input (informed serialization reused from writer.py) -------------------------
        with open(path) as fh:
            rec = json.load(fh)
        messages_in = build_input_messages(rec)
        messages = messages_in + [{"role": "assistant", "content": target}]

        split = "dev" if stem in dev_stems else "train"
        obj = {"messages": messages, "stem": stem, "split": split}
        (dev_rows if split == "dev" else train_rows).append(obj)
        if example_pair is None:
            example_pair = obj

    # --- leakage + integrity assertions (hard-fail) ---------------------------------------
    train_stems = {o["stem"] for o in train_rows}
    dev_stems_used = {o["stem"] for o in dev_rows}
    all_stems = train_stems | dev_stems_used

    # 1. no valid_ anywhere (targets or dev list)
    assert not any(s.startswith("valid_") for s in all_stems), "valid_* leaked into targets"
    assert not any(s.startswith("valid_") for s in dev_stems), "valid_* in dev_ids"
    # 2. every stem is train_*
    assert all(s.startswith("train_") for s in all_stems), "non-train_ stem present"
    # 3. split routing: dev stems only in dev.jsonl, train only in train.jsonl; disjoint
    assert all(o["stem"] in dev_stems for o in dev_rows), "dev row not in dev_ids"
    assert all(o["stem"] not in dev_stems for o in train_rows), "train row in dev_ids"
    assert train_stems.isdisjoint(dev_stems_used), "stem in both splits"
    # 4. no patient straddle
    patients_train = {patient_of(s) for s in train_stems}
    patients_dev = {patient_of(s) for s in dev_stems_used}
    assert patients_train.isdisjoint(patients_dev), (
        f"patient straddles train/dev: {patients_train & patients_dev}")

    # --- write jsonl ----------------------------------------------------------------------
    def write_jsonl(path, rows):
        with open(path, "w") as fh:
            for o in rows:
                fh.write(json.dumps(o, ensure_ascii=False) + "\n")

    write_jsonl(TRAIN_OUT, train_rows)
    write_jsonl(DEV_OUT, dev_rows)

    # --- summary --------------------------------------------------------------------------
    n_train, n_dev = len(train_rows), len(dev_rows)
    print("=" * 78)
    print("SFT pair build (informed / Arm-B, real numbers, no distillation)")
    print("=" * 78)
    print(f"records scanned      : {len(record_paths)}")
    print(f"n_train              : {n_train}   -> {TRAIN_OUT}")
    print(f"n_dev                : {n_dev}   -> {DEV_OUT}")
    print(f"n_skipped(no report) : {n_skipped_no_report}")
    print(f"emitted total        : {n_train + n_dev}")
    print(f"assert emitted+skip==scanned: {n_train + n_dev + n_skipped_no_report == len(record_paths)}")
    print("=" * 78)

    if example_pair is not None:
        def trunc(s, n=900):
            return s if len(s) <= n else s[:n] + f"\n... [truncated {len(s) - n} chars]"
        print(f"EXAMPLE PAIR  stem={example_pair['stem']}  split={example_pair['split']}")
        for m in example_pair["messages"]:
            print("-" * 78)
            print(f"[{m['role'].upper()}]")
            print(trunc(m["content"]))
        print("=" * 78)


if __name__ == "__main__":
    main()
