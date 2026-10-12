#!/usr/bin/env python3
"""Build German SFT pairs: (language-agnostic worksheet -> German befund), accnr-keyed.

Mirrors report_writer/build_sft_pairs.py but: targets = German befund (Findings-only),
split by an explicit dev_ids.csv of accnrs (NOT train_/valid_ stem prefixes, which don't
exist for opaque accnrs). Each line: {"messages":[system,user,assistant],"stem","split"}.
  USER      = writer.build_informed_worksheet(record)   (English worksheet, real numbers)
  ASSISTANT = "BEFUND:\\n" + cleaned German befund
"""
from __future__ import annotations
import argparse, csv, glob, json, os, re, sys

RW = "/workspace/code/text_route/report_writer"
MB = "/workspace/code/shared/segmentation_toolbox"
sys.path.insert(0, MB); sys.path.insert(0, RW)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import writer as W          # noqa: E402
from german import GERMAN_SYSTEM, GERMAN_DIRECTIVE, TARGET_HEADER  # noqa: E402

_EMPTY = {"", "nan", "none", "null"}


def clean(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True, help="records_inhouse_train_grounded dir")
    ap.add_argument("--targets", required=True, help="targets_train.csv (accnr,befund)")
    ap.add_argument("--dev-ids", required=True, help="dev_ids.csv (one dev accnr/line)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    befund = {r["accnr"]: r["befund"] for r in csv.DictReader(open(args.targets))}
    dev = {l.strip() for l in open(args.dev_ids) if l.strip()}
    print(f"targets={len(befund)} dev_ids={len(dev)}", file=sys.stderr)

    n_tr = n_dev = n_skip = 0
    ftr = open(os.path.join(args.out_dir, "train_de.jsonl"), "w")
    fdev = open(os.path.join(args.out_dir, "dev_de.jsonl"), "w")
    for path in sorted(glob.glob(os.path.join(args.records, "*.json"))):
        acc = os.path.basename(path)[:-5]              # <accnr>.json -> accnr
        tgt = clean(befund.get(acc, ""))
        if tgt.lower() in _EMPTY:
            n_skip += 1; continue
        rec = json.load(open(path))
        worksheet = W.build_informed_worksheet(rec)
        if not worksheet or not worksheet.strip():
            n_skip += 1; continue
        msgs = W.build_messages(worksheet, exemplar=None, directive=GERMAN_DIRECTIVE,
                                system=GERMAN_SYSTEM)
        assistant = f"{TARGET_HEADER}\n{tgt}"
        rec_out = {"messages": msgs + [{"role": "assistant", "content": assistant}],
                   "stem": acc, "split": "dev" if acc in dev else "train"}
        (fdev if acc in dev else ftr).write(json.dumps(rec_out, ensure_ascii=False) + "\n")
        if acc in dev: n_dev += 1
        else: n_tr += 1
    ftr.close(); fdev.close()
    print(f"train={n_tr} dev={n_dev} skipped={n_skip} -> {args.out_dir}", file=sys.stderr)
    return 0 if n_tr else 1


if __name__ == "__main__":
    sys.exit(main())
