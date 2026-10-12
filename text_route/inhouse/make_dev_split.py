#!/usr/bin/env python3
"""Patient-grouped dev split from the 3038-vol German train cohort.

Reads patients_train.csv (accnr, PatientID, <labels>). Splits PATIENTS (not accnrs) so
no patient straddles train/dev — mandatory here (up to 16 scans/patient). Deterministic
(seed 0). Official val = the 2953 test set — we NEVER carve dev from test.

Emits <out>/dev_ids.csv : one dev accnr per line (consumed by build_sft_pairs_de.py).
"""
from __future__ import annotations
import argparse, csv, os, sys, hashlib


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", required=True, help="patients_train.csv (accnr,PatientID,...)")
    ap.add_argument("--out", required=True, help="dev_ids.csv output")
    ap.add_argument("--fraction", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.patients)))
    if not rows:
        sys.exit("empty patients file")
    pid_key = "PatientID" if "PatientID" in rows[0] else "accnr"  # fallback: per-scan
    # group accnrs by patient
    by_pat: dict[str, list[str]] = {}
    for r in rows:
        by_pat.setdefault(str(r[pid_key]), []).append(str(r["accnr"]))
    # deterministic patient hash -> stable pseudo-random ordering (seeded)
    def h(p: str) -> float:
        d = hashlib.md5(f"{args.seed}:{p}".encode()).hexdigest()
        return int(d[:8], 16) / 0xFFFFFFFF
    pats = sorted(by_pat, key=h)
    n_dev = max(1, round(len(pats) * args.fraction))
    dev_pats = set(pats[:n_dev])
    dev_accnrs = [a for p in dev_pats for a in by_pat[p]]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        for a in sorted(dev_accnrs):
            f.write(a + "\n")
    print(f"patients={len(pats)} dev_patients={len(dev_pats)} "
          f"dev_accnrs={len(dev_accnrs)}/{len(rows)} -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
