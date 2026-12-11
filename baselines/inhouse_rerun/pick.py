"""Shared choice of in-house smoke / visual-check volumes, so every arm's smoke covers the same orientation cases.

    from inhouse_rerun import pick
    pick.smoke_volumes()            # ['<accnr>.nii.gz', ...] in this order:
        1. flip_z=1 with an L,P,I header (prefers a name starting with '-', which trips naive CLI parsing)
        2. flip_z=0 with an L,P,S header
        3. one volume whose header code is neither LPI nor LPS (any flip_z), if the table has one
        4. (extra=True) one more volume per further (header code, flip_z) combination, e.g. the true L,P,I scan
    python pick.py [--extra] [--zfix PATH]      # prints the list, comma separated

Inputs: the cohort manifest (manifest order), the orientation table (orient.TABLE or --zfix) and the header codes in
vista_content_table.tsv next to it. Without the content table, steps 1-2 fall back to flip_z only and step 3 is skipped.
Stdlib only (also imported under Reg2RG's Python 3.9).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

MANIFEST = Path("/workspace/code/text_route/report_writer/data/cohorts/inhouse_seg_manifest.csv")
REPO = Path(__file__).resolve().parents[2]
DEFAULT_TABLE = REPO / "runs/external_baselines/inhouse_rerun/orientation/zfix.tsv"


def _acc(v: str) -> str:
    return v[:-7] if v.endswith(".nii.gz") else v[:-4] if v.endswith(".nii") else v


def _read(path: Path, key: str, col: str) -> dict:
    with open(path, newline="", encoding="utf-8") as f:
        return {r[key]: (r.get(col) or "").strip() for r in csv.DictReader(f, delimiter="\t")}


def smoke_volumes(zfix: str | os.PathLike | None = None, extra: bool = False, manifest: Path = MANIFEST) -> list:
    table = Path(zfix or os.environ.get("INHOUSE_ZFIX_TABLE") or DEFAULT_TABLE)
    flip = {a: v == "1" for a, v in _read(table, "accnr", "flip_z").items()}
    ct = table.with_name("vista_content_table.tsv")
    hdr = _read(ct, "accnr", "header") if ct.is_file() else {}
    with open(manifest, newline="", encoding="utf-8") as f:
        order = [r["VolumeName"] for r in csv.DictReader(f)]
    known = [v for v in order if _acc(v) in flip]
    if len(known) < 2:
        raise SystemExit(f"orientation table {table} covers {len(known)} manifest volumes")

    def first(cond, prefer_dash=False):
        c = [v for v in known if cond(v)]
        if prefer_dash:
            c = [v for v in c if v.startswith("-")] + [v for v in c if not v.startswith("-")]
        return c[0] if c else None

    h = lambda v: hdr.get(_acc(v), "")  # noqa: E731
    sel = []
    a = first(lambda v: flip[_acc(v)] and (not hdr or h(v) == "LPI"), True) or first(lambda v: flip[_acc(v)], True)
    b = first(lambda v: not flip[_acc(v)] and (not hdr or h(v) == "LPS")) or first(lambda v: not flip[_acc(v)])
    for v in (a, b):
        if v and v not in sel:
            sel.append(v)
    if hdr:
        c = first(lambda v: h(v) not in ("LPI", "LPS", "") and v not in sel)
        if c:
            sel.append(c)
        if extra:
            seen = {(h(v), flip[_acc(v)]) for v in sel}
            for v in known:
                k = (h(v), flip[_acc(v)])
                if k[0] and k not in seen:
                    sel.append(v)
                    seen.add(k)
    while len(sel) < 2:                     # single-valued table: fill with the next volumes in manifest order
        sel.append(next(v for v in known if v not in sel))
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zfix", default=None)
    ap.add_argument("--extra", action="store_true")
    a = ap.parse_args()
    print(",".join(smoke_volumes(a.zfix, a.extra)))


if __name__ == "__main__":
    sys.exit(main())
