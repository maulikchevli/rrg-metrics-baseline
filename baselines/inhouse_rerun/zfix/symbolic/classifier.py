"""Classifier block of the in-house TEST records (records_test_fixed): the stored recipe is text_route/pipeline/
ih_prep_ofix.py `fixed` = inhouse_seg/symbolic/value_dump/build_prompt_records.py with only SRC/OUT swapped (populates
findings_classifier with all 87 probe probabilities and sections_present with the labels present at the per-class 5-fold
OOF operating point: KFold(5, shuffle, random_state=0), threshold grid 0.02..0.98, F1-optimal on the train folds).
Here POOL is swapped as well, to the pool rebuilt on corrected input (pool.py); nothing else changes. Same
assert-count guard as ih_prep_ofix.py (each replaced line must occur exactly once).

    <eval venv python> classifier.py run [--src DIR] [--out DIR] [--pool NPZ]   (defaults: the zfix run dir + new pool)
    python3 classifier.py ok                                                 done check: stamp matches the current
                                                                             records_test_v2 fingerprint + pool sha256
"""
from __future__ import annotations

import argparse
import os
import runpy
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

BPR = C.SYM / "value_dump/build_prompt_records.py"
LINES = ('POOL = "/workspace/third_party/lexpert/results/paper/pools/colipri-crm_inhouse.npz"',
         'SRC = f"{MS}/symbolic/data/records_inhouse_test"',
         'OUT = f"{MS}/symbolic/data/records_inhouse_test_fixed"')


def variant(src: str, out: str, pool: str, where: Path) -> Path:
    s = BPR.read_text()
    for line in LINES:
        assert s.count(line) == 1, f"build_prompt_records.py changed: {line!r} occurs {s.count(line)} times"
    s = (s.replace(LINES[0], f'POOL = "{pool}"').replace(LINES[1], f'SRC = "{src}"').replace(LINES[2], f'OUT = "{out}"'))
    p = where / "_build_prompt_records_zfix.py"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(s)
    return p


def cmd_run(a):
    os.umask(0o007)
    C.require_recipe(["build_prompt_records.py"])
    src, out, pool = Path(a.src), Path(a.out), Path(a.pool)
    if out.exists():                                          # never mix records of two builds
        shutil.rmtree(out)
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    p = variant(str(src), str(tmp), str(pool), out.parent)
    runpy.run_path(str(p), run_name="__main__")
    n_src, n_out = len(list(src.glob("*.json"))), len(list(tmp.glob("*.json")))
    if n_src != n_out:
        raise SystemExit(f"wrote {n_out} records for {n_src} inputs")
    os.replace(tmp, out)
    if a.stamp:
        fp, _ = C.records_fingerprint(src)
        C.write_json(C.CLS_STAMP, {"time": C.now(), "src_fingerprint": fp, "pool_sha256": C.sha256_file(pool),
                                   "out_fingerprint": C.records_fingerprint(out)[0], "n": n_out, "pool": str(pool)})
    return 0


def cmd_ok(a):
    s = C.read_json(C.CLS_STAMP)
    try:
        ok = (s and C.POOL.is_file() and C.sha256_file(C.POOL) == s["pool_sha256"]
              and C.records_fingerprint(C.RECORDS_V2)[0] == s["src_fingerprint"]
              and C.records_fingerprint(C.RECORDS_FIXED)[0] == s["out_fingerprint"])
    except (OSError, KeyError):
        ok = False
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--src", default=str(C.RECORDS_V2))
    r.add_argument("--out", default=str(C.RECORDS_FIXED))
    r.add_argument("--pool", default=str(C.POOL))
    r.add_argument("--no-stamp", dest="stamp", action="store_false")
    sp.add_parser("ok")
    a = ap.parse_args(argv)
    return {"run": cmd_run, "ok": cmd_ok}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
