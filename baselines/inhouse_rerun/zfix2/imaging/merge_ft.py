"""Merge of one FT arm into the launcher's scoring format (jobs zfix2_img.merge_<arm>; registry merge_job).

The phase-1 merge (zfix/imaging/merge.py, unchanged) after z2img.patch_ft(): D2/gen/<arm>_ft12.jsonl ->
runs/external_baselines/inhouse/<stem>/{reports.csv, rate_arm.csv, merge_check.json, missing.tsv, gen_record.json}, with
all of its checks (2,953 test cohort only, no duplicates, tokens of every row made with the current TEST table,
generation on the current test token / sidecar status, <= 14 missing). Added: the FT generation must be current for the
current training (z2img.py done-gen), and merge_check.json gets the training provenance (variant, n_train, eval losses,
checkpoint files).

    <.venv python> merge_ft.py --work W --derived D --arm A --out DIR [--zfix T]       merge (T = the TEST table)
    python3 merge_ft.py --check --work W --derived D --arm A --out DIR                    done check (stdlib)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z2img as Z2  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--derived", required=True)
    ap.add_argument("--arm", required=True, choices=list(Z2.ARMS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--zfix", default=os.environ.get("INHOUSE_ZFIX_TABLE"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    try:
        cur = Z2.done_gen(a.work, a.derived, a.arm)
    except (OSError, ValueError, KeyError):
        cur = False
    Z = Z2.patch_ft(Z2.phase1(), a.derived)
    import merge                                          # phase 1 (zfix/imaging), sees the patched zimg
    assert Path(merge.__file__).resolve().parent == Z2.P1 and merge.Z is Z
    if a.check:
        return 0 if (cur and merge.check(a.work, a.arm, a.out)) else 1
    if not cur:
        print(f"[zfix2_img.merge {a.arm}] the FT generation is not current for the current training "
              f"(z2img.py done-gen): re-run zfix2_img.gen_{a.arm}", flush=True)
        return 1
    rc = merge.main(["--work", a.work, "--derived", a.derived, "--arm", a.arm, "--out", a.out, "--zfix", a.zfix])
    mp = Path(a.out) / "merge_check.json"
    mc = Z2.read_json(mp)
    t = Z2.read_json(Z2.train_rec(a.work, a.arm))
    if mc is not None and t is not None:
        mc["stored_key"] = Z2.ARMS[a.arm]["stored_key"]
        mc["train"] = {k: t.get(k) for k in ("variant", "config", "config_sha256", "stored_config", "init_from_ckpt",
                                              "n_train", "stored_n_train", "n_val", "global_step", "stored_steps",
                                              "eval_loss", "peak_gpu", "files", "time")}
        tmp = mp.with_name(f".{mp.name}.tmp")
        tmp.write_text(json.dumps(mc, indent=1, default=str))
        os.replace(tmp, mp)
    return rc


if __name__ == "__main__":
    sys.exit(main())
