"""Merge of symbolic_lora_zfix for scoring: phase-1 merge.py (coverage <= max(1, 0.5%) missing of the 2,953, every output
from the current test record, flip_z at generation == table, phase-1 worksheet gate + classifier stamp current; writes
runs/external_baselines/inhouse/symbolic_lora_zfix/{reports.csv, rate_arm.csv, merge_check.json, missing.tsv} and the
run-dir CSV / index.json / README.md of runs/symbolic_zfix), preceded by the phase-2 checks:

  * the train side is current end to end (lora_train.py chain-ok, run under the train environment): train worksheet
    gate, records_train_fixed, SFT pairs, adapter == training marker;
  * every shard was generated with the current adapter (parts/<i>ofN.adapter.json);
  * German share of the outputs (phase-1 gen.lang) >= 0.95 (ZFIX2_SYM_MIN_DE; stored row 2,947/2,953 = 0.998, the
    no-FT base writer ~0.86: a lower share means the adapter did not act).
Their record: runs/external_baselines/inhouse/symbolic_lora_zfix/zfix2_check.json.

    <eval venv python> merge_lora.py merge [--shards 4]
    <eval venv python> merge_lora.py ok    [--shards 4]     done check
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common2 as K  # noqa: E402

C = K.phase1("test")
import merge as M  # noqa: E402  (phase-1 merge.py, bound to the extended common)
import gen as G  # noqa: E402
from inhouse_rerun.zfix2 import train_env as TE  # noqa: E402


def train_chain_ok() -> tuple[bool, str]:
    """lora_train.py chain-ok in a fresh process with the TRAIN environment (one side per process)"""
    env = dict(os.environ)
    if os.environ.get("ZFIX2_SYM_TEST") == "1" and os.environ.get("ZFIX2_SYM_TRAIN_ENV"):
        env.update(json.loads(os.environ["ZFIX2_SYM_TRAIN_ENV"]))     # tests: the synthetic train world
    else:
        env.update(TE.TRAIN_ENV, ZFIX_SYM_MANIFEST=str(TE.MANIFEST_TRAIN))
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, str(K.HERE / "lora_train.py"), "chain-ok"], env=env, capture_output=True,
                       text=True, timeout=1800)
    return r.returncode == 0, (r.stdout.strip() or r.stderr.strip()[-300:])


def shard_stamps(n: int, sha: str) -> list:
    bad = []
    for i in range(n):
        s = K.read_json(C.parts_dir(K.STEM) / f"{i}of{n}.adapter.json") or {}
        if s.get("adapter_sha256") != sha:
            bad.append(f"{i}/{n}")
    return bad


def phase2_checks(n_shards: int) -> tuple[list, dict]:
    errs, info = [], {}
    st = K.adapter_state()
    if not st["ok"]:
        errs.append(f"adapter: {st['why']}")
    ok, out = train_chain_ok()
    info["train_chain"] = out
    if not ok:
        errs.append(f"train side not current (lora_train.py chain-ok): {out}")
    if st["ok"]:
        bad = shard_stamps(n_shards, st["adapter_sha256"])
        if bad:
            errs.append(f"shards {bad} not generated with the current adapter")
    res = M.outputs(K.STEM)
    langs = {}
    for t, _ in res.values():
        lg = G.lang(t)
        langs[lg] = langs.get(lg, 0) + 1
    share = langs.get("de", 0) / len(res) if res else 0.0
    if share < K.MIN_DE_SHARE:
        errs.append(f"German share {share:.3f} < {K.MIN_DE_SHARE} ({langs}; stored {K.STORED['lang_counts']})")
    info.update(adapter_sha256=st.get("adapter_sha256"), languages=langs, de_share=round(share, 4),
                stored_languages=K.STORED["lang_counts"], outputs_fingerprint=M.fingerprint(res), n_outputs=len(res),
                training=(st.get("marker") or {}).get("parsed_log"), trainer_state=(st.get("marker") or {}).get(
                    "trainer_state"))
    return errs, info


def cmd_merge(a):
    os.umask(0o007)
    errs, info = phase2_checks(a.shards)
    md = C.inhouse_dir(K.STEM)
    md.mkdir(parents=True, exist_ok=True)
    rc = 1
    if not errs:
        rc = M.cmd_merge(argparse.Namespace(stem=K.STEM))
        if rc:
            errs.append("phase-1 merge.py failed (merge_check.json has the reasons)")
    rec = {"time": K.now(), "stem": K.STEM, "passed": not errs, "errors": errs, "replaces": K.REPLACES,
           "adapter_dir": str(K.CKPT), **info}
    K.write_json(md / "zfix2_check.json", rec)
    for e in errs:
        print("ERROR: " + e, file=sys.stderr)
    print(f"[{K.GROUP}.merge_lora] {'ok' if not errs else 'FAILED'}: German {info.get('de_share')}, "
          f"{info.get('n_outputs')} outputs -> {md}")
    return 0 if not errs else 1


def cmd_ok(a):
    md = C.inhouse_dir(K.STEM)
    rec = K.read_json(md / "zfix2_check.json")
    mc = K.read_json(md / "merge_check.json")
    try:
        st = K.adapter_state()
        ok = (rec and rec.get("passed") and mc and st["ok"] and rec.get("adapter_sha256") == st["adapter_sha256"]
              and rec.get("outputs_fingerprint") == mc.get("outputs_fingerprint")
              and not shard_stamps(a.shards, st["adapter_sha256"])
              and M.cmd_ok(argparse.Namespace(stem=K.STEM)) == 0 and train_chain_ok()[0])
    except Exception:  # noqa: BLE001
        ok = False
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["merge", "ok"])
    ap.add_argument("--shards", type=int, default=K.N_SHARDS)
    a = ap.parse_args(argv)
    return {"merge": cmd_merge, "ok": cmd_ok}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
