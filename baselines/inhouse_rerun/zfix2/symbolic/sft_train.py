"""records_train_fixed and the German SFT pairs from the corrected train worksheets: the stored commands
(text_route/pipeline/orchestrate_ofix.py jobs ih_train_fixed and ih_sft) run unchanged as subprocesses; only --records and
the output dirs differ.

  fixed   inhouse_seg/symbolic/value_dump/populate_records_from_questions.py
            --questions inhouse_seg/rate_de/rate_out/rate_symbolic_train_befund/questions.csv   (unchanged: report-derived labels)
            --records runs/symbolic_zfix/inhouse/records_train_v2 --out runs/symbolic_zfix/inhouse/records_train_fixed
  sft     inhouse_seg/symbolic/build_sft_pairs_de.py --records records_train_fixed --targets symbolic/data/targets_train.csv
            --dev-ids symbolic/data/dev_ids.csv --out-dir runs/symbolic_zfix/inhouse/sft_de_fixed

Both write into a temp dir that replaces the output only when complete (the scripts never clear --out themselves).

    <eval venv python> sft_train.py fixed run | fixed ok      (ok: stamp matches the current records_train_v2 + output,
                                                               and the train worksheet gate passed for these worksheets)
    <eval venv python> sft_train.py sft run   | sft ok        (ok: stamp matches the current records_train_fixed + files)

Pair-count check (sft run, exit 1 on failure): the stems / splits of the new pairs must equal those of the stored
runs/symbolic_ofix/inhouse/sft_de_fixed (2,884 train / 152 dev) minus volumes without a new worksheet (recorded worksheet
failures, listed); the German target (assistant turn) of every stem must be byte-identical to the stored one (targets are
unchanged), and at least 50% of the flip_z=1 user prompts (worksheets) must differ from the stored ones (the orientation
fix reached the training input). Per flip_z stratum the share of changed prompts is recorded. Only the stem / split
fields and sha256 digests of the turns are compared; no text is printed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common2 as K  # noqa: E402

C = K.phase1("train")
import worksheets as WS  # noqa: E402


def _env():
    env = dict(os.environ, PYTHONUTF8="1")
    env.pop("PYTHONPATH", None)
    return env


def _run(argv, cwd, log: Path) -> tuple[int, str]:
    K.say(f"run: (cd {cwd} && {K.PY_EVAL} {' '.join(map(str, argv))})")
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8") as lf:
        rc = subprocess.run([str(K.PY_EVAL), *map(str, argv)], cwd=cwd, env=_env(), stdout=lf, stderr=subprocess.STDOUT).returncode
    out = log.read_text(encoding="utf-8", errors="replace")
    print(out[-2000:], flush=True)
    return rc, out


def _swap(tmp: Path, out: Path):
    if out.exists():
        shutil.rmtree(out)
    os.replace(tmp, out)


# ---------------------------------------------------------------- records_train_fixed
def fixed_run(a):
    os.umask(0o007)
    K.require_recipe2()
    if WS.cmd_gate_ok(argparse.Namespace()) != 0:
        K.say("FAIL: the train worksheet gate has not passed for the current records_train_v2 (ws_train.py gate)")
        return 1
    src, out = K.RECORDS_TRAIN_V2, K.RECORDS_TRAIN_FIXED
    fp_src, shas = K.records_fingerprint(src)
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    rc, log = _run([K.POPULATE, "--questions", K.QUESTIONS, "--records", src, "--out", tmp], str(K.SYM),
                   K.ih("logs", "train_fixed.log"))
    if rc:
        shutil.rmtree(tmp, ignore_errors=True)
        return 1
    m = re.search(r"wrote (\d+) populated records \(\+(\d+) pass-through\)", log)
    n_pop, n_pass = (int(m.group(1)), int(m.group(2))) if m else (None, None)
    n_out = len(list(tmp.glob("*.json")))
    errs = []
    if n_out != len(shas):
        errs.append(f"wrote {n_out} records for {len(shas)} worksheets")
    if n_pop is None or n_pop + n_pass != len(shas):
        errs.append(f"populated {n_pop} + pass-through {n_pass} != {len(shas)} worksheets")
    n_missing = len(C.cohort()) - len(shas)
    if n_missing == 0 and (n_pop, n_pass) != (K.STORED["populated"], K.STORED["pass_through"]):
        errs.append(f"all {len(shas)} worksheets present but populated/pass-through {n_pop}/{n_pass} != stored "
                    f"{K.STORED['populated']}/{K.STORED['pass_through']}")
    if errs:
        shutil.rmtree(tmp, ignore_errors=True)
        for e in errs:
            K.say("FAIL: " + e)
        return 1
    _swap(tmp, out)
    K.write_json(K.FIXED_STAMP, {
        "time": K.now(), "src_fingerprint": fp_src, "out_fingerprint": K.records_fingerprint(out)[0], "n": n_out,
        "n_populated": n_pop, "n_pass_through": n_pass, "n_cohort": len(C.cohort()), "n_missing_worksheets": n_missing,
        "stored": {"populated": K.STORED["populated"], "pass_through": K.STORED["pass_through"]},
        "questions": str(K.QUESTIONS), "questions_sha256": K.sha256_file(K.QUESTIONS),
        "script_sha256": K.sha256_file(K.POPULATE), "ws_check_fingerprint": (C.read_json(C.WS_CHECK) or {}).get(
            "records_fingerprint")})
    K.say(f"records_train_fixed: {n_out} records ({n_pop} populated + {n_pass} pass-through; stored 3036 + 2) -> {out}")
    return 0


def fixed_ok(a=None) -> int:
    s = K.read_json(K.FIXED_STAMP)
    try:
        ok = (s and WS.cmd_gate_ok(argparse.Namespace()) == 0
              and K.records_fingerprint(K.RECORDS_TRAIN_V2)[0] == s["src_fingerprint"]
              and K.records_fingerprint(K.RECORDS_TRAIN_FIXED)[0] == s["out_fingerprint"])
    except (OSError, KeyError):
        ok = False
    return 0 if ok else 1


# ---------------------------------------------------------------- SFT pairs
def _pairs(path: Path) -> dict:
    """stem -> (split, sha256 of the user turn, sha256 of the assistant turn); no text leaves this function"""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            msgs = d["messages"]
            user = next(m["content"] for m in msgs if m["role"] == "user")
            asst = msgs[-1]["content"] if msgs[-1]["role"] == "assistant" else ""
            out[d["stem"]] = (d.get("split"), K.sha256_text(user), K.sha256_text(asst))
    return out


def compare_to_stored(new_dir: Path, stored_dir: Path, missing_ws: set, flips: dict) -> tuple[list, dict]:
    errs, info = [], {}
    new, old = {}, {}
    for sp in ("train_de", "dev_de"):
        new.update(_pairs(new_dir / f"{sp}.jsonl"))
        old.update(_pairs(stored_dir / f"{sp}.jsonl"))
    expect = {s for s in old if s not in missing_ws}
    extra, lost = sorted(set(new) - expect), sorted(expect - set(new))
    if extra or lost:
        errs.append(f"SFT stems differ from the stored pairs minus missing worksheets: {len(extra)} extra {extra[:3]}, "
                    f"{len(lost)} lost {lost[:3]}")
    common = sorted(set(new) & set(old))
    bad_split = [s for s in common if new[s][0] != old[s][0]]
    bad_tgt = [s for s in common if new[s][2] != old[s][2]]
    if bad_split:
        errs.append(f"{len(bad_split)} stems changed split: {bad_split[:3]}")
    if bad_tgt:
        errs.append(f"{len(bad_tgt)} German targets differ from the stored ones (targets are unchanged): {bad_tgt[:3]}")
    strata = {}
    for s in common:
        f = str(flips.get(s, "?"))
        st = strata.setdefault(f, {"n": 0, "prompt_changed": 0})
        st["n"] += 1
        st["prompt_changed"] += int(new[s][1] != old[s][1])
    for f, st in strata.items():
        st["share_changed"] = round(st["prompt_changed"] / st["n"], 4) if st["n"] else None
    s1 = strata.get("1", {})
    if not s1.get("n") or s1["share_changed"] < K.MIN_FLIP1_CHANGED:
        errs.append(f"only {s1.get('prompt_changed', 0)}/{s1.get('n', 0)} flip_z=1 worksheets differ from the stored "
                    f"(upside-down) ones (need >= {K.MIN_FLIP1_CHANGED:.0%}): the corrected inputs did not reach the SFT")
    info.update(n_new=len(new), n_stored=len(old), missing_worksheets=sorted(missing_ws & set(old)), extra=extra[:20],
                lost=lost[:20], n_split_changed=len(bad_split), n_target_changed=len(bad_tgt), prompt_changed=strata)
    return errs, info


def sft_run(a):
    os.umask(0o007)
    K.require_recipe2()
    if fixed_ok() != 0:
        K.say("FAIL: records_train_fixed is not the build of the current gated train worksheets (sft_train.py fixed ok)")
        return 1
    out = K.SFT_DIR
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    rc, log = _run([K.BUILD_SFT, "--records", K.RECORDS_TRAIN_FIXED, "--targets", K.TARGETS, "--dev-ids", K.DEV_IDS,
                    "--out-dir", tmp], str(K.SYM), K.ih("logs", "sft.log"))
    if rc:
        shutil.rmtree(tmp, ignore_errors=True)
        return 1
    m = re.search(r"train=(\d+) dev=(\d+) skipped=(\d+)", log)
    n_tr, n_dev, n_skip = (int(x) for x in m.groups()) if m else (None, None, None)
    lines = {sp: sum(1 for l in open(tmp / f"{sp}.jsonl", encoding="utf-8") if l.strip()) for sp in ("train_de", "dev_de")}
    cohort = C.cohort()
    have = {p.name[:-5] for p in K.RECORDS_TRAIN_FIXED.glob("*.json")}
    missing_ws = set(cohort) - have
    errs = []
    if (n_tr, n_dev) != (lines["train_de"], lines["dev_de"]):
        errs.append(f"log says train={n_tr} dev={n_dev}, files have {lines}")
    if not missing_ws and (lines["train_de"], lines["dev_de"]) != (K.STORED["sft_train"], K.STORED["sft_dev"]):
        errs.append(f"all worksheets present but {lines['train_de']}/{lines['dev_de']} pairs != stored "
                    f"{K.STORED['sft_train']}/{K.STORED['sft_dev']}")
    cerrs, info = compare_to_stored(tmp, K.STORED_SFT, missing_ws, C.zfix_table())
    errs += cerrs
    rec = {"time": K.now(), "passed": not errs, "errors": errs, "n_train": lines["train_de"], "n_dev": lines["dev_de"],
           "n_skipped": n_skip, "stored": {"train": K.STORED["sft_train"], "dev": K.STORED["sft_dev"],
                                           "skipped": K.STORED["sft_skipped"]},
           "n_missing_worksheets": len(missing_ws), "comparison": info,
           "fixed_fingerprint": K.records_fingerprint(K.RECORDS_TRAIN_FIXED)[0],
           "targets_sha256": K.sha256_file(K.TARGETS), "dev_ids_sha256": K.sha256_file(K.DEV_IDS),
           "script_sha256": K.sha256_file(K.BUILD_SFT)}
    if errs:
        shutil.rmtree(tmp, ignore_errors=True)
        K.write_json(K.SFT_STAMP.with_name("sft_de_fixed.failed.json"), rec)
        for e in errs:
            K.say("FAIL: " + e)
        return 1
    _swap(tmp, out)
    rec.update(train_sha256=K.sha256_file(out / "train_de.jsonl"), dev_sha256=K.sha256_file(out / "dev_de.jsonl"))
    K.write_json(K.SFT_STAMP, rec)
    K.say(f"SFT pairs: train {lines['train_de']} / dev {lines['dev_de']} (stored 2884 / 152; missing worksheets "
          f"{len(missing_ws)}); prompts changed per flip_z: "
          + ", ".join(f"{f}: {v['prompt_changed']}/{v['n']}" for f, v in sorted(info["prompt_changed"].items())))
    return 0


def sft_ok(a=None) -> int:
    s = K.read_json(K.SFT_STAMP)
    try:
        ok = (s and s.get("passed") and fixed_ok() == 0
              and K.records_fingerprint(K.RECORDS_TRAIN_FIXED)[0] == s["fixed_fingerprint"]
              and K.sha256_file(K.SFT_DIR / "train_de.jsonl") == s["train_sha256"]
              and K.sha256_file(K.SFT_DIR / "dev_de.jsonl") == s["dev_sha256"])
    except (OSError, KeyError):
        ok = False
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["fixed", "sft"])
    ap.add_argument("cmd", choices=["run", "ok"])
    a = ap.parse_args(argv)
    return {("fixed", "run"): fixed_run, ("fixed", "ok"): fixed_ok, ("sft", "run"): sft_run,
            ("sft", "ok"): sft_ok}[(a.what, a.cmd)](a)


if __name__ == "__main__":
    sys.exit(main())
