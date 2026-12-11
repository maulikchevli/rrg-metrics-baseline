"""Generation shards + smokes of the two LLM writers (the stored commands, run unchanged as subprocesses):

  prompt  symbolic_prompt_zfix       inhouse_seg/symbolic/gen_german.py --base Qwen/Qwen3.5-2B-Base --adapter none
                                     --skip-existing --batch-size 16 --max-new 1024 --sample --no-repeat-ngram 3
                                     (gen_german defaults: T 0.7, top-p 0.9, repetition penalty 1.1; no seed is set, as
                                     stored); German BEFUND output
  ctrate  symbolic_ctrate_noft_zfix  report_writer/eval_lora_gate.py --base Qwen/Qwen3.5-2B-Base --adapter
                                     runs/symbolic_ofix/ckpt/lora2b_clf_n22914_ofix (read only) --all-records
                                     --batch-size 16 --skip-existing (greedy, max_new 1024); English output

Input = runs/symbolic_zfix/inhouse/records_test_fixed (corrected worksheets + corrected pool); output = per-study JSON
in runs/symbolic_zfix/reports/inhouse/<stem>/ (as stored). Shards are contiguous blocks of the sorted record list whose
sizes are multiples of the batch size, so a fresh shard forms exactly the batches of the stored single-process run.

    <eval venv python> gen.py run   --kind prompt|ctrate --shard i/N    run the shard (resumable), exit 0 = shard done
    <eval venv python> gen.py smoke --kind prompt|ctrate                 pick.smoke_volumes() -> runs/symbolic_zfix/smoke/
    python3 gen.py done|progress    --kind K --shard i/N [--quiet]       done check / "<done>/<total>"
    python3 gen.py smoke-ok         --kind K

Per shard, <out>/parts/<i>of<N>.prov.tsv records for every planned volume the sha256 of the record it was generated from
(and its flip_z, batch size, attempt): an output is valid only if it parses and its record is unchanged, so outputs made
from older records are deleted and regenerated. Failures (inhouse_rerun/shard_failures.py rules): a crash inside the
generation loop is attributed to the batch being generated (the scripts write every finished batch, so it is the next
batch of the sorted list); after its second failure each member is retried alone (--batch-size 1, noted in the
provenance) and a volume that also fails alone is a recorded failure; max(1, 1%) per shard tolerated. A crash outside the
loop (model load, CUDA, out of memory) exits 3 without a record (the launcher retries).
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

PROV_COLS = ["VolumeName", "record_sha256", "flip_z", "batch_size", "attempt", "time"]
LOOP_MARKERS = ("model.generate(", "generate_batch(", "build_informed_worksheet", "build_messages", "verify_numbers",
                "json.load(open(p))", "synthesis_directive", "batch_decode", "tok(prompts")
INFRA_MARKERS = ("out of memory", "OutOfMemoryError", "CUDA error", "no CUDA", "from_pretrained", "PeftModel",
                 "CUDA driver", "NCCL")


def shard_vols(kind: str, shard: str, rec_dir: Path = None) -> list:
    i, n = (int(x) for x in shard.split("/"))
    recs = sorted(str(p) for p in Path(rec_dir or C.RECORDS_FIXED).glob("*.json"))
    accs = [os.path.basename(p)[:-5] for p in recs]
    b = C.BATCH[kind]
    per = -(-len(accs) // n)                                  # ceil(N / n)
    size = -(-per // b) * b                                   # rounded up to whole batches
    return accs[i * size:(i + 1) * size]


def tag(shard: str) -> str:
    return shard.replace("/", "of")


def read_prov(stem: str, t: str) -> dict:
    p = C.parts_dir(stem) / f"{t}.prov.tsv"
    if not p.is_file():
        return {}
    with open(p, newline="", encoding="utf-8") as f:
        return {r["VolumeName"]: r for r in csv.DictReader(f, delimiter="\t")}


def write_prov(stem: str, t: str, prov: dict):
    p = C.parts_dir(stem) / f"{t}.prov.tsv"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PROV_COLS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(prov[k] for k in sorted(prov))
    os.replace(tmp, p)


def valid_outputs(stem: str, vols: list, shas: dict, prov: dict, out: Path = None) -> set:
    out = out or C.out_dir(stem)
    ok = set()
    for a in vols:
        o = out / f"{a}.json"
        if o.is_file() and prov.get(a, {}).get("record_sha256") == shas.get(a) and C.report_text(o) is not None:
            ok.add(a)
    return ok


def _sf():
    from inhouse_rerun import shard_failures as SF
    return SF


class GpuPeak:
    """max nvidia-smi used_memory (MiB) of a child process tree root, polled every 15 s"""

    def __init__(self, pid):
        self.pid, self.peak, self._stop = pid, None, threading.Event()
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        while not self._stop.wait(15):
            try:
                out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=20).stdout
            except (OSError, subprocess.SubprocessError):
                return
            for line in out.strip().splitlines():
                try:
                    pid, mib = (int(x) for x in line.split(","))
                except ValueError:
                    continue
                if pid == self.pid:
                    self.peak = max(self.peak or 0, mib)

    def stop(self):
        self._stop.set()


def run_script(kind: str, in_dir: Path, out: Path, batch: int, log: Path) -> tuple[int, str, int | None]:
    argv, cwd = C.recipe_args(kind, str(in_dir), str(out), batch)
    env = dict(os.environ, HF_HOME=os.environ.get("HF_HOME", C.HF_HOME), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTORCH_CUDA_ALLOC_CONF=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"))
    env.pop("PYTHONPATH", None)
    log.parent.mkdir(parents=True, exist_ok=True)
    C.say(f"run: (cd {cwd} && {C.PY_EVAL} {' '.join(argv)})")
    with open(log, "w", encoding="utf-8") as lf:
        p = subprocess.Popen([str(C.PY_EVAL), *argv], cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        mon = GpuPeak(p.pid)
        rc = p.wait()
        mon.stop()
    tail = log.read_text(encoding="utf-8", errors="replace")[-6000:]
    sys.stdout.write(tail[-3000:] if rc else tail[-600:])
    return rc, tail, mon.peak


def link_dir(d: Path, accs: list):
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    for a in accs:
        os.symlink(C.RECORDS_FIXED / f"{a}.json", d / f"{a}.json")


def attributable(tail: str) -> bool:
    if any(m in tail for m in INFRA_MARKERS):
        return False
    return any(m in tail for m in LOOP_MARKERS)


def last_error(tail: str) -> str:
    lines = [l for l in tail.strip().splitlines() if l.strip()]
    return lines[-1][:300] if lines else "no output"


def cmd_run(a):
    os.umask(0o007)
    C.require_recipe(["gen_german.py", "german.py", "writer.py", "eval_lora_gate.py", "adapter_model.safetensors"])
    kind, stem = a.kind, C.KIND2STEM[a.kind]
    out, pd, t = C.out_dir(stem), C.parts_dir(stem), tag(a.shard)
    out.mkdir(parents=True, exist_ok=True)
    pd.mkdir(parents=True, exist_ok=True)
    SF = _sf()
    vols = shard_vols(kind, a.shard)
    _, shas = C.records_fingerprint(C.RECORDS_FIXED, set(vols))
    zt = C.zfix_table()
    prov = read_prov(stem, t)
    for v in vols:                                           # outputs of older records / cut files never survive
        o = out / f"{v}.json"
        if o.exists() and (prov.get(v, {}).get("record_sha256") != shas[v] or C.report_text(o) is None):
            o.unlink()
            prov.pop(v, None)
    B = C.BATCH[kind]
    attempt, isolated, peaks = 0, set(), []
    for _ in range(4 * len(vols) + 8):
        done = valid_outputs(stem, vols, shas, prov)
        recs = SF.read(out_parts_root(stem), t)
        rem = [v for v in vols if v not in done and recs.get(v, (0, ""))[0] < SF.FAIL_ATTEMPTS]
        # members of a batch that failed twice get one try alone, before they count as recorded failures
        # (attempts == 2: failed twice in a batch; a volume that also failed alone has 3 and is not retried again)
        solo = [v for v in vols if v not in done and v not in isolated and recs.get(v, (0, ""))[0] == SF.FAIL_ATTEMPTS]
        if not rem and not solo:
            break
        run_set, bs = (rem, B) if rem else (solo[:1], 1)
        attempt += 1
        for v in run_set:
            prov[v] = {"VolumeName": v, "record_sha256": shas[v], "flip_z": zt.get(v, ""), "batch_size": bs,
                       "attempt": attempt, "time": C.now()}
        write_prov(stem, t, prov)                            # planned: the record each output will come from
        in_dir = pd / f"in_{t}"
        link_dir(in_dir, run_set)
        rc, tail, peak = run_script(kind, in_dir, out, bs, pd / f"{t}.attempt{attempt}.log")
        peaks.append(peak)
        new = valid_outputs(stem, run_set, shas, prov)
        if bs == 1:
            isolated.update(run_set)
        if rc == 0:
            miss = [v for v in run_set if v not in new]
            fails = {v: "no output after a successful run" for v in miss}
        else:
            if not attributable(tail):
                C.say(f"FAILED outside the generation loop (rc {rc}): {last_error(tail)}; no failure recorded")
                write_prov(stem, t, prov)
                return 3
            k = len(new) // bs
            batch = [v for v in run_set[k * bs:(k + 1) * bs] if v not in new]
            fails = {v: f"rc {rc}: {last_error(tail)}" for v in batch}
            C.say(f"batch {k} ({len(batch)} volumes) failed: {last_error(tail)}")
        if fails:
            SF.record(out_parts_root(stem), t, vols, valid_outputs(stem, vols, shas, prov), fails)
    done = valid_outputs(stem, vols, shas, prov)
    left, ok = SF.record(out_parts_root(stem), t, vols, done, {})
    rp = [p for p in peaks if p]
    C.write_json(pd / f"{t}.run.json", {"time": C.now(), "shard": a.shard, "n": len(vols), "done": len(done),
                                        "left": left, "tolerated": ok, "gpu_peak_mib": max(rp) if rp else None,
                                        "isolated_batch1": sorted(isolated & done)})
    C.say(f"shard {a.shard}: {len(done)}/{len(vols)} done; left {len(left)} ({'tolerated' if ok else 'NOT tolerated'})"
          f"; GPU peak {max(rp) if rp else '?'} MiB")
    return 0 if ok else 1


def out_parts_root(stem: str) -> Path:
    """shard_failures keeps <root>/parts/<tag>.failed.tsv: root = the arm's out dir, so records sit in <out>/parts"""
    return C.out_dir(stem)


def shard_state(kind: str, shard: str) -> tuple[int, int, bool, list]:
    stem = C.KIND2STEM[kind]
    vols = shard_vols(kind, shard)
    _, shas = C.records_fingerprint(C.RECORDS_FIXED, set(vols))
    prov = read_prov(stem, tag(shard))
    done = valid_outputs(stem, vols, shas, prov)
    SF = _sf()
    left = [v for v in vols if v not in done]
    ok = bool(vols) and SF.tolerated(left, SF.read(out_parts_root(stem), tag(shard)), len(vols))
    return len(done), len(vols), ok, left


def cmd_done(a):
    try:
        d, n, ok, left = shard_state(a.kind, a.shard)
    except Exception as e:  # noqa: BLE001
        if not a.quiet:
            print(f"done check failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    if not a.quiet:
        print(f"{d}/{n}" + (f"; left {len(left)}: {left[:5]}" if left else ""))
    return 0 if ok else 1


def cmd_progress(a):
    try:
        d, n, _, _ = shard_state(a.kind, a.shard)
        print(f"{d}/{n}")
    except Exception:  # noqa: BLE001
        print("?/?")
    return 0


# ---------------------------------------------------------------- smoke
DE_WORDS = {"der", "die", "das", "und", "ist", "mit", "kein", "keine", "nicht", "im", "des", "ein", "eine", "von", "zu",
            "befund", "lunge", "regelrecht", "unauffällig", "beidseits", "sich", "bei"}
EN_WORDS = {"the", "and", "is", "with", "no", "of", "in", "are", "there", "findings", "lung", "seen", "normal"}


def lang(text: str) -> str:
    w = [x.strip(".,:;()-").lower() for x in text.split()]
    de, en = sum(x in DE_WORDS for x in w), sum(x in EN_WORDS for x in w)
    return "de" if de > en else "en" if en > de else "?"


def worksheet_signature(rec: dict) -> dict:
    """orientation-relevant content of the model input (the worksheet is built from these record fields)"""
    ao = {i.get("location"): i.get("size_mm") for i in rec.get("items", []) if i.get("finding_type") == "aorta"}
    nod = [(i.get("location") or "", i.get("third") or "", i.get("size_mm")) for i in rec.get("items", [])
           if i.get("finding_type") == "nodule"]
    eff = [(i.get("laterality") or "", i.get("size_mm")) for i in rec.get("items", [])
           if i.get("finding_type") == "pleural_effusion"]
    up = [n for n in nod if n[0] in ("RUL", "LUL") and n[1] in ("upper", "lower")]
    lo = [n for n in nod if n[0] in ("RLL", "LLL") and n[1] in ("upper", "lower")]
    return {"aorta_stations_mm": ao, "nodules_lobe_third_mm": nod[:12], "pleural_effusion": eff,
            "upper_lobe_nodules_in_upper_third": f"{sum(n[1] == 'upper' for n in up)}/{len(up)}",
            "lower_lobe_nodules_in_lower_third": f"{sum(n[1] == 'lower' for n in lo)}/{len(lo)}"}


def smoke_dir(kind: str) -> Path:
    return C.RUN / "smoke" / C.KIND2STEM[kind]


def cmd_smoke(a):
    os.umask(0o007)
    C.require_recipe(["gen_german.py", "german.py", "writer.py", "eval_lora_gate.py", "adapter_model.safetensors"])
    import json
    from inhouse_rerun import pick
    sys.path[:0] = [str(C.MB), str(C.RW)]
    import writer as W
    kind = a.kind
    picked = pick.smoke_volumes()
    accs = [C.accnr_of(v) for v in picked]
    sd = smoke_dir(kind)
    if sd.exists():
        shutil.rmtree(sd.with_name(sd.name + ".prev"), ignore_errors=True)
        os.replace(sd, sd.with_name(sd.name + ".prev"))
    out = sd / "reports"
    out.mkdir(parents=True)
    miss = [x for x in accs if not (C.RECORDS_FIXED / f"{x}.json").is_file()]
    reasons, ok = [], True
    if miss:
        reasons.append(f"FAIL no record for smoke volumes {miss}")
        ok = False
    run_accs = [x for x in accs if x not in miss]
    link_dir(sd / "in", run_accs)
    rc, tail, peak = run_script(kind, sd / "in", out, C.BATCH[kind], sd / "gen.log")
    if rc:
        ok = False
        reasons.append(f"FAIL generation exit {rc}: {last_error(tail)}")
    zt = C.zfix_table()
    per = []
    want = C.STEMS[C.KIND2STEM[kind]]["lang"]
    for x in run_accs:
        rec = json.loads((C.RECORDS_FIXED / f"{x}.json").read_text())
        wprov = C.read_json(C.RECORDS_PROV / f"{x}.json") or {}
        ws = W.build_informed_worksheet(rec)
        txt = C.report_text(out / f"{x}.json") or ""
        r = {"accnr": x, "flip_z_table": zt.get(x), "flip_z_worksheet": wprov.get("flip_z"),
             "worksheet_ct_axcodes_raw": wprov.get("raw_axcodes"), "worksheet_ct_axcodes_corrected": wprov.get("corrected_axcodes"),
             "worksheet_masks_on_corrected_grid": all(m.get("on_corrected_grid") for m in wprov.get("masks", [])),
             "record_sha256": C.sha256_file(C.RECORDS_FIXED / f"{x}.json"), "worksheet_text_sha256": C.sha256_text(ws),
             "worksheet_signature": worksheet_signature(rec), "report_chars": len(txt), "report_lang": lang(txt),
             "report_head": txt[:160]}
        good = bool(txt.strip()) and r["report_lang"] == want and r["flip_z_worksheet"] == r["flip_z_table"]
        ok &= good
        reasons.append(f"{'ok' if good else 'FAIL'} {x}: flip_z {r['flip_z_worksheet']} (table {r['flip_z_table']}), "
                       f"{len(txt)} chars, lang {r['report_lang']} (want {want})")
        per.append(r)
    gate = __import__("worksheets").cmd_gate_ok(argparse.Namespace()) == 0
    if not gate:
        ok = False
        reasons.append("FAIL worksheet gate (worksheets_check.json) not passed for the current records")
    res = {"time": C.now(), "kind": kind, "stem": C.KIND2STEM[kind], "passed": bool(ok), "reasons": reasons,
           "picked": picked, "volumes": per, "gpu_peak_mib": peak, "command": C.recipe_args(kind, "<in>", "<out>")[0],
           "zfix_sha256": C.zfix_sha()}
    C.write_json(sd / "smoke.json", res)
    for r in reasons:
        print("  " + r)
    print(f"[zfix_sym.smoke_{kind}] {'PASSED' if ok else 'FAILED'}; GPU peak {peak} MiB")
    return 0 if ok else 1


def cmd_smoke_ok(a):
    s = C.read_json(smoke_dir(a.kind) / "smoke.json")
    if not s or not s.get("passed") or s.get("zfix_sha256") != C.zfix_sha():
        return 1
    try:
        from inhouse_rerun import pick
        if s.get("picked") != pick.smoke_volumes():
            return 1
        return 0 if all(C.sha256_file(C.RECORDS_FIXED / f"{v['accnr']}.json") == v["record_sha256"]
                        for v in s["volumes"]) else 1
    except Exception:  # noqa: BLE001
        return 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("run", "done", "progress"):
        p = sp.add_parser(n)
        p.add_argument("--kind", choices=["prompt", "ctrate"], required=True)
        p.add_argument("--shard", required=True)
        p.add_argument("--quiet", action="store_true")
    for n in ("smoke", "smoke-ok"):
        p = sp.add_parser(n)
        p.add_argument("--kind", choices=["prompt", "ctrate"], required=True)
    a = ap.parse_args(argv)
    return {"run": cmd_run, "done": cmd_done, "progress": cmd_progress, "smoke": cmd_smoke,
            "smoke-ok": cmd_smoke_ok}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
