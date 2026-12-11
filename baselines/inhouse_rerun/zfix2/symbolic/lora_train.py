"""LoRA training of the in-house German writer on the corrected SFT pairs: the stored command (orchestrate_ofix.py ih_lora)
run unchanged as a subprocess, only --train / --dev / --out differ:

    cd report_writer && $PY train/train_lora.py --model Qwen/Qwen3.5-2B-Base --train sft_de_fixed/train_de.jsonl
        --dev sft_de_fixed/dev_de.jsonl --out <ckpt> --r 16 --alpha 32 --epochs 3 --bs 1 --grad-accum 16
    (train_lora defaults: lr 1e-4 cosine, warmup 0.03, dropout 0.05, all-linear, max_len 4096, bf16, grad checkpointing,
     HF Trainer seed 42; eval + save every epoch, keep 2 checkpoints)

    <eval venv python> lora_train.py smoke     tiny run (<= 32 train pairs incl. 8 long ones, 8 dev, 1 epoch = 2 optimizer
                                               steps) into runs/symbolic_zfix/smoke/train_lora_zfix: exit 0, adapter
                                               saved, trainable params == stored 16,819,200, finite loss, GPU peak
    <eval venv python> lora_train.py smoke-ok
    <eval venv python> lora_train.py run       full training into a fresh temp dir; on success the dir replaces
                                               runs/symbolic_zfix/ckpt/lora2b_inhouse_de_fixed_zfix and the marker
                                               zfix2_train.json is written last (adapter sha256, SFT sha256s, data counts,
                                               eval losses, runtime, GPU peak); a killed run leaves no marker = not done
    <eval venv python> lora_train.py ok        done check: marker passed, adapter == marker, SFT files == marker, and the
                                               SFT stamp is current (sft_train.py sft ok)
    <eval venv python> lora_train.py chain-ok  every train-side stage current: worksheet gate, records_train_fixed, SFT
                                               pairs, adapter (used by the merge)

Sanity (run fails): eval loss NaN or > 1.5 at the last epoch (stored 1.215 / 1.133 / 1.121), fewer than 90% of the pairs
used (stored 2,844 of 2,884: 40 prompts longer than max_len 4,096 tokens leave no supervised token), trainable params
differ from the stored 16,819,200.
"""
from __future__ import annotations

import argparse
import json
import math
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
import sft_train as SFT  # noqa: E402


def _env():
    env = dict(os.environ, HF_HOME=os.environ.get("HF_HOME", K.HF_HOME), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTORCH_CUDA_ALLOC_CONF=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
               PYTHONUTF8="1")
    env.pop("PYTHONPATH", None)
    return env


def _train(train: Path, dev: Path, out: Path, log: Path, epochs=None) -> tuple[int, str, int | None]:
    import gen as G                                           # phase-1 gen.py: GpuPeak only
    argv, cwd = K.train_argv(train, dev, out, epochs)
    log.parent.mkdir(parents=True, exist_ok=True)
    K.say(f"run: (cd {cwd} && {K.PY_EVAL} {' '.join(argv)})")
    with open(log, "w", encoding="utf-8") as lf:
        p = subprocess.Popen([str(K.PY_EVAL), *argv], cwd=cwd, env=_env(), stdout=lf, stderr=subprocess.STDOUT)
        mon = G.GpuPeak(p.pid)
        rc = p.wait()
        mon.stop()
    txt = log.read_text(encoding="utf-8", errors="replace")
    tail = "\n".join(l for l in txt.replace("\r", "\n").splitlines() if l.strip() and "it/s]" not in l
                     and "s/it]" not in l)[-3000:]
    print(tail, flush=True)
    return rc, txt, mon.peak


def parse_log(txt: str) -> dict:
    t = txt.replace("\r", "\n")
    d = {}
    m = re.search(r"\[data\] train (\d+)/(\d+) \| dev (\d+)/(\d+)", t)
    if m:
        d.update(train_used=int(m.group(1)), train_lines=int(m.group(2)), dev_used=int(m.group(3)),
                 dev_lines=int(m.group(4)))
    m = re.search(r"trainable params: ([\d,]+)", t)
    d["trainable_params"] = m.group(1) if m else None
    d["eval_loss"] = [float(x) for x in re.findall(r"'eval_loss': '?([-\d.eE+naNinf]+)'?", t)]
    d["loss"] = [float(x) for x in re.findall(r"\{'loss': '?([-\d.eE+naNinf]+)'?", t)]
    m = re.search(r"'train_loss': '?([-\d.eE+naNinf]+)'?", t)      # final mean loss (a 2-step smoke logs no step loss)
    d["train_loss"] = float(m.group(1)) if m else None
    m = re.search(r"'train_runtime': '?([\d.]+)'?", t)
    d["train_runtime_s"] = float(m.group(1)) if m else None
    d["done_line"] = "[done] adapter ->" in t
    return d


def trainer_state(out: Path) -> dict:
    """eval losses + global step from the last checkpoint's trainer_state.json (HF Trainer)"""
    cks = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1)
    if not cks:
        return {}
    st = K.read_json(cks[-1] / "trainer_state.json") or {}
    ev = [h["eval_loss"] for h in st.get("log_history", []) if "eval_loss" in h]
    return {"checkpoint": cks[-1].name, "global_step": st.get("global_step"), "eval_loss": ev}


def _finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------- smoke
def smoke(a):
    os.umask(0o007)
    K.require_recipe2()
    if SFT.sft_ok() != 0:
        K.say("FAIL: SFT pairs not current (sft_train.py sft ok)")
        return 1
    sd = K.SMOKE_TRAIN
    if sd.exists():
        shutil.rmtree(sd.with_name(sd.name + ".prev"), ignore_errors=True)
        os.replace(sd, sd.with_name(sd.name + ".prev"))
    sd.mkdir(parents=True)
    tr = [l for l in open(K.SFT_DIR / "train_de.jsonl", encoding="utf-8") if l.strip()]
    dv = [l for l in open(K.SFT_DIR / "dev_de.jsonl", encoding="utf-8") if l.strip()]
    # the 2 longest lines (truncated at max_len 4,096 tokens; stored: the 40 longest prompts leave no supervised token and
    # are dropped) + 6 just below them (length ranks 40-90: the longest pairs that are trained), for the GPU peak
    by_len = sorted(range(len(tr)), key=lambda i: -len(tr[i]))
    longest = [by_len[r] for r in (0, 1, 40, 50, 60, 70, 80, 90) if r < len(by_len)]
    pick = sorted(set(range(min(24, len(tr)))) | set(longest))[:32]
    (sd / "train.jsonl").write_text("".join(tr[i] for i in pick), encoding="utf-8")
    (sd / "dev.jsonl").write_text("".join(dv[:8]), encoding="utf-8")
    rc, txt, peak = _train(sd / "train.jsonl", sd / "dev.jsonl", sd / "ckpt", sd / "train.log", epochs="1")
    p = parse_log(txt)
    reasons, ok = [], True

    def need(c, msg):
        nonlocal ok
        ok &= bool(c)
        reasons.append(("ok " if c else "FAIL ") + msg)

    need(rc == 0, f"train_lora.py exit {rc}")
    need((sd / "ckpt/adapter_model.safetensors").is_file() and p["done_line"], "adapter saved ([done] adapter ->)")
    need(p["trainable_params"] == K.STORED["trainable_params"],
         f"trainable params {p['trainable_params']} == stored {K.STORED['trainable_params']} (same LoRA config + base)")
    need(p.get("train_used", 0) >= 1, f"pairs used {p.get('train_used')}/{p.get('train_lines')} (dev {p.get('dev_used')})")
    tl = p["loss"] or ([p["train_loss"]] if p.get("train_loss") is not None else [])
    need(tl and all(_finite(x) for x in tl + p["eval_loss"]), f"finite losses {tl} / {p['eval_loss']}")
    rec = {"time": K.now(), "passed": bool(ok), "reasons": reasons, "parsed": p, "gpu_peak_mib": peak,
           "picked_lines": pick, "sft_train_sha256": K.sha256_file(K.SFT_DIR / "train_de.jsonl"),
           "command": K.train_argv(sd / "train.jsonl", sd / "dev.jsonl", sd / "ckpt", "1")[0]}
    K.write_json(sd / "smoke.json", rec)
    shutil.rmtree(sd / "ckpt", ignore_errors=True)            # the tiny adapter is not needed after the check
    for r in reasons:
        print("  " + r)
    print(f"[{K.GROUP}.smoke_train] {'PASSED' if ok else 'FAILED'}; GPU peak {peak} MiB")
    return 0 if ok else 1


def smoke_ok(a=None) -> int:
    s = K.read_json(K.SMOKE_TRAIN / "smoke.json")
    try:
        return 0 if (s and s.get("passed") and s.get("sft_train_sha256") == K.sha256_file(K.SFT_DIR / "train_de.jsonl")) else 1
    except OSError:
        return 1


# ---------------------------------------------------------------- full training
def run(a):
    os.umask(0o007)
    K.require_recipe2()
    if SFT.sft_ok() != 0:
        K.say("FAIL: SFT pairs not current (sft_train.py sft ok)")
        return 1
    if ok() == 0:
        K.say(f"adapter already current: {K.CKPT}")
        return 0
    tr, dv = K.SFT_DIR / "train_de.jsonl", K.SFT_DIR / "dev_de.jsonl"
    sha_tr, sha_dv = K.sha256_file(tr), K.sha256_file(dv)
    tmp = K.CKPT_TMP
    shutil.rmtree(tmp, ignore_errors=True)                    # train_lora.py never resumes: every attempt starts fresh
    tmp.parent.mkdir(parents=True, exist_ok=True)
    log = K.CKPT.parent / "logs" / "train_lora_zfix.log"
    rc, txt, peak = _train(tr, dv, tmp, log)
    p = parse_log(txt)
    ts = trainer_state(tmp)
    ev = ts.get("eval_loss") or p["eval_loss"]
    errs = []
    if rc != 0:
        K.say(f"train_lora.py exit {rc} (log {log})")
        return 3                                              # infrastructure / training crash: the launcher retries
    if not (tmp / "adapter_model.safetensors").is_file() or not p["done_line"]:
        errs.append("no adapter_model.safetensors / no '[done] adapter' line")
    if p["trainable_params"] != K.STORED["trainable_params"]:
        errs.append(f"trainable params {p['trainable_params']} != stored {K.STORED['trainable_params']}")
    if not ev or not _finite(ev[-1]) or float(ev[-1]) > K.MAX_EVAL_LOSS:
        errs.append(f"final eval loss {ev[-1] if ev else None} (stored {K.STORED['eval_loss']}, limit {K.MAX_EVAL_LOSS})")
    if not p.get("train_lines") or p.get("train_used", 0) < 0.9 * p["train_lines"]:
        errs.append(f"only {p.get('train_used')}/{p.get('train_lines')} pairs used for training")
    if sha_tr != K.sha256_file(tr) or sha_dv != K.sha256_file(dv):
        errs.append("SFT files changed during training")
    rec = {"time": K.now(), "passed": not errs, "errors": errs, "adapter_dir": str(K.CKPT),
           "sft_train_sha256": sha_tr, "sft_dev_sha256": sha_dv, "parsed_log": p, "trainer_state": ts,
           "gpu_peak_mib": peak, "command": K.train_argv(tr, dv, K.CKPT)[0], "stored": {
               k: K.STORED[k] for k in ("train_used", "dev_used", "trainable_params", "steps", "train_runtime_s", "eval_loss")},
           "stored_adapter": str(K.STORED_CKPT), "log": str(log)}
    if errs:
        K.write_json(K.CKPT.parent / "zfix2_train.failed.json", rec)
        for e in errs:
            K.say("FAIL: " + e)
        return 1
    if K.CKPT.exists():
        shutil.rmtree(K.CKPT)
    os.replace(tmp, K.CKPT)
    rec["adapter_sha256"] = K.sha256_file(K.CKPT / "adapter_model.safetensors")
    K.write_json(K.MARKER, rec)                               # last: the marker means 'complete'
    K.say(f"adapter -> {K.CKPT}; pairs used {p.get('train_used')}/{p.get('train_lines')} (stored 2844/2884); eval loss "
          f"{ev} (stored {K.STORED['eval_loss']}); runtime {p.get('train_runtime_s')} s (stored 4100); GPU peak {peak} MiB")
    return 0


def ok(a=None) -> int:
    st = K.adapter_state()
    return 0 if st["ok"] and SFT.sft_ok() == 0 else 1


def chain_ok(a=None) -> int:
    parts = {"worksheet gate": WS.cmd_gate_ok(argparse.Namespace()), "records_train_fixed": SFT.fixed_ok(),
             "sft": SFT.sft_ok(), "adapter": 0 if K.adapter_state()["ok"] else 1}
    if not getattr(a, "quiet", False):
        print(json.dumps(parts))
    return 0 if not any(parts.values()) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["smoke", "smoke-ok", "run", "ok", "chain-ok"])
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    return {"smoke": smoke, "smoke-ok": smoke_ok, "run": run, "ok": ok, "chain-ok": chain_ok}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
