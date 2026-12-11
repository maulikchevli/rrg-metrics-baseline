"""FT12 re-training of one in-house COLIPRI arm on the orientation-corrected train inputs (jobs zfix2_img.train_<arm>
and, with --smoke, the training half of zfix2_img.smoke_train_<arm>).

Recipe = the stored ft12 run (image_route/inhouse/run_arm_ofix.sh <gpu> <arm> ft with FT_TAG=ft12):
    python -m vlm_rrg.models.vlm_3d.train --config <stem>_inhouse_ofix_ft12.yaml --output-dir out_ofix/<arm>_inhouse_ft12
        --run-name <arm>_inhouse_ft12_ofix --no-wandb                  (then the _bs2 twin if it fails: the job's bash loop)
with the repo .venv python, PYTHONPATH = cwd = image_route/inhouse, HF_HOME, OMP_NUM_THREADS=4, expandable_segments. This wrapper
calls train.main() in-process with exactly those arguments (config = the zfix2 twin, which differs from the stored one
only in the token / sidecar dirs, output_dir and run_name) and adds bookkeeping only:
  * clean start: the output dir and the record are removed first. train.py has no resume (trainer.train() without
    resume_from_checkpoint, and its _save writes projector.pt + adapter/ only, no HF-loadable model weights), so a
    restarted job always trains from init_from_ckpt again, as the stored recipe did;
  * training-set check BEFORE the first step (hook on train.build_datasets, which it calls unchanged): the train / val
    VolumeNames CTRateDataset kept must equal the report rows whose token (and sidecar) is a current ok item of the
    phase-2 status records (CTRateDataset silently drops rows without files, so a missing shard would otherwise train on
    fewer scans without notice). Stored for comparison: train 2,936 (global) / 2,884 (anat, lesion), val 64;
  * after a complete run (train.main returned, "[done] saved projector + adapter"): projector.pt and adapter/
    (adapter_config.json + weights) present, every logged loss finite; record W2/train/train_<arm>.json with ok, the
    config used + sha256, train / val counts vs stored, eval losses per epoch, global step, runtime, peak GPU memory,
    size / mtime / sha256 of every checkpoint file and the fingerprint of the token / sidecar status (z2img.py
    done-train). The record is the done marker: it exists only after a complete run.
Exit: 0 ok; 4 train.py failed (OOM or anything else: the job then tries the _bs2 twin, as run_arm_ofix.sh did);
2 precondition / output check failed (no point in the _bs2 twin).

    <.venv python> train_ft.py --work W --derived D --arm global|anat|lesion --variant bs8|bs2 [--smoke]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z2img as Z2  # noqa: E402


class Precondition(Exception):
    pass


def ok_items(Z, work, derived, kind, version=None):
    """accnrs whose token (version None) / sidecar is a current ok item (phase-1 items_state on the phase-2 layout)"""
    zfix = Z2.read_json(Z2.wdir(work) / "prep.json")["zfix"]
    table, zsha = Z.zfix_table(zfix), Z.sha256(zfix)
    accs = [c[1] for c in Z2.cohort(work, kind)]
    if version is None:
        ok, _, _ = Z.items_state(accs, Z2.tokens_dir(derived), Z2.tok_rec_dir(work), table, zsha, Z.TOKEN_MIN_BYTES)
    else:
        ok, _, _ = Z.items_state(accs, Z2.sidecar_dir(derived, version), Z2.sc_rec_dir(work, version), table, zsha)
    return set(ok)


def expected_rows(cfg, work, derived, arm, smoke):
    """-> (train VolumeNames, val VolumeNames) CTRateDataset must keep: same read + dropna + file filter + head(N) as
    vlm_rrg/data/ct_rate.py, and every kept file must be a current ok item"""
    import pandas as pd
    Z = Z2.phase1()
    v = Z2.ARMS[arm]["sidecar"]
    tok_ok = ok_items(Z, work, derived, "tokens")
    sc_ok = ok_items(Z, work, derived, "sidecars", v) if v else None
    e = Path(cfg["embeddings_dir_train"])
    w = Path(cfg["weights_dir_train"]) if v else None
    assert e == Z2.tokens_dir(derived) and Path(cfg["embeddings_dir_val"]) == e, "config twin token dirs"
    assert (w is None and "weights_dir_val" not in cfg) or (w == Z2.sidecar_dir(derived, v)
                                                             and Path(cfg["weights_dir_val"]) == w), "sidecar dirs"
    assert cfg.get("dedup_recons") is False, "stored FT configs set dedup_recons: false"

    def kept(csv_path):
        rows = list(pd.read_csv(csv_path).dropna(subset=["Findings_EN"])["VolumeName"])
        out, stale = [], []
        for vn in rows:
            stem = vn.replace(".nii.gz", ".pt")
            if (e / stem).exists() and (w is None or (w / stem).exists()):
                acc = Z2.accnr_of(vn)
                if acc not in tok_ok or (sc_ok is not None and acc not in sc_ok):
                    stale.append(vn)
                out.append(vn)
        if stale:
            raise Precondition(f"{len(stale)} files present without a current ok status (stale / partial), e.g. "
                               f"{stale[:3]}: re-run the token / sidecar jobs")
        return out
    tr, va = kept(cfg["train_reports_csv"]), kept(cfg["val_reports_csv"])
    if smoke:
        return tr[:Z2.SMOKE_SAMPLES], va[:min(32, Z2.SMOKE_SAMPLES)]          # train.py --max-samples semantics
    n = cfg.get("val_max_samples", 32)
    return tr, (va[:n] if n else va)


def file_rec(p: Path):
    st = p.stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": Z2.sha256(p)}


def main(argv=None, train_main=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--derived", required=True)
    ap.add_argument("--arm", required=True, choices=list(Z2.ARMS))
    ap.add_argument("--variant", required=True, choices=list(Z2.VARIANTS))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    import yaml
    cfgp = Z2.train_config(a.work, a.arm, a.variant, a.smoke)
    cfg = yaml.safe_load(open(cfgp))
    out = Z2.ckpt_dir(a.derived, a.arm, a.smoke)
    rec = Z2.train_rec(a.work, a.arm, a.smoke)
    tag = f"[zfix2_img.train {a.arm} {a.variant}{' smoke' if a.smoke else ''}]"
    if Path(cfg["output_dir"]) != out:
        print(f"{tag} config output_dir {cfg['output_dir']} != {out}", flush=True)
        return 2
    rec.unlink(missing_ok=True)                   # done marker gone while (re)training
    if out.exists():
        print(f"{tag} clean start: removing {out} (train.py cannot resume)", flush=True)
        shutil.rmtree(out)
    try:
        exp_tr, exp_va = expected_rows(cfg, a.work, a.derived, a.arm, a.smoke)
    except Precondition as e:
        print(f"{tag} PRECONDITION: {e}", flush=True)
        return 2
    fp0 = Z2.fingerprint(a.work, a.arm)
    print(f"{tag} expecting train={len(exp_tr)} val={len(exp_va)} (stored ft12: train={Z2.STORED_N_TRAIN[a.arm]} "
          f"val={Z2.STORED_N_VAL}); config {cfgp}", flush=True)

    if os.getcwd() != str(Z2.BR):
        os.chdir(Z2.BR)                           # relative anatomical_labels_config, as run_arm_ofix.sh (cd $INHOUSE_REPO)
    from vlm_rrg.models.vlm_3d import train as T
    seen, hist = {}, {}
    orig_bd = T.build_datasets

    def build_datasets_checked(c, max_samples):
        tr, va = orig_bd(c, max_samples)
        got_tr, got_va = list(tr.df["VolumeName"]), list(va.df["VolumeName"])
        seen.update(train=len(got_tr), val=len(got_va))
        if got_tr != exp_tr or got_va != exp_va:
            raise Precondition(f"CTRateDataset kept train={len(got_tr)} val={len(got_va)}, expected exactly "
                               f"{len(exp_tr)} / {len(exp_va)} (current ok tokens/sidecars); first difference "
                               f"{sorted(set(exp_tr) ^ set(got_tr))[:3]} {sorted(set(exp_va) ^ set(got_va))[:3]}")
        return tr, va
    T.build_datasets = build_datasets_checked
    orig_train = T.TrainableOnlyTrainer.train

    def train_hook(self, *args, **kw):
        res = orig_train(self, *args, **kw)
        hist.update(log_history=list(self.state.log_history), global_step=int(self.state.global_step),
                    max_steps=int(self.state.max_steps))
        return res
    T.TrainableOnlyTrainer.train = train_hook
    argv0 = sys.argv
    sys.argv = ["train.py", "--config", str(cfgp), "--output-dir", str(out), "--run-name", cfg["run_name"], "--no-wandb"]
    if a.smoke:
        sys.argv += ["--max-samples", str(Z2.SMOKE_SAMPLES)]
    print(f"{tag} train.py {' '.join(sys.argv[1:])} (cwd {os.getcwd()})", flush=True)
    try:
        (train_main or T.main)()
    except Precondition as e:
        print(f"{tag} PRECONDITION: {e}", flush=True)
        return 2
    except (Exception, SystemExit) as e:  # noqa: BLE001  (anything train.py raises -> the _bs2 twin; not ^C)
        traceback.print_exc()
        print(f"{tag} train.py FAILED ({type(e).__name__}) -> exit 4", flush=True)
        return 4
    finally:
        sys.argv = argv0
        T.build_datasets, T.TrainableOnlyTrainer.train = orig_bd, orig_train
    peak = {}
    try:
        import torch
        if torch.cuda.is_available():
            peak = dict(max_allocated_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                        max_reserved_gib=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2))
    except Exception:  # noqa: BLE001
        pass
    reasons = []
    ad = out / "adapter"
    if not (out / "projector.pt").is_file():
        reasons.append("projector.pt missing")
    if not (ad / "adapter_config.json").is_file() or not any(ad.glob("adapter_model.*")):
        reasons.append("adapter/ incomplete (infer.py would silently use the base LLM)")
    if seen.get("train") != len(exp_tr):
        reasons.append(f"training-set check did not run / mismatch ({seen})")
    lh = hist.get("log_history", [])
    evals = [(x.get("epoch"), x["eval_loss"]) for x in lh if "eval_loss" in x]
    losses = [x[k] for x in lh for k in ("loss", "eval_loss", "train_loss") if k in x]
    if any(not math.isfinite(float(v)) for v in losses):
        reasons.append("non-finite loss in the log history")
    if hist.get("max_steps") and hist.get("global_step") != hist.get("max_steps"):
        reasons.append(f"stopped at step {hist.get('global_step')} of {hist.get('max_steps')}")
    if Z2.fingerprint(a.work, a.arm) != fp0:
        reasons.append("tokens / sidecars changed during training")
    files = {}
    if not reasons:
        for p in [out / "projector.pt"] + sorted(q for q in ad.rglob("*") if q.is_file()):
            files[str(p.relative_to(out))] = file_rec(p)
    summ = [x for x in lh if "train_runtime" in x]
    j = {"ok": not reasons, "reasons": reasons, "arm": a.arm, "stem": Z2.ARMS[a.arm]["stem"], "smoke": a.smoke,
         "variant": a.variant, "config": str(cfgp), "config_sha256": Z2.sha256(cfgp),
         "stored_config": str(Z2.stored_train_config(a.arm, a.variant)), "init_from_ckpt": cfg.get("init_from_ckpt"),
         "output_dir": str(out), "argv": ["--config", str(cfgp), "--output-dir", str(out), "--run-name", cfg["run_name"],
                                          "--no-wandb"] + (["--max-samples", str(Z2.SMOKE_SAMPLES)] if a.smoke else []),
         "n_train": seen.get("train"), "n_val": seen.get("val"), "stored_n_train": Z2.STORED_N_TRAIN[a.arm],
         "stored_n_val": Z2.STORED_N_VAL, "global_step": hist.get("global_step"), "max_steps": hist.get("max_steps"),
         "stored_steps": Z2.STORED_STEPS[a.arm], "eval_loss": evals, "train_summary": summ[-1] if summ else None,
         "n_epoch_checkpoints": len(list(out.glob("checkpoint-*"))), "peak_gpu": peak, "files": files,
         "inputs_fingerprint": fp0, "zfix_sha256": (Z2.read_json(Z2.wdir(a.work) / "prep.json") or {}).get("zfix_sha256"),
         "seconds": round(time.time() - t0, 1), "time": time.strftime("%F %T")}
    if not reasons:
        rec.parent.mkdir(parents=True, exist_ok=True)
        tmp = rec.with_name(f".{rec.name}.tmp")
        tmp.write_text(json.dumps(j, indent=1, default=str))
        os.replace(tmp, rec)
    else:
        failed = rec.with_name(rec.stem + ".failed.json")
        failed.parent.mkdir(parents=True, exist_ok=True)
        failed.write_text(json.dumps(j, indent=1, default=str))
    print(f"{tag} {'OK' if not reasons else 'FAIL: ' + '; '.join(reasons)}: train={seen.get('train')} val={seen.get('val')}"
          f" steps {hist.get('global_step')}, eval_loss {evals[-3:]}, peak {peak or 'n/a'}, "
          f"{(time.time() - t0) / 3600:.2f} h -> {rec}", flush=True)
    return 0 if not reasons else 2


if __name__ == "__main__":
    sys.exit(main())
