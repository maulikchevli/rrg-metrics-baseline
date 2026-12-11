"""No-FT report generation for one zfix imaging arm (jobs zfix_img.gen_<arm>, and with --smoke zfix_img.smoke_<arm>).

Recipe = the stored no-FT run (image_route/inhouse/run_arm_ofix.sh <gpu> <arm> noft -> gen()):
    python -m vlm_rrg.models.vlm_3d.infer --config <eval config> --checkpoint <CT-RATE checkpoint> --output <partial>
        --n 999999 --split validation --max-new-tokens 512 --batch-size 32        (retried at --batch-size 8 only if 32
                                                                                   fails, as run_arm_ofix.sh did)
with the repo .venv python, PYTHONPATH = image_route/inhouse, cwd = image_route/inhouse (relative labels yaml), HF_HOME=/workspace/data/hf_cache,
OMP_NUM_THREADS=4, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, greedy decoding (infer.py without --do-sample).
This wrapper calls infer.main() itself (one attempt per process; the job's bash loop does the 32 -> 8 fallback) and only
adds bookkeeping: the config twin (W/configs/*_inhouse_eval_zfix.yaml) differs from the stored one in val_reports_csv,
embeddings_dir_val and weights_dir_val only, so the orientation fix arrives through the zfix tokens / sidecars; the
partial output is moved into place only if it holds exactly the volumes the dataset was expected to contain (cohort rows
with an ok token [and sidecar], gen_order.txt order), each once; a record (W/gen/<arm>_noft.json) keeps the batch size,
peak GPU memory (torch.cuda.max_memory_allocated / reserved), config sha256, checkpoint, timing and the fingerprint of
the token / sidecar status files it ran on (zimg.py done-gen).
--smoke: the smoke config (smoke tokens / sidecars, W/smoke/smoke_reports.csv = the 3 pick.smoke_volumes() repeated to one
full batch of 32: the memory probe at the real batch size); the record lists per volume the flip_z applied to its tokens
and the generated text's length, and passes iff every smoke volume got a non-empty report.

    <.venv python> gen_noft.py --work W --derived D --arm global|anat|lesion --batch-size 32 [--smoke]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zimg as Z  # noqa: E402


def expected_volumes(work, derived, arm, smoke):
    """the rows CTRateDataset will keep (same pandas read + dropna as vlm_rrg/data/ct_rate.py:188-193, no dedup):
    val CSV order, rows whose token (and sidecar) file exists"""
    import pandas as pd
    import yaml
    cfg = yaml.safe_load(open(Z.config_path(work, arm, smoke)))
    assert cfg.get("dedup_recons") is False, "the stored eval configs set dedup_recons: false"
    rows = list(pd.read_csv(cfg["val_reports_csv"]).dropna(subset=["Findings_EN"])["VolumeName"])
    e, w = Path(cfg["embeddings_dir_val"]), cfg.get("weights_dir_val")
    keep = [v for v in rows if (e / v.replace(".nii.gz", ".pt")).exists()
            and (w is None or (Path(w) / v.replace(".nii.gz", ".pt")).exists())]
    return keep, cfg


def main(argv=None, build_model=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--derived", required=True)
    ap.add_argument("--arm", required=True, choices=list(Z.ARMS))
    ap.add_argument("--batch-size", type=int, default=Z.GEN_BATCH)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    A = Z.ARMS[a.arm]
    cfgp = Z.config_path(a.work, a.arm, a.smoke)
    final = Z.jsonl_path(a.derived, a.arm, a.smoke)
    partial = Z.gen_dir(a.derived) / "partial" / final.name
    partial.parent.mkdir(parents=True, exist_ok=True)
    rec = Z.gen_rec(a.work, a.arm, a.smoke)
    fp_before = Z.status_fingerprint(Z.gen_inputs(a.work, a.arm, a.smoke))
    exp, cfg = expected_volumes(a.work, a.derived, a.arm, a.smoke)
    if not exp:
        print(f"[zfix_img.gen {a.arm}] nothing to generate (no tokens/sidecars)", flush=True)
        return 2
    if os.getcwd() != str(Z.BR):
        os.chdir(Z.BR)                       # relative anatomical_labels_config, as run_arm_ofix.sh (cd $INHOUSE_REPO)
    from vlm_rrg.models.vlm_3d import infer as I
    if build_model is not None:              # tests: a CPU stand-in for the 2B LLM; everything else is infer.main()
        I.build_inference_model = build_model
    if partial.exists():
        partial.unlink()
    argv0 = sys.argv
    sys.argv = ["infer.py", "--config", str(cfgp), "--checkpoint", str(Z.ckpt(a.arm)), "--output", str(partial),
                *Z.GEN_ARGS, "--batch-size", str(a.batch_size)]
    print(f"[zfix_img.gen {a.arm}{' smoke' if a.smoke else ''}] infer.py {' '.join(sys.argv[1:])} (cwd {os.getcwd()}; "
          f"{len(exp)} volumes expected)", flush=True)
    try:
        I.main()
    except Exception:  # noqa: BLE001  (exit 4 = infer.py itself failed: the job retries at batch 8, as run_arm_ofix.sh)
        import traceback
        traceback.print_exc()
        return 4
    finally:
        sys.argv = argv0
    peak = {}
    try:
        import torch
        if torch.cuda.is_available():
            peak = dict(max_allocated_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                        max_reserved_gib=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2))
    except Exception:  # noqa: BLE001
        pass
    recs = [json.loads(x) for x in open(partial, encoding="utf-8") if x.strip()]
    names = [r["volume_name"] for r in recs]
    reasons = []
    if a.smoke:
        if names != exp:
            reasons.append(f"smoke output rows {len(names)} != expected {len(exp)}")
    else:
        if len(names) != len(set(names)):
            reasons.append(f"duplicate volume names in the output ({len(names) - len(set(names))})")
        if names != exp:
            reasons.append(f"output holds {len(names)} rows, expected exactly {len(exp)} in gen order "
                           f"(missing e.g. {sorted(set(exp) - set(names))[:3]})")
    if Z.status_fingerprint(Z.gen_inputs(a.work, a.arm, a.smoke)) != fp_before:
        reasons.append("tokens / sidecars changed during generation")
    sys.path.insert(0, str(HERE))
    from extract_tokens import latest_prov
    prov = latest_prov(Z.tok_rec_dir(a.work, a.smoke))
    flips = {}
    for v in set(names):
        k = prov.get(Z.accnr_of(v), {}).get("flip_z", "?")
        flips[k] = flips.get(k, 0) + 1
    out = {"arm": a.arm, "stem": A["stem"], "smoke": a.smoke, "config": str(cfgp), "config_sha256": Z.sha256(cfgp),
           "stored_config": str(Z.stored_config(a.arm)), "checkpoint": str(Z.ckpt(a.arm)), "batch_size": a.batch_size,
           "args": Z.GEN_ARGS, "n_rows": len(recs), "n_expected": len(exp), "token_flip_z_counts": flips,
           "n_empty": sum(1 for r in recs if not (r.get("prediction") or "").strip()), "peak_gpu": peak,
           "inputs_fingerprint": fp_before, "seconds": round(time.time() - t0, 1), "time": time.strftime("%F %T")}
    if a.smoke:
        vols = []
        for v in dict.fromkeys(names):
            preds = [r["prediction"] for r in recs if r["volume_name"] == v]
            vols.append(dict(volume=v, flip_z_applied=prov.get(Z.accnr_of(v), {}).get("flip_z"),
                             axis3_S_sign=prov.get(Z.accnr_of(v), {}).get("axis3_S_sign"),
                             chars=len(preds[0]), copies=len(preds), copies_identical=len(set(preds)) == 1,
                             head=preds[0][:120]))
            if not preds[0].strip():
                reasons.append(f"{v}: empty report")
        out["volumes"] = vols
    out["ok"] = not reasons
    out["reasons"] = reasons
    if not reasons:
        os.replace(partial, final)
        out["jsonl"] = str(final)
        out["jsonl_size"] = final.stat().st_size
        out["jsonl_sha256"] = Z.sha256(final)
    Z.write_json(rec, out)
    print(f"[zfix_img.gen {a.arm}{' smoke' if a.smoke else ''}] {'OK' if not reasons else 'FAIL: ' + '; '.join(reasons)}"
          f" ({len(recs)} rows, batch {a.batch_size}, peak {peak or 'n/a'}, {out['seconds']:.0f} s) -> {rec}", flush=True)
    return 0 if not reasons else 1


if __name__ == "__main__":
    sys.exit(main())
