"""AdaRAG-CT (8B) report generation with the official code, unchanged: adaragct.inference.inference_rag @ df78b36
(load_model -> PEFT checkpoint results/adaragct_8b/checkpoint_step_2000 on results/base_8b/checkpoint, fp16;
load_validation_data; load_text_encoder (best_e2e.pth CXR-BERT retriever); load_sentence_db; the prompt main() builds
(inference_rag.py:1153-1158); rag_token_generate with main()'s defaults, which are also the settings recorded in every
record of the released infer_step_2000.jsonl: normal_rag (probe_text logs), cooldown 5, rag_logit_bias 0, no global
context, max_new_tokens 600, max_retrievals 8, top_k 3, repetition penalty 1.2, greedy).

Our wrapper only swaps the inputs: the visual embeddings / Stage-1 img2img come from build_index.py (re-extracted
features; CT-RATE "ours" or the in-house cohort) or, with --released, from the authors' bundle (smoke test).
Changes around the official code: nltk.download is a no-op (inference_rag calls it per sample and train_rag at import;
normal_rag never tokenizes with punkt), the per-token prints are captured into raw.jsonl instead of the log, and the
config comes from configs/adaragct_8b.yaml (identical inference fields to the base run's logged config) instead of the
4.5 GB training_state.pt.
    python infer.py --cohort ctrate|inhouse --index-dir DIR --shard i/n --out-dir DIR [--retrieval-stage two]
    python infer.py --cohort inhouse --index-dir DIR --volumes-file F --out-dir DIR      (explicit list, e.g. the smoke set)
    python infer.py --cohort ctrate --released --smoke 64 --out-dir DIR
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EB = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EB))
from common import ctrate  # noqa: E402

BUNDLE = Path(os.environ.get("ADARAG_BUNDLE", EB / "_work/hf_adaragct"))
CLONE = Path(os.environ.get("ADARAG_CLONE", EB / "_work/third_party/adaragct"))
CKPT = "results/adaragct_8b/checkpoint_step_2000"
DEFAULTS = dict(max_new_tokens=600, max_retrievals=8, cooldown_tokens=5, rag_logit_bias=0.0, top_k=3)
OOM_TRIES, OOM_WAIT_S = 3, 60


def official():
    import nltk
    nltk.download = lambda *a, **k: True          # before train_rag's import-time nltk.download('punkt_tab')
    sys.path.insert(0, str(CLONE))
    os.chdir(BUNDLE)                               # inference_rag uses data/... and results/... relative paths
    import adaragct.inference.inference_rag as R
    return R


def index_digests(ix):
    """VolumeName -> 16-hex digest of its model input rows in the index (ct_clip_max + the 4 organ vectors)."""
    import hashlib
    import numpy as np
    zv = np.load(Path(ix) / "visd_embeds.npz", allow_pickle=False)
    zc = np.load(Path(ix) / "ct_clip_embeds.npz", allow_pickle=False)
    crow = {str(s): i for i, s in enumerate(zc["sample_ids"])}
    out = {}
    for i, sid in enumerate(zv["sample_ids"]):
        sid = str(sid)
        parts = [np.asarray(zc["ct_clip_max"][crow[sid]], np.float32)] if sid in crow else [np.zeros(0, np.float32)]
        parts += [np.asarray(zv[o][i], np.float32) for o in ("lung", "heart", "esophagus", "aorta")]
        out[sid] = hashlib.sha256(np.concatenate(parts).tobytes()).hexdigest()[:16]
    return out


def stale_reports(out_dir, vols, digests):
    """Volumes of this shard whose existing report was generated from other embeddings than the current index
    (e.g. features recomputed after an orientation-table change). ReportWriter would silently keep those rows."""
    want, bad = set(vols), []
    for p in sorted((Path(out_dir) / "parts").glob("*.raw.jsonl")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                v = r.get("VolumeName")
                if v in want and r.get("emb_sha") and v in digests and r["emb_sha"] != digests[v]:
                    bad.append(v)
    return sorted(set(bad))


def main():
    ap = argparse.ArgumentParser()
    ctrate.add_common_args(ap)
    ap.add_argument("--cohort", choices=("ctrate", "inhouse"), required=True)
    ap.add_argument("--index-dir", help="build_index.py output")
    ap.add_argument("--released", action="store_true", help="authors' released CT-RATE embeddings + img2img (smoke)")
    ap.add_argument("--smoke", type=int, default=0, help="with --released: the first N calibration-subset volumes")
    ap.add_argument("--selection", help="selection.json (retrieval_stage)")
    ap.add_argument("--retrieval-stage", choices=("two", "one"), default=None)
    ap.add_argument("--arm", default=None)
    import volumes as V
    V.add_volumes_file(ap)
    a = V.apply_volumes_file(ap.parse_args())
    if a.out_dir is None:
        sys.exit("--out-dir is required")
    out_dir = Path(a.out_dir).resolve()
    stage = a.retrieval_stage or (json.loads(Path(a.selection).read_text()).get("retrieval_stage", "two")
                                  if a.selection else "two")
    if a.released and a.smoke:
        vols = V.calib_subset(a.smoke)[: a.smoke]
    else:
        vols = V.volumes(a.cohort, a)
    if a.released:
        npz, wct, vjson, i2i = ("data/embeddings/visd_boost/valid_embeds.npz", "data/embeddings/ct_clip/valid_embeds.npz",
                                "data/annotations/valid_organ_reports.json", "data/retrieval/img2img_top20.json")
        npz, wct, vjson, i2i = (str(BUNDLE / x) for x in (npz, wct, vjson, i2i))
    else:
        ix = Path(a.index_dir).resolve()
        npz, wct, vjson, i2i = (str(ix / x) for x in ("visd_embeds.npz", "ct_clip_embeds.npz", "val_reports.json",
                                                         "img2img_top20.json"))
    arm = a.arm or out_dir.name
    import markers
    # launcher done check (markers.py): removed now, rewritten only if this run ends within tolerance
    mark = markers.gen_marker(out_dir, a.shard) if not (a.released or a.limit or a.volumes) else None
    stamp = markers.index_stamp(ix) if not a.released else None
    if mark is not None:
        markers.clear(mark)
    digests = index_digests(ix) if not a.released else {}
    if digests:
        bad = stale_reports(out_dir, vols, digests)
        if bad:
            ctrate.log(f"ERROR {len(bad)} reports in {out_dir}/parts were generated from other embeddings than {ix} "
                       f"(e.g. {bad[:5]}): features changed after generation (orientation table / recipe). Move "
                       f"{out_dir}/parts aside (or use a new stem) and re-run; refusing to mix.")
            return 4
    writer = ctrate.ReportWriter(out_dir, arm, tag=ctrate.part_tag(a.shard, a.limit, a.volumes))
    todo = writer.todo(vols)
    ctrate.log(f"{arm}: {len(vols)} volumes in shard, {len(todo)} to do; retrieval stage {stage}; inputs {npz}")
    if not todo:
        if mark is not None:
            markers.write(mark, index_stamp=stamp, n=len(vols), n_left=0, left=[])
        return 0

    R = official()
    R.IMG2IMG_PATH = i2i
    import torch
    import yaml
    cfg = yaml.safe_load(open(CLONE / "configs/adaragct_8b.yaml"))
    cfg["data"].update(val_embeddings_npz=npz, whole_ct_embeddings_npz_val=wct, val_organ_reports_json=vjson)
    samples = {s["image_id"]: s for s in R.load_validation_data(cfg)}
    lost = [v for v in todo if v not in samples]
    if lost:
        ctrate.log(f"WARNING {len(lost)} volumes have no embeddings and are skipped: {lost[:10]}")
    todo = [v for v in todo if v in samples]

    device = torch.device("cuda")
    model, tok, ret_s, ret_e, rag_id = R.load_model(CKPT, device)
    res = {"e2e_model": R.load_text_encoder(device)}
    res["sentence_data"], res["sentence_embeds"], res["sid_to_idx"], _ = R.load_sentence_db()
    res["img2img_top20"] = R.load_img2img_top20()
    system_prompt = R.SYSTEM_PROMPTS[cfg["data"]["system_prompt"]]
    user = (f"{R.ORGAN_TOKENS_DESC}\n{R.TASK_TOKENS['report_generation']}\n"
            "Would you mind generating the radiology report for the specified chest CT scan?")
    (prompt,) = R._build_chat_prompt(system_prompt, user)

    consec = 0
    for i, v in enumerate(todo):
        s = samples[v]
        t0 = time.time()
        buf = io.StringIO()
        try:
            for attempt in range(OOM_TRIES):
                try:
                    with contextlib.redirect_stdout(buf):
                        out = R.rag_token_generate(
                            model=model, tokenizer=tok, embeddings=s["embeddings"].to(device), prompt=prompt,
                            sample_id=s["norm_id"], context_index=None, ret_start_id=ret_s, ret_end_id=ret_e,
                            rag_token_id=rag_id, device=device, no_rag=False, corrupt_rag=False, all_context_texts=None,
                            mode="normal_rag", rag_resources=res, retrieval_stage=stage, **DEFAULTS)
                    break
                except Exception as e:  # noqa: BLE001
                    oom = isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()
                    if oom and attempt + 1 < OOM_TRIES:   # GPU shared with other jobs: wait, retry the same volume
                        ctrate.log(f"[{i + 1}/{len(todo)}] CUDA OOM on {v} (attempt {attempt + 1}/{OOM_TRIES}) -> retry "
                                   f"in {OOM_WAIT_S}s")
                        buf = io.StringIO()
                        torch.cuda.empty_cache()
                        time.sleep(OOM_WAIT_S)
                        continue
                    raise
        except Exception as e:  # noqa: BLE001
            consec += 1
            ctrate.log(f"[{i + 1}/{len(todo)}] FAILED {v}: {type(e).__name__}: {e}")
            if consec >= 5:
                ctrate.log("5 consecutive failures -> abort")
                return 1
            continue
        consec = 0
        warn = buf.getvalue().count("WARNING")
        writer.write(v, out["generated_text"], raw=out["generated_text"], retrieval_count=out["retrieval_count"],
                     retrieval_log=out["retrieval_log"], retrieval_stage=stage, retrieval_warnings=warn,
                     emb_sha=digests.get(v),
                     seconds=round(time.time() - t0, 1), **{k: DEFAULTS[k] for k in ("cooldown_tokens", "rag_logit_bias")})
        ctrate.log(f"[{i + 1}/{len(todo)}] {v} {time.time() - t0:.1f}s retrievals={out['retrieval_count']} "
                   f"words={len(out['generated_text'].split())}")
    writer.close()
    left = writer.todo(vols)
    ctrate.log(f"done; {len(left)} of {len(vols)} shard volumes without a report")
    ok = len(left) <= len(lost) + max(1, int(0.01 * len(vols)))
    if ok and mark is not None:
        markers.write(mark, index_stamp=stamp, n=len(vols), n_left=len(left), left=left[:50], no_features=lost[:50])
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
