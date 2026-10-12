#!/usr/bin/env python
"""Astra (zh-Wang-Med/Astra @ 42061d5, weights zzzwzh/Astra_CTRG) on the CT-RATE eval set.

Everything model-side is the official infer_one_ct.py, imported from the pinned clone:
  load_ct(path, "chest")              MONAI LoadImage(nibabel) -> channel-first -> Orientation RAS
                                      -> CropForeground(HU > -1000) -> Resize (224,224,160) "area"
                                      -> window [-1000, 200] HU -> [0, 1]; returns [1,1,224,224,160] fp32
  AstraInference(use_lora=False)      Merlin I3ResNet-152 -> 32-latent Perceiver -> Linear 2048->3584
                                      -> LayerNorm -> Qwen2.5-VL-7B language model (vision tower deleted)
  .load_astra_checkpoint(converted_weights.pth)
  .generate_report(image, region="chest", min_new_tokens=2, max_new_tokens=600)
                                      greedy (do_sample=False) + Qwen generation_config
                                      (repetition_penalty 1.05, eos <|im_end|>/<|endoftext|>), bf16 autocast
Batch use only adds: one model load per job, strict checkpoint/key gates (the released checkpoint is
LoRA-merged; the demo's default use_lora=True would silently drop all LLM weights), the fp32->bf16 cast
of the visual embeddings before generate_report writes them (the demo's advanced-index put fails on
the dtype mismatch in torch 2.5.1; the authors' infer_one_ct_offload.py casts the same way), threaded
prefetch of the (unchanged) preprocessing, per-volume error handling. See PREPROCESSING.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # everything is local after `run.sh prepare`
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")   # = infer_one_ct.py:532

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import astra_lib as L  # noqa: E402
from common import cohort, ctrate  # noqa: E402
from common.ctrate import ReportWriter, add_common_args, log, part_tag, resolve_volumes, results_dir  # noqa: E402

MAX_CONSECUTIVE_FAILURES = 5


def parse_args():
    ap = argparse.ArgumentParser(description="Astra CT-RATE runner (see PREPROCESSING.md)")
    add_common_args(ap)
    ap.add_argument("--source", choices=["radgenome", "ctrate"], default="radgenome",
                    help="input NIfTI: RadGenome-ChestCT valid_preprocessed volume (the CT-RATE input the "
                         "Astra authors use; default) or the CT-RATE volume under /workspace/data/ct_rate")
    ap.add_argument("--radgenome-root", default=None,
                    help="local mirror containing dataset/valid_preprocessed/... (overrides the prepare manifest)")
    ap.add_argument("--min-new-tokens", type=int, default=L.MIN_NEW_TOKENS, help="official default 2")
    ap.add_argument("--max-new-tokens", type=int, default=L.MAX_NEW_TOKENS, help="official default 600")
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default=L.DTYPE,
                    help="official default bfloat16 (autocast + LLM weights)")
    ap.add_argument("--prefetch", type=int, default=2, help="volumes preprocessed ahead in threads (0 = inline)")
    ap.add_argument("--cpu-threads", type=int, default=16, help="torch intra-op threads for preprocessing")
    ap.add_argument("--compare-sources", action="store_true",
                    help="dry-run only: also run the other input source and report correlation / MAD")
    ap.add_argument("--cohort", choices=["ctrate", "inhouse"], default="ctrate",
                    help="inhouse: the in-house chest-CT test set (common/cohort.py); raw NIfTIs go through the "
                         "official load_ct like --source ctrate (no RadGenome files exist for it)")
    return ap.parse_args()


# ------------------------------------------------------------------------------- inputs
def input_path(v, args, man):
    if getattr(args, "cohort", "ctrate") != "ctrate":
        return cohort.path(args.cohort, v)
    if args.source == "ctrate":
        return ctrate.volume_path(v)
    if args.radgenome_root:
        return Path(args.radgenome_root) / L.radgenome_relpath(v)
    rec = ((man or {}).get("radgenome") or {}).get("files", {}).get(v)
    if rec:
        return Path(rec["path"])
    raise FileNotFoundError(f"no prepared RadGenome volume for {v}: run `bash run.sh prepare` "
                            f"(or pass --source ctrate / --radgenome-root DIR)")


def preprocess(off, path):
    """Official infer_one_ct.load_ct, unchanged. MetaTensor -> plain tensor (same storage/values)."""
    t = time.time()
    img = off.load_ct(Path(path), L.REGION)                     # [1, 1, 224, 224, 160] float32
    if hasattr(img, "as_tensor"):
        img = img.as_tensor()
    return img, time.time() - t


class Prefetcher:
    """Runs preprocess() for the next `depth` volumes in threads; exceptions surface per volume."""

    def __init__(self, off, vols, path_fn, depth):
        self.off, self.vols, self.path_fn, self.depth = off, vols, path_fn, depth
        self.ex = ThreadPoolExecutor(max_workers=depth) if depth > 0 else None
        self.futs = {}

    def _job(self, v):
        p = self.path_fn(v)
        img, sec = preprocess(self.off, p)
        return img, sec, p

    def _submit(self, i):
        if self.ex is not None and i < len(self.vols) and i not in self.futs:
            self.futs[i] = self.ex.submit(self._job, self.vols[i])

    def get(self, i):
        for j in range(i, i + self.depth + 1):
            self._submit(j)
        if self.ex is None:
            return self._job(self.vols[i])
        return self.futs.pop(i).result()

    def close(self):
        if self.ex is not None:
            for f in self.futs.values():
                f.cancel()
            self.ex.shutdown(wait=False, cancel_futures=True)


def tensor_stats(x):
    x = x.float()
    return dict(shape=tuple(x.shape), dtype=str(x.dtype).replace("torch.", ""), min=round(float(x.min()), 4),
                max=round(float(x.max()), 4), mean=round(float(x.mean()), 4), std=round(float(x.std()), 4),
                frac_zero=round(float((x == 0).float().mean()), 4), frac_one=round(float((x == 1).float().mean()), 4))


# ------------------------------------------------------------------------------- dry run
def dry_run(args, vols, man):
    import numpy as np
    import torch
    off = L.import_official()
    torch.set_num_threads(args.cpu_threads)
    log(f"DRY RUN: official infer_one_ct.load_ct(path, '{L.REGION}') on {len(vols)} volume(s), source={args.source}")
    pf = Prefetcher(off, vols, lambda v: input_path(v, args, man), args.prefetch)
    ok = True
    try:
        for i, v in enumerate(vols):
            try:
                img, sec, path = pf.get(i)        # exactly what the real run feeds the model
            except Exception as e:  # noqa: BLE001
                ok = False
                log(f"[{i + 1}/{len(vols)}] {v}: FAILED {type(e).__name__}: {e}")
                continue
            ref, _ = preprocess(off, path)        # independent direct call of the official function
            same = torch.equal(img, ref)
            ok &= same
            st = tensor_stats(img)
            import nibabel as nib
            raw = np.asanyarray(nib.load(str(path)).dataobj)
            log(f"[{i + 1}/{len(vols)}] {v} <- {path}")
            log(f"    input {raw.shape} {raw.dtype} [{raw.min():.0f}, {raw.max():.0f}] HU-calibrated: "
                f"{ctrate.hu_sanity(raw)}")
            del raw
            log(f"    model input {st} | preprocess {sec:.2f}s | bit-identical to a direct official "
                f"load_ct call: {same}")
            if args.compare_sources:
                other = argparse.Namespace(**{**vars(args), "source": "ctrate" if args.source == "radgenome" else "radgenome"})
                try:
                    alt, _ = preprocess(off, input_path(v, other, man))
                    a, b = img.flatten().numpy(), alt.flatten().numpy()
                    log(f"    vs source={other.source}: corr {np.corrcoef(a, b)[0, 1]:.4f}  "
                        f"MAD {np.abs(a - b).mean():.4f}  max|d| {np.abs(a - b).max():.4f}")
                except Exception as e:  # noqa: BLE001
                    log(f"    vs source={other.source}: unavailable ({e})")
    finally:
        pf.close()
    log(f"dry run {'OK' if ok else 'FAILED (see the volumes above)'}")
    return 0 if ok else 1


# ------------------------------------------------------------------------------- model
def preflight(args, todo, man):
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available (run via `bash run.sh infer <gpu>`)")
    if not man:
        raise SystemExit(f"{L.MANIFEST} missing: run `bash run.sh prepare` first")
    for k in ("qwen", "astra", "merlin"):
        if not man.get(k, {}).get("complete"):
            raise SystemExit(f"prepare incomplete ({k}): rerun `bash run.sh prepare`")
    need = [Path(man["astra"]["file"]["path"]), Path(man["merlin"]["official_path"]),
            Path(man["qwen"]["dir"]) / "config.json", Path(man["qwen"]["dir"]) / "model.safetensors.index.json"]
    need += [Path(r["path"]) for r in man["qwen"]["files"].values()]
    miss = [str(p) for p in need if not p.exists()]
    if miss:
        raise SystemExit(f"prepared files missing ({miss[:3]}): rerun `bash run.sh prepare`")
    if args.source == "radgenome":
        bad = []
        for v in todo:
            try:
                p = input_path(v, args, man)
                if not p.is_file():
                    bad.append(v)
            except FileNotFoundError:
                bad.append(v)
        if bad:
            raise SystemExit(f"{len(bad)} RadGenome inputs missing (e.g. {bad[:3]}): run `bash run.sh prepare` "
                             f"(or use --source ctrate)")


def load_model(man, device, dtype):
    import torch
    off = L.import_official()
    qdir = Path(man["qwen"]["dir"])
    ckpt = Path(man["astra"]["file"]["path"])
    log(f"building official AstraInference(use_lora={L.USE_LORA}) from {qdir}")
    t = time.time()
    model = off.AstraInference(repo_root=L.REPO_DIR, qwen_path=qdir, dtype=dtype, use_lora=L.USE_LORA)
    # Gate 1: the checkpoint must match the model key-for-key (weights_only=True also refuses any
    # non-tensor object in the pickle before the official torch.load(weights_only=False) runs).
    sd = L.checkpoint_state(ckpt)
    r = L.compare_state({k: tuple(v.shape) for k, v in model.state_dict().items()},
                        {k: tuple(v.shape) for k, v in sd.items()})
    if any(r.values()):
        raise RuntimeError(f"checkpoint/model mismatch: missing {r['missing'][:5]} unexpected "
                           f"{r['unexpected'][:5]} mismatched {r['mismatched'][:5]}")
    model.load_astra_checkpoint(ckpt)         # official loader (prints missing=1 alias, unexpected=0)
    # Gate 2: loaded parameters equal the checkpoint tensors (spot check across all components)
    msd = model.state_dict()
    last = int(model.language_model.config.num_hidden_layers) - 1
    for k in ("language_model.lm_head.weight", "language_model.model.embed_tokens.weight",
              "language_model.model.layers.0.self_attn.q_proj.bias",
              f"language_model.model.layers.{last}.mlp.down_proj.weight", "language_model.model.norm.weight",
              "perceiver.latents", f"perceiver.layers.{len(model.perceiver.layers) - 1}.1.3.weight",
              "llama_proj.weight", "layer_norm.weight",
              "visual_encoder.model.encode_image.i3_resnet.conv1.weight",
              "visual_encoder.model.encode_image.i3_resnet.layer4.2.bn3.running_var"):
        if not torch.equal(msd[k].float(), sd[k].float()):
            raise RuntimeError(f"parameter {k} differs from the checkpoint after loading")
    if msd["embed_tokens.weight"].data_ptr() != msd["language_model.model.embed_tokens.weight"].data_ptr():
        raise RuntimeError("embed_tokens alias is not shared with the language model embedding")
    del sd, msd
    # Gate 3: decoding defaults come from the pinned generation_config.json (repetition_penalty 1.05, ...)
    from transformers import GenerationConfig
    ref, gc = GenerationConfig.from_pretrained(str(qdir)), model.language_model.generation_config
    for f in ("repetition_penalty", "eos_token_id", "pad_token_id", "bos_token_id"):
        if getattr(gc, f) != getattr(ref, f):
            raise RuntimeError(f"generation_config.{f}={getattr(gc, f)!r} != {getattr(ref, f)!r} in {qdir}")
    install_embedding_cast(model)
    model.eval()
    model.to(device)
    mem = f" | CUDA allocated {torch.cuda.memory_allocated() / 2**30:.1f} GiB" if device.type == "cuda" else ""
    log(f"model ready in {time.time() - t:.0f}s{mem}")
    return model, off


def install_embedding_cast(model):
    """Cast the 32 visual embeddings to the LLM embedding dtype before generate_report writes them
    into the prompt embeddings.

    infer_one_ct.py:460 does `input_embeddings[0, positions] = image_embeddings[0]` (advanced-index
    put). image_embeddings is the fp32 LayerNorm output (also under CUDA bf16 autocast, where
    layer_norm runs in fp32) and input_embeddings is bf16; torch 2.5.1 rejects that dtype mismatch.
    The authors' infer_one_ct_offload.py:707-712 casts first; the training code's slice assignment
    (sft/models/Astra.py:264, r1_v/.../trainer/my_model.py:126) casts implicitly. Values are identical.
    """
    orig = model.encode_img
    dtype = model.embed_tokens.weight.dtype

    def encode_img_cast(image):
        return orig(image).to(dtype=dtype)

    model.encode_img = encode_img_cast


def install_generate_capture(model):
    """Record the token ids returned by language_model.generate (for the raw output / stop reason)."""
    lm = model.language_model
    orig = lm.generate
    cap = {}

    def capturing_generate(*a, **k):
        out = orig(*a, **k)
        cap["ids"] = out.detach().to("cpu")
        return out

    lm.generate = capturing_generate
    return cap


def run(args, todo, man, writer, device="cuda:0"):
    import torch
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(device)
    dtype = getattr(torch, args.dtype)
    autocast = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)   # = infer_one_ct.py:560-568
    model, off = load_model(man, device, dtype)
    cap = install_generate_capture(model)
    tok = model.tokenizer
    eos = model.language_model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    log(f"decoding: greedy, min_new_tokens={args.min_new_tokens}, max_new_tokens={args.max_new_tokens}, "
        f"repetition_penalty={model.language_model.generation_config.repetition_penalty}, eos={sorted(eos)}")

    err_path = writer.parts / (writer.csv_path.stem + ".errors.jsonl")
    pf = Prefetcher(off, todo, lambda v: input_path(v, args, man), args.prefetch)
    consecutive, failed, t_start = 0, [], time.time()
    try:
        for i, v in enumerate(todo):
            t0 = time.time()
            try:
                img, pre_s, path = pf.get(i)
                wait_s = time.time() - t0
                img = img.to(device)
                t1 = time.time()
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast):
                    report = model.generate_report(img, region=L.REGION, min_new_tokens=args.min_new_tokens,
                                                   max_new_tokens=args.max_new_tokens)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                gen_s = time.time() - t1
                ids = cap.pop("ids")[0]
                n = int(ids.numel())
                last = int(ids[-1]) if n else None
                stop = "eos" if last in eos else ("max_new_tokens" if n >= args.max_new_tokens else "other")
                raw = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                writer.write(v, report, raw=raw, seconds=round(gen_s, 2), preprocess_seconds=round(pre_s, 2),
                             n_new_tokens=n, stop=stop, source=args.source, input=str(path))
                consecutive = 0
                done = i + 1
                eta = (time.time() - t_start) / done * (len(todo) - done)
                log(f"[{done}/{len(todo)}] {v}: {n} tok ({stop}) gen {gen_s:.1f}s pre {pre_s:.1f}s "
                    f"wait {wait_s:.1f}s | ETA {eta / 60:.0f} min")
            except Exception as e:  # noqa: BLE001
                consecutive += 1
                failed.append(v)
                tb = traceback.format_exc()
                log(f"FAILED {v} ({consecutive} consecutive): {type(e).__name__}: {str(e)[:500]}")
                print(tb, file=sys.stderr, flush=True)
                with open(err_path, "a") as f:
                    f.write(json.dumps({"VolumeName": v, "error": f"{type(e).__name__}: {e}"[:2000],
                                        "traceback": tb[-4000:], "time": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
                cap.pop("ids", None)
                if isinstance(e, torch.cuda.OutOfMemoryError) and device.type == "cuda":
                    torch.cuda.empty_cache()
                if consecutive >= MAX_CONSECUTIVE_FAILURES:
                    log(f"ABORT: {MAX_CONSECUTIVE_FAILURES} consecutive failures")
                    return 1
    finally:
        pf.close()
    log(f"finished {len(todo) - len(failed)}/{len(todo)} volumes in {(time.time() - t_start) / 60:.1f} min; "
        f"{len(failed)} failed{(' (rerun the same command to retry): ' + ','.join(failed[:10])) if failed else ''}")
    return 3 if failed else 0


def main():
    args = parse_args()
    if args.cohort != "ctrate":
        args.source = "ctrate"     # raw NIfTI -> official load_ct (no RadGenome files for this cohort)
        vols = cohort.volumes(args.cohort, args)
    else:
        vols = resolve_volumes(args)
    man = L.load_manifest()
    if args.dry_run:
        return dry_run(args, vols, man)
    default_out = results_dir(L.ARM) if args.cohort == "ctrate" else cohort.results_dir(args.cohort, L.ARM)
    out_dir = Path(args.out_dir) if args.out_dir else default_out
    writer = ReportWriter(out_dir, L.ARM, tag=part_tag(args.shard, args.limit, args.volumes))
    todo = writer.todo(vols)
    log(f"{len(vols)} selected, {len(vols) - len(todo)} already done, {len(todo)} to run | out {writer.csv_path} "
        f"| source={args.source} | env {L.env_report()}")
    if not todo:
        writer.close()
        return 0
    try:
        preflight(args, todo, man)
        return run(args, todo, man, writer)
    finally:
        writer.close()


if __name__ == "__main__":
    sys.exit(main())
