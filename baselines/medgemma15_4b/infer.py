#!/usr/bin/env python
"""MedGemma 1.5 4B (google/medgemma-1.5-4b-it): zero-shot CT-RATE report generation.

Recipe = the official Hugging Face CT notebook (google-health/medgemma @ a60a660,
notebooks/high_dimensional_ct_hugging_face.ipynb), executed verbatim via official_ct.py:
85 uniformly sampled axial slices (InstanceNumber order = superior -> inferior), RGB
encoding of three HU windows, JPEG data URIs interleaved with "SLICE n" labels, the
Gemma 3 chat template, greedy decoding with max_new_tokens=2000, and the notebook's
post-processing. NIfTI-specific glue (this file): read the volume as stored (already HU,
the sanctioned deviation: no metadata rescale) and present each axial slice exactly like a
DICOM pixel_array (rows = anterior->posterior, columns = patient right->left).
See PREPROCESSING.md for provenance, deviations and the prompt choice.

    python infer.py --dry-run --limit 3              # preprocessing + tokenization only
    bash run.sh infer 0 --shard 0/4                  # generation on GPU 0
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ARM = "medgemma15_4b"
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(BASE))
from common.ctrate import (ReportWriter, add_common_args, hu_sanity, log, part_tag,  # noqa: E402
                          resolve_volumes, results_dir, volume_path)
from official_ct import OfficialCT  # noqa: E402

WORK = BASE / "_work"
CLONE = WORK / "third_party" / ARM
HF_SMALL = WORK / "hf_small" / ARM
MODEL_ID = "google/medgemma-1.5-4b-it"
MODEL_REVISION = "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"
EOS_IDS = (1, 106)  # generation_config.json eos_token_id: <eos>, <end_of_turn>
IMAGE_TOKEN_ID = 262144  # <image_soft_token>
MAX_CONSECUTIVE_FAILURES = 5

# Prompt: the notebook's layout (instruction, 85 x [slice image, "SLICE n"], query) with
# report-generation wording. The notebook's own wording asks a liver yes/no teaching
# question (official_ct.OfficialCT.notebook_instruction / notebook_query_text). Sentence
# sources: "You are an expert radiologist for chest CT." = the CT-RATE prompt of the
# MedGemma 1.5 technical report (arXiv:2604.05081, Table 13); "You are analyzing a
# contiguous block of CT slices from ...", "Please review the slices provided below
# carefully." and "Based on the visual evidence in the slices provided above, " =
# notebook cell 14 (abdomen -> chest); the report request itself is ours.
INSTRUCTION = ("You are an expert radiologist for chest CT. You are analyzing a contiguous "
               "block of CT slices from the chest. Please review the slices provided below "
               "carefully.")
QUERY_TEXT = ("\n\nBased on the visual evidence in the slices provided above, write a "
              "radiology report for this chest CT, including findings and impression.")


class SliceRef:
    """Stands in for a DICOM instance in the notebook's cell-9 sort/sample code.

    InstanceNumber 1 is the most superior slice: the notebook sorts by InstanceNumber, and
    its own rendered example (cell 12 GIF) runs from the heart (frame 1) to the lower
    abdomen (frame 85), i.e. the usual cranio-caudal InstanceNumber order."""

    __slots__ = ("InstanceNumber", "k")

    def __init__(self, instance_number, k):
        self.InstanceNumber = instance_number
        self.k = k


def load_volume_lps(volume_name):
    """NIfTI as stored (already HU; no metadata rescale), reoriented to LPS = DICOM patient axes.

    Returns (data[i, j, k] with i -> patient Left (DICOM columns), j -> Posterior (DICOM rows),
    k -> Superior, header info). All 1,564 eval volumes are stored LPS, so this is a no-op
    view for them; other orientations would be brought to the same convention."""
    import nibabel as nib
    img = nib.load(str(volume_path(volume_name)))
    data = np.asanyarray(img.dataobj)  # int16; scl_slope/inter are NaN -> no scaling applied
    ornt = nib.orientations.ornt_transform(nib.io_orientation(img.affine),
                                           nib.orientations.axcodes2ornt(("L", "P", "S")))
    data = nib.orientations.apply_orientation(data, ornt)
    info = {"shape": tuple(int(s) for s in img.shape), "axcodes": "".join(nib.aff2axcodes(img.affine)),
            "zooms": tuple(round(float(z), 4) for z in img.header.get_zooms()), "dtype": str(data.dtype)}
    return data, info


def dicom_like_slices(data_lps):
    """Official cell-9 selection on the volume's slices; each slice as a DICOM pixel_array.

    pixel_array[r, c] of a standard axial DICOM (ImageOrientationPatient [1,0,0,0,1,0]) has
    r along +y (posterior) and c along +x (patient left) -> data_lps[:, :, k].T."""
    n = data_lps.shape[2]
    instances = [SliceRef(n - k, k) for k in range(n)]
    selected = OFFICIAL.select_instances(instances)
    ks = [s.k for s in selected]
    return [np.ascontiguousarray(data_lps[:, :, k].T) for k in ks], ks


def build_inputs(volume_name, processor):
    """Volume -> official messages -> processor inputs (CPU). Returns a dict."""
    t0 = time.time()
    data, info = load_volume_lps(volume_name)
    ct_volume_slices, ks = dicom_like_slices(data)
    del data
    hu_ok = hu_sanity(np.stack(ct_volume_slices, axis=-1))
    normalized = OFFICIAL.window_slices(ct_volume_slices)       # cell 12
    messages = OFFICIAL.build_messages(normalized, INSTRUCTION, QUERY_TEXT)  # cell 14
    inputs = OFFICIAL.tokenize(processor, messages)              # cell 19 (first statement)
    return {"volume": volume_name, "info": info, "ks": ks, "hu_ok": bool(hu_ok),
            "hu_minmax": (int(min(s.min() for s in ct_volume_slices)), int(max(s.max() for s in ct_volume_slices))),
            "normalized": normalized, "messages": messages, "inputs": inputs,
            "seconds_prep": round(time.time() - t0, 2)}


def _stats(x):
    """min/max/mean(/std) without materialising float64 copies of large arrays."""
    if hasattr(x, "detach"):  # torch tensor
        import torch
        std, mean = torch.std_mean(x.float())
        return f"min={x.min().item():.4f} max={x.max().item():.4f} mean={mean.item():.4f} std={std.item():.4f}"
    return f"min={x.min()} max={x.max()} mean={x.mean(dtype=np.float64):.3f}"


def render_prompt(processor, item, n_show=2):
    """Chat-template text before image expansion, and the tokenized prompt with each run of
    256 <image_soft_token> collapsed; the middle slices are elided for display."""
    templ = processor.apply_chat_template(item["messages"], add_generation_prompt=True, tokenize=False)
    ids = item["inputs"]["input_ids"][0].tolist()
    out, run = [], 0
    for t in ids:
        if t == IMAGE_TOKEN_ID:
            run += 1
            continue
        if run:
            out.append(f"[{run} x <image_soft_token>]")
            run = 0
        out.append(processor.tokenizer.decode([t], skip_special_tokens=False))
    expanded = "".join(out)
    def elide(s, marker):
        parts = s.split(marker)
        if len(parts) <= 2 * n_show + 1:
            return s
        return marker.join(parts[: n_show + 1]) + f"\n[... {len(parts) - 1 - 2 * n_show} more slices elided ...]" + \
            marker + marker.join(parts[-n_show:])
    return elide(templ, "<start_of_image>"), elide(expanded, "<start_of_image>")


def print_dry_run(item, processor, first, dump_dir=None):
    v, inputs, normalized = item["volume"], item["inputs"], item["normalized"]
    stack = np.stack(normalized)                      # (85, H, W, 3) uint8
    pv = inputs["pixel_values"]
    ids = inputs["input_ids"]
    jpeg_bytes = sum(len(c["image"]) for m in item["messages"] for c in m["content"] if c["type"] == "image")
    ks = item["ks"]
    log(f"{v}: nifti {item['info']['shape']} {item['info']['dtype']} axcodes={item['info']['axcodes']} "
        f"zooms={item['info']['zooms']} HU[min,max] of selected slices={item['hu_minmax']} hu_sanity={item['hu_ok']}")
    log(f"  slices: {len(ks)} selected (k, superior->inferior): {ks[:3]} ... {ks[-3:]}")
    log(f"  windowed RGB stack: shape={tuple(stack.shape)} dtype={stack.dtype} "
        + " | ".join(f"{c}: {_stats(stack[..., i])}" for i, c in enumerate("RGB")))
    log(f"  JPEG data URIs: {jpeg_bytes / 1e6:.2f} MB of base64 text")
    log(f"  pixel_values: shape={tuple(pv.shape)} dtype={pv.dtype} {_stats(pv)}")
    tti = inputs.get("token_type_ids")
    log(f"  input_ids: shape={tuple(ids.shape)} image_soft_tokens={int((ids == IMAGE_TOKEN_ID).sum())} "
        f"token_type_ids.sum={None if tti is None else int(tti.sum())} keys={sorted(inputs.keys())} "
        f"| prep {item['seconds_prep']} s")
    if first:
        templ, expanded = render_prompt(processor, item)
        print("----- chat template output (tokenize=False; images are <start_of_image>) -----")
        print(templ)
        print("----- tokenized prompt fed to the model (decoded; soft-token runs collapsed) -----")
        print(expanded)
        print("-------------------------------------------------------------------------------")
    if dump_dir:
        from PIL import Image, ImageDraw
        d = Path(dump_dir)
        d.mkdir(parents=True, exist_ok=True)
        sel = [0, 10, 21, 32, 42, 53, 63, 74, 84][: len(normalized)]
        w = 256
        sheet = Image.new("RGB", (w * len(sel), w + 20), "white")
        for j, i in enumerate(sel):
            sheet.paste(Image.fromarray(normalized[i]).resize((w, w)), (j * w, 20))
            ImageDraw.Draw(sheet).text((j * w + 5, 3), f"SLICE {i + 1} (k={ks[i]})", fill="black")
        sheet.save(d / f"{v.replace('.nii.gz', '')}_slices.png")
        templ, expanded = render_prompt(processor, item)
        (d / f"{v.replace('.nii.gz', '')}_prompt.txt").write_text(templ + "\n\n=== tokenized ===\n" + expanded)


def _gib(torch, cuda, fn):
    return round(getattr(torch.cuda, fn)() / 2**30, 2) if cuda else None


def resolve_model_path(model_path=None, allow_small=False):
    """Local snapshot of the pinned official revision (downloaded by `run.sh prepare`)."""
    if model_path:
        return str(model_path), "explicit"
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True), "hf-cache"
    except Exception as e:  # noqa: BLE001
        if allow_small and (HF_SMALL / "preprocessor_config.json").exists():
            return str(HF_SMALL), "hf_small (config/tokenizer only)"
        raise SystemExit(f"[{ARM}] weights for {MODEL_ID}@{MODEL_REVISION[:8]} not found in HF_HOME="
                         f"{os.environ.get('HF_HOME', '~/.cache/huggingface')} ({type(e).__name__}); "
                         f"run `bash {HERE}/run.sh prepare` first")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--model-path", default=None, help="local model dir (default: pinned snapshot in HF_HOME)")
    ap.add_argument("--dump-dir", default=None, help="dry-run: write slice contact sheets + rendered prompts here")
    ap.add_argument("--no-prefetch", action="store_true", help="do not pre-process the next volume during generation")
    ap.add_argument("--allow-cpu", action="store_true", help=argparse.SUPPRESS)  # tests with a tiny random model
    args = ap.parse_args()

    global OFFICIAL
    OFFICIAL = OfficialCT(CLONE)
    vols = resolve_volumes(args)
    model_path, src = resolve_model_path(args.model_path, allow_small=args.dry_run)
    log(f"[{ARM}] {len(vols)} volumes | model files: {model_path} ({src}) | dry_run={args.dry_run}")
    processor = OFFICIAL.load_processor(model_path)                 # cell 17

    if args.dry_run:
        for n, v in enumerate(vols):
            print_dry_run(build_inputs(v, processor), processor, first=(n == 0), dump_dir=args.dump_dir)
        log("dry run done (no weights loaded, nothing written)")
        return 0

    import torch
    cuda = torch.cuda.is_available()
    if not cuda and not args.allow_cpu:
        raise SystemExit(f"[{ARM}] no CUDA device visible (CUDA_VISIBLE_DEVICES="
                         f"{os.environ.get('CUDA_VISIBLE_DEVICES')}); use `bash run.sh infer <gpu>`")
    index = Path(model_path) / "model.safetensors.index.json"
    if index.exists():
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        missing = [s for s in shards if not (Path(model_path) / s).exists()]
        if missing:
            raise SystemExit(f"[{ARM}] incomplete snapshot {model_path}: missing {missing}; "
                             f"run `bash {HERE}/run.sh prepare`")
    out_dir = Path(args.out_dir) if args.out_dir else results_dir(ARM)
    writer = ReportWriter(out_dir, ARM, tag=part_tag(args.shard, args.limit, args.volumes))
    todo = writer.todo(vols)
    log(f"[{ARM}] out={writer.csv_path} | {len(vols) - len(todo)} already done, {len(todo)} to do")
    if not todo:
        writer.close()
        return 0

    t_load = time.time()
    model = OFFICIAL.load_model(model_path)                          # cell 17
    model.eval()
    devices = sorted({str(d) for d in (getattr(model, "hf_device_map", None) or {}).values()})
    log(f"[{ARM}] model loaded in {time.time() - t_load:.0f} s on "
        f"{torch.cuda.get_device_name(0) if cuda else 'CPU'} ({_gib(torch, cuda, 'memory_allocated')} GiB) | "
        f"device_map devices={devices} | attn={model.config._attn_implementation} | "
        f"transformers {__import__('transformers').__version__} torch {torch.__version__}")
    if cuda and any(d in ("cpu", "disk") for d in devices):
        log(f"  WARNING: device_map='auto' offloaded part of the model to {devices} (GPU busy?); "
            "generation will be very slow")
    log(f"[{ARM}] prompt instruction: {INSTRUCTION!r} | query: {QUERY_TEXT!r} | decoding: do_sample=False, "
        f"max_new_tokens=2000 (notebook cell 19)")

    pool = None if args.no_prefetch else concurrent.futures.ThreadPoolExecutor(max_workers=1)
    submit = (lambda v: pool.submit(build_inputs, v, processor)) if pool else None
    pending = submit(todo[0]) if pool else None
    n_ok = n_fail = consecutive = 0
    t_start = time.time()
    try:
        for idx, v in enumerate(todo):
            t0 = time.time()
            try:
                item = pending.result() if pool else build_inputs(v, processor)
            except Exception:  # noqa: BLE001
                item = None
                err = traceback.format_exc()
            if pool:
                pending = submit(todo[idx + 1]) if idx + 1 < len(todo) else None
            try:
                if item is None:
                    raise RuntimeError("pre-processing failed:\n" + err)
                if cuda:
                    torch.cuda.reset_peak_memory_stats()
                t1 = time.time()
                ns = OFFICIAL.generate(processor, model, item["inputs"])  # cell 19 (generate + post)
                t_gen = time.time() - t1
                in_len = int(ns["inputs"]["input_ids"].shape[-1])
                new_ids = ns["generated_sequence"][0][in_len:]
                raw = processor.decode(new_ids, skip_special_tokens=False)
                response = ns["medgemma_response"]
                report = OFFICIAL.strip_thinking(response)               # cxr notebook cell 15
                thinking = "<unused95>" in response
                unterminated = "<unused94>" in report
                if unterminated:   # trace never closed: no report text was produced
                    report = ""
                n_new = int(new_ids.numel())
                eos = bool(n_new and int(new_ids[-1]) in EOS_IDS)
                writer.write(v, report, raw=raw, seconds=round(time.time() - t0, 2),
                             seconds_prep=item["seconds_prep"], seconds_generate=round(t_gen, 2),
                             n_input_tokens=in_len, n_new_tokens=n_new, stopped_on_eos=eos,
                             thinking_trace=thinking, thinking_unterminated=unterminated,
                             slices_k=item["ks"], nifti_shape=item["info"]["shape"], hu_ok=item["hu_ok"],
                             peak_vram_gib=_gib(torch, cuda, "max_memory_allocated"))
                del ns, item, new_ids
                n_ok += 1
                consecutive = 0
                done = idx + 1
                eta = (time.time() - t_start) / done * (len(todo) - done) / 3600
                log(f"[{done}/{len(todo)}] {v}: {n_new} new tokens ({'eos' if eos else 'max_new_tokens'}"
                    f"{', thinking' if thinking else ''}) gen {t_gen:.1f} s, total {time.time() - t0:.1f} s, "
                    f"peak {_gib(torch, cuda, 'max_memory_allocated')} GiB | ETA {eta:.2f} h")
                if not report:
                    log(f"  WARNING {v}: empty report (thinking_unterminated={unterminated})")
            except Exception:  # noqa: BLE001
                n_fail += 1
                consecutive += 1
                log(f"FAILED {v} ({consecutive} consecutive):\n{traceback.format_exc()}")
                item = ns = None
                if cuda:
                    torch.cuda.empty_cache()
                if consecutive >= MAX_CONSECUTIVE_FAILURES:
                    log(f"[{ARM}] aborting: {MAX_CONSECUTIVE_FAILURES} consecutive failures")
                    return 2
    finally:
        if pool:
            pool.shutdown(wait=False, cancel_futures=True)
        writer.close()
    log(f"[{ARM}] finished: {n_ok} written, {n_fail} failed (re-run to retry failures) -> {writer.csv_path}")
    return 0 if n_fail == 0 else 1


OFFICIAL = None

if __name__ == "__main__":
    sys.exit(main())
