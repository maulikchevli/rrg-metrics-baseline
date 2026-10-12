#!/usr/bin/env python
"""ClinFusion-8B (Alibaba DAMO, 2026) -> CT-RATE validation reports (arm `clinfusion_8b`).

Everything model-specific is the OFFICIAL code of the pinned clone (_work/third_party/clinfusion_8b @ 2db9d00),
called the way the official ClinFusion-Eval rollout calls it (eval/InferenceEngine/rollout.py):
  * volume I/O      eval/InferenceEngine/models/utils.py: read_nifti -> nifti_resize(min 32, max 1024)
  * preprocessing   custom_model/medevalkit_adapter_qwen3_vl.py: _ct_preprocessing_flexible (in-memory nibabel path,
                    MedEvalKitAdapter._process_nifti_object), target (32, 256, 256) from the checkpoint's
                    preprocessor_config.json
  * model + processor construction, 4 anchor slices, chat template, generate, decode:
                    MedEvalKitAdapter.__init__ / MedEvalKitAdapter.generate, unchanged
The only change to the call graph: the (official) CPU preprocessing of the next volume runs in a prefetch thread while
the GPU generates, and MedEvalKitAdapter._process_nifti_object returns that precomputed tensor. PREPROCESSING.md has
the provenance table, prompt/decoding choices and every deviation.

  python infer.py --dry-run --limit 3        # real preprocessing + official-chain equality + processor/prompt + meta model
  python infer.py --shard 0/4                # (via `bash run.sh infer <gpu> --shard 0/4`)
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import time
import traceback
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

ARM = "clinfusion_8b"
ARM_DIR = Path(__file__).resolve().parent
BASE = ARM_DIR.parent
sys.path.insert(0, str(BASE))
from common import ctrate  # noqa: E402

WORK = BASE / "_work"
REPO = WORK / "third_party" / ARM
REPO_COMMIT = "2db9d000f52479b42be75c952c1bac17d4868d07"
HF_SMALL = WORK / "hf_small" / ARM
MODELS = REPO / "cache" / "models"                      # official layout; symlinks created by `run.sh prepare`
CLINFUSION_DIR = "cache/models/ClinFusion-8B"           # == model_path in eval/test/test_clinfusion_3d.yaml
PREPARE_MARKER = HF_SMALL / "prepare_ok.json"
EVAL_JSONL = REPO / "eval/Evaluation/datasets/3d_eval_data_ct-rate_amos_3d-rad.jsonl"
EVALUATOR_3D = REPO / "eval/Evaluation/evaluators/evaluator_3d.py"

# eval/Evaluation/config_templates/clinfusion/config_3d_clinfusion.yaml (== eval/test/test_clinfusion_3d.yaml)
OFFICIAL_GENERATION_CONFIG = {"batch_size": 2, "max_new_tokens": 4096, "temperature": 0.0, "top_p": 1.0, "seed": 42}
OFFICIAL_MODEL_CONFIG = {"model_type": "custom", "model_path": CLINFUSION_DIR,
                         "model_definition_path": "custom_model/medevalkit_adapter_qwen3_vl.py",
                         "total_gpus": 1, "gpus_per_worker": 1}
# CustomWrapper defaults (eval/InferenceEngine/models/custom.py:60-61), passed to RolloutDataset -> nifti_resize
NIFTI_MIN_SIZE, NIFTI_MAX_SIZE = 32, 1024

# Official RoI-grounded report prompt (evaluator_3d.py::_prepare_report_generation_prompt, lines 283-292) filled with
# the official no-context fallback values (lines 274 + 280). Re-derived from the official source at run time
# (official_fallback_prompt) and asserted equal to this copy.
EXPECTED_FALLBACK_PROMPT = (
    "You are an expert radiologist. Your task is to analyze a medical image and write a report based on the provided "
    "clinical context.\n\n"
    "**Clinical Indication:** General radiological evaluation.\n\n"
    "Based on this indication, you are asked to evaluate the following key areas. Your report must focus on these "
    "topics.\n\n"
    "**Areas of Focus:**\n"
    "General evaluation of all visible structures.\n\n"
    "**CRITICAL INSTRUCTION:** Your generated report MUST ONLY describe findings related to the **Areas of Focus** "
    "listed above. Do NOT include any findings, observations, or comments about areas or structures NOT mentioned in "
    "the list. Your response will be evaluated based on how accurately you perform a focused examination based on the "
    "clinical context.\n\n"
    "Generate a complete report with two sections, 'Findings' and 'Impression'. Your output must follow this format "
    "EXACTLY:\n"
    "Findings: [Text of your findings here, covering ONLY the focus areas]\n\n"
    "Impression: [Text of your impression here, summarizing ONLY the focus areas]"
)

log = ctrate.log


# ----------------------------------------------------------------------------------------------------------------
# official code
# ----------------------------------------------------------------------------------------------------------------
def import_official():
    """Import the official modules exactly as eval/InferenceEngine/models/custom.py does (package root on sys.path,
    `custom_model.medevalkit_adapter_qwen3_vl`), with the repo root as CWD like the official launch scripts."""
    os.chdir(REPO)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import custom_model.medevalkit_adapter_qwen3_vl as adapter_mod
    import custom_model.multi_enc_utils as multi_enc_utils
    import custom_model.loader as loader
    import custom_model.openclip_encoder as openclip_encoder
    from custom_model.medical_image_preprocessing import sample_slices_from_volume_to_pil_fast
    from eval.InferenceEngine.models.utils import read_nifti, nifti_resize
    return SimpleNamespace(
        adapter_mod=adapter_mod, MedEvalKitAdapter=adapter_mod.MedEvalKitAdapter,
        ct_preprocessing=adapter_mod._ct_preprocessing_flexible, multi_enc_utils=multi_enc_utils, loader=loader,
        openclip_encoder=openclip_encoder, sample_slices=sample_slices_from_volume_to_pil_fast,
        read_nifti=read_nifti, nifti_resize=nifti_resize)


def check_clone():
    """The official clone must be the pinned commit with unmodified tracked files."""
    try:
        head = subprocess.run(["git", "-C", str(REPO), "-c", "safe.directory=*", "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "-c", "safe.directory=*", "status", "--porcelain",
                                "--untracked-files=no"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception as e:  # noqa: BLE001
        log(f"WARNING: could not check the official clone with git ({e})")
        return
    if head != REPO_COMMIT:
        raise SystemExit(f"official clone {REPO} is at {head}, expected {REPO_COMMIT}; run setup_env.sh")
    if dirty:
        raise SystemExit(f"official clone {REPO} has modified tracked files:\n{dirty}")


def official_fallback_prompt():
    """Evaluate `final_prompt_instruction` of evaluator_3d.py::_prepare_report_generation_prompt from the official
    source (the module itself imports `openai`, so it is parsed, not imported) with the official fallback values
    indication_part = "General radiological evaluation." / focus_part = "General evaluation of all visible
    structures." (the values the official code uses when no clinical context could be extracted)."""
    src = EVALUATOR_3D.read_text()
    fn = next(n for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.FunctionDef) and n.name == "_prepare_report_generation_prompt")

    def assigns(node, name):
        return [a for a in ast.walk(node) if isinstance(a, ast.Assign) and len(a.targets) == 1
                and isinstance(a.targets[0], ast.Name) and a.targets[0].id == name]

    indication = next(a.value.value for a in assigns(fn, "indication_part") if isinstance(a.value, ast.Constant))
    handlers = [h for h in ast.walk(fn) if isinstance(h, ast.ExceptHandler)]
    focus = next(a.value.value for h in handlers for a in assigns(h, "focus_part") if isinstance(a.value, ast.Constant))
    expr = assigns(fn, "final_prompt_instruction")[0].value
    prompt = eval(compile(ast.Expression(expr), str(EVALUATOR_3D), "eval"),  # noqa: S307 - pinned official source
                  {"__builtins__": {}}, {"indication_part": indication, "focus_part": focus})
    if prompt != EXPECTED_FALLBACK_PROMPT:
        raise RuntimeError("official report prompt differs from the expected copy; check evaluator_3d.py")
    return prompt


def ctrate_questions():
    """VolumeName -> the CT-RATE report-generation question the official eval data assigns to that volume."""
    out = {}
    with open(EVAL_JSONL) as f:
        for line in f:
            if '"report_generation"' not in line or '"ct_rate_vqa"' not in line:
                continue
            r = json.loads(line)
            if r.get("source") == "ct_rate_vqa" and r.get("eval_method") == "report_generation":
                out[os.path.basename(r["ct_path"][0])] = r["question"]
    return out


class Prompts:
    def __init__(self, mode):
        self.mode = mode
        if mode == "official_fallback":
            self.fixed = official_fallback_prompt()
        else:
            self.fixed, self.questions = None, ctrate_questions()

    def __call__(self, volume_name):
        return self.fixed if self.fixed is not None else self.questions[volume_name]


def clinfusion_preproc_config():
    """merlin_* settings from the checkpoint's preprocessor_config.json (what the adapter puts on the processor)."""
    for d in (MODELS / "ClinFusion-8B", HF_SMALL / "ClinFusion-8B"):
        p = d / "preprocessor_config.json"
        if p.exists():
            return json.loads(p.read_text()), p
    raise SystemExit("ClinFusion-8B preprocessor_config.json not found (run `bash run.sh prepare`)")


def nifti_resize_changes(shape, min_size=NIFTI_MIN_SIZE, max_size=NIFTI_MAX_SIZE):
    """Same arithmetic as eval/InferenceEngine/models/utils.py::nifti_resize: True iff it would resample.
    (Calling it unconditionally is equivalent but costs an extra float64 copy of the whole volume.)"""
    if len(shape) != 3:
        return True  # let the official function raise its own error
    w, h = shape[0], shape[1]
    tw, th = w, h
    if max_size is not None and max(tw, th) > max_size:
        s = max_size / max(tw, th)
        tw, th = int(tw * s), int(th * s)
    if min_size is not None and min(tw, th) < min_size:
        s = min_size / min(tw, th)
        tw, th = int(tw * s), int(th * s)
    return (tw, th) != (w, h)


class Preprocessor:
    """CPU part of the official pipeline for one volume (RolloutDataset.__getitem__ + _process_nifti_object)."""

    def __init__(self, off, target_size):
        self.off, self.target_size = off, tuple(target_size)

    def __call__(self, volume_name):
        import numpy as np
        t0 = time.time()
        path = ctrate.volume_path(volume_name)
        img = self.off.read_nifti(str(path))                  # official: nib.load (lazy, header only)
        resized = nifti_resize_changes(img.shape)
        if resized:                                           # never on CT-RATE (in-plane 512/1024)
            img = self.off.nifti_resize(img, NIFTI_MIN_SIZE, NIFTI_MAX_SIZE)
        # Volumes on disk are already HU (CT-RATE valid_fixed); no rescale is applied anywhere (sanctioned deviation
        # is moot here: the official pipeline does not read validation_metadata.csv either).
        arr = img.get_fdata(dtype=np.float32)                 # cached by nibabel; _ct_preprocessing_flexible reuses it
        if not ctrate.hu_sanity(arr[:, :, ::4]):
            raise ValueError(f"{volume_name}: volume does not look HU-calibrated (central 5th pct >= -500)")
        hu = (float(arr.min()), float(arr.max()))
        t1 = time.time()
        vol = self.off.ct_preprocessing(img, target_size=self.target_size)   # == MedEvalKitAdapter._process_nifti_object
        img.uncache()
        del arr
        img._clinfusion_volume = vol                          # consumed by the patched _process_nifti_object
        meta = {"shape": [int(s) for s in img.shape], "zooms": [round(float(z), 5) for z in img.header.get_zooms()],
                "hu_min_max": hu, "nifti_resized": resized, "read_s": round(t1 - t0, 2),
                "preprocess_s": round(time.time() - t0, 2)}
        return img, vol, meta


def patch_prefetched_volumes(adapter):
    """MedEvalKitAdapter._pre_sample_slices_from_volume calls self._process_nifti_object(nifti, processor), which is
    `_ct_preprocessing_flexible(nifti, target_size=(depth, size, size))`. The prefetch thread already ran exactly that
    call; return its result instead of recomputing (falls back to the official method otherwise)."""
    official = adapter._process_nifti_object

    def _process_nifti_object(nifti_object, processor):
        vol = getattr(nifti_object, "_clinfusion_volume", None)
        return vol if vol is not None else official(nifti_object, processor)

    adapter._process_nifti_object = _process_nifti_object


def tensor_stats(t):
    kind = type(t).__name__
    t = t.as_tensor() if hasattr(t, "as_tensor") else t      # MONAI MetaTensor -> plain view
    tf = t.float()
    return {"type": kind, "shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""),
            "min": round(float(tf.min()), 5), "max": round(float(tf.max()), 5), "mean": round(float(tf.mean()), 5),
            "std": round(float(tf.std()), 5)}


# ----------------------------------------------------------------------------------------------------------------
# dry run (no weights, no GPU)
# ----------------------------------------------------------------------------------------------------------------
def dry_run(args, vols):
    import numpy as np
    import torch
    off = import_official()
    cfg, cfg_path = clinfusion_preproc_config()
    target = (cfg["merlin_volume_depth"], cfg["merlin_image_size"], cfg["merlin_image_size"])
    n_slices = cfg["merlin_sample_images"]
    log(f"DRY RUN on {len(vols)} volume(s); target {target}, {n_slices} anchor slices ({cfg_path})")
    pre = Preprocessor(off, target)
    tmp = Path(os.environ.get("TMPDIR", WORK / "tmp" / ARM)) / "dryrun"
    tmp.mkdir(parents=True, exist_ok=True)
    proc_stub = SimpleNamespace(image_processor=SimpleNamespace(
        merlin_volume_depth=target[0], merlin_image_size=target[1], merlin_sample_images=n_slices,
        CT_volume_cache=str(tmp / "no_b2nd_cache")))
    stub = off.MedEvalKitAdapter.__new__(off.MedEvalKitAdapter)   # official methods, no weights
    results = []
    for v in vols:
        img, vol, meta = pre(v)
        slices = off.sample_slices(vol, num_slices=n_slices, random=False)   # what MedEvalKitAdapter.generate does
        st = tensor_stats(vol)
        log(f"{v}: nifti {meta['shape']} zooms {meta['zooms']} HU [{meta['hu_min_max'][0]:.0f}, "
            f"{meta['hu_min_max'][1]:.0f}] read {meta['read_s']}s total {meta['preprocess_s']}s")
        log(f"   pe_3d volume {st}")
        log("   anchor slices " + ", ".join(f"{s.mode}{s.size} mean {np.asarray(s).mean():.1f}" for s in slices))
        # (a) the full official chain, as RolloutDataset + MedEvalKitAdapter.generate run it
        t = time.time()
        img2 = off.read_nifti(str(ctrate.volume_path(v)))
        img2r = off.nifti_resize(img2, NIFTI_MIN_SIZE, NIFTI_MAX_SIZE)
        vols_off, imgs_off = stub._pre_sample_slices_from_volume([img2r], proc_stub)
        eq_vol = torch.equal(vol.as_tensor(), vols_off[0].as_tensor())
        eq_type = type(vol) is type(vols_off[0])
        eq_slices = all(a.tobytes() == b.tobytes() and a.mode == b.mode and a.size == b.size
                        for a, b in zip(slices, imgs_off)) and len(slices) == len(imgs_off)
        log(f"   official chain (read_nifti -> nifti_resize -> _pre_sample_slices_from_volume): nifti_resize no-op "
            f"{img2r is img2}; volume bit-identical {eq_vol} (type {type(vols_off[0]).__name__} same {eq_type}); "
            f"slices identical {eq_slices} [{time.time() - t:.1f}s]")
        # (b) informational: the adapter's file-path branch (_cache_and_load_nii_gz -> LoadImaged), unused by the rollout
        t = time.time()
        v_path = stub._cache_and_load_nii_gz(str(ctrate.volume_path(v)), proc_stub)
        d = (v_path.as_tensor() - vol.as_tensor()).abs()
        log(f"   file-path branch (LoadImaged) vs in-memory branch: max|diff| {float(d.max()):.3g}, "
            f"mean|diff| {float(d.mean()):.3g} [{time.time() - t:.1f}s]")
        if args.save_slices:
            for i, s in enumerate(slices):
                s.save(tmp / f"{v[:-7]}_slice{i}.png")
            np.save(tmp / f"{v[:-7]}_pe3d.npy", vol.as_tensor().numpy())
            log(f"   saved slices + volume to {tmp}")
        results.append(dict(volume=v, meta=meta, stats=st, eq_vol=eq_vol, eq_slices=eq_slices,
                            nifti_resize_noop=img2r is img2, path_branch_maxdiff=float(d.max())))
        if v == vols[0]:
            first = (v, img, vol)
    ok = all(r["eq_vol"] and r["eq_slices"] and r["nifti_resize_noop"] for r in results)
    log(f"official-chain equality on {len(results)} volume(s): {'PASS' if ok else 'FAIL'}")
    if not args.skip_processor_check:
        processor_check(args, off, cfg, first)
    if not args.skip_model_check:
        model_check(off)
    return 0 if ok else 1


def build_processor(off, qwen_dir, dinov2_dir, convnext_dir, clinfusion_dir):
    """Step 4 of MedEvalKitAdapter.__init__, verbatim, with explicit directories (dry run only; the real run uses the
    adapter itself). Without the ConvNeXt weights the open_clip transform is built with pretrained=None (identical
    transform: open_clip has no pretrained cfg for a checkpoint file path either)."""
    import open_clip
    from transformers import AutoProcessor
    am = off.adapter_mod
    cv = am.get_config_values(str(clinfusion_dir), [
        "vision_config.fusion_type", "vision_config.vision_model_config",
        "vision_config.vision_model_config.convnext.model_cfg.vision_cfg.image_size"])
    types = [t for t in cv["vision_config.vision_model_config"].keys() if t != "original_enc"]
    paths = {"dinov2": str(dinov2_dir), "convnext": str(convnext_dir), "pe_3d": ""}
    model_args = am.DummyArgs(
        new_encoder_type=types[0], new_encoder_path=paths[types[0]],
        new_encoder_2_type=None if len(types) <= 1 else types[1],
        new_encoder_2_path=None if len(types) <= 1 else paths[types[1]],
        new_encoder_3_type=None if len(types) <= 2 else types[2],
        new_encoder_3_path=None if len(types) <= 2 else paths[types[2]],
        compute_dtype="auto", multi_enc_fusion_type=cv["vision_config.fusion_type"],
        convnext_image_size=cv["vision_config.vision_model_config.convnext.model_cfg.vision_cfg.image_size"])
    model_args.update(am.get_config_values(os.path.join(clinfusion_dir, "preprocessor_config.json"), ["merlin_patch_size"]))
    init_kwargs = {'trust_remote_code': False, 'cache_dir': None, 'revision': 'main', 'token': None}
    processor = AutoProcessor.from_pretrained(str(qwen_dir), **init_kwargs)
    extra = am.get_config_values(os.path.join(clinfusion_dir, "preprocessor_config.json"),
                                 ["merlin_patch_size", "merlin_image_size", "merlin_num_channels",
                                  "merlin_volume_depth", "merlin_sample_images"])
    extra["CT_volume_cache"] = "cache/3d_volume"
    model_args.update(extra)
    real = open_clip.create_model_and_transforms
    no_weights = not (Path(convnext_dir) / "open_clip_pytorch_model.bin").exists()

    def cmt(*a, **kw):
        if no_weights:
            kw["pretrained"] = None
        return real(*a, **kw)

    open_clip.create_model_and_transforms = cmt
    try:
        new_processors, new_processor_kwargs = off.multi_enc_utils.load_new_processors(model_args, init_kwargs)
    finally:
        open_clip.create_model_and_transforms = real
    processor.image_processor = off.adapter_mod.ImageMultiProcessor(processor.image_processor, **new_processors,
                                                                    **new_processor_kwargs)
    processor.tokenizer.padding_side = 'left'
    processor.tokenizer.pad_token = processor.tokenizer.eos_token
    return processor, model_args, types, no_weights


class CaptureLLM:
    """Stands in for adapter.llm in the dry run: records what MedEvalKitAdapter.generate feeds to llm.generate."""

    def __init__(self, eos):
        self.eos, self.calls = eos, []

    def generate(self, **kw):
        import torch
        self.calls.append(kw)
        ids = kw["input_ids"]
        return torch.cat([ids, torch.full((ids.shape[0], 1), self.eos, dtype=ids.dtype)], 1)


def processor_check(args, off, cfg, first):
    import torch
    v, img, vol = first
    have_weights = (MODELS / "Qwen3-VL-8B-Instruct" / "tokenizer.json").exists()
    root = MODELS if have_weights else HF_SMALL
    dirs = dict(qwen_dir=root / "Qwen3-VL-8B-Instruct", dinov2_dir=root / "dinov2-large",
                convnext_dir=root / "CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup",
                clinfusion_dir=root / "ClinFusion-8B")
    log(f"PROCESSOR / PROMPT check from {root}")
    processor, model_args, types, no_w = build_processor(off, **dirs)
    ip = processor.image_processor
    log(f"   encoders {types}; fusion {model_args.multi_enc_fusion_type}; merlin depth/size/slices "
        f"{ip.merlin_volume_depth}/{ip.merlin_image_size}/{ip.merlin_sample_images}; CT_volume_cache {ip.CT_volume_cache}")
    for i in (1, 2, 3):   # order follows config.json's vision_model_config keys (convnext, dinov2, pe_3d)
        p, kind = getattr(ip, f"new_processor_{i}"), getattr(ip, f"new_processor_{i}_type")
        if kind == "dinov2":
            desc = (f"{type(p).__name__} resize {p.size} crop {p.crop_size} resample {p.resample} "
                    f"mean {p.image_mean} std {p.image_std}")
        elif kind == "convnext":
            desc = (" | ".join(repr(t).replace("\n", " ") for t in p.transforms)
                    + (" [built with pretrained=None: no weights in the sandbox]" if no_w else ""))
        else:
            desc = repr(p)
        log(f"   new_processor_{i} ({kind}): {desc}")
    for i in (1, 2):
        exp = json.loads((dirs["clinfusion_dir"] / f"new_processor_{i}" / "preprocessor_config.json").read_text())
        log(f"   checkpoint's saved new_processor_{i} config (not read by the adapter): {exp}")
    prompts = Prompts(args.prompt)
    prompt = prompts(v)
    stub = off.MedEvalKitAdapter.__new__(off.MedEvalKitAdapter)
    stub.device = "cpu"
    stub.temperature = OFFICIAL_GENERATION_CONFIG["temperature"]
    stub.top_p = OFFICIAL_GENERATION_CONFIG["top_p"]
    stub.repetition_penalty = OFFICIAL_GENERATION_CONFIG.get("repetition_penalty", 1.0)
    stub.max_new_tokens = args.max_new_tokens
    stub.processor = processor
    stub.eos_token_id = processor.tokenizer.eos_token_id
    stub.llm = CaptureLLM(stub.eos_token_id)
    patch_prefetched_volumes(stub)
    img._clinfusion_volume = vol
    out = stub.generate([{"messages": {"prompt": prompt, "nifti": [img]}}])   # OFFICIAL generate()
    kw = stub.llm.calls[-1]
    ids = kw["input_ids"][0]
    log("   official generate() -> llm.generate kwargs: " + ", ".join(
        f"{k}={tuple(t.shape)}:{str(t.dtype).replace('torch.', '')}" if hasattr(t, "shape") else f"{k}={t}"
        for k, t in kw.items()))
    for k in ("pixel_values", "pixel_values_dinov2", "pixel_values_convnext", "pixel_values_pe_3d"):
        log(f"     {k}: {tensor_stats(kw[k])}")
    pe = kw["pixel_values_pe_3d"]
    pe = pe.as_tensor() if hasattr(pe, "as_tensor") else pe
    log(f"     pixel_values_pe_3d == prefetched volume: {torch.equal(pe[0], vol.as_tensor())}; "
        f"image_grid_thw {kw['image_grid_thw'].tolist()}")
    n_img = int((ids == processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum())
    text = processor.tokenizer.decode(ids, skip_special_tokens=False)
    text = text.replace("<|image_pad|>" * (n_img // 4), "<|image_pad|>x%d" % (n_img // 4))
    log(f"   input tokens {len(ids)} ({n_img} image tokens = 4 slices x {n_img // 4}); decoded output stub {out!r}")
    print("------- RENDERED PROMPT (chat template, image pads collapsed) -------\n" + text +
          "\n---------------------------------------------------------------------", flush=True)
    gen = json.loads((dirs["qwen_dir"] / "generation_config.json").read_text())
    eff = effective_decoding(args, gen, stub.eos_token_id)
    log(f"   base generation_config.json (Qwen3-VL-8B-Instruct, used by the adapter's llm): {gen}")
    log(f"   effective decoding [{args.decoding}]: {eff}")


def effective_decoding(args, gen_cfg, eos):
    """What HF generate() ends up using: adapter gen_kwargs (repetition_penalty, max_new_tokens, eos_token_id;
    do_sample/temperature/top_p only when temperature > 0) on top of the model's generation_config."""
    if args.decoding == "greedy":
        return {"do_sample": False, "max_new_tokens": args.max_new_tokens, "repetition_penalty": 1.0,
                "eos_token_id": eos}
    return {"do_sample": gen_cfg.get("do_sample", False), "temperature": gen_cfg.get("temperature"),
            "top_p": gen_cfg.get("top_p"), "top_k": gen_cfg.get("top_k"), "repetition_penalty": 1.0,
            "max_new_tokens": args.max_new_tokens, "eos_token_id": eos, "seed": f"{args.seed} (reset per volume)"}


def model_check(off):
    """Run the official model-construction path (from_qwen_model -> add_new_enc_to_model -> set_model) on the meta
    device from config files only, then compare the resulting state_dict with the ClinFusion checkpoint (key names
    from model.safetensors.index.json, shapes/dtypes from the shard headers fetched by HTTP range requests)."""
    import torch
    from transformers import AutoConfig, AutoModel
    log("MODEL-CONSTRUCTION check (meta device, no weights)")
    root = MODELS if (MODELS / "Qwen3-VL-8B-Instruct" / "config.json").exists() else HF_SMALL
    am, loader, oc = off.adapter_mod, off.loader, off.openclip_encoder
    cdir = root / "ClinFusion-8B"
    cv = am.get_config_values(str(cdir), ["vision_config.fusion_type", "vision_config.vision_model_config",
                                          "vision_config.vision_model_config.convnext.model_cfg.vision_cfg.image_size"])
    types = [t for t in cv["vision_config.vision_model_config"].keys() if t != "original_enc"]
    paths = {"dinov2": str(root / "dinov2-large"),
             "convnext": str(root / "CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup"), "pe_3d": ""}
    model_args = am.DummyArgs(
        new_encoder_type=types[0], new_encoder_path=paths[types[0]],
        new_encoder_2_type=types[1], new_encoder_2_path=paths[types[1]],
        new_encoder_3_type=types[2], new_encoder_3_path=paths[types[2]],
        compute_dtype="auto", multi_enc_fusion_type=cv["vision_config.fusion_type"],
        convnext_image_size=cv["vision_config.vision_model_config.convnext.model_cfg.vision_cfg.image_size"])
    model_args.update(am.get_config_values(str(cdir / "preprocessor_config.json"), ["merlin_patch_size"]))
    qcfg = AutoConfig.from_pretrained(str(root / "Qwen3-VL-8B-Instruct"))
    real_lc = oc.load_checkpoint
    had_own = "from_pretrained" in loader.AutoModel.__dict__
    real_am_fp = loader.AutoModel.__dict__.get("from_pretrained")
    loader.AutoModel.from_pretrained = lambda p, **kw: AutoModel.from_config(AutoConfig.from_pretrained(p))
    oc.load_checkpoint = lambda model, path, strict=True: []   # (no weights here; the real run loads them)
    # PE-3D's Rope3D hardcodes device "cuda" for its rotary tables (plain tensors, not parameters); no GPU here -> meta.
    import custom_model.medical_vit.rope as rope
    real_rope_init = rope.Rope3D.init_tensors

    def rope_init_meta(self):
        self.device = "meta"
        return real_rope_init(self)

    rope.Rope3D.init_tensors = rope_init_meta
    t = time.time()
    try:
        with torch.device("meta"):
            llm = am.MultiEnc_Qwen3VLForConditionalGeneration(qcfg).to(torch.bfloat16)
            vl_model = am.MultiEnc_Qwen3VLModel.from_qwen_model(llm.model)
            vl_model = loader.add_new_enc_to_model(vl_model, model_args)
            llm.set_model(vl_model)
    finally:
        oc.load_checkpoint = real_lc
        rope.Rope3D.init_tensors = real_rope_init
        if had_own:
            loader.AutoModel.from_pretrained = real_am_fp
        else:
            del loader.AutoModel.from_pretrained
    sd = llm.state_dict()
    index = json.loads((cdir / "model.safetensors.index.json").read_text())["weight_map"]
    missing = sorted(set(sd) - set(index))
    unexpected = sorted(set(index) - set(sd))
    log(f"   built {type(llm).__name__} on meta in {time.time() - t:.0f}s: {len(sd)} state_dict entries, "
        f"{sum(p.numel() for p in llm.parameters()) / 1e9:.3f} B params; visual = {type(llm.model.visual).__name__}")
    log(f"   vs checkpoint index ({len(index)} tensors): missing in ckpt {len(missing)} {missing[:8]}; "
        f"unexpected in ckpt {len(unexpected)} {unexpected[:8]}")
    hdr_dir = HF_SMALL / "ClinFusion-8B" / "_safetensors_headers"
    if hdr_dir.exists():
        hdr = {}
        for p in sorted(hdr_dir.glob("*.header.json")):
            h = json.loads(p.read_text())
            h.pop("__metadata__", None)
            hdr.update(h)
        bad = [(k, list(sd[k].shape), v["shape"]) for k, v in hdr.items() if k in sd and list(sd[k].shape) != v["shape"]]
        dt = {v["dtype"] for v in hdr.values()}
        log(f"   shapes vs shard headers: {len(hdr)} compared, {len(bad)} mismatches {bad[:5]}; checkpoint dtypes {dt}; "
            f"model param dtypes {sorted({str(p.dtype) for p in llm.parameters()})}")
    log(f"   attn_implementation in config: {llm.config._attn_implementation} (real run: flash_attention_2 as in the adapter)")


# ----------------------------------------------------------------------------------------------------------------
# real run
# ----------------------------------------------------------------------------------------------------------------
def require_weights():
    need = {"ClinFusion-8B": ["config.json", "preprocessor_config.json", "model.safetensors.index.json"],
            "Qwen3-VL-8B-Instruct": ["config.json", "generation_config.json", "tokenizer.json"],
            "dinov2-large": ["config.json", "model.safetensors"],
            "CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup": ["open_clip_config.json",
                                                                       "open_clip_pytorch_model.bin"]}
    missing = [f"{d}/{f}" for d, fs in need.items() for f in fs if not (MODELS / d / f).exists()]
    if missing or not PREPARE_MARKER.exists():
        raise SystemExit(f"weights not prepared (missing: {missing[:4]}{'...' if len(missing) > 4 else ''}"
                         f"{'' if PREPARE_MARKER.exists() else '; no ' + PREPARE_MARKER.name}). "
                         f"Run: bash {ARM_DIR}/run.sh prepare")


def choose_attn(requested):
    import torch
    if requested != "auto":
        return requested, "requested"
    try:
        from transformers.utils import is_flash_attn_2_available
        cap = torch.cuda.get_device_capability(0)
        if is_flash_attn_2_available() and cap[0] >= 8:
            import flash_attn_2_cuda  # noqa: F401
            return "flash_attention_2", f"official (sm_{cap[0]}{cap[1]})"
        return "sdpa", f"flash-attn unusable (available={is_flash_attn_2_available()}, sm_{cap[0]}{cap[1]})"
    except Exception as e:  # noqa: BLE001
        return "sdpa", f"flash-attn import failed: {type(e).__name__}: {e}"


def load_model(args, off):
    import numpy as np
    import random
    import torch
    attn, why = choose_attn(args.attn)
    if attn != "flash_attention_2":
        log(f"WARNING: attention = {attn} ({why}); the official adapter uses flash_attention_2")
        cls = off.adapter_mod.MultiEnc_Qwen3VLForConditionalGeneration
        real = cls.from_pretrained.__func__

        def from_pretrained(c, *a, **kw):
            kw["attn_implementation"] = attn
            return real(c, *a, **kw)

        cls.from_pretrained = classmethod(from_pretrained)
    else:
        log(f"attention = flash_attention_2 ({why})")
    # RolloutWorker.__init__ (eval/InferenceEngine/rollout.py:166-171): seed = generation_config.seed + worker_id(0)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    gen_cfg = dict(OFFICIAL_GENERATION_CONFIG, max_new_tokens=args.max_new_tokens, seed=args.seed)
    t = time.time()
    adapter = off.MedEvalKitAdapter(model_path=CLINFUSION_DIR, model_config=dict(OFFICIAL_MODEL_CONFIG),
                                    generation_config=gen_cfg)
    log(f"model loaded in {time.time() - t:.0f}s; GPU mem allocated {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    llm = adapter.llm
    gc = llm.generation_config
    log(f"llm dtype {llm.dtype}, attn {llm.config._attn_implementation}, device {adapter.device}; "
        f"generation_config: do_sample={gc.do_sample} temperature={gc.temperature} top_p={gc.top_p} top_k={gc.top_k} "
        f"repetition_penalty={gc.repetition_penalty} eos={gc.eos_token_id}; adapter: temperature={adapter.temperature} "
        f"max_new_tokens={adapter.max_new_tokens} repetition_penalty={adapter.repetition_penalty} eos={adapter.eos_token_id}")
    if args.decoding == "greedy":
        gc.do_sample, gc.temperature, gc.top_p, gc.top_k = False, 1.0, 1.0, 50
        log("decoding = greedy (do_sample=False, as the official HF Space app.py does for temperature 0)")
    else:
        log(f"decoding = official adapter behaviour (generation_config.do_sample={gc.do_sample}: temperature "
            f"{gc.temperature}, top_p {gc.top_p}, top_k {gc.top_k}), torch seed {args.seed} reset before every volume")
    return adapter, attn


def run(args, vols):
    import torch
    import transformers
    out_dir = Path(args.out_dir) if args.out_dir else ctrate.results_dir(ARM)
    out_dir = out_dir if out_dir.is_absolute() else (Path.cwd() / out_dir)
    tag = ctrate.part_tag(args.shard, args.limit, args.volumes)
    done = ctrate.done_volumes(out_dir)
    todo = [v for v in vols if v not in done]
    log(f"{len(vols)} volumes selected, {len(vols) - len(todo)} already done, {len(todo)} to run -> "
        f"{out_dir}/parts/{tag}.csv")
    if not todo:
        return 0
    require_weights()           # all checks before anything is written
    check_clone()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available (run via `bash run.sh infer <gpu> ...`)")
    writer = ctrate.ReportWriter(out_dir, ARM, tag=tag)
    todo = writer.todo(vols)
    off = import_official()
    prompts = Prompts(args.prompt)
    missing_q = [v for v in todo if args.prompt == "ctrate_question" and v not in prompts.questions]
    if missing_q:
        raise SystemExit(f"no official question for {missing_q[:3]}")
    adapter, attn = load_model(args, off)
    ip = adapter.processor.image_processor
    target = (ip.merlin_volume_depth, ip.merlin_image_size, ip.merlin_image_size)
    assert target == (32, 256, 256) and ip.merlin_sample_images == 4, (target, ip.merlin_sample_images)
    patch_prefetched_volumes(adapter)
    gen_stats = {}
    real_generate = adapter.llm.generate

    def generate_and_count(*a, **kw):  # observation only: token counts for the raw log
        out = real_generate(*a, **kw)
        n_in = kw["input_ids"].shape[1]
        new = out[0, n_in:]
        gen_stats.update(n_input_tokens=int(n_in), n_new_tokens=int(new.shape[0]),
                         stopped_by_eos=bool(new.numel() and int(new[-1]) == adapter.eos_token_id))
        return out

    adapter.llm.generate = generate_and_count
    run_cfg = {"arm": ARM, "official_commit": REPO_COMMIT, "prompt_mode": args.prompt,
               "prompt": prompts.fixed if prompts.fixed else "per-volume CT-RATE question (official eval jsonl)",
               "decoding": args.decoding, "effective_generation_config": adapter.llm.generation_config.to_dict(),
               "adapter_gen_kwargs": {"repetition_penalty": adapter.repetition_penalty,
                                      "max_new_tokens": adapter.max_new_tokens, "eos_token_id": adapter.eos_token_id},
               "seed": args.seed, "attn_implementation": attn, "target_size": target, "anchor_slices": 4,
               "prepare_marker": json.loads(PREPARE_MARKER.read_text()), "argv": sys.argv,
               "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out_dir / "parts" / f"{tag}.run_config.json").write_text(json.dumps(run_cfg, indent=1, default=str))

    pre = Preprocessor(off, target)
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prefetch")
    pending, it = deque(), iter(todo)

    def submit_next():
        v = next(it, None)
        if v is not None:
            pending.append((v, pool.submit(pre, v)))

    for _ in range(max(1, args.prefetch)):
        submit_next()
    n_ok = n_fail = consecutive = 0
    t_start, failed = time.time(), []
    while pending:
        v, fut = pending.popleft()
        submit_next()
        t0 = time.time()
        try:
            img, vol, meta = fut.result()
            t_wait = time.time() - t0
            # per-volume reset: results independent of order/shard/resume. CLINFUSION_SEED_PER_VOLUME=1 (2026-10-12 audit):
            # seed + crc32(VolumeName), so volumes do not all replay one random stream (247 shared reports before)
            transformers.set_seed((args.seed + (zlib.crc32(v.encode()) if os.environ.get("CLINFUSION_SEED_PER_VOLUME") else 0)) % 2**32)
            gen_stats.clear()
            t1 = time.time()
            raw = adapter.generate([{"messages": {"prompt": prompts(v), "nifti": [img]}}])[0]
            t_gen = time.time() - t1
            report = raw.split("</think>")[-1].strip()   # == official evaluator's parsed_answer (minus judge truncation)
            if not report:
                raise ValueError("empty generation")
            extra = {"question": prompts(v)} if args.prompt == "ctrate_question" else {}
            writer.write(v, report, raw=raw, seconds=round(time.time() - t0, 2), generate_seconds=round(t_gen, 2),
                         wait_preprocess_seconds=round(t_wait, 2), preprocess=meta, prompt_mode=args.prompt,
                         decoding=args.decoding, seed=args.seed, attn_implementation=attn, **extra, **gen_stats)
            n_ok += 1
            consecutive = 0
            n_new = gen_stats.get("n_new_tokens", 0)
            done = n_ok + n_fail
            eta = (time.time() - t_start) / done * (len(todo) - done) / 3600
            log(f"[{done}/{len(todo)}] {v}: {t_gen:.1f}s gen ({n_new} tok, {n_new / max(t_gen, 1e-6):.1f} tok/s, "
                f"eos={gen_stats.get('stopped_by_eos')}), waited {t_wait:.1f}s for preprocessing; ETA {eta:.1f} h")
            del img, vol
        except Exception as e:  # noqa: BLE001 - per-volume isolation
            n_fail += 1
            consecutive += 1
            failed.append(v)
            log(f"[{n_ok + n_fail}/{len(todo)}] FAILED {v}: {type(e).__name__}: {e}")
            traceback.print_exc()
            if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
            if consecutive >= 5:
                log("ABORT: 5 consecutive failures")
                for _, f in pending:
                    f.cancel()
                pool.shutdown(wait=False, cancel_futures=True)
                writer.close()
                return 3
    pool.shutdown(wait=True)
    writer.close()
    el = time.time() - t_start
    log(f"done: {n_ok} ok, {n_fail} failed in {el / 3600:.2f} h ({el / max(n_ok + n_fail, 1):.1f} s/volume)"
        + (f"; failed (re-run to retry): {failed[:10]}" if failed else ""))
    log(f"merge all parts with: bash {ARM_DIR}/run.sh merge {out_dir}")
    return 1 if n_fail else 0


def main():
    ap = ctrate.add_common_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    ap.add_argument("--prompt", choices=["official_fallback", "ctrate_question"], default="official_fallback",
                    help="official_fallback: official RoI-grounded report prompt with the official no-context "
                         "values (default); ctrate_question: the CT-RATE question the official eval jsonl assigns")
    ap.add_argument("--decoding", choices=["official", "greedy"], default="official",
                    help="official: the adapter's effective behaviour (temperature 0.0 in the yaml is not forwarded, "
                         "so Qwen3-VL-8B-Instruct's generation_config samples: T 0.7, top-p 0.8, top-k 20); "
                         "greedy: do_sample=False (HF Space app.py behaviour for temperature 0)")
    ap.add_argument("--max-new-tokens", type=int, default=OFFICIAL_GENERATION_CONFIG["max_new_tokens"])
    ap.add_argument("--seed", type=int, default=OFFICIAL_GENERATION_CONFIG["seed"])
    ap.add_argument("--attn", choices=["auto", "flash_attention_2", "sdpa"], default="auto",
                    help="auto: flash_attention_2 (official) when usable, else sdpa with a warning")
    ap.add_argument("--prefetch", type=int, default=2, help="volumes preprocessed ahead on CPU (1 worker thread)")
    ap.add_argument("--cpu-threads", type=int, default=16, help="torch intra-op threads (MONAI resampling)")
    ap.add_argument("--save-slices", action="store_true", help="dry run: save anchor slices (PNG) + volume (npy)")
    ap.add_argument("--skip-processor-check", action="store_true", help="dry run: skip processor/prompt check")
    ap.add_argument("--skip-model-check", action="store_true", help="dry run: skip meta-device model construction")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(args.cpu_threads)
    vols = ctrate.resolve_volumes(args)
    if args.dry_run:
        return dry_run(args, vols[: args.limit or 3] if not args.volumes else vols)
    return run(args, vols)


if __name__ == "__main__":
    sys.exit(main())
