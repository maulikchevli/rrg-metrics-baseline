"""Shared helpers for the Astra runner: pinned artifacts, official-code import, checkpoint checks.

Official code: github.com/zh-Wang-Med/Astra @ 42061d5 (cloned by setup_env.sh into
_work/third_party/astra). Everything model-related is imported from its infer_one_ct.py.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
WORK = BASE / "_work"
ARM = "astra"
REPO_DIR = WORK / "third_party" / ARM
REPO_COMMIT = "42061d5fe7b7c92a465f123a13f218c194691175"
HF_SMALL = WORK / "hf_small" / ARM
QWEN_SMALL = HF_SMALL / "qwen2_5_vl_7b_instruct"      # config/tokenizer/processor files only
MANIFEST = HF_SMALL / "PREPARED.json"                  # written by prepare.py, read by infer.py

# ---- pinned artifacts (sizes / LFS sha256 from the Hub API, 2026-10-10) -------------------
ASTRA = dict(repo="zzzwzh/Astra_CTRG", rev="a28dd29e497b5ec2d5c7ab64a83930c27027e095",
             file="converted_weights.pth", size=16_085_715_648,
             sha256="99ca826452484ce639e1330abd80306e0c95738dc95ff857adb902783f27b707")
# Base model whose config / tokenizer / processor / generation_config infer_one_ct.py loads via
# from_pretrained(qwen_path). Its LLM weights are fully overwritten by ASTRA (checked).
QWEN = dict(repo="Qwen/Qwen2.5-VL-7B-Instruct", rev="cc594898137f460bfe9f0759e9844b3ce807cfb5")
# Merlin(ImageEmbedding=True) downloads + strictly loads this file at construction
# (Merlin-main/merlin/models/load.py:15-55); every tensor is then overwritten by ASTRA.
MERLIN = dict(repo="stanfordmimi/Merlin", rev="66dd07585de79e4d8d70d67806da88f3ccaa5a0c",
              file="i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt",
              size=1_084_889_630,
              sha256="e274ec09ba6cf86ab4e5b9923a346e1ef35b4150607896264941875975674ff6")
MERLIN_LOCAL_COPY = Path("/workspace/checkpoints/merlin") / MERLIN["file"]
MERLIN_OFFICIAL_DIR = REPO_DIR / "Merlin-main" / "merlin" / "models" / "checkpoints"
# RadGenome-ChestCT's preprocessed CT-RATE validation volumes = the CT-RATE inputs the Astra
# authors use (see PREPROCESSING.md, "input source").
RADGENOME = dict(repo="RadGenome/RadGenome-ChestCT", rev="9f7043ea46a5bfa1adc5f209be017fd085527b28",
                 repo_type="dataset")

# ---- official inference settings (infer_one_ct.py) ------------------------------------------
REGION = "chest"            # CT-RATE = chest CT -> CHEST_PROMPT + chest transform
MIN_NEW_TOKENS = 2          # infer_one_ct.py:520 (= sft/scripts/test.sh)
MAX_NEW_TOKENS = 600        # infer_one_ct.py:521 (= sft/scripts/test.sh)
DTYPE = "bfloat16"          # infer_one_ct.py:516-519
USE_LORA = False            # released checkpoint is LoRA-merged ("converted_weights", no lora_A/B keys)
ALIAS_KEYS = {"embed_tokens.weight"}   # AstraInference.embed_tokens is the same module as
                                       # language_model.model.embed_tokens (loaded via that key)


def radgenome_relpath(volume_name):
    """valid_787_d_1.nii.gz -> dataset/valid_preprocessed/valid_787/valid_787d/valid_787_d_1.nii.gz
    (folder naming of RadGenome's processed_code/preprocess_ctrate_valid.py:122)."""
    stem = volume_name[:-7] if volume_name.endswith(".nii.gz") else volume_name
    parts = stem.split("_")
    return f"dataset/valid_preprocessed/valid_{parts[1]}/valid_{parts[1]}{parts[2]}/{stem}.nii.gz"


def import_official():
    """The official infer_one_ct module from the pinned clone (never a copy)."""
    p = str(REPO_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)
    import infer_one_ct
    src = Path(infer_one_ct.__file__).resolve()
    if src.parent != REPO_DIR.resolve():
        raise RuntimeError(f"imported infer_one_ct from {src}, expected {REPO_DIR}")
    return infer_one_ct


def sha256_file(path, bufsize=16 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_manifest():
    if not MANIFEST.exists():
        return None
    return json.loads(MANIFEST.read_text())


def write_manifest(man):
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(man, indent=1, sort_keys=True))
    tmp.replace(MANIFEST)


def skeleton_state_shapes(qwen_dir=QWEN_SMALL, use_lora=USE_LORA):
    """{state_dict key: shape} of the official AstraInference, built without any weights.

    Mirrors AstraInference.__init__ (infer_one_ct.py:272-351): Merlin(ImageEmbedding=True) ->
    `visual_encoder.model.*`; Qwen2.5-VL with `visual` deleted -> `language_model.*`; the
    `embed_tokens` alias; optional PEFT LoRA wrap; PerceiverResampler(2048, 256, 8, 32);
    llama_proj Linear(2048, 3584); layer_norm LayerNorm(3584). The Qwen part lives on the meta
    device (no weights needed); Merlin's I3ResNet is built on CPU from a random ResNet-152.
    """
    import torch
    from torch import nn
    from accelerate import init_empty_weights
    from transformers import AutoConfig, Qwen2_5_VLForConditionalGeneration

    off = import_official()
    merlin_root = str(REPO_DIR / "Merlin-main")
    if merlin_root not in sys.path:
        sys.path.insert(0, merlin_root)
    from merlin.models.build import MerlinArchitecture

    class MerlinShell(nn.Module):           # merlin.models.load.Merlin minus the weight download
        def __init__(self):
            super().__init__()
            self.model = MerlinArchitecture(ImageEmbedding=True)

    class Skeleton(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual_encoder = MerlinShell()
            with init_empty_weights():
                self.language_model = Qwen2_5_VLForConditionalGeneration(AutoConfig.from_pretrained(str(qwen_dir)))
            if hasattr(self.language_model, "visual"):
                del self.language_model.visual
            self.embed_tokens = self.language_model.get_input_embeddings()
            if use_lora:   # identical LoraConfig to infer_one_ct.py:316-336
                from peft import LoraConfig, TaskType, get_peft_model
                cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, inference_mode=False, r=32, lora_alpha=64,
                                 lora_dropout=0.1, target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                                   "gate_proj", "up_proj", "down_proj"])
                self.language_model = get_peft_model(self.language_model, cfg)
            with init_empty_weights():
                self.perceiver = off.PerceiverResampler(dim=2048, dim_head=256, heads=8, num_latents=32)
                hidden = int(self.language_model.config.hidden_size)
                self.llama_proj = nn.Linear(2048, hidden)
                self.layer_norm = nn.LayerNorm(hidden)

    with torch.device("cpu"):
        m = Skeleton()
    return {k: tuple(v.shape) for k, v in m.state_dict().items()}


def checkpoint_state(path):
    """Memory-mapped state dict of the Astra checkpoint. weights_only=True refuses anything
    but tensors/containers in the pickle (safety gate before the official torch.load)."""
    import torch
    try:
        obj = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as e:          # mmap unsupported for this archive -> same tensors, read into RAM
        if "mmap" not in str(e).lower():
            raise
        obj = torch.load(str(path), map_location="cpu", weights_only=True)
    # same unwrapping as AstraInference.load_astra_checkpoint (infer_one_ct.py:359-376)
    if isinstance(obj, dict) and "model" in obj:
        obj = obj["model"]
    elif isinstance(obj, dict) and "state_dict" in obj:
        obj = obj["state_dict"]
    if obj and all(k.startswith("module.") for k in obj):
        obj = {k[len("module."):]: v for k, v in obj.items()}
    return obj


def compare_state(expected_shapes, actual_shapes, alias_keys=ALIAS_KEYS):
    """missing (expected but absent, minus aliases) / unexpected / shape mismatches."""
    missing = sorted(set(expected_shapes) - set(actual_shapes) - set(alias_keys))
    unexpected = sorted(set(actual_shapes) - set(expected_shapes))
    mismatched = sorted(k for k in set(expected_shapes) & set(actual_shapes)
                        if tuple(expected_shapes[k]) != tuple(actual_shapes[k]))
    return dict(missing=missing, unexpected=unexpected, mismatched=mismatched)


def retry(fn, what, tries=12, log=print):
    """Call fn() with backoff on transient Hub errors (429 rate limit, 5xx, connection)."""
    delay = 10.0
    for i in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - classify below
            status = getattr(getattr(e, "response", None), "status_code", None)
            name = type(e).__name__
            msg = str(e).lower()
            transient = status in (429, 500, 502, 503, 504) or name in (
                "ConnectionError", "ReadTimeout", "ConnectTimeout", "Timeout", "ChunkedEncodingError",
                "ProtocolError", "RemoteDisconnected", "IncompleteRead") or (
                status is None and "no space left" not in msg and any(t in msg for t in (
                    "timed out", "timeout", "connection reset", "connection aborted", "connection refused",
                    "temporarily unavailable", "too many requests")))
            if not transient or i == tries:
                raise
            wait = 300.0 if status == 429 else delay
            log(f"{what}: {name} (HTTP {status}); retry {i}/{tries - 1} in {wait:.0f}s")
            time.sleep(wait)
            delay = min(delay * 2, 300.0)


def env_report():
    import torch, transformers, monai, peft
    return dict(torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
                monai=monai.__version__, peft=peft.__version__, python=sys.version.split()[0],
                repo_commit=REPO_COMMIT, hf_home=os.environ.get("HF_HOME"))
