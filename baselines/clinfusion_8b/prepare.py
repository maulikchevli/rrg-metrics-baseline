#!/usr/bin/env python
"""`bash run.sh prepare`: download + verify every checkpoint the official ClinFusion-8B adapter loads.

custom_model/medevalkit_adapter_qwen3_vl.py (MedEvalKitAdapter.__init__) reads four checkpoints through
paths relative to the repo root (official README, "Model Download": `--local-dir cache/models/...`):
  cache/models/Qwen3-VL-8B-Instruct      base LLM + processor/tokenizer/chat template + generation_config
  cache/models/dinov2-large              DINOv2 encoder + its image processor
  cache/models/CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup   OpenCLIP ConvNeXt + its transform
  cache/models/ClinFusion-8B             the fine-tuned checkpoint loaded on top (load_sharded_checkpoint)
We download into the user's HF cache ($HF_HOME, on /workspace) at pinned revisions and symlink the snapshot
directories into <clone>/cache/models/ (gitignored by the official repo), so the official code runs unchanged.

Idempotent and resumable: snapshot_download skips complete files and resumes partial ones; sha256 of every
LFS file is verified once and recorded in _work/hf_small/clinfusion_8b/prepare_ok.json (later runs re-check
sizes only, unless --rehash). Exits non-zero with an actionable message on any problem.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ARM = "clinfusion_8b"
ARM_DIR = Path(__file__).resolve().parent
BASE = ARM_DIR.parent
WORK = BASE / "_work"
REPO = WORK / "third_party" / ARM
MODELS = REPO / "cache" / "models"
MARKER = WORK / "hf_small" / ARM / "prepare_ok.json"
HF_ACCOUNT = "jawbra"

# revisions = HEAD of each repo on 2026-10-10 (Qwen/dinov2/laion unchanged since before the ClinFusion release,
# ClinFusion-8B unchanged since its 2026-07-28 upload); sizes in GB from the Hub API.
CHECKPOINTS = [
    dict(repo_id="Alibaba-DAMO-Academy/ClinFusion-8B", revision="884c6ad8c3a970080640daca72deb2d216482aa5",
         link="ClinFusion-8B", allow=None, approx_gb=24.2),
    dict(repo_id="Qwen/Qwen3-VL-8B-Instruct", revision="0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
         link="Qwen3-VL-8B-Instruct", allow=None, approx_gb=17.6),
    # AutoModel/AutoProcessor read config.json, preprocessor_config.json and model.safetensors (preferred over
    # the duplicate pytorch_model.bin, which is skipped).
    dict(repo_id="facebook/dinov2-large", revision="47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
         link="dinov2-large", allow=["config.json", "preprocessor_config.json", "model.safetensors"], approx_gb=1.2),
    # OpenCLIPVisionTower + load_new_processors read exactly these two files (open_clip_model.safetensors,
    # the tokenizer and tensorboard logs are not used).
    dict(repo_id="laion/CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup",
         revision="654d0f80ff73c58e7281a3ca7dc425589049e2e1",
         link="CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup",
         allow=["open_clip_config.json", "open_clip_pytorch_model.bin"], approx_gb=1.4),
]
# files the official code needs (checked after download, on top of the Hub file list)
REQUIRED = {
    "ClinFusion-8B": ["config.json", "preprocessor_config.json", "model.safetensors.index.json"],
    "Qwen3-VL-8B-Instruct": ["config.json", "generation_config.json", "preprocessor_config.json",
                             "chat_template.json", "tokenizer.json", "tokenizer_config.json",
                             "model.safetensors.index.json"],
    "dinov2-large": ["config.json", "preprocessor_config.json", "model.safetensors"],
    "CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup": ["open_clip_config.json", "open_clip_pytorch_model.bin"],
}


def log(msg):
    print(time.strftime("[prepare %H:%M:%S] ") + str(msg), flush=True)


def die(msg, code=1):
    print("\nPREPARE FAILED: " + msg, file=sys.stderr, flush=True)
    sys.exit(code)


def sha256_file(path, bufsize=16 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def wanted(name, allow):
    return allow is None or any(fnmatch.fnmatch(name, pat) for pat in allow)


def remote_files(api, ck):
    """Hub file list (name, size, lfs sha256) at the pinned revision; actionable error if not accessible."""
    from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError, HfHubHTTPError
    rid, rev = ck["repo_id"], ck["revision"]
    url = f"https://huggingface.co/{rid}"
    try:
        info = api.model_info(rid, revision=rev, files_metadata=True)
    except GatedRepoError:
        die(f"{rid} is gated and the token in $HF_HOME/token has no access. Accept the terms at {url} while "
            f"logged in as {HF_ACCOUNT}, then re-run `bash run.sh prepare`.")
    except RevisionNotFoundError:
        die(f"{rid}: pinned revision {rev} no longer exists on the Hub (repo rewritten?). Check {url}/commits "
            f"and update the revision in {Path(__file__).name} after reviewing what changed.")
    except RepositoryNotFoundError:
        die(f"{rid} not found or not accessible with the token in $HF_HOME/token (account {HF_ACCOUNT}). "
            f"Open {url} while logged in as {HF_ACCOUNT}; if it is gated/private, request access there, then re-run.")
    except HfHubHTTPError as e:
        die(f"{rid}: Hub request failed ({e}). If this is 401/403: log in as {HF_ACCOUNT} "
            f"(`huggingface-cli login`, token in $HF_HOME/token) and accept the terms at {url}. "
            f"If it is a network error, re-run (downloads resume).")
    except Exception as e:  # noqa: BLE001 - connection/proxy errors
        die(f"{rid}: could not reach the Hub ({type(e).__name__}: {e}). Check network/proxy "
            f"(SOCKS proxy vars must be unset for huggingface_hub; run.sh does this) and re-run.")
    if getattr(info, "gated", False):
        log(f"  note: {rid} is gated ({info.gated}); access with the current token is OK")
    files = {}
    for s in info.siblings or []:
        if not wanted(s.rfilename, ck["allow"]):
            continue
        lfs = getattr(s, "lfs", None)
        sha = None
        if lfs is not None:
            sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        files[s.rfilename] = (s.size, sha)
    if not files:
        die(f"{rid}@{rev}: no files matched {ck['allow']}")
    return files


def download(ck, retries=4):
    from huggingface_hub import snapshot_download
    for attempt in range(1, retries + 1):
        try:
            return Path(snapshot_download(ck["repo_id"], revision=ck["revision"], allow_patterns=ck["allow"],
                                          max_workers=8))
        except Exception as e:  # network hiccups: retry (snapshot_download resumes)
            if attempt == retries:
                die(f"download of {ck['repo_id']} failed after {retries} attempts: {type(e).__name__}: {e}. "
                    f"Re-run `bash run.sh prepare` to resume.")
            log(f"  attempt {attempt} failed ({type(e).__name__}: {e}); retrying in {30 * attempt}s")
            time.sleep(30 * attempt)


def link_into_repo(name, snap):
    MODELS.mkdir(parents=True, exist_ok=True)
    dst = MODELS / name
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and Path(os.readlink(dst)) == snap:
            return dst
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            die(f"{dst} exists and is a real directory; move it away (the runner expects a symlink to the HF snapshot)")
    dst.symlink_to(snap, target_is_directory=True)
    return dst


def check_clinfusion(ck_dir):
    """Every shard referenced by the index must be present and readable; merlin settings as expected."""
    from safetensors import safe_open
    index = json.loads((ck_dir / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    n = 0
    for sh in shards:
        with safe_open(str(ck_dir / sh), framework="pt") as f:
            n += len(list(f.keys()))
    if n != len(index["weight_map"]):
        die(f"ClinFusion-8B shards hold {n} tensors, index lists {len(index['weight_map'])}")
    log(f"ClinFusion-8B: {len(shards)} shards, {n} tensors readable")
    pre = json.loads((ck_dir / "preprocessor_config.json").read_text())
    got = (pre["merlin_volume_depth"], pre["merlin_image_size"], pre["merlin_sample_images"])
    if got != (32, 256, 4):
        die(f"unexpected ClinFusion-8B preprocessor_config merlin settings {got}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rehash", action="store_true", help="re-verify sha256 of every LFS file even if recorded")
    ap.add_argument("--skip-sha", action="store_true", help="size check only (faster; not recommended)")
    ap.add_argument("--check-access", action="store_true",
                    help="only query the Hub (access, gating, sizes) for every checkpoint; download nothing")
    args = ap.parse_args()

    if not (REPO / "custom_model" / "medevalkit_adapter_qwen3_vl.py").exists():
        die(f"official clone missing at {REPO}; run `bash setup_env.sh` first")
    from huggingface_hub import HfApi, constants
    hf_home = Path(constants.HF_HOME)
    log(f"HF_HOME={hf_home}  hub cache={constants.HF_HUB_CACHE}")
    api = HfApi()
    try:
        who = api.whoami().get("name")
        log(f"logged in as {who}")
    except Exception as e:  # noqa: BLE001 - public repos still work anonymously
        who = None
        log(f"warning: no valid HF token ({type(e).__name__}); public repos still download")

    marker = json.loads(MARKER.read_text()) if MARKER.exists() else {}
    need_gb = 0.0
    plans = []
    for ck in CHECKPOINTS:
        files = remote_files(api, ck)
        plans.append((ck, files))
        gb = sum(sz or 0 for sz, _ in files.values()) / 1e9
        need_gb += gb
        log(f"  access ok: {ck['repo_id']}@{ck['revision'][:10]}  {len(files)} files, {gb:.2f} GB")
    if args.check_access:
        log(f"CHECK-ACCESS OK ({need_gb:.1f} GB in total); nothing downloaded")
        return
    free_gb = shutil.disk_usage(constants.HF_HUB_CACHE if Path(constants.HF_HUB_CACHE).exists() else hf_home).free / 1e9
    log(f"total checkpoint size {need_gb:.1f} GB (already-cached files are skipped); free on HF cache fs {free_gb:.0f} GB")
    if free_gb < 5:
        die(f"only {free_gb:.0f} GB free on the HF cache filesystem; need up to {need_gb:.0f} GB")

    record = {"account": who, "checkpoints": {}}
    for ck, files in plans:
        name, rid, rev = ck["link"], ck["repo_id"], ck["revision"]
        log(f"{rid}@{rev[:10]} (~{ck['approx_gb']} GB, {len(files)} files) ...")
        snap = download(ck)
        problems = []
        for fn, (size, _) in files.items():
            p = snap / fn
            if not p.exists():
                problems.append(f"missing {fn}")
            elif size is not None and p.stat().st_size != size:
                problems.append(f"size mismatch {fn}: {p.stat().st_size} != {size}")
        for fn in REQUIRED[name]:
            if not (snap / fn).exists():
                problems.append(f"required file missing: {fn}")
        if problems:
            die(f"{rid}: " + "; ".join(problems) + ". Delete the broken blobs under "
                f"{constants.HF_HUB_CACHE}/models--{rid.replace('/', '--')} and re-run `bash run.sh prepare`.")
        prev = marker.get("checkpoints", {}).get(name, {})
        hashed = dict(prev.get("sha256_ok", {})) if prev.get("revision") == rev and not args.rehash else {}
        if not args.skip_sha:
            for fn, (size, sha) in sorted(files.items()):
                if sha is None or hashed.get(fn) == sha:
                    continue
                t = time.time()
                got = sha256_file(snap / fn)
                if got != sha:
                    die(f"{rid}/{fn}: sha256 {got} != Hub {sha}. Delete that blob and re-run `bash run.sh prepare`.")
                hashed[fn] = sha
                log(f"  sha256 ok {fn} ({(snap / fn).stat().st_size / 1e9:.2f} GB, {time.time() - t:.0f}s)")
        dst = link_into_repo(name, snap)
        log(f"  ok -> {dst} -> {snap}")
        record["checkpoints"][name] = {"repo_id": rid, "revision": rev, "snapshot": str(snap),
                                       "n_files": len(files), "sha256_ok": hashed}

    check_clinfusion(MODELS / "ClinFusion-8B")
    record["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    MARKER.parent.mkdir(parents=True, exist_ok=True)
    MARKER.write_text(json.dumps(record, indent=1))
    log(f"PREPARE OK -> {MARKER}")


if __name__ == "__main__":
    main()
