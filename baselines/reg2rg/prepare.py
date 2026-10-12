#!/usr/bin/env python
"""Reg2RG `prepare` (CPU only): download + verify everything infer.py needs, write manifest.json.

Idempotent and resumable: files already in the HF cache are not re-downloaded (partial downloads
resume), verified hashes are remembered, mask extraction is skipped once complete. Fails loudly.

  1. Trusure/Reg2RG (ungated, rev 6987b93): pytorch_model.bin 13.7 GB (self-contained: every Llama-2
     weight + LoRA + vision modules, bf16), RadFM_vit3d.pth 265 MB, RadFM_perceiver_fc.pth 167 MB.
     sha256 == the LFS oids. (RadBertClassifier.pth is evaluation-only: not downloaded.)
  2. meta-llama/Llama-2-7b-chat-hf (gated, rev f5db02db) config/tokenizer/generation_config only, ~2.4 MB.
     The official repo is tried first; if the account has no access, ungated mirrors are used and every
     file must be byte-identical to the official one (git blob sha1 / LFS sha256 below, read from the
     official repo's tree API, which exposes them even when gated). No base weights needed.
  3. RadGenome/RadGenome-ChestCT (ungated, rev 9f7043e): validation_region_report.csv 9.6 MB and
     valid_region_mask.tar.gz 2.17 GB -> the masks of the 1,564 eval volumes are extracted
     (~8 GB, official layout seg_<volume>/<region>.nii.gz).
  4. CPU check that the official model's state_dict == the checkpoint's tensor index (strict load),
     and a one-volume dry run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
WORK = BASE / "_work"
DATA_DIR = WORK / "data" / "reg2rg"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(HERE))
from common import ctrate  # noqa: E402

REG2RG_REPO, REG2RG_REV = "Trusure/Reg2RG", "6987b93b4d835e95dec3f2fef73e04368e7cd0c0"
REG2RG_FILES = {  # filename -> (size, LFS sha256)
    "pytorch_model.bin": (13715151289, "e531d8788d1600e1c00a26e6a3e608839b4dbc4a5e7a3182a9a094171f353fe2"),
    "RadFM_vit3d.pth": (264876195, "d3d231bc58b22e602c1abbc3e539e3e330ccccdf45e8086c21058c0853d5da1a"),
    "RadFM_perceiver_fc.pth": (166980851, "e27d96e68400afa1bb8a5827d72bac2269ba38bd87603eff8ac10be704207d5a"),
}
LLAMA_REPO, LLAMA_REV = "meta-llama/Llama-2-7b-chat-hf", "f5db02db724555f92da89c216ac04704f23d4590"
LLAMA_FILES = {  # filename -> ("blob", git blob sha1) | ("sha256", LFS sha256); official repo @ LLAMA_REV
    "config.json": ("blob", "54ca0443a890c461f0d7b05fa06ff7a3ed6e1edc"),
    "generation_config.json": ("blob", "e0cf7ed0d308d91b704d3652d4c2632144035cdd"),
    "tokenizer_config.json": ("blob", "a0024735c8dd7afe47fe72792b2c4edaff63bd3b"),
    "special_tokens_map.json": ("blob", "451134b2ddc2e78555d1e857518c54b4bdc2e87d"),
    "tokenizer.json": ("blob", "a6e931b92caff4c79c5c56282f1e89569a0ae558"),
    "tokenizer.model": ("sha256", "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347"),
}
LLAMA_MIRRORS = ["bienpr/Llama-2-7b-chat-hf", "W404NET/Llama-2-7b-chat-hf", "Pereki/llama-2-7b-chat-hf",
                 "sungjunhan/meta-llama-2-7b-chat-hf", "giovannidemuri/mycopy-llama-2-7b-chat-hf"]
RG_REPO, RG_REV = "RadGenome/RadGenome-ChestCT", "9f7043ea46a5bfa1adc5f209be017fd085527b28"
RG_CSV = ("dataset/radgenome_files/validation_region_report.csv", "blob", "90812f85172f60aad5f52aa4f8ab2a72ae9ebe43")
RG_MASK_TAR = ("dataset/valid_region_mask.tar.gz", 2165981473, "a3dfcf35d74c333f5cee44bf393610ed33e7270074f4fcd3bc86c2525c733be2")
REGIONS = ['abdomen', 'bone', 'breast', 'esophagus', 'heart', 'lung', 'mediastinum', 'pleura', 'thyroid',
           'trachea and bronchie']   # src/Dataset/radgenome_dataset_test.py:19-30


def log(msg):
    ctrate.log("[prepare] " + msg)


def die(msg):
    ctrate.log("[prepare] ERROR: " + msg)
    sys.exit(1)


def git_blob_sha1(path):
    b = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verified_sha256(path, expected):
    """sha256 check, remembered per (path, size, mtime) so re-runs do not re-hash 13.7 GB."""
    path = Path(path).resolve()
    st = path.stat()
    marker = DATA_DIR / "verified" / f"{expected}.json"
    key = {"path": str(path), "size": st.st_size, "mtime": st.st_mtime}
    if marker.exists() and json.loads(marker.read_text()) == key:
        return True
    t0 = time.time()
    got = sha256_file(path)
    if got != expected:
        return False
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(key))
    log(f"  sha256 OK {path.name} ({st.st_size / 1e9:.2f} GB, {time.time() - t0:.0f}s)")
    return True


def hf_download(repo_id, filename, revision, repo_type=None, retries=3):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError, EntryNotFoundError, RevisionNotFoundError
    last = None
    for k in range(retries):
        try:
            return hf_hub_download(repo_id, filename, revision=revision, repo_type=repo_type)
        except RevisionNotFoundError:
            # pinned commit gone (history rewrite): content is hash-verified by the caller anyway
            log(f"  {repo_id}@{revision} not found; using main (content is still hash-verified)")
            revision = None
            continue
        except GatedRepoError:
            raise
        except (RepositoryNotFoundError, EntryNotFoundError):
            raise
        except Exception as e:  # noqa: BLE001  (network hiccup: hf_hub_download resumes .incomplete files)
            last = e
            log(f"  download error ({type(e).__name__}: {str(e)[:200]}), retry {k + 1}/{retries} in {30 * (k + 1)}s")
            time.sleep(30 * (k + 1))
    raise last or RuntimeError(f"download of {repo_id}/{filename} failed")


def gated_hint(repo_id, repo_type=None):
    kind = "datasets/" if repo_type == "dataset" else ""
    return (f"{repo_id} is gated/not accessible for the HF account in $HF_HOME/token: accept the terms at "
            f"https://huggingface.co/{kind}{repo_id} while logged in as jawbra (or `huggingface-cli login` "
            f"with a token of an account that has access), then re-run `bash run.sh prepare`.")


def step_reg2rg():
    from huggingface_hub.utils import GatedRepoError
    out = {}
    for fname, (size, sha) in REG2RG_FILES.items():
        log(f"{REG2RG_REPO}/{fname} ({size / 1e9:.2f} GB)")
        try:
            p = hf_download(REG2RG_REPO, fname, REG2RG_REV)
        except GatedRepoError:
            die(gated_hint(REG2RG_REPO))
        if Path(p).stat().st_size != size:
            die(f"{p}: size {Path(p).stat().st_size} != {size}; delete it and re-run")
        if not verified_sha256(p, sha):
            die(f"{p}: sha256 mismatch (expected {sha}); delete it and re-run")
        out[fname] = str(Path(p).resolve())
    return out


def step_llama():
    """Official config/tokenizer/generation_config, byte-identical, into DATA_DIR/Llama-2-7b-chat-hf."""
    from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError, EntryNotFoundError
    dst = DATA_DIR / "Llama-2-7b-chat-hf"
    dst.mkdir(parents=True, exist_ok=True)

    def ok(path, kind, want):
        return (git_blob_sha1(path) if kind == "blob" else sha256_file(path)) == want

    todo = [f for f, (kind, want) in LLAMA_FILES.items() if not ((dst / f).exists() and ok(dst / f, kind, want))]
    sources, unusable = {}, set()
    for f in todo:
        kind, want = LLAMA_FILES[f]
        for repo, rev in [(LLAMA_REPO, LLAMA_REV)] + [(m, None) for m in LLAMA_MIRRORS]:
            if repo in unusable:
                continue
            try:
                p = hf_download(repo, f, rev, retries=2)
            except (GatedRepoError, RepositoryNotFoundError, EntryNotFoundError) as e:
                if repo == LLAMA_REPO:
                    log(f"  {LLAMA_REPO} not accessible to this account ({type(e).__name__}); "
                        f"using mirrors, each file must be byte-identical to the official one")
                unusable.add(repo)
                continue
            except Exception as e:  # noqa: BLE001
                log(f"  {repo}/{f}: {type(e).__name__}: {str(e)[:120]}")
                continue
            if ok(p, kind, want):
                shutil.copyfile(p, dst / f)
                sources[f] = repo
                break
            log(f"  {repo}/{f} differs from the official file; trying next source")
        else:
            die(f"no source with a byte-identical {f}. " + gated_hint(LLAMA_REPO))
    for f, (kind, want) in LLAMA_FILES.items():
        if not ok(dst / f, kind, want):
            die(f"{dst / f} failed verification")
    weights = [p.name for p in dst.iterdir() if p.suffix in (".bin", ".safetensors")]
    log(f"Llama-2-7b-chat-hf config/tokenizer files verified (sources: {sources or 'already present'}); "
        f"weights in dir: {weights or 'none (not needed: checkpoint is self-contained)'}")
    return str(dst)


def extract_masks(tar_p, want, mask_dir, tar_sha256):
    """Stream the tar once; keep only valid_region_mask/seg_<eval volume>/<region>.nii.gz members."""
    mask_dir = Path(mask_dir)
    part = mask_dir.parent / (mask_dir.name + ".partial")
    if part.exists():
        shutil.rmtree(part)
    part.mkdir(parents=True)
    log(f"extracting masks of {len(want)} eval volumes -> {mask_dir} (streaming, ~2-5 min)")
    t0, n_files, seen = time.time(), 0, set()
    allowed = {r + ".nii.gz" for r in REGIONS}
    with tarfile.open(tar_p, mode="r|gz") as tf:
        for m in tf:
            parts = m.name.split("/")
            # expected: valid_region_mask/seg_<stem>/<region>.nii.gz ; anything else is ignored
            if not m.isfile() or len(parts) != 3 or not parts[1].startswith("seg_") or parts[2] not in allowed:
                continue
            stem = parts[1][4:]
            if stem not in want:
                continue
            d = part / parts[1]
            d.mkdir(exist_ok=True)
            with tf.extractfile(m) as src, open(d / parts[2], "wb") as f:
                shutil.copyfileobj(src, f, 1 << 20)
            n_files += 1
            seen.add(stem)
    missing = sorted(want - seen)
    incomplete = sorted(s for s in seen if len(list((part / f"seg_{s}").iterdir())) != len(REGIONS))
    log(f"extracted {n_files} mask files for {len(seen)} volumes in {time.time() - t0:.0f}s; "
        f"volumes without masks: {len(missing)} {missing[:5]}; with <{len(REGIONS)} region files: "
        f"{len(incomplete)} {incomplete[:5]}")
    if mask_dir.exists():
        shutil.rmtree(mask_dir)
    part.rename(mask_dir)
    (mask_dir / ".complete.json").write_text(json.dumps(
        {"tar": str(tar_p), "tar_sha256": tar_sha256, "revision": RG_REV, "requested": sorted(want),
         "volumes": sorted(seen),
         "missing": missing, "incomplete": incomplete, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}))
    if missing:
        log(f"WARNING: {len(missing)} eval volumes have no RadGenome masks; Reg2RG cannot run on them")
    return seen, missing, incomplete


def step_radgenome(volumes, keep_tar=True):
    from huggingface_hub.utils import GatedRepoError
    log(f"{RG_REPO}/{RG_CSV[0]}")
    try:
        csv_p = hf_download(RG_REPO, RG_CSV[0], RG_REV, repo_type="dataset")
    except GatedRepoError:
        die(gated_hint(RG_REPO, "dataset"))
    if git_blob_sha1(csv_p) != RG_CSV[2]:
        die(f"{csv_p}: content differs from the pinned RadGenome revision")

    mask_dir = DATA_DIR / "valid_region_mask"
    done_marker = mask_dir / ".complete.json"
    want = {v[:-7] for v in volumes}
    if done_marker.exists():
        info = json.loads(done_marker.read_text())
        if info.get("tar_sha256") == RG_MASK_TAR[2] and want <= set(info.get("requested", [])):
            log(f"masks already extracted: {mask_dir} ({len(info['volumes'])} volumes, "
                f"{len(info.get('missing', []))} without masks)")
            return str(Path(csv_p).resolve()), str(mask_dir)
    name, size, sha = RG_MASK_TAR
    log(f"{RG_REPO}/{name} ({size / 1e9:.2f} GB)")
    try:
        tar_p = hf_download(RG_REPO, name, RG_REV, repo_type="dataset")
    except GatedRepoError:
        die(gated_hint(RG_REPO, "dataset"))
    if Path(tar_p).stat().st_size != size or not verified_sha256(tar_p, sha):
        die(f"{tar_p}: size/sha256 mismatch; delete it and re-run")

    extract_masks(tar_p, want, mask_dir, sha)
    if not keep_tar:
        os.remove(tar_p)
        log(f"removed {tar_p}")
    return str(Path(csv_p).resolve()), str(mask_dir)


def step_model_check(man):
    """Official model built on CPU (no weights loaded) vs the checkpoint's tensor index (zip pickle only)."""
    from ckpt_index import tensor_index
    from infer import build_model
    log("CPU check: official Reg2RG state_dict vs checkpoint keys/shapes (~1-3 min, ~30 GB RAM)")
    with open(man["ckpt"], "rb") as f:
        obj, _ = tensor_index(f)
    ck = {k: tuple(v["shape"]) for k, v in obj.items()}
    model = build_model(man["llama_dir"], man["vit3d"], man["perceiver"], ckpt_path=None, device="cpu")
    sd = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    missing, unexpected = sorted(set(sd) - set(ck)), sorted(set(ck) - set(sd))
    bad = [k for k in set(sd) & set(ck) if sd[k] != ck[k]]
    del model
    if missing or unexpected or bad:
        die(f"state_dict mismatch: missing {missing[:5]} ({len(missing)}), unexpected {unexpected[:5]} "
            f"({len(unexpected)}), shape {bad[:5]} ({len(bad)})")
    log(f"OK: {len(sd)} state_dict entries == checkpoint tensors (strict=True will load)")


def main():
    ap = argparse.ArgumentParser(description="Reg2RG prepare: download + verify weights / masks")
    ap.add_argument("--skip-model-check", action="store_true")
    ap.add_argument("--skip-dry-run", action="store_true")
    ap.add_argument("--remove-mask-tar", action="store_true", help="delete the 2.17 GB tar after extraction")
    args = ap.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    log(f"HF_HOME={os.environ.get('HF_HOME')}  DATA_DIR={DATA_DIR}")
    try:
        from huggingface_hub import whoami
        log(f"HF account: {whoami().get('name')}")
    except Exception as e:  # noqa: BLE001
        log(f"WARNING: not logged in to HF ({type(e).__name__}); ungated repos still work")
    vols = ctrate.eval_volumes()
    missing_ct = [v for v in vols if not ctrate.volume_path(v).exists()]
    if missing_ct:
        die(f"{len(missing_ct)} CT-RATE volumes missing locally, e.g. {missing_ct[:3]}")

    w = step_reg2rg()
    llama_dir = step_llama()
    region_csv, mask_dir = step_radgenome(vols, keep_tar=not args.remove_mask_tar)
    man = {"llama_dir": llama_dir, "ckpt": w["pytorch_model.bin"], "vit3d": w["RadFM_vit3d.pth"],
           "perceiver": w["RadFM_perceiver_fc.pth"], "mask_dir": mask_dir, "region_csv": region_csv,
           "reg2rg_hf": f"{REG2RG_REPO}@{REG2RG_REV}", "radgenome_hf": f"{RG_REPO}@{RG_REV}",
           "llama_official": f"{LLAMA_REPO}@{LLAMA_REV}", "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if not args.skip_model_check:
        step_model_check(man)
    (DATA_DIR / "manifest.json").write_text(json.dumps(man, indent=1))
    log(f"manifest -> {DATA_DIR / 'manifest.json'}")
    if not args.skip_dry_run:
        log("one-volume dry run (preprocessing + official dataset item, no weights)")
        r = subprocess.run([sys.executable, str(HERE / "infer.py"), "--dry-run", "--limit", "1", "--num-workers", "0"])
        if r.returncode != 0:
            die("dry run failed")
    log("prepare OK")


if __name__ == "__main__":
    main()
