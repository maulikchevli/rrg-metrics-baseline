#!/usr/bin/env python
"""Download + verify google/medgemma-1.5-4b-it at the pinned revision into HF_HOME.

Called by `bash run.sh prepare`. Idempotent and resumable: huggingface_hub skips complete
files and resumes partial ones; a verified snapshot (sizes + sha256 / git-blob ids from
hf_manifest.json) is stamped under _work/cache so re-runs skip re-hashing 8.6 GB.
Fails loudly (exit 1) with an actionable message when the token is missing or the gated
repo's terms have not been accepted.

    python prepare_weights.py               # all files (~8.64 GB)
    python prepare_weights.py --only-small  # config/tokenizer files only (testing)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "hf_manifest.json").read_text())
REPO, REV = MANIFEST["repo_id"], MANIFEST["revision"]
STAMP = HERE.parent / "_work" / "cache" / "medgemma15_4b" / f"weights_verified_{REV[:12]}.json"


def fail(msg):
    print(f"[prepare] ERROR: {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


def check_access(api, repo):
    """Returns the HF username; exits with an actionable message when access is missing."""
    from huggingface_hub import get_token
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
    if get_token() is None:
        fail(f"no Hugging Face token (HF_TOKEN or {os.environ.get('HF_HOME', '~/.cache/huggingface')}/token). "
             "Log in with `hf auth login` (account jawbra) and re-run `bash run.sh prepare`.")
    try:
        user = api.whoami()["name"]
    except Exception as e:  # noqa: BLE001
        fail(f"cannot authenticate with huggingface.co ({type(e).__name__}: {str(e)[:200]}); "
             "check network access and the token (`hf auth whoami`).")
    try:
        api.auth_check(repo)
    except GatedRepoError:
        fail(f"account '{user}' has no access to the gated repo {repo}. Open https://huggingface.co/{repo} "
             f"while logged in as {user}, click 'Acknowledge license' (Health AI Developer Foundations "
             "terms; approval is immediate), then re-run `bash run.sh prepare`.")
    except RepositoryNotFoundError:
        fail(f"{repo} not found or not visible to '{user}' (check the repo id / token scopes).")
    except HfHubHTTPError as e:
        fail(f"access check for {repo} failed: {str(e)[:300]}")
    return user


def _git_blob_sha1(path):
    h = hashlib.sha1()
    h.update(b"blob %d\0" % path.stat().st_size)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(snapshot, files):
    """Size + content hash of every file against the official manifest (stamped)."""
    stamps = json.loads(STAMP.read_text()) if STAMP.exists() else {}
    stamp = stamps.get(str(snapshot), {})
    new_stamp, bad = {}, []
    for f in files:
        p = Path(snapshot) / f
        exp = MANIFEST["files"][f]
        if not p.exists():
            bad.append(f"{f}: missing")
            continue
        st = p.stat()
        key = [st.st_size, st.st_mtime_ns]
        if st.st_size != exp["size"]:
            bad.append(f"{f}: size {st.st_size} != {exp['size']}")
            continue
        if stamp.get(f) == key:
            new_stamp[f] = key
            continue
        ok = _sha256(p) == exp["lfs_sha256"] if exp["lfs_sha256"] else _git_blob_sha1(p) == exp["blob_id"]
        if not ok:
            bad.append(f"{f}: content hash mismatch")
            continue
        new_stamp[f] = key
        print(f"[prepare]   verified {f} ({st.st_size / 1e9:.2f} GB)", flush=True)
    if bad:
        fail("snapshot verification failed:\n  " + "\n  ".join(bad) +
             f"\n  delete the bad files under {snapshot} (and their blobs) and re-run `bash run.sh prepare`.")
    STAMP.parent.mkdir(parents=True, exist_ok=True)
    stamps[str(snapshot)] = {**stamp, **new_stamp}
    STAMP.write_text(json.dumps(stamps, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only-small", action="store_true", help="skip the two safetensors shards (testing)")
    args = ap.parse_args()
    from huggingface_hub import HfApi, snapshot_download
    files = [f for f in MANIFEST["files"] if f != ".gitattributes"
             and not (args.only_small and f.endswith(".safetensors"))]
    total = sum(MANIFEST["files"][f]["size"] for f in files)
    try:  # fully present + verified already? (no network needed)
        snap = snapshot_download(REPO, revision=REV, allow_patterns=files, local_files_only=True)
        if all((Path(snap) / f).exists() for f in files):
            verify(snap, files)
            print(f"[prepare] weights present and verified: {snap}", flush=True)
            return 0
    except Exception:  # noqa: BLE001  (not cached yet -> download)
        pass
    api = HfApi()
    user = check_access(api, REPO)
    print(f"[prepare] downloading {REPO}@{REV[:8]} ({len(files)} files, {total / 1e9:.2f} GB) as {user} "
          f"-> {os.environ.get('HF_HUB_CACHE') or os.path.join(os.environ.get('HF_HOME', '~/.cache/huggingface'), 'hub')}",
          flush=True)
    try:
        snap = snapshot_download(REPO, revision=REV, allow_patterns=files)
    except Exception as e:  # noqa: BLE001
        fail(f"download failed ({type(e).__name__}: {str(e)[:300]}); re-run `bash run.sh prepare` to resume.")
    verify(snap, files)
    index = json.loads((Path(snap) / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    if not args.only_small:
        missing = [s for s in shards if not (Path(snap) / s).exists()]
        if missing:
            fail(f"index lists shards that are missing: {missing}")
    local = snapshot_download(REPO, revision=REV, local_files_only=True)
    assert Path(local) == Path(snap), (local, snap)
    print(f"[prepare] OK: {snap} ({len(files)} files verified; shards {shards})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
