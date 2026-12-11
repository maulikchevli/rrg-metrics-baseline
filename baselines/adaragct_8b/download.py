"""Fetch every AdaRAG-CT (8B) asset listed in assets_manifest.json into the bundle dir (repo layout), resumable, each file
checked against the size and hash recorded from the pinned revisions (HF LFS sha256 / git blob sha1; GitHub-LFS sha256).

  python3 download.py [--bundle DIR] [--check]       (stdlib only; any python3)

Sources (all pinned): huggingface.co/LiangRenjie/AdaRAG-CT @ b6a67a1 (8B track only: embeddings, retrieval DB + E2E
retriever, base_8b merged model, adaragct_8b LoRA/projector, released predictions; training_state.pt (4.5 GB optimizer
state) and the 70B / oracle / VQA files are skipped), ViSD-Boost GitHub-LFS checkpoint.pth + checkpoint_vqvae.pth @ 42d18a9
(the official organ encoder, a calibration axis), and microsoft/BiomedVLP-CXR-BERT-specialized copied from another account's HF cache
into <bundle>/hf_home (downloaded only if that copy is missing). Writes <bundle>/.download_ok when everything verifies.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAN = json.loads((HERE / "assets_manifest.json").read_text())
CHUNK = 8 << 20


def log(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg, flush=True)


def git_blob_sha1(p):
    h = hashlib.sha1()
    h.update(b"blob %d\0" % p.stat().st_size)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def verified(p, ent):
    """Size + hash check, cached in <file>.ok (size, mtime, digest) so reruns do not re-hash 16 GB."""
    if not p.is_file() or p.stat().st_size != ent["size"]:
        return False
    want = ent.get("sha256") or ent.get("git_oid")
    ok = p.with_name(p.name + ".ok")
    stamp = f"{p.stat().st_size} {int(p.stat().st_mtime)} {want}"
    if ok.is_file() and ok.read_text().strip() == stamp:
        return True
    got = sha256(p) if "sha256" in ent else git_blob_sha1(p)
    if got != want:
        log(f"HASH MISMATCH {p}: {got} != {want}")
        return False
    ok.write_text(stamp + "\n")
    return True


def fetch(url, dest, size, headers=None, tries=6):
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for t in range(tries):
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        if have == size:
            break
        req = urllib.request.Request(url, headers=dict(headers or {}, **({"Range": f"bytes={have}-"} if have else {})))
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206:      # server ignored Range: restart
                    have = 0
                with open(part, "ab" if have else "wb") as f:
                    for b in iter(lambda: r.read(CHUNK), b""):
                        f.write(b)
        except Exception as e:  # noqa: BLE001
            log(f"  retry {t + 1}/{tries} {dest.name}: {type(e).__name__}: {e}")
            time.sleep(min(60, 5 * (t + 1)))
    if not part.exists() or part.stat().st_size != size:
        raise RuntimeError(f"download incomplete: {dest} ({part.stat().st_size if part.exists() else 0}/{size})")
    part.replace(dest)


def github_lfs_url(ent):
    """media.githubusercontent.com first; fall back to the LFS batch API."""
    media = f"https://media.githubusercontent.com/media/{ent['repo']}/{ent['commit']}/{ent['path']}"
    try:
        with urllib.request.urlopen(urllib.request.Request(media, method="HEAD"), timeout=60) as r:
            if int(r.headers.get("Content-Length", -1)) == ent["size"]:
                return media
    except Exception:  # noqa: BLE001
        pass
    body = json.dumps({"operation": "download", "transfers": ["basic"],
                       "objects": [{"oid": ent["sha256"], "size": ent["size"]}]}).encode()
    req = urllib.request.Request(f"https://github.com/{ent['repo']}.git/info/lfs/objects/batch", data=body,
                                 headers={"Accept": "application/vnd.git-lfs+json",
                                          "Content-Type": "application/vnd.git-lfs+json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        obj = json.load(r)["objects"][0]
    return obj["actions"]["download"]["href"]


def hub_snapshot(bundle, ent, check):
    name = "models--" + ent["repo"].replace("/", "--")
    dst = bundle / "hf_home" / "hub" / name
    ok = dst / "refs" / "main"
    if ok.is_file() and any((dst / "snapshots").glob("*/model.safetensors")):
        return True
    if check:
        return False
    src = Path(ent["copy_from"]) / name
    if src.is_dir() and any(src.glob("snapshots/*/model.safetensors")):
        log(f"copy {src} -> {dst}")
        shutil.copytree(src, dst, symlinks=True, dirs_exist_ok=True)
    else:
        log(f"download {ent['repo']} (not in {ent['copy_from']})")
        from huggingface_hub import snapshot_download  # env python
        snapshot_download(ent["repo"], cache_dir=str(bundle / "hf_home" / "hub"))
    return ok.is_file()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=os.environ.get("ADARAG_BUNDLE", str(HERE.parent / "_work/hf_adaragct")))
    ap.add_argument("--check", action="store_true", help="verify only (exit 1 if anything is missing/bad)")
    ap.add_argument("--progress", action="store_true", help="print <GB present>/<GB total> (sizes only, fast)")
    a = ap.parse_args()
    bundle = Path(a.bundle)
    if a.progress:
        ents = [(bundle / e["path"], e["size"]) for e in MAN["files"]] + [(bundle / e["dest"], e["size"]) for e in MAN["github_lfs"]]
        have = sum(min(s, (p.stat().st_size if p.exists() else (p.with_name(p.name + ".part").stat().st_size
                                                                if p.with_name(p.name + ".part").exists() else 0)))
                   for p, s in ents)
        print(f"{have / 1e9:.1f}/{sum(s for _, s in ents) / 1e9:.1f}")
        return
    bad = []
    total = sum(e["size"] for e in MAN["files"]) + sum(e["size"] for e in MAN["github_lfs"])
    done = 0
    for ent in MAN["files"]:
        p = bundle / ent["path"]
        if not verified(p, ent):
            if a.check:
                bad.append(ent["path"])
                continue
            url = f"https://huggingface.co/{MAN['hf_repo']}/resolve/{MAN['hf_rev']}/{ent['path']}"
            log(f"get {ent['path']} ({ent['size'] / 1e9:.2f} GB)")
            fetch(url, p, ent["size"])
            if not verified(p, ent):
                p.unlink()
                raise SystemExit(f"verification failed: {p}")
        done += ent["size"]
    for ent in MAN["github_lfs"]:
        p = bundle / ent["dest"]
        if not verified(p, ent):
            if a.check:
                bad.append(ent["dest"])
                continue
            log(f"get {ent['repo']}:{ent['path']} ({ent['size'] / 1e9:.2f} GB)")
            fetch(github_lfs_url(ent), p, ent["size"])
            if not verified(p, ent):
                p.unlink()
                raise SystemExit(f"verification failed: {p}")
        done += ent["size"]
    for ent in MAN["hub_snapshots"]:
        if not hub_snapshot(bundle, ent, a.check):
            bad.append(ent["repo"])
    if bad:
        print(f"missing/unverified ({len(bad)}): {bad[:8]}")
        sys.exit(1)
    if not a.check:
        (bundle / ".download_ok").write_text(f"{MAN['hf_rev']} {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
    log(f"all {len(MAN['files']) + len(MAN['github_lfs'])} files verified ({total / 1e9:.1f} GB) + hub snapshots")


if __name__ == "__main__":
    main()
