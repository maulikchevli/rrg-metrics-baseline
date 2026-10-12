#!/usr/bin/env python
"""`bash run.sh prepare`: download + verify everything infer.py needs (CPU only).

Idempotent and resumable: verified files are recorded in _work/hf_small/astra/PREPARED.json and
skipped (no network call) on the next run; interrupted downloads resume from the HF cache.

  1. Qwen/Qwen2.5-VL-7B-Instruct @ pinned rev (~16.6 GB): config / tokenizer / processor /
     generation_config + base weights that infer_one_ct.py loads with from_pretrained(qwen_path).
     The LLM weights are then overwritten by the Astra checkpoint (verified key-for-key).
  2. zzzwzh/Astra_CTRG converted_weights.pth (16.1 GB): size + sha256 + key/shape check against
     the official model skeleton with use_lora=False.
  3. stanfordmimi/Merlin i3_resnet_..._epoch_99.pt (1.1 GB), which Merlin(ImageEmbedding=True)
     loads at construction: the local copy is reused when its sha256 matches the Hub, otherwise it
     is downloaded; then symlinked to the path the official code reads
     (Merlin-main/merlin/models/checkpoints/) with huggingface_hub local-dir metadata.
  4. RadGenome-ChestCT dataset/valid_preprocessed/* for the 1,564 eval volumes (~62 GB), the
     CT-RATE inputs used by the Astra authors (--no-radgenome to skip; then use infer --source ctrate).

Flags: --check-only (access / coverage / sizes, no downloads), --workers N, --no-radgenome.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import astra_lib as L  # noqa: E402
from common.ctrate import eval_volumes, log  # noqa: E402

GB = 1e9


def die(msg, code=2):
    log("ERROR: " + msg)
    sys.exit(code)


def hub_url(spec):
    return "https://huggingface.co/" + ("datasets/" if spec.get("repo_type") == "dataset" else "") + spec["repo"]


def check_access(api, spec, user):
    """Fail loudly with an actionable message if the repo/revision is not readable."""
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
    rtype = spec.get("repo_type", "model")
    who = user or "jawbra (no HF token found: run `huggingface-cli login`)"
    try:
        L.retry(lambda: api.auth_check(spec["repo"], repo_type=rtype), f"auth_check {spec['repo']}", log=log)
        info = L.retry(lambda: api.repo_info(spec["repo"], repo_type=rtype, revision=spec["rev"]),
                       f"repo_info {spec['repo']}", log=log)
    except GatedRepoError:
        die(f"{spec['repo']} is gated and this account has no access: accept the terms at {hub_url(spec)} "
            f"while logged in as {who}, then rerun `bash run.sh prepare`.")
    except RepositoryNotFoundError:
        die(f"{spec['repo']} @ {spec['rev']} is not accessible with the current HF token ({who}). "
            f"Open {hub_url(spec)} while logged in as jawbra (accept terms if asked), then rerun.")
    except HfHubHTTPError as e:
        code = getattr(getattr(e, "response", None), "status_code", None)
        if code in (401, 403):
            die(f"HTTP {code} for {spec['repo']}: accept the terms at {hub_url(spec)} while logged in as {who}.")
        raise
    log(f"access ok: {spec['repo']} @ {spec['rev'][:10]} (gated={getattr(info, 'gated', None)})")
    return info


def ensure_space(nbytes, what, margin=5 * GB):
    """Fail early (not after hours of retries) if HF_HOME cannot hold the files still to fetch.
    Already-cached files are counted too, so this is conservative."""
    root = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    free = shutil.disk_usage(root).free
    if free < nbytes + margin:
        die(f"[{what}] needs up to {nbytes / GB:.1f} GB under {root} but only {free / GB:.1f} GB are free")


def verified(rec, path, size, sha):
    """True if the manifest already vouches for this exact file (no re-hash needed)."""
    try:
        st = os.stat(path)
    except OSError:
        return False
    return bool(rec) and rec.get("path") == str(path) and rec.get("sha256") == sha and st.st_size == size \
        and abs(rec.get("mtime", -1) - st.st_mtime) < 1e-3


def file_rec(path, sha):
    st = os.stat(path)
    return {"path": str(path), "size": st.st_size, "sha256": sha, "mtime": st.st_mtime}


def verify_file(path, size, sha, what):
    st = os.stat(path)
    if size is not None and st.st_size != size:
        raise RuntimeError(f"{what}: size {st.st_size} != expected {size} ({path})")
    if sha:
        h = L.sha256_file(path)
        if h != sha:
            raise RuntimeError(f"{what}: sha256 {h} != expected {sha} ({path})")
    return file_rec(path, sha)


# ---------------------------------------------------------------------------------------------
def prep_qwen(api, man, check_only):
    from huggingface_hub import snapshot_download
    info = L.retry(lambda: api.model_info(L.QWEN["repo"], revision=L.QWEN["rev"], files_metadata=True),
                   "model_info qwen", log=log)
    files = {s.rfilename: (s.size, s.lfs.sha256 if s.lfs else None) for s in info.siblings}
    need = sum(v[0] or 0 for v in files.values())
    log(f"[qwen] {L.QWEN['repo']} @ {L.QWEN['rev'][:10]}: {len(files)} files, {need / GB:.1f} GB")
    if check_only:
        return need
    ensure_space(need, "qwen")
    old = man.get("qwen", {})
    qdir = Path(L.retry(lambda: snapshot_download(L.QWEN["repo"], revision=L.QWEN["rev"]),
                        "snapshot_download qwen", log=log))
    recs = {}
    for fn, (size, sha) in sorted(files.items()):
        p = qdir / fn
        if not p.is_file():
            die(f"[qwen] missing after download: {p}")
        rec = old.get("files", {}).get(fn)
        recs[fn] = rec if verified(rec, p, size, sha) else verify_file(p, size, sha, f"qwen {fn}")
    for fn in ("config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json",
               "tokenizer_config.json", "model.safetensors.index.json"):
        if fn not in recs:
            die(f"[qwen] {fn} missing from snapshot {qdir}")
    man["qwen"] = {"dir": str(qdir), "rev": L.QWEN["rev"], "files": recs, "complete": True}
    log(f"[qwen] verified {len(recs)} files in {qdir}")
    return need


def prep_astra(man, check_only):
    from huggingface_hub import hf_hub_download
    log(f"[astra] {L.ASTRA['repo']}/{L.ASTRA['file']} @ {L.ASTRA['rev'][:10]}: {L.ASTRA['size'] / GB:.1f} GB")
    if check_only:
        return L.ASTRA["size"]
    ensure_space(L.ASTRA["size"], "astra")
    p = Path(L.retry(lambda: hf_hub_download(L.ASTRA["repo"], L.ASTRA["file"], revision=L.ASTRA["rev"]),
                     "download astra", log=log))
    old = man.get("astra", {})
    rec = old.get("file")
    if not (verified(rec, p, L.ASTRA["size"], L.ASTRA["sha256"]) and old.get("keys_ok")):
        log("[astra] verifying size + sha256 (one-off, ~1 min) ...")
        rec = verify_file(p, L.ASTRA["size"], L.ASTRA["sha256"], "astra checkpoint")
        log("[astra] checking keys/shapes against the official model skeleton (use_lora=False) ...")
        exp = L.skeleton_state_shapes(Path(man["qwen"]["dir"]), use_lora=False)
        act = {k: tuple(v.shape) for k, v in L.checkpoint_state(p).items()}
        r = L.compare_state(exp, act)
        if any(r.values()):
            die(f"[astra] checkpoint does not match the official model: missing {r['missing'][:5]} "
                f"unexpected {r['unexpected'][:5]} mismatched {r['mismatched'][:5]}")
        log(f"[astra] {len(act)} tensors match the official AstraInference(use_lora=False) exactly")
    man["astra"] = {"file": rec, "rev": L.ASTRA["rev"], "keys_ok": True, "complete": True}
    return L.ASTRA["size"]


def prep_merlin(man, check_only):
    from huggingface_hub import hf_hub_download
    from huggingface_hub._local_folder import write_download_metadata
    dst = L.MERLIN_OFFICIAL_DIR / L.MERLIN["file"]
    local_ok = L.MERLIN_LOCAL_COPY.is_file() and L.MERLIN_LOCAL_COPY.stat().st_size == L.MERLIN["size"]
    log(f"[merlin] {L.MERLIN['repo']}/{L.MERLIN['file']}: {L.MERLIN['size'] / GB:.2f} GB "
        f"(local copy {'present' if local_ok else 'absent'}: {L.MERLIN_LOCAL_COPY})")
    if check_only:
        return 0 if local_ok else L.MERLIN["size"]
    old = man.get("merlin", {})
    if old.get("complete") and dst.is_file() and verified(old.get("file"), dst.resolve(), L.MERLIN["size"],
                                                        L.MERLIN["sha256"]):
        log(f"[merlin] already in place: {dst} -> {dst.resolve()}")
        return 0
    src = None
    if local_ok:
        try:
            verify_file(L.MERLIN_LOCAL_COPY, L.MERLIN["size"], L.MERLIN["sha256"], "merlin local copy")
            src = L.MERLIN_LOCAL_COPY
            log("[merlin] local copy verified (sha256 == Hub LFS sha256); reusing it read-only")
        except Exception as e:  # noqa: BLE001
            log(f"[merlin] local copy rejected ({e}); downloading")
    if src is None:
        src = Path(L.retry(lambda: hf_hub_download(L.MERLIN["repo"], L.MERLIN["file"], revision=L.MERLIN["rev"]),
                           "download merlin", log=log))
        verify_file(src, L.MERLIN["size"], L.MERLIN["sha256"], "merlin checkpoint")
    target = src.resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        if dst.resolve() != target:
            dst.unlink()
    if not dst.exists():
        os.symlink(target, dst)
    # metadata so Merlin's own hf_hub_download(local_dir=...) accepts the file without re-hashing
    write_download_metadata(local_dir=L.MERLIN_OFFICIAL_DIR, filename=L.MERLIN["file"],
                            commit_hash=L.MERLIN["rev"], etag=L.MERLIN["sha256"])
    man["merlin"] = {"official_path": str(dst), "file": file_rec(target, L.MERLIN["sha256"]),
                     "rev": L.MERLIN["rev"], "complete": True}
    log(f"[merlin] {dst} -> {target}")
    return 0


def radgenome_expected(api, vols):
    rels = {v: L.radgenome_relpath(v) for v in vols}
    meta, paths = {}, list(rels.values())
    for i in range(0, len(paths), 400):
        batch = paths[i:i + 400]
        infos = L.retry(lambda: api.get_paths_info(L.RADGENOME["repo"], batch, repo_type="dataset",
                                                   revision=L.RADGENOME["rev"]), "paths-info radgenome", log=log)
        for it in infos:
            meta[it.path] = (it.size, it.lfs.sha256 if getattr(it, "lfs", None) else None)
    return rels, meta


def prep_radgenome(api, man, check_only, workers):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    vols = eval_volumes()
    rels, meta = radgenome_expected(api, vols)
    missing = [v for v in vols if rels[v] not in meta]
    total = sum(meta[rels[v]][0] or 0 for v in vols if rels[v] in meta)
    log(f"[radgenome] {len(vols) - len(missing)}/{len(vols)} eval volumes have a valid_preprocessed file "
        f"({total / GB:.1f} GB)")
    if missing:
        die(f"[radgenome] {len(missing)} eval volumes have no RadGenome file (e.g. {missing[:3]}); "
            f"use `infer --source ctrate` or report this", code=3)
    if check_only:
        return total
    old = man.get("radgenome", {}).get("files", {})
    recs, todo = {}, []
    for v in vols:
        rec = old.get(v)
        size, sha = meta[rels[v]]
        if rec and verified(rec, Path(rec["path"]), size, sha):
            recs[v] = rec
        else:
            todo.append(v)
    log(f"[radgenome] {len(recs)} already verified, {len(todo)} to fetch/verify (workers={workers})")
    ensure_space(sum(meta[rels[v]][0] or 0 for v in todo), "radgenome")

    def fetch(v):
        rel = rels[v]
        size, sha = meta[rel]
        kw = dict(repo_type="dataset", revision=L.RADGENOME["rev"])
        try:
            p = hf_hub_download(L.RADGENOME["repo"], rel, local_files_only=True, **kw)
        except (LocalEntryNotFoundError, FileNotFoundError):
            p = L.retry(lambda: hf_hub_download(L.RADGENOME["repo"], rel, **kw), f"download {rel}", log=log)
        try:
            return v, verify_file(p, size, sha, rel)
        except RuntimeError as e:          # corrupt blob: drop it and fetch once more
            log(f"[radgenome] {e}; re-downloading")
            p = L.retry(lambda: hf_hub_download(L.RADGENOME["repo"], rel, force_download=True, **kw),
                        f"re-download {rel}", log=log)
            return v, verify_file(p, size, sha, rel)

    errors, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch, v): v for v in todo}
        for i, f in enumerate(as_completed(futs), 1):
            v = futs[f]
            try:
                recs[v] = f.result()[1]
            except Exception as e:  # noqa: BLE001
                errors.append((v, repr(e)[:300]))
                log(f"[radgenome] FAILED {v}: {repr(e)[:300]}")
            if i % 50 == 0 or i == len(todo):
                log(f"[radgenome] {i}/{len(todo)} done ({time.time() - t0:.0f}s, {len(errors)} errors)")
                man["radgenome"] = {"rev": L.RADGENOME["rev"], "files": dict(recs), "complete": False}
                L.write_manifest(man)          # checkpoint progress for a resumed run
    complete = not errors and len(recs) == len(vols)
    man["radgenome"] = {"rev": L.RADGENOME["rev"], "files": recs, "complete": complete}
    if errors:
        L.write_manifest(man)
        die(f"[radgenome] {len(errors)} files failed (e.g. {errors[:2]}); rerun `bash run.sh prepare` to resume")
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-only", action="store_true", help="access / coverage / size checks, no downloads")
    ap.add_argument("--no-radgenome", action="store_true", help="skip the RadGenome volumes (infer --source ctrate)")
    ap.add_argument("--workers", type=int, default=8, help="parallel RadGenome downloads")
    args = ap.parse_args()

    from huggingface_hub import HfApi
    api = HfApi()
    try:
        user = api.whoami().get("name")
    except Exception:  # noqa: BLE001 - no token: every repo here is ungated, continue
        user = None
    log(f"HF_HOME={os.environ.get('HF_HOME')} | HF user: {user or '(no token)'}")
    specs = [L.QWEN, L.ASTRA, L.MERLIN] + ([] if args.no_radgenome else [L.RADGENOME])
    for spec in specs:
        if spec is L.MERLIN and L.MERLIN_LOCAL_COPY.is_file():
            continue                          # reused locally; only needed if the copy is rejected
        check_access(api, spec, user)

    man = L.load_manifest() or {}
    man.setdefault("created", time.strftime("%Y-%m-%dT%H:%M:%S"))
    man["hf_home"] = os.environ.get("HF_HOME")
    man["env"] = L.env_report()

    hf_home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    hf_home.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(hf_home).free
    log(f"free space under {hf_home}: {free / GB:.0f} GB")

    need = prep_qwen(api, man, args.check_only)
    if not args.check_only:
        L.write_manifest(man)
    need += prep_astra(man, args.check_only)
    if not args.check_only:
        L.write_manifest(man)
    need += prep_merlin(man, args.check_only)
    if not args.check_only:
        L.write_manifest(man)
    if not args.no_radgenome:
        need += prep_radgenome(api, man, args.check_only, args.workers)
    if args.check_only:
        log(f"check-only: total footprint {need / GB:.1f} GB (already-cached files are not re-downloaded); "
            f"free {free / GB:.0f} GB")
        if need > free:
            die("not enough free space under HF_HOME")
        return
    man["complete"] = all(man.get(k, {}).get("complete") for k in ("qwen", "astra", "merlin")) and \
        (args.no_radgenome or man.get("radgenome", {}).get("complete", False))
    man["radgenome_prepared"] = not args.no_radgenome
    L.write_manifest(man)
    log(f"prepare done (complete={man['complete']}); manifest: {L.MANIFEST}")
    if not man["complete"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
