"""Completion markers for the AdaRAG-CT launcher jobs (stdlib only; imported by the runners and by status.py).

The launcher decides success by a job's `done` check (inhouse_rerun/jobspec.py; image_route/inhouse/orchestrate_imaging.py
reaps a finished process by calling its done check). The runners tolerate a few unreadable volumes (exit 0), so "every
volume has an output" is not the success criterion: each job writes a marker when it exits 0 under its own rule and
removes it when it starts, and the done check reads that marker. Markers are tied to their inputs:
  feat shard  <feat_dir>/.ok_feat_<i>of<n>.json      selection digest (organ + whole-CT recipe of selection.json);
                                                     in-house also the sha256 of the orientation table (zfix.tsv)
  index       <index>/.index_ok.json                 selection digest + stamp of the cohort's feature NPZs
  gen shard   <out_dir>/.adaragct_ok/gen_<i>of<n>.json  stamp of the index marker it generated from
In-house the feature and index dirs are under the restricted derived tree; every reader here treats an unreadable path
as "no marker / no NPZ" (done checks then exit 1 quietly instead of a traceback).
"""
import hashlib
import json
import os
import time
from pathlib import Path


def sel_digest(sel):
    """16-hex digest of the recipe part of a selection (dict or path to selection.json)."""
    if not isinstance(sel, dict):
        sel = json.loads(Path(sel).read_text())
    key = {"organ": sel["organ"], "wholect": sel["wholect"]}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def shard_tag(shard):
    return "all" if not shard else str(shard).replace("/", "of")


def feat_marker(feat_dir, shard):
    return Path(feat_dir) / f".ok_feat_{shard_tag(shard)}.json"


def index_marker(index_dir):
    return Path(index_dir) / ".index_ok.json"


def gen_marker(out_dir, shard):
    return Path(out_dir) / ".adaragct_ok" / f"gen_{shard_tag(shard)}.json"


def index_stamp(index_dir):
    try:
        return hashlib.sha256(index_marker(index_dir).read_bytes()).hexdigest()[:16]
    except OSError:
        return None


def file_sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def features_stamp(feat_dir, stems):
    """Stamp of the feature NPZs of the given volume stems (name, size, mtime): changes when any NPZ is (re)written."""
    lines = []
    for s in sorted(stems):
        p = Path(feat_dir) / f"{s}.npz"
        try:
            st = p.stat()
        except OSError:
            continue
        lines.append(f"{s}:{st.st_size}:{st.st_mtime_ns}")
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16], len(lines)


def write(path, **rec):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rec.setdefault("time", time.strftime("%Y-%m-%dT%H:%M:%S"))
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(rec, indent=1))
    os.replace(tmp, path)


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def clear(path):
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass


def is_npz_output(p):
    """Per-volume NPZ, not an interrupted save (<stem>.npz.tmp.npz)."""
    n = Path(p).name
    return n.endswith(".npz") and not n.endswith(".tmp.npz")
