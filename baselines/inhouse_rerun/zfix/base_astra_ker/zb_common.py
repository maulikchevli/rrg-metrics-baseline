"""Runtime helpers shared by the two zfix runners of component base_astra_ker (astra_zfix.py, ker_zfix.py).

Nothing model-side lives here: path -> VolumeName routing, the model-input signature (sha256 of the exact tensor the
model receives), the guards every generation run passes before it touches a model (refuse the stored out dirs, refuse
stale rows, log + record the code / table fingerprints) and the per-shard failure record (inhouse_rerun/
shard_failures.py rules). Imported after the arm's own infer.py, so baselines/ is on sys.path.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True                       # never drop __pycache__ into the shared tree
HERE = Path(__file__).resolve().parent
EB = HERE.parents[2]
if str(EB) not in sys.path:
    sys.path.insert(0, str(EB))
from common import cohort, ctrate  # noqa: E402
from inhouse_rerun import orient  # noqa: E402
from inhouse_rerun import shard_failures as SF  # noqa: E402
from inhouse_rerun.zfix.base_astra_ker import zb_check as C  # noqa: E402  (applies ZFIX_BASE_MANIFEST)

COHORT = C.COHORT
DERIVED_ROOT = Path(os.environ.get("IM_DERIVED", "/workspace/data/inhouse/derived_inhouse_rerun"))
_PATH2VOL: dict = {}


def volume_of_path(path) -> str:
    """VolumeName of an in-house NIfTI path (cohort manifest; file name as a fallback, = VolumeName in-house)."""
    if not _PATH2VOL:
        _PATH2VOL.update({str(p): v for v, p in cohort._load(COHORT).items()})
    return _PATH2VOL.get(str(Path(str(path))), Path(str(path)).name)


def sha16(t) -> str:
    """sha256 (16 hex) of a tensor / array's dtype, shape and C-order bytes: the model-input signature."""
    import numpy as np
    a = t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(f"{a.dtype.str}|{a.shape}|".encode())
    h.update(a.tobytes())
    return h.hexdigest()[:16]


def axcodes(affine) -> str:
    import nibabel as nib
    return "".join(nib.aff2axcodes(affine))


def orient_fields(volume, raw_affine, used_affine, flip) -> dict:
    return {"flip_z": int(bool(flip)), "axcodes_header": axcodes(raw_affine), "axcodes_used": axcodes(used_affine)}


def inside(p, root) -> bool:
    try:
        Path(p).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def check_save_dir(d):
    """--save-input (tests): model-input tensors are image data; only for a test manifest or inside the derived tree."""
    if d and not (os.environ.get("ZFIX_BASE_MANIFEST") or inside(d, DERIVED_ROOT)):
        raise SystemExit(f"--save-input {d}: model inputs of in-house scans are image data; write them inside "
                         f"{DERIVED_ROOT} (IM_DERIVED) or use a test manifest (ZFIX_BASE_MANIFEST)")
    if d:
        Path(d).mkdir(parents=True, exist_ok=True)


def refuse_stored_out(arm, out):
    """Never append to a stored arm's out dir (the arms' own default out dirs ARE the stored rows)."""
    stored = C.RUNS / "inhouse" / C.ARMS[arm]["stored"]
    if out is None:
        raise SystemExit(f"[{arm}-zfix] --out-dir is required (the default would be the stored row {stored})")
    if inside(out, stored) or Path(out).resolve() == stored.resolve():
        raise SystemExit(f"[{arm}-zfix] refusing --out-dir {out}: that is the stored (header-oriented) row")
    for a in C.ARMS.values():                    # nor any other stored arm dir
        s = C.RUNS / "inhouse" / a["stored"]
        if Path(out).resolve() == s.resolve():
            raise SystemExit(f"[{arm}-zfix] refusing --out-dir {out}: stored row {s}")


def peak_fields() -> dict:
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        return {"peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2),
                "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
    return {}


def _ends_with_newline(p) -> bool:
    with open(p, "rb") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() == 0:
            return True
        f.seek(-1, os.SEEK_END)
        return f.read(1) == b"\n"


def repair_own_part(arm, out, tag, orphans, own_vols, log):
    """Recover from a job killed inside ReportWriter.write (CSV row flushed, raw record missing or cut off). Only this
    run's own part files are touched (no other job writes them; the launcher runs one job per shard):
      * parts/<tag>.raw.jsonl not ending in a newline (record cut off) gets one, so the next record is not glued to it;
      * rows of parts/<tag>.csv without a raw record are dropped (atomic rewrite), so they are regenerated.
    -> None (go) or 3 when an orphan row of this run's volumes sits in ANOTHER part (cannot be repaired here)."""
    parts = Path(out) / "parts"
    raw, own_csv = parts / f"{tag}.raw.jsonl", parts / f"{tag}.csv"
    if raw.is_file() and not _ends_with_newline(raw):
        with open(raw, "a", encoding="utf-8") as f:
            f.write("\n")
        log(f"[{arm}-zfix] {raw.name}: last record was cut off (killed mid-write); terminated it")
    if not orphans:
        return None
    in_own = set(C.part_rows(own_csv))
    foreign = sorted(v for v in orphans if v not in in_own and v in set(own_vols or ()))
    if foreign:
        log(f"[{arm}-zfix] ABORT: {len(foreign)} rows of this run's volumes have no raw.jsonl record and sit in another "
            f"part than {own_csv.name} (e.g. {foreign[:2]}): remove them by hand or use a new stem")
        return 3
    drop = set(orphans) & in_own
    if drop:
        import csv
        with open(own_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        keep = [rows[0]] + [r for r in rows[1:] if not (r and r[0] in drop)]
        tmp = own_csv.with_name(own_csv.name + ".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(keep)
        tmp.replace(own_csv)
        log(f"[{arm}-zfix] dropped {len(drop)} rows without a raw.jsonl record from {own_csv.name} (interrupted "
            f"write; regenerated now): {sorted(drop)[:5]}")
    return None


def guard_and_record(arm, out, tag, info, log, own_vols=None):
    """Generation start: exit code 3 if the out dir holds rows that fail the zfix provenance check (another table,
    another runner, stored rows copied in); rows of this run's own part without a raw record (a kill inside
    ReportWriter.write) are dropped and regenerated (repair_own_part); then append the run config (code + table
    fingerprints) to parts/<tag>.run_config.jsonl. Returns None (go) or 3."""
    bad, orphans = C.split_bad(C.stale_rows(arm, out))
    if bad:
        log(f"[{arm}-zfix] ABORT: {len(bad)} written rows in {out} fail the zfix provenance check (e.g. {bad[:2]}): "
            f"stale out dir, move it away (never reuse a stem)")
        return 3
    if repair_own_part(arm, out, tag, orphans, own_vols, log):
        return 3
    (Path(out) / "parts").mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "parts" / f"{tag}.run_config.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(info) + "\n")
    return None


def base_info(arm, argv, code_files, picked=None) -> dict:
    t = orient._table()                         # raises if the table is missing
    return {"arm": arm, "route": C.ROUTE, "cohort": COHORT, "argv": argv, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "host": socket.gethostname(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "sha256_16": {Path(p).name: C.sha256_file(p, 16) for p in code_files},
            "zfix_table": str(orient.TABLE), "zfix_sha256": C.sha256_file(orient.TABLE), "zfix_n": len(t),
            "zfix_flipped": sum(t.values()), "manifest": str(cohort.MANIFESTS[COHORT]), "picked": picked,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "tmpdir": os.environ.get("TMPDIR")}


def record_failures(arm, out, shard, fails, log):
    """After a completed shard run: shard_failures.record (failed in 2 completed runs = recorded; CUDA OOM never counts).
    -> 0 if every volume left is a tolerated recorded failure, else 1."""
    vols, tag = C.shard_volumes(shard), SF.part_tag(shard)
    left, ok = SF.record(out, tag, vols, ctrate.done_volumes(out), fails, SF.env_count(C.ALLOW_ENV))
    if left:
        log(f"[{arm}-zfix] {len(left)} of {len(vols)} volumes without a report ({SF.failed_path(out, tag)}): "
            f"{'tolerated' if ok else 'NOT tolerated yet'} (each must fail in {SF.FAIL_ATTEMPTS} runs; at most "
            f"{SF.shard_tolerance(len(vols))}): {left[:10]}")
    return 0 if ok else 1


def write_orient_record(path, rec):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(path)


def relation(zfix, ctrl, axis):
    """How the zfix-route model input relates to the uncorrected (header-only = stored) route's: 'identical',
    'z-reversed' (exactly the uncorrected input flipped along the model's slice axis) or 'other (...)'."""
    import numpy as np
    a = zfix.detach().cpu().numpy() if hasattr(zfix, "detach") else np.asarray(zfix)
    b = ctrl.detach().cpu().numpy() if hasattr(ctrl, "detach") else np.asarray(ctrl)
    if a.shape != b.shape:
        return f"other (shape {a.shape} vs {b.shape})"
    if np.array_equal(a, b):
        return "identical"
    if np.array_equal(a, np.flip(b, axis)):
        return "z-reversed"
    d0 = float(np.abs(a.astype(np.float64) - b).max())
    d1 = float(np.abs(a.astype(np.float64) - np.flip(b, axis)).max())
    return f"other (max|d| as-is {d0:.3g}, z-flipped {d1:.3g})"
