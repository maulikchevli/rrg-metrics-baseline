"""Per-shard record of volumes that fail deterministically, and the coverage rules built on it (MedGemma, ClinFusion).

A volume that fails on every attempt (corrupt file, a per-volume seed that always samples an empty answer) must not keep
its shard failing forever and leave the arm's merge empty. Rules (the same as reg2rg/infer_inhouse.py, adaragct_8b/infer.py):
  * after every COMPLETED run of a shard (or of the whole list), the runner calls record(): each volume that failed in it
    gets one more attempt in <out>/parts/<tag>.failed.tsv (VolumeName, error, attempts); volumes that now have a row are
    dropped. CUDA out-of-memory never counts (a GPU shared with other jobs says nothing about the volume);
  * a volume with >= FAIL_ATTEMPTS (2) attempts is a recorded failure (the gen jobs re-run their runner once right away);
  * a shard is done when every volume has a row or is a recorded failure, and those are <= max(1, 1%) of the shard
    (or <= the arm's env count below, if that is larger: the only way past a shard with more recorded failures; a
    volume never attempted or failed only once still keeps its shard not done, so a stopped shard is never skipped);
  * a merge accepts up to max(1, 0.5%) of the cohort missing (>= 99.5% present) unless an explicit count is set in the
    arm's env variable (MEDGEMMA_ALLOW_MISSING, CLINFUSION_ALLOW_MISSING), lists them in <out>/missing.tsv and does not
    pad: reports.csv / rate_arm.csv hold generated rows only (the scoring stage pads missing volumes as empty reports).
Infrastructure failures (model load, CUDA missing, 5 consecutive failures, a stale out dir) never reach record(); they
fail the shard as before. A record survives restarts; delete parts/<tag>.failed.tsv to give its volumes a fresh start.
Stdlib only.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

FAIL_TOLERANCE = 0.01
FAIL_ATTEMPTS = 2
MERGE_TOLERANCE = 0.005
COLUMNS = ["VolumeName", "error", "attempts"]


def part_tag(shard=None):
    """common.ctrate.part_tag for a shard / whole-list run (no --limit / --volumes)."""
    return "all" if not shard else str(shard).replace("/", "of")


def failed_path(out, tag):
    return Path(out) / "parts" / f"{tag}.failed.tsv"


def read(out, tag=None):
    """VolumeName -> (attempts, error) from parts/<tag>.failed.tsv (every part's if tag is None)."""
    parts = Path(out) / "parts"
    paths = [failed_path(out, tag)] if tag else (sorted(parts.glob("*.failed.tsv")) if parts.is_dir() else [])
    recs = {}
    for p in paths:
        if p.is_file():
            with open(p, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f, delimiter="\t"):
                    recs[r["VolumeName"]] = (int(r.get("attempts") or 0), r.get("error") or "")
    return recs


def transient(error):
    return "out of memory" in error.lower() or "OutOfMemoryError" in error


def shard_tolerance(n):
    return max(1, int(FAIL_TOLERANCE * n))


def tolerated(left, recs, n, allow=None):
    """True iff every volume in `left` (no row) is a recorded failure and they are <= max(1, 1%) of the n volumes, or
    <= `allow` (the arm's explicit env count, env_count()) when that is larger."""
    cap = shard_tolerance(n) if allow is None else max(shard_tolerance(n), allow)
    return all(recs.get(v, (0, ""))[0] >= FAIL_ATTEMPTS for v in left) and len(left) <= cap


def record(out, tag, vols, done, fails, allow=None):
    """After a completed run of `vols` (part `tag`; `done` = volumes with a row in any part, `fails` = VolumeName ->
    error of this run's failures): update parts/<tag>.failed.tsv. Returns (left, tolerated(left, allow=allow))."""
    done = set(done)
    recs = {v: r for v, r in read(out, tag).items() if v not in done}
    for v, err in fails.items():
        if v not in done:
            err = " ".join(str(err).split())[:300]
            recs[v] = (recs.get(v, (0, ""))[0] + (0 if transient(err) else 1), err)
    p = failed_path(out, tag)
    if recs:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            w.writerow(COLUMNS)
            w.writerows([v, e, n] for v, (n, e) in sorted(recs.items()))
        tmp.replace(p)
    elif p.exists():
        p.unlink()
    left = [v for v in vols if v not in done]
    return left, tolerated(left, recs, len(vols), allow)


def env_count(name):
    """An explicit-count override (int) from the environment, None when unset."""
    v = (os.environ.get(name) or "").strip()
    return int(v) if v else None


def merge_allowed(n, env_name):
    """Missing volumes a merge of n volumes accepts: the env override if set, else max(1, 0.5% of n)."""
    env = env_count(env_name)
    return env if env is not None else max(1, int(MERGE_TOLERANCE * n))


def reasons(out, missing):
    """VolumeName -> why it is missing (the failure record's error, else 'no row (not recorded as failed)')."""
    recs = read(out)
    return {v: (f"{recs[v][1]} [{recs[v][0]} failed runs]" if v in recs else "no row (not recorded as failed)")
            for v in missing}


def write_missing(out, why):
    """<out>/missing.tsv (VolumeName, reason), header only when nothing is missing."""
    with open(Path(out) / "missing.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["VolumeName", "reason"])
        w.writerows([v, r] for v, r in why.items())
