"""In-house smoke test of the AdaRAG-CT runner (launcher job adaragct.smoke_inhouse; it gates the in-house feature shards):
the pick.smoke_volumes() set (flip_z=1 L,P,I with a '-' name, flip_z=0 L,P,S, one odd header code) through the
production path -- extract_features.py --mode prod (selected recipe, vista_zfix labels), build_index.py, infer.py (the
official generator) -- into separate smoke dirs. The production feature / index / output dirs are never touched.

  features + index (in-house image-derived data)    --feat-dir / --index-dir, under cfg["derived"] (restricted tree)
  volumes.txt, reports (parts/), coverage, verdict  --out-dir (runs/.../inhouse_rerun/adaragct/smoke_inhouse)

Pass iff every step exits 0 and every volume has a production feature NPZ (selected recipe, current flip_z, CT-CLIP
vector) and a report of >= 20 words that reads as English (>= 98% ASCII, English function words outnumber German ones
2:1) and holds no [RAG] / <|...|> / organ / task tokens. Verdict: <out-dir>/smoke_inhouse.json (passed, reasons, per volume),
pinned to the selection digest and the orientation table's sha256 (either changes -> the smoke re-runs).

    python smoke_inhouse.py --selection SEL --zfix TSV --feat-dir D --index-dir D --out-dir D [--volumes-file F]
    python3 smoke_inhouse.py --check --selection SEL --zfix TSV --out-dir D        (stdlib only: the launcher's done check)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EB = HERE.parent
sys.path.insert(0, str(HERE))
import markers  # noqa: E402  (stdlib)

MIN_WORDS = 20
SPECIAL = re.compile(r"\[/?RAG\]|<\|[^<>|]{1,40}\|>|</?(?:whole_ct|lung|heart|esophagus|aorta|report_generation|"
                     r"long_answer|short_answer|multiple_choice|s|unk|pad|image)>")
EN = {"the", "and", "of", "is", "are", "no", "with", "there", "not", "or", "to", "seen", "normal", "left", "right",
      "both", "within", "limits", "evidence", "observed", "lung", "lungs", "heart"}
DE = {"der", "die", "das", "und", "ist", "sind", "kein", "keine", "mit", "nicht", "im", "bei", "beidseits",
      "unauffällig", "links", "rechts", "lunge", "herz", "befund", "eine", "ein", "zum", "vom"}
VERDICT = "smoke_inhouse.json"


def log(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + str(msg), flush=True)


def report_problems(text):
    """-> list of reasons why `text` is not a usable English report (empty list = fine)."""
    t = (text or "").strip()
    if not t:
        return ["empty report"]
    probs = []
    words = re.findall(r"[^\W\d_]+", t.lower())
    if len(words) < MIN_WORDS:
        probs.append(f"{len(words)} words (< {MIN_WORDS})")
    tok = sorted(set(SPECIAL.findall(t)))
    if tok:
        probs.append(f"special tokens {tok[:5]}")
    asc = sum(c.isascii() for c in t) / len(t)
    en, de = sum(w in EN for w in words), sum(w in DE for w in words)
    if asc < 0.98 or en < 3 or en < 2 * de:
        probs.append(f"not English (ascii {asc:.2f}, English/German function words {en}/{de})")
    return probs


def feature_problems(npz, digest, flip):
    """-> reasons why the production NPZ of one volume is missing or not from the selected recipe / current flip_z."""
    import numpy as np
    if not Path(npz).is_file():
        return ["no feature NPZ"]
    try:
        z = np.load(npz, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        probs = []
        if meta.get("selection_digest") != digest:
            probs.append(f"recipe digest {meta.get('selection_digest')} != selection {digest}")
        if meta.get("flip_z") != flip:
            probs.append(f"flip_z {meta.get('flip_z')} != orientation table {flip}")
        if "ct_clip_max" not in z.files or not np.isfinite(z["ct_clip_max"]).all():
            probs.append("no CT-CLIP vector")
        if "present" in z.files and not np.asarray(z["present"]).any():
            probs.append("no organ feature (all four zero-filled)")
        return probs
    except Exception as e:  # noqa: BLE001
        return [f"unreadable NPZ: {type(e).__name__}: {e}"]


def reports(out_dir):
    """VolumeName -> generated report, from <out_dir>/parts/*.raw.jsonl (as written by ctrate.ReportWriter)."""
    rows = {}
    for p in sorted((Path(out_dir) / "parts").glob("*.raw.jsonl")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                rows.setdefault(r.get("VolumeName"), r.get("report") or "")
    return rows


def evaluate(vols, feat_dir, out_dir, digest, flips, rcs):
    per, reasons = {}, [f"FAIL step {k} exited {rc}" for k, rc in rcs.items() if rc != 0]
    rep = reports(out_dir)
    for v in vols:
        stem = v[:-7] if v.endswith(".nii.gz") else v
        fp = feature_problems(Path(feat_dir) / f"{stem}.npz", digest, flips[v])
        rp = report_problems(rep[v]) if v in rep else ["no report"]
        per[v] = {"flip_z": flips[v], "features_ok": not fp, "report_ok": not rp, "problems": fp + rp,
                  "words": len((rep.get(v) or "").split()), "report_head": (rep.get(v) or "")[:200]}
        reasons += [f"FAIL {v}: {x}" for x in fp + rp]
    passed = not reasons and bool(vols)
    if passed:
        reasons = [f"ok {len(vols)} volumes: features from the selected recipe + English reports without special tokens"]
    return passed, reasons, per


def check(a):
    """Launcher done check (stdlib): a passed verdict for the current selection and orientation table."""
    try:
        s = json.loads((Path(a.out_dir) / VERDICT).read_text())
        ok = (s.get("passed") is True and s.get("selection_digest") == markers.sel_digest(a.selection)
              and s.get("zfix_sha256") == markers.file_sha256(a.zfix))
    except (OSError, ValueError, KeyError, TypeError):
        return 1
    return 0 if ok else 1


def run_step(name, argv):
    """One runner script as a child process (same interpreter and environment: GPU, TMPDIR, HF offline)."""
    log(f"step {name}: {' '.join(map(str, argv))}")
    t0 = time.time()
    rc = subprocess.run([sys.executable, "-u"] + [str(x) for x in argv], cwd=str(HERE)).returncode
    log(f"step {name}: exit {rc} after {time.time() - t0:.0f}s")
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selection", required=True)
    ap.add_argument("--zfix", required=True, help="orientation table (zfix.tsv)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--feat-dir", help="smoke feature NPZs (restricted derived tree)")
    ap.add_argument("--index-dir", help="smoke index (restricted derived tree)")
    ap.add_argument("--volumes-file", default=None, help="instead of pick.smoke_volumes() (tests)")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.check:
        return check(a)
    if not (a.feat_dir and a.index_dir):
        ap.error("--feat-dir and --index-dir are required (except with --check)")
    out, fd, ix = Path(a.out_dir), Path(a.feat_dir), Path(a.index_dir)
    if a.volumes_file:
        vols = [l.strip() for l in Path(a.volumes_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        sys.path.insert(0, str(EB))
        from inhouse_rerun import pick
        vols = pick.smoke_volumes(a.zfix)
    os.environ["INHOUSE_ZFIX_TABLE"] = str(Path(a.zfix).resolve())   # children: the same table as the verdict pins
    sys.path.insert(0, str(EB))
    from inhouse_rerun import orient
    orient.TABLE = Path(a.zfix)
    orient._table.cache_clear()
    flips = {v: bool(orient.flip_z(v)) for v in vols}
    digest, zsha = markers.sel_digest(a.selection), markers.file_sha256(a.zfix)
    # a fresh run every time: earlier smoke outputs go (only these smoke dirs, never the production ones)
    (out / VERDICT).unlink(missing_ok=True)
    for d in (fd, ix, out / "parts", out / "index"):
        shutil.rmtree(d, ignore_errors=True)
    for d in (out, fd, ix):
        d.mkdir(parents=True, exist_ok=True)
    vf = out / "volumes.txt"
    vf.write_text("".join(v + "\n" for v in vols), encoding="utf-8")
    log(f"smoke set ({len(vols)}): " + ", ".join(f"{v} (flip_z={int(flips[v])})" for v in vols))
    steps = [("extract", ["extract_features.py", "--cohort", "inhouse", "--mode", "prod", "--selection", a.selection,
                          "--volumes-file", vf, "--out-dir", fd]),
             ("index", ["build_index.py", "--cohort", "inhouse", "--features", fd, "--out", ix, "--stats-dir",
                        out / "index", "--selection", a.selection, "--volumes-file", vf]),
             ("generate", ["infer.py", "--cohort", "inhouse", "--index-dir", ix, "--selection", a.selection,
                           "--volumes-file", vf, "--out-dir", out, "--arm", "adaragct_8b_smoke_inhouse"])]
    rcs = {}
    for name, args in steps:
        rcs[name] = run_step(name, args)
        if rcs[name] != 0:
            break
    passed, reasons, per = evaluate(vols, fd, out, digest, flips, rcs)
    s = {"passed": passed, "reasons": reasons, "volumes": per, "steps": rcs, "selection": str(a.selection),
         "selection_digest": digest, "zfix": str(a.zfix), "zfix_sha256": zsha, "feat_dir": str(fd), "index_dir": str(ix),
         "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    tmp = out / f".{VERDICT}.tmp"
    tmp.write_text(json.dumps(s, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(out / VERDICT)
    for v, r in per.items():
        log(f"  {v}: flip_z={int(r['flip_z'])} features {'ok' if r['features_ok'] else 'BAD'} report "
            f"{'ok' if r['report_ok'] else 'BAD'} ({r['words']} words) {'; '.join(r['problems'])}")
    log(f"AdaRAG-CT in-house smoke {'PASSED' if passed else 'FAILED'}: " + "; ".join(reasons) + f" -> {out / VERDICT}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
