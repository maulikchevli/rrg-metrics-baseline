"""Small CPU helpers for the scoring stages (score.sh): staging, completeness gates, input stamps, progress, the CT-RATE
CT-FineBench chance input and gain. Every path comes in on the command line; nothing here knows the launcher layout.

    tools.py stage      --src rate_arm.csv --dst rate_de/arms/<stem>.csv --rate-out rate_de/rate_out/rate_<stem>
                        --manifest <csv> --record <json> [--min-frac 0.99]
    tools.py ct-stage   --reports <reports.csv> --vols <ctrate_val_1564.txt> --out <staged csv> --record <json>
                        [--min-frac 0.99]
    tools.py staged-ok  --src <arm file> --dst <staged file> --record <staged json>   exit 0 = staged file is current
    tools.py rate-gate  --csv <staged csv> --final <final_results.json> --gt <gt_labels.csv> --q2l <sidecar json>
                        --record <json> [--min-frac 0.995]
    tools.py n-gate     --file <json> --path a.b.c --expect N [--label txt]   exit 0 = the integer at the path equals N
    tools.py stamp      --out <stamp json> --inputs f1 [f2 ...]          (sha256 of every input)
    tools.py stamp-ok   --out <stamp json> --inputs f1 [f2 ...] [--need o1 o2 ...]   exit 0 = outputs current
    tools.py json-has   --file <json> --path a.b.c                         exit 0 = key path present, value truthy
    tools.py rows       --csv <csv> [--total N]                            prints <rows>/<total>
    tools.py rate-progress --dir rate_out/rate_<stem>                     prints <RATE stages done>/5
    tools.py null-csv   --reports <reports.csv> --vols <ctrate_val_1564.txt> --out <null csv>
    tools.py c3         --obs <per_scan/<s>_ctfb.json> --null <per_scan/<s>__null_ctfb.json>
                        --control <stored control__chance_ctfb.json> --out <json>

Missing studies (stage, ct-stage): a cohort study the arm has no row for is staged as a row with an EMPTY
generated_report, so every column (RATE-87 labels, CRG, measurement, location, sizes, CT-FineBench) scores the full
cohort (2,953 in-house volumes / 1,564 CT-RATE volumes) and the n-gates compare with the cohort size. The arm needs >= 99%
of the cohort as its own rows (--min-frac; score.sh: SCORING_MIN_COVERAGE). How each scorer treats such a row:
  RATE     rate_src/cli.py:108-114 reads the CSV with pandas.read_csv: an empty field becomes NaN and every prompt gets the
           text "nan" (str.format); nothing is dropped and nothing crashes (questions are asked on the raw report,
           engine.py:313-330), so the study is answered (expected: no finding). No stored in-house arm had an empty
           report (all 33 readable rate_de/arms/*.csv checked 2026-11-22), so this code path is the only precedent; an
           arm's own empty reports already take it.
  CTFB     ctfinebench_eval.run_config scores reports.get(v, ""): an empty row and a missing row are the same (0 unless the
           judge finds the answer in an empty report).
  location / sizes / paper metrics   the scorers read missing studies as "" already (score_loc, common.reports).
  RadBERT (CT-RATE)                  ci_normalize keeps the row; the labeler sees an empty string.
Padded rows are appended after the arm's own rows (manifest / ctrate_val_1564.txt order); an arm without missing studies
is staged byte-identical. The record lists n_generated, n_padded_missing, n_empty (empty reports among the arm's rows)
and every padded study.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import time
from pathlib import Path

csv.field_size_limit(10 ** 9)
REPO = Path(__file__).resolve().parents[3]
STORY = REPO / "evaluation/story_checks"


# ------------------------------------------------------------------ io
def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(p, obj):
    """atomic: readers (summary hook) never see a half-written file"""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, p)


def read_rows(path, key_col):
    """[(key, report)] in file order (csv module: reports contain newlines, never wc -l)"""
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        if key_col not in (r.fieldnames or []) or "generated_report" not in (r.fieldnames or []):
            raise SystemExit(f"{path}: expected columns {key_col},generated_report, got {r.fieldnames}")
        return [(row[key_col], row["generated_report"] or "") for row in r]


def fail(msg, record=None, info=None):
    print(f"[scoring] FAIL: {msg}", flush=True)
    if record:
        write_json(record, {**(info or {}), "ok": False, "error": msg, "time": time.strftime("%F %T")})
    sys.exit(1)


# ------------------------------------------------------------------ staging (both cohorts)
def padded(src: Path, key_col: str, cohort: list, min_frac: float, record):
    """-> (bytes to stage, info): the arm's file unchanged, plus one empty-report row per cohort study it lacks"""
    rows = read_rows(src, key_col)
    keys = [k for k, _ in rows]
    have = set(keys)
    miss = [x for x in cohort if x not in have]
    info = {"src": str(src), "cohort": len(cohort), "n_generated": len(rows), "unique": len(have),
            "n_empty": sum(1 for _, t in rows if not t.strip()), "n_padded_missing": len(miss), "padded": miss,
            "coverage": round(len(rows) / max(1, len(cohort)), 5), "min_coverage": min_frac,
            "src_sha256": sha256(src)}
    if len(have) != len(keys):
        fail(f"{src}: duplicate {key_col}s ({len(keys) - len(have)})", record, info)
    extra = sorted(have - set(cohort))
    if extra:
        fail(f"{src}: {len(extra)} {key_col}s not in the cohort list, e.g. {extra[:3]}", record, info)
    if len(rows) < min_frac * len(cohort):
        fail(f"{src}: the arm has rows for only {len(rows)} of {len(cohort)} cohort studies (< {min_frac:.1%}; "
             f"SCORING_MIN_COVERAGE); not scoring an incomplete arm", record, info)
    data = src.read_bytes()
    if miss:
        with open(src, newline="", encoding="utf-8") as f:
            fields = csv.DictReader(f).fieldnames
        eol = "\r\n" if b"\r\n" in data[:4096] else "\n"
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=fields, lineterminator=eol)
        w.writerows({key_col: k, "generated_report": ""} for k in miss)
        if data and not data.endswith(b"\n"):
            data += eol.encode()
        data += buf.getvalue().encode("utf-8")
    info["n_staged"] = len(rows) + len(miss)
    info["sha256"] = hashlib.sha256(data).hexdigest()
    return data, info


def cmd_stage(a):
    """in-house: rate_arm.csv (+ padding) -> rate_de/arms/<stem>.csv, written once (never over an existing file)"""
    src, dst, rate_out = Path(a.src), Path(a.dst), Path(a.rate_out)
    if not src.is_file():
        fail(f"{src} missing (merge job not finished?)", a.record)
    with open(a.manifest, newline="", encoding="utf-8") as f:
        man = [r["VolumeName"] for r in csv.DictReader(f)]
    man_acc = [v[:-7] if v.endswith(".nii.gz") else v for v in man]
    data, info = padded(src, "accnr", man_acc, a.min_frac, a.record)
    info.update(dst=str(dst), manifest=len(man_acc))
    if dst.exists():
        if sha256(dst) != info["sha256"]:
            fail(f"{dst} exists with DIFFERENT content: RATE/CTFB would score the old file. Regenerated arms need a new "
                 f"stem (registry.py); never overwrite the arm CSVs.", a.record, info)
        info["copied"] = False
    else:
        if rate_out.exists():
            fail(f"{rate_out} exists although {dst} does not: run_german_f1.sh would reuse it. Refusing.", a.record, info)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        try:
            os.link(tmp, dst)                     # fails if dst appeared meanwhile: never overwrite
        finally:
            tmp.unlink(missing_ok=True)
        if sha256(dst) != info["sha256"]:
            fail(f"copy check failed for {dst}", a.record, info)
        info["copied"] = True
    info.update(ok=True, time=time.strftime("%F %T"))
    write_json(a.record, info)
    print(f"[scoring] staged {dst.name}: {info['n_generated']}/{len(man_acc)} volumes from the arm, "
          f"{info['n_padded_missing']} missing padded with an empty report, {info['n_empty']} empty reports"
          + (" (copied)" if info["copied"] else " (already staged, identical)"), flush=True)


def cmd_ct_stage(a):
    """CT-RATE: reports.csv (+ padding) -> the stage's own copy (a file of this launcher; rewritten when it changes)"""
    src, out = Path(a.reports), Path(a.out)
    if not src.is_file():
        fail(f"{src} missing (merge job not finished?)", a.record)
    vols = [v.strip() for v in open(a.vols) if v.strip()]
    data, info = padded(src, "VolumeName", vols, a.min_frac, a.record)
    info.update(dst=str(out), expected=len(vols))
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.is_file() or sha256(out) != info["sha256"]:
        tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, out)
    info.update(ok=True, time=time.strftime("%F %T"))
    write_json(a.record, info)
    print(f"[scoring] CT-RATE reports staged: {info['n_generated']}/{len(vols)} volumes from the arm, "
          f"{info['n_padded_missing']} missing padded with an empty report, {info['n_empty']} empty -> {out}", flush=True)


def cmd_staged_ok(a):
    """exit 0 iff the stage succeeded for the arm file as it is now and the staged file is what it wrote"""
    try:
        rec = json.load(open(a.record))
        if not rec.get("ok") or rec.get("src_sha256") != sha256(a.src) or rec.get("sha256") != sha256(a.dst):
            sys.exit(1)
    except (OSError, ValueError):
        sys.exit(1)


# ------------------------------------------------------------------ RATE completeness
def answered_accnrs(final_json, q2l) -> set:
    """accnrs with at least one mapped Yes/No answer: what ci_inhouse_rate87._question_matrix keeps"""
    data = json.load(open(final_json))
    out = set()
    for acc, scan in data.items():
        qa = (scan or {}).get("qa_results") or {}
        if any(q in q2l for items in qa.values() for it in items for q in it):
            out.add(str(acc))
    return out


def cmd_rate_gate(a):
    q2l = json.load(open(a.q2l))
    rows = read_rows(a.csv, "accnr")
    with open(a.gt, newline="") as f:
        gt = {r["accnr"] for r in csv.DictReader(f)}
    staged = {k for k, _ in rows}
    nonempty = {k for k, t in rows if t.strip()}
    want = staged & gt
    info = {"staged": len(staged), "staged_in_gt": len(want), "nonempty_in_gt": len(nonempty & gt)}
    if not Path(a.final).is_file():
        fail(f"{a.final} missing: RATE did not finish this arm (see rate_de/results/rate_<stem>.log)", a.record, info)
    ans = answered_accnrs(a.final, q2l)
    foreign = ans - staged
    info.update(answered=len(ans & want), foreign=len(foreign), not_answered=sorted(want - ans)[:20])
    if foreign:
        fail(f"{len(foreign)} answered accnrs are not in the staged CSV: wrong rate_out dir?", a.record, info)
    need = a.min_frac * len(want)
    if len(ans & want) < need:
        fail(f"RATE answered {len(ans & want)} of {len(want)} studies (< {a.min_frac:.1%}): run_german_f1.sh accepts 90%, "
             f"labels would silently drop studies", a.record, info)
    info.update(ok=True, time=time.strftime("%F %T"))
    write_json(a.record, info)
    print(f"[scoring] RATE gate ok: {len(ans & want)}/{len(want)} studies answered", flush=True)


def cmd_n_gate(a):
    """the integer at --path of --file must equal --expect (cohort size, or 0 for a count of missing predictions)"""
    try:
        x = json.load(open(a.file))
        for k in a.path.split("."):
            x = x[k]
        n = int(x)
    except (OSError, ValueError, KeyError, TypeError) as e:
        fail(f"{a.file}: no integer at {a.path} ({type(e).__name__}: {e})")
    if n != a.expect:
        fail(f"{a.label or a.path} = {n} in {a.file}, expected {a.expect}")
    print(f"[scoring] {a.label or a.path} = {n} ok", flush=True)


# ------------------------------------------------------------------ stamps
def cmd_stamp(a):
    write_json(a.out, {"inputs": {str(p): sha256(p) for p in a.inputs}, "time": time.strftime("%F %T")})


def cmd_stamp_ok(a):
    try:
        st = json.load(open(a.out))["inputs"]
        for p in a.inputs:
            if st.get(str(p)) != sha256(p):
                sys.exit(1)
        for o in a.need or []:
            if not Path(o).is_file() or Path(o).stat().st_size == 0:
                sys.exit(1)
    except (OSError, ValueError, KeyError):
        sys.exit(1)


def cmd_json_has(a):
    """exit 0 if the key path exists and its value is truthy"""
    try:
        x = json.load(open(a.file))
        for k in a.path.split("."):
            x = x[k]
    except (OSError, ValueError, KeyError, TypeError):
        sys.exit(1)
    if not x:
        sys.exit(1)


def cmd_rows(a):
    try:
        with open(a.csv, newline="", encoding="utf-8") as f:
            n = sum(1 for _ in csv.reader(f)) - 1
    except OSError:
        n = 0
    print(f"{max(n, 0)}/{a.total}")


def cmd_rate_progress(a):
    d = Path(a.dir)
    files = ["no_comparisons.csv", "findings.csv", "category_findings.csv", "questions.csv", "final_results.json"]
    print(f"{sum((d / f).exists() for f in files)}/{len(files)}")


# ------------------------------------------------------------------ CT-FineBench chance (C3) for a new CT-RATE arm
def _study(v):
    return re.sub(r"_\d+$", "", v.replace(".nii.gz", ""))


def _recon(v):
    m = re.search(r"_(\d+)$", v.replace(".nii.gz", ""))
    return int(m.group(1)) if m else 0


def cmd_null_csv(a):
    """C3_ctfb_null/build_null_inputs.py for one arm: study i gets the arm's report for study d[i], d = the first of
    common.derangements(1564, 100) over the sorted study keys (the paper's null pairing for every system)."""
    sys.path.insert(0, str(STORY))
    import common as C
    vol_of = {_study(v.strip()): v.strip() for v in open(a.vols) if v.strip()}
    keys = sorted(vol_of)
    d = C.derangements(len(keys), 100)[0]
    best = {}
    for v, p in read_rows(a.reports, "VolumeName"):          # lowest reconstruction per study, as ci_ctfb
        s = _study(v)
        if s not in best or _recon(v) < _recon(best[s][0]):
            best[s] = (v, p)
    pred = {s: p for s, (_, p) in best.items()}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["VolumeName", "generated_report"])
        for i, s in enumerate(keys):
            w.writerow([vol_of[s], pred.get(keys[d[i]], "")])
    os.replace(tmp, out)
    print(f"[scoring] null input: {len(keys)} studies ({sum(1 for p in pred.values() if p.strip())} non-empty reports) "
          f"-> {out}", flush=True)


def c3_entry(obs_p, null_p, ctrl_p):
    """run_c3.py for one system: CTFB micro with the per-system null and the chance-corrected gain (CIs: patient-level
    bootstrap over the studies with questions, score and null on the same draws; common.boot_weights)."""
    import numpy as np
    sys.path.insert(0, str(STORY))
    import common as C

    def per_study(p):
        return {s: (float(np.sum(v)), len(v)) for s, v in json.load(open(p))["per_study"].items()}

    ctrl, obs, nul = per_study(ctrl_p), per_study(obs_p), per_study(null_p)
    studies = sorted(ctrl)
    if not set(obs) == set(nul) == set(ctrl):
        raise SystemExit(f"study sets differ: obs {len(obs)} null {len(nul)} control {len(ctrl)}")
    if not all(obs[s][1] == nul[s][1] == ctrl[s][1] for s in studies):
        raise SystemExit("QA counts differ between observed, null and control")
    n = np.array([ctrl[s][1] for s in studies], float)
    W = C.boot_weights(studies)
    o = np.array([obs[s][0] for s in studies])
    u = np.array([nul[s][0] for s in studies])
    pct = lambda a_, b_: 100.0 * a_ / b_  # noqa: E731
    sc, nu = pct(o.sum(), n.sum()), pct(u.sum(), n.sum())
    bo = pct(C.bsum(W, o), C.bsum(W, n))
    bu = pct(C.bsum(W, u), C.bsum(W, n))
    return {"score": sc, "score_ci": C.ci(bo), "null": nu, "null_ci": C.ci(bu), "net": sc - nu, "net_ci": C.ci(bo - bu),
            "net_norm": 100 * (sc - nu) / (100 - nu), "net_norm_ci": C.ci(100 * (bo - bu) / (100 - bu)),
            "n_studies": len(studies), "n_qa": int(n.sum())}


def cmd_c3(a):
    e = c3_entry(a.obs, a.null, a.control)
    write_json(a.out, e)
    print(f"[scoring] CTFB {e['score']:.1f} null {e['null']:.1f} gain {e['net_norm']:.1f} "
          f"[{e['net_norm_ci'][0]:.1f}, {e['net_norm_ci'][1]:.1f}] -> {a.out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("stage")
    for k in ("src", "dst", "rate-out", "manifest", "record"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--min-frac", type=float, default=0.99)
    p = sp.add_parser("ct-stage")
    for k in ("reports", "vols", "out", "record"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--min-frac", type=float, default=0.99)
    p = sp.add_parser("staged-ok")
    for k in ("src", "dst", "record"):
        p.add_argument(f"--{k}", required=True)
    p = sp.add_parser("rate-gate")
    for k in ("csv", "final", "gt", "q2l", "record"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--min-frac", type=float, default=0.995)
    p = sp.add_parser("n-gate")
    for k in ("file", "path"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--expect", type=int, required=True)
    p.add_argument("--label", default="")
    for name in ("stamp", "stamp-ok"):
        p = sp.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--inputs", nargs="+", required=True)
        p.add_argument("--need", nargs="*")
    p = sp.add_parser("json-has")
    p.add_argument("--file", required=True)
    p.add_argument("--path", required=True)
    p = sp.add_parser("rows")
    p.add_argument("--csv", required=True)
    p.add_argument("--total", required=True)
    p = sp.add_parser("rate-progress")
    p.add_argument("--dir", required=True)
    p = sp.add_parser("null-csv")
    for k in ("reports", "vols", "out"):
        p.add_argument(f"--{k}", required=True)
    p = sp.add_parser("c3")
    for k in ("obs", "null", "control", "out"):
        p.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    {"stage": cmd_stage, "ct-stage": cmd_ct_stage, "staged-ok": cmd_staged_ok, "rate-gate": cmd_rate_gate,
     "n-gate": cmd_n_gate, "stamp": cmd_stamp,
     "stamp-ok": cmd_stamp_ok, "json-has": cmd_json_has, "rows": cmd_rows, "rate-progress": cmd_rate_progress,
     "null-csv": cmd_null_csv, "c3": cmd_c3}[a.cmd](a)


if __name__ == "__main__":
    main()
