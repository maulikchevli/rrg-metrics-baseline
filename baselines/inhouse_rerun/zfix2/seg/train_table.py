"""zfix2_seg.table: orientation table of the in-house TRAIN cohort (train_env.TRAIN_TABLE: accnr, flip_z, source) for
all 3,091 train_env.train_cohort() accnrs, by the phase-1 rule.

Phase 1 (test cohort): vista_content_table.py measures, per ORIGINAL VISTA label, which way raw k runs anatomically (organ
order: liver vs trachea / lungs, heart vs trachea; organ positions follow the tissue even when VISTA saw the scan upside
down) and make_zfix.py sets flip_z = (content direction != the header's third axis); a volume without a clear vote gets
the majority decision of the confidently voted volumes with the same header code. Both scripts hardcode the test cohort
(VISTA dir inhouse_test, test manifest, output paths), so this module runs the SAME per-volume function
(vista_content_table.one, its module-level VISTA dir pointed at VISTA_TRAIN_ORIG) and applies make_zfix.py's rule
(parameterized copy of its 15-line loop, `decide` below) to the train cohort.

Header code per accnr (the rule's key): the original label's header code (as phase 1), else the NIfTI's (manifest
nifti_path), else the NPZ's: the 53 report-only accnrs have no NIfTI and no VISTA label; their stored COLIPRI tokens came
from common.NPZ_DIR/<acc>.npz (direction / spacing / origin in LPS; the NIfTIs were written from the same NPZs by
the npz_or_dicom_to_nifti._sitk_from_npz, so the NIfTI code = aff2axcodes(diag(-1,-1,1) @ LPS affine)). The job reads
the NPZ header of every accnr it can and gates on NPZ code == label / NIfTI code for the manifest scans.

Rule (make_zfix.py --rule content), in order:
  vista_content        clear content vote from the original label: flip_z = (content direction != header's third axis)
  majority_<code>      no clear vote (no label: report-only, or label unreadable / ambiguous): majority flip_z of the
                       confidently voted train volumes with the same header code
  majority_k<S|I>      EXTENSION (phase 1 would keep the header, 'unknown_header_kept'): a header code with no voted
                       volume at all -> majority over the voted volumes whose header's third axis letter is the same
  unknown_header_kept  header code known but its third axis is not S|I (non-axial) and no vote: flip_z 0, as phase 1
                       (covered; listed in the summary)
  no_header            no header code at all (label, NIfTI and NPZ unreadable): flip_z 0 but NOT covered -> job fails

Gate (the job FAILS and leaves TRAIN_TABLE untouched, writing <table>.candidate.tsv instead, unless --force):
  coverage == 1          every cohort accnr has a row with a header code (no no_header, no duplicates)
  LPI flip rate >= 0.95  test cohort: 2,444 / 2,445 (0.9996); a train cohort from the same scanners must agree
  LPS flip rate <= 0.05  test cohort: 0 / 499
  content share >= 0.90  manifest accnrs decided by their own label's vote (test: 2,935 / 2,953 = 0.994)
  label code == NIfTI code >= 0.99, NPZ code == label / NIfTI code >= 0.99 (each applied with >= 50 pairs; the NPZ one
                         validates the header codes the report-only accnrs are decided by)

Outputs (text only, next to TRAIN_TABLE in runs/external_baselines/inhouse_rerun/orientation/):
  zfix_train.tsv                 accnr, flip_z, source (train_cohort() order, deterministic: an identical rebuild keeps
                                 its sha256, so VISTA index / seg plan pinned to it stay fresh)
  zfix_train.vista_content.tsv   vista_content_table.one() columns + header_label / header_nifti / header_npz /
                                 header (used) / header_src / in_manifest / flip_z / source
  zfix_train.summary.{json,txt}  gate criteria (value, threshold, op, pass, margin), counts by header code x flip_z x
                                 source, flip rates per header code (train vs test), header agreement, report-only block

    <VISTA venv python> train_table.py build [--workers 48] [--force]
    python3 train_table.py check          done check (stdlib): summary accepted for the current table, table == cohort,
                                          table newer than its inputs (cohort CSVs, original labels, report-only NPZs,
                                          this file, vista_content_table.py, make_zfix.py)
    python3 train_table.py status
Overrides (tests): --table --vista-dir --npz-dir --manifest --reports (comma list) --test-table.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
IM = HERE.parents[1]                                   # inhouse_rerun
EB = IM.parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]
if str(EB) not in sys.path:
    sys.path.insert(0, str(EB))
from inhouse_rerun.zfix2 import train_env as T  # noqa: E402
from inhouse_rerun.zfix2.seg import common as C  # noqa: E402

VCT_PATH = IM / "vista_content_table.py"
MAKE_ZFIX_PATH = IM / "make_zfix.py"
TEST_TABLE = T.WORK / "orientation/zfix.tsv"
TEST_CONTENT = T.WORK / "orientation/vista_content_table.tsv"
G_COVERAGE = 1.0
G_LPI_FLIP = 0.95
G_LPS_FLIP = 0.05
G_CONTENT_SHARE = 0.90
G_AGREE = 0.99
MIN_N = 50


def log(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S] ") + str(msg), flush=True)


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _accs(p):
    return T._accs(Path(p))


def cohort(manifest, reports):
    """train_env.train_cohort() over the given CSVs (manifest order first, then report-only accnrs in report order)."""
    seen, out = set(), []
    for p in [manifest] + list(reports):
        for a in _accs(p):
            if a not in seen:
                seen.add(a)
                out.append(a)
    return out


def manifest_nifti(manifest):
    with open(manifest, newline="", encoding="utf-8") as f:
        return {r["VolumeName"].removesuffix(".nii.gz"): r["nifti_path"] for r in csv.DictReader(f)}


# ------------------------------------------------------------------------------------------------------- per volume
_VCT = None


def _vct(vista_dir):
    global _VCT
    if _VCT is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("zfix2_vista_content_table", VCT_PATH)
        _VCT = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_VCT)         # no side effects: its work is under `if __name__ == "__main__"`
    _VCT.VISTA = Path(vista_dir)               # the train labels instead of the hardcoded inhouse_test
    return _VCT


def axcode(ras_affine) -> str:
    import nibabel as nib
    return "".join(nib.aff2axcodes(ras_affine))


def npz_code(npz) -> str:
    """Header code of the NIfTI that the _sitk_from_npz writes from this NPZ: RAS = diag(-1,-1,1) @ LPS affine."""
    import numpy as np
    with np.load(npz) as z:                     # NpzFile: only the three small members are decompressed
        d = np.asarray(z["direction"], dtype=np.float64).reshape(3, 3)
        s = np.asarray(z["spacing"], dtype=np.float64).ravel()[:3]
        o = np.asarray(z["origin"], dtype=np.float64).ravel()[:3]
    A = np.eye(4)
    A[:3, :3] = d @ np.diag(s)
    A[:3, 3] = o
    return axcode(np.diag([-1.0, -1.0, 1.0, 1.0]) @ A)


def probe(t):
    """One accnr -> content row (vista_content_table.one on the original train label) + NIfTI / NPZ header codes."""
    acc, nifti, npz, vista_dir = t
    r = {"accnr": acc}
    lab = Path(vista_dir) / acc / f"{acc}_trans.nii.gz"
    if lab.is_file():
        c = _vct(vista_dir).one(acc)
        if "error" in c:
            r["label_error"] = c["error"][:200]
        else:
            r.update(c)
            r["header_label"] = c["header"]
    else:
        r["label_error"] = "no_label"
    if nifti:
        try:
            import nibabel as nib
            r["header_nifti"] = axcode(nib.load(nifti).affine)
        except Exception as e:  # noqa: BLE001
            r["nifti_error"] = f"{type(e).__name__}: {str(e)[:120]}"
    if npz:
        try:
            r["header_npz"] = npz_code(npz)
        except Exception as e:  # noqa: BLE001
            r["npz_error"] = f"{type(e).__name__}: {str(e)[:120]}"
    return r


# ------------------------------------------------------------------------------------------------------------ rule
def decide(rows: dict, accs: list):
    """make_zfix.py --rule content (+ the majority_k extension) over `accs`. rows: accnr -> probe() row with 'header'
    (the code used). -> (out [(acc, flip, source)], vote {code: Counter}, kvote {letter: Counter})."""
    vote, kvote = defaultdict(Counter), defaultdict(Counter)
    for r in rows.values():
        h, c = r.get("header_k_toward", ""), r.get("content_k_toward", "")
        if h in ("S", "I") and c in ("S", "I"):
            vote[r["header_label"]][int(h != c)] += 1
            kvote[h][int(h != c)] += 1
    out = []
    for acc in accs:
        r = rows.get(acc, {})
        code = r.get("header", "")
        h = code[2] if len(code) == 3 else ""
        c = r.get("content_k_toward", "")
        hl = r.get("header_k_toward", "")
        if hl in ("S", "I") and c in ("S", "I"):
            f, src = int(hl != c), "vista_content"
        elif h in ("S", "I") and vote.get(code):
            f, src = vote[code].most_common(1)[0][0], f"majority_{code}"
        elif h in ("S", "I") and kvote.get(h):
            f, src = kvote[h].most_common(1)[0][0], f"majority_k{h}"
        elif code:
            f, src = 0, "unknown_header_kept"
        else:
            f, src = 0, "no_header"
        out.append((acc, f, src))
    return out, vote, kvote


def excluded_overlap(accs):
    """how many of `accs` are in the train exclusion list (info only; None if unreadable)"""
    try:
        ex = {x.strip() for x in C.EXCLUDED_TRAIN.read_text().split() if x.strip()}
    except OSError:
        return None
    return sum(a in ex for a in accs)


def criterion(value, threshold, op=">="):
    ok = value is not None and (value >= threshold if op == ">=" else value <= threshold)
    margin = None if value is None else round((value - threshold) if op == ">=" else (threshold - value), 4)
    return {"value": value, "threshold": threshold, "op": op, "pass": bool(ok), "margin": margin}


def test_reference(test_table=TEST_TABLE, test_content=TEST_CONTENT):
    """Flip rates per header code of the phase-1 TEST table (text TSVs only)."""
    try:
        with open(test_content, newline="", encoding="utf-8") as f:
            hdr = {r["accnr"]: r.get("header", "") for r in csv.DictReader(f, delimiter="\t")}
        with open(test_table, newline="", encoding="utf-8") as f:
            tab = [(r["accnr"], r["flip_z"].strip()) for r in csv.DictReader(f, delimiter="\t")]
    except (OSError, KeyError):
        return {}
    by = defaultdict(Counter)
    for a, fz in tab:
        by[hdr.get(a, "?")][fz] += 1
    return {k: {"n": sum(c.values()), "flip_z=1": c["1"], "flip_rate": round(c["1"] / max(1, sum(c.values())), 4)}
            for k, c in sorted(by.items(), key=lambda kv: -sum(kv[1].values()))}


def cmd_build(a):
    t0 = time.time()
    table = Path(a.table)
    reports = [Path(x) for x in a.reports.split(",")]
    accs = cohort(a.manifest, reports)
    if Path(a.table) == T.TRAIN_TABLE and accs != T.train_cohort():
        raise SystemExit("[zfix2_seg.table] cohort over the given CSVs != train_env.train_cohort()")
    nif = manifest_nifti(a.manifest)
    in_man = set(nif)
    npz_dir = Path(a.npz_dir)
    items = [(acc, nif.get(acc, ""), str(npz_dir / f"{acc}.npz") if (npz_dir / f"{acc}.npz").is_file() else "",
              str(a.vista_dir)) for acc in accs]
    if not os.access(npz_dir, os.R_OK | os.X_OK):
        log(f"WARNING: NPZ dir {npz_dir} not readable: report-only accnrs cannot get a header code")
    log(f"{len(accs)} accnrs ({len(in_man)} manifest, {len(accs) - len(in_man & set(accs))} report-only); labels "
        f"{a.vista_dir}; NPZ headers {npz_dir} ({sum(bool(i[2]) for i in items)} present); {a.workers} workers")
    from multiprocessing import Pool
    with Pool(a.workers) as pool:
        res = pool.map(probe, items, chunksize=4)
    rows = {}
    for r in res:
        hs = [("label", r.get("header_label")), ("nifti", r.get("header_nifti")), ("npz", r.get("header_npz"))]
        src, code = next(((s, c) for s, c in hs if c), ("none", ""))
        r.update(header=code, header_src=src, in_manifest=int(r["accnr"] in in_man))
        rows[r["accnr"]] = r
    out, vote, kvote = decide(rows, accs)
    for acc, f, s in out:
        rows[acc].update(flip_z=f, source=s)

    # ------------------------------------------------------------------ summary + gate
    n = len(accs)
    decided = [x for x in out if x[2] != "no_header"]
    dup = n - len(set(accs))
    man = [x for x in out if x[0] in in_man]
    by_code = defaultdict(Counter)
    for acc, f, s in out:
        by_code[rows[acc]["header"] or "?"][f] += 1
    rate = {k: {"n": sum(c.values()), "flip_z=1": c[1], "flip_rate": round(c[1] / max(1, sum(c.values())), 4)}
            for k, c in sorted(by_code.items(), key=lambda kv: -sum(kv[1].values()))}

    def agree(k1, k2s):
        pairs = [(r[k1], next(r[k] for k in k2s if r.get(k))) for r in rows.values()
                 if r.get(k1) and any(r.get(k) for k in k2s)]
        bad = [(a1, a2) for a1, a2 in pairs if a1 != a2]
        return (round(1 - len(bad) / len(pairs), 4) if pairs else None), len(pairs), Counter(bad).most_common(5)
    ag_ln, n_ln, bad_ln = agree("header_label", ["header_nifti"])
    ag_np, n_np, bad_np = agree("header_npz", ["header_label", "header_nifti"])
    crit = {"coverage": criterion(round(len(decided) / n, 6) if n and not dup else 0.0, G_COVERAGE)}
    info = []
    if rate.get("LPI", {}).get("n", 0) >= MIN_N:
        crit["LPI_flip_rate"] = criterion(rate["LPI"]["flip_rate"], G_LPI_FLIP)
    else:
        info.append(f"LPI flip rate not applied: n={rate.get('LPI', {}).get('n', 0)} < {MIN_N}")
    if rate.get("LPS", {}).get("n", 0) >= MIN_N:
        crit["LPS_flip_rate"] = criterion(rate["LPS"]["flip_rate"], G_LPS_FLIP, "<=")
    else:
        info.append(f"LPS flip rate not applied: n={rate.get('LPS', {}).get('n', 0)} < {MIN_N}")
    crit["content_share_manifest"] = criterion(
        round(sum(s == "vista_content" for _, _, s in man) / len(man), 4) if man else None, G_CONTENT_SHARE)
    for name, (ag, nn) in (("header_label_eq_nifti", (ag_ln, n_ln)), ("header_npz_eq_label_or_nifti", (ag_np, n_np))):
        if nn >= MIN_N:
            crit[name] = criterion(ag, G_AGREE)
        else:
            info.append(f"{name} not applied: {nn} pairs < {MIN_N}")
    passed = all(c["pass"] for c in crit.values())
    accepted = passed or a.force
    reasons = [f"{'ok' if c['pass'] else 'FAIL'} {k}: {c['value']} (need {c['op']} {c['threshold']}, margin "
               f"{'n/a' if c['margin'] is None else format(c['margin'], '+g')})" for k, c in crit.items()]
    ronly = [x for x in out if x[0] not in in_man]
    counts = Counter((rows[acc]["header"] or "?", f, s) for acc, f, s in out)
    summ = {
        "passed": passed, "accepted": accepted, "forced": bool(a.force and not passed), "reasons": reasons,
        "info": info, "criteria": crit, "n": n, "n_manifest": len(man), "n_report_only": len(ronly),
        "n_flip_z1": sum(f for _, f, _ in out), "duplicates": dup,
        "counts_header_flip_source": {f"{h}/flip_z={f}/{s}": v for (h, f, s), v in sorted(counts.items(),
                                                                                         key=lambda kv: -kv[1])},
        "counts_source": dict(Counter(s for _, _, s in out).most_common()),
        "counts_header_src": dict(Counter(r["header_src"] for r in rows.values()).most_common()),
        "flip_rate_by_header": rate, "test_reference_flip_rate_by_header": test_reference(a.test_table, a.test_content),
        "votes_by_header": {k: {"flip_z=0": v[0], "flip_z=1": v[1]} for k, v in sorted(vote.items())},
        "votes_by_k": {k: {"flip_z=0": v[0], "flip_z=1": v[1]} for k, v in sorted(kvote.items())},
        "header_agreement": {"label_vs_nifti": {"rate": ag_ln, "n": n_ln, "mismatches": [list(x) for x in bad_ln]},
                             "npz_vs_label_or_nifti": {"rate": ag_np, "n": n_np, "mismatches": [list(x) for x in bad_np]}},
        "report_only": {"n": len(ronly), "header_src": dict(Counter(rows[x[0]]["header_src"] for x in ronly)),
                        "by_header_flip_source": dict(Counter(f"{rows[acc]['header'] or '?'}/flip_z={f}/{s}"
                                                              for acc, f, s in ronly).most_common()),
                        "in_excluded_list": excluded_overlap([x[0] for x in ronly]),
                        "note": "the broken-geometry exclusions (non-uniform slice spacing): no NIfTI in "
                                "MANIFEST_TRAIN and no train VISTA label; VISTA re-run and eff/nod masks cover "
                                "MANIFEST_TRAIN only (as the stored train data)"},
        "label_problems": dict(Counter((rows[acc].get("label_error") or "")[:40] for acc in accs
                                       if acc in in_man and rows[acc].get("label_error")).most_common(10)),
        "npz_problems": dict(Counter((r.get("npz_error") or "")[:60] for r in rows.values() if r.get("npz_error"))),
        "unknown": [acc for acc, _, s in out if s == "no_header"][:50],
        "kept_nonaxial": [acc for acc, _, s in out if s == "unknown_header_kept"][:50],
        "inputs": {"manifest": str(a.manifest), "reports": [str(x) for x in reports], "vista_dir": str(a.vista_dir),
                   "npz_dir": str(npz_dir), "rule": "make_zfix.py --rule content (+ majority_k extension)",
                   "content_fn": str(VCT_PATH)},
        "table": str(table), "seconds": round(time.time() - t0), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}

    # ------------------------------------------------------------------ write
    keys = []
    for r in res:
        keys += [k for k in r if k not in keys]
    lead = ["accnr", "flip_z", "source", "header", "header_src", "in_manifest", "header_label", "header_nifti", "header_npz"]
    keys = lead + [k for k in keys if k not in lead]
    content = content_lines(keys, [rows[acc] for acc in accs])
    tab = "accnr\tflip_z\tsource\n" + "".join(f"{acc}\t{f}\t{s}\n" for acc, f, s in out)
    dst = table if accepted else table.with_name(table.name[:-4] + ".candidate.tsv")
    atomic_write(C.content_for(table), content)
    atomic_write(dst, tab)
    summ["written"] = str(dst)
    summ["table_sha256"] = sha256_file(dst)
    atomic_write(C.summary_for(table), json.dumps(summ, indent=1) + "\n")
    atomic_write(C.summary_for(table, "txt"), summary_text(summ))
    sys.stdout.write(summary_text(summ))
    log(f"zfix2_seg.table {'PASSED' if passed else ('FORCED' if accepted else 'FAILED')}: {n} accnrs, "
        f"{summ['n_flip_z1']} flip_z=1 -> {dst}")
    return 0 if accepted else 1


def content_lines(keys, rows):
    import io
    b = io.StringIO()
    w = csv.DictWriter(b, fieldnames=keys, delimiter="\t", lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return b.getvalue()


def summary_text(s):
    L = [f"zfix2_seg.table: {'PASSED' if s['passed'] else ('FORCED (gate failed)' if s['accepted'] else 'FAILED')} "
         f"-> {s.get('written', '')}",
         f"n={s['n']} (manifest {s['n_manifest']}, report-only {s['n_report_only']}), flip_z=1: {s['n_flip_z1']}"]
    L += ["", "gate:"] + [f"  {r}" for r in s["reasons"]] + [f"  info {x}" for x in s["info"]]
    L += ["", "flip rate by header code (train | phase-1 test):"]
    ref = s.get("test_reference_flip_rate_by_header", {})
    for k, v in s["flip_rate_by_header"].items():
        t = ref.get(k)
        L.append(f"  {k:4s} n={v['n']:5d} flip_z=1 {v['flip_z=1']:5d} rate {v['flip_rate']:.4f}"
                 + (f"   | test n={t['n']} rate {t['flip_rate']:.4f}" if t else "   | test -"))
    L += ["", "header code x flip_z x source:"] + [f"  {v:5d}  {k}" for k, v in s["counts_header_flip_source"].items()]
    L += ["", f"header source: {s['counts_header_src']}",
          f"header agreement: {json.dumps(s['header_agreement'])}",
          f"report-only: {json.dumps(s['report_only']['by_header_flip_source'])} (header from "
          f"{s['report_only']['header_src']})",
          f"label problems (manifest): {s['label_problems']}", f"npz problems: {s['npz_problems']}"]
    if s["unknown"]:
        L.append(f"NOT covered (no header code): {s['unknown']}")
    if s["kept_nonaxial"]:
        L.append(f"header kept (non-axial code, no vote; phase-1 rule): {s['kept_nonaxial']}")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------------------ check
def inputs_mtime(a, accs, in_man):
    paths = [Path(a.manifest)] + [Path(x) for x in a.reports.split(",")] + [VCT_PATH, MAKE_ZFIX_PATH, Path(__file__)]
    m = max(p.stat().st_mtime for p in paths)
    vd, nd = Path(a.vista_dir), Path(a.npz_dir)
    for acc in accs:
        p = vd / acc / f"{acc}_trans.nii.gz" if acc in in_man else nd / f"{acc}.npz"
        try:
            m = max(m, p.stat().st_mtime)
        except FileNotFoundError:
            pass
    return m


def cmd_check(a, verbose=False):
    table = Path(a.table)
    try:
        s = json.loads(C.summary_for(table).read_text())
        if not (s.get("accepted") and s.get("written") == str(table) and s.get("table_sha256") == sha256_file(table)):
            return _no(verbose, "summary not accepted for the current table")
        accs = cohort(a.manifest, [Path(x) for x in a.reports.split(",")])
        with open(table, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        have = [r["accnr"] for r in rows]
        if have != accs or any(r["flip_z"] not in ("0", "1") for r in rows):
            return _no(verbose, f"table rows != cohort ({len(have)} vs {len(accs)}) or bad flip_z")
        in_man = set(_accs(a.manifest))
        if table.stat().st_mtime + 1 < inputs_mtime(a, accs, in_man):
            return _no(verbose, "an input is newer than the table")
        return 0
    except (OSError, ValueError, KeyError) as e:
        return _no(verbose, f"{type(e).__name__}: {e}")


def _no(verbose, why):
    if verbose:
        print(f"not done: {why}")
    return 1


def cmd_status(a):
    if cmd_check(a, verbose=True) == 0:
        s = json.loads(C.summary_for(Path(a.table)).read_text())
        print(f"done: {s['n']} accnrs, {s['n_flip_z1']} flip_z=1, {'passed' if s['passed'] else 'FORCED'}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("build", "check", "status"))
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--force", action="store_true", help="write TRAIN_TABLE although the gate failed (after review)")
    ap.add_argument("--table", default=str(T.TRAIN_TABLE))
    ap.add_argument("--vista-dir", default=str(T.VISTA_TRAIN_ORIG))
    ap.add_argument("--npz-dir", default=str(C.NPZ_DIR))
    ap.add_argument("--manifest", default=str(T.MANIFEST_TRAIN))
    ap.add_argument("--reports", default=f"{T.TRAIN_REPORTS},{T.DEV_REPORTS}")
    ap.add_argument("--test-table", default=str(TEST_TABLE))
    ap.add_argument("--test-content", default=str(TEST_CONTENT))
    a = ap.parse_args(argv)
    return {"build": cmd_build, "check": cmd_check, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
