"""Merge one zfix symbolic arm for scoring (stdlib only; the launcher's python3).

    python3 merge.py merge   --stem S     coverage + provenance / zfix-consistency gate, then
                                           runs/external_baselines/inhouse/<S>/{reports.csv, rate_arm.csv, merge_check.json,
                                           missing.tsv} (what scoring.ih_<S>.* reads) and runs/symbolic_zfix/reports/
                                           inhouse/<S>.csv + index.json + README.md (the run-dir registry)
    python3 merge.py ok      --stem S     done check: merged outputs current for the current per-study outputs

Rules (as the other in-house merges): the arm must cover the 2,953-volume cohort up to max(1, 0.5%) missing volumes
(ZFIX_SYM_ALLOW_MISSING=<n> overrides), never pads (scoring.ih_<S>.stage pads missing volumes as empty reports), and lists
every missing volume with its reason. Every output must come from the CURRENT record (sha256 recorded at generation),
every record from the current worksheets (records_test_fixed stamp), the worksheets from the current orientation table
(worksheets_check.json passed for these records), and the flip_z recorded at generation must equal the table.
Text: reports keep the generator's text exactly (gen_german / eval_lora_gate JSON 'report', template .txt), as
text_route/pipeline/export_reports.py did for the stored rows.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

csv.field_size_limit(10 ** 9)


def outputs(stem: str) -> dict:
    """acc -> (text, provenance row) for every per-study output whose recorded record sha256 matches the current
    records_test_fixed (others are ignored as stale)"""
    kind = C.STEMS[stem]["kind"]
    out, pd = C.out_dir(stem), C.parts_dir(stem)
    _, shas = C.records_fingerprint(C.RECORDS_FIXED)
    prov = {}
    if kind == "template":
        with open(pd / "render.prov.tsv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                prov[r["accnr"]] = {"record_sha256": r["record_sha256"], "flip_z": r["flip_z"], "batch_size": ""}
        ext = ".txt"
    else:
        for p in sorted(pd.glob("*.prov.tsv")):
            with open(p, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f, delimiter="\t"):
                    prov[r["VolumeName"]] = r
        ext = ".json"
    res = {}
    for a, s in shas.items():
        o = out / f"{a}{ext}"
        if not o.is_file() or prov.get(a, {}).get("record_sha256") != s:
            continue
        t = C.report_text(o)
        if t is not None:
            res[a] = (t, prov[a])
    return res


def failure_reasons(stem: str) -> dict:
    from inhouse_rerun import shard_failures as SF
    why = {}
    for p in sorted(C.ih("records_test_v2.fail").glob("*.json")) if C.ih("records_test_v2.fail").is_dir() else []:
        d = C.read_json(p) or {}
        why[p.name[:-5]] = f"worksheet build failed: {d.get('error', '')[:200]}"
    if C.SPLIT_FAIL.is_file():
        with open(C.SPLIT_FAIL, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                why.setdefault(r["accnr"], f"VISTA split failed: {r['reason']}")
    for a, (n, e) in SF.read(C.out_dir(stem)).items():
        why[a] = f"generation failed {n}x: {e}"
    return why


def fingerprint(res: dict) -> str:
    return C.sha256_text("".join(f"{a}\t{C.sha256_text(t)}\n" for a, (t, _) in sorted(res.items())))


def cmd_merge(a):
    import os
    os.umask(0o007)
    stem = a.stem
    info = C.STEMS[stem]
    sys.path.insert(0, str(C.HERE))
    import worksheets as WS
    import classifier as CL
    errs = []
    if WS.cmd_gate_ok(argparse.Namespace()) != 0:
        errs.append("worksheet gate (worksheets_check.json) not passed for the current worksheets")
    if CL.cmd_ok(argparse.Namespace()) != 0:
        errs.append("records_test_fixed is not the classifier build of the current worksheets + pool")
    cohort = C.cohort()
    zt = C.zfix_table()
    res = outputs(stem)
    stray = sorted(set(res) - set(cohort))
    if stray:
        errs.append(f"{len(stray)} outputs outside the cohort: {stray[:3]}")
    badz = sorted(x for x, (_, p) in res.items() if str(p.get("flip_z", "")) != str(zt.get(x, "")))
    if badz:
        errs.append(f"{len(badz)} outputs generated under another flip_z than the table: {badz[:3]}")
    miss = [x for x in cohort if x not in res]
    allowed = C.merge_tolerance(len(cohort))
    if len(miss) > allowed:
        errs.append(f"{len(miss)} of {len(cohort)} volumes missing (allowed {allowed}): {miss[:5]}")
    why = failure_reasons(stem)
    reasons = {x: why.get(x, "no current output") for x in miss}
    md = C.inhouse_dir(stem)
    md.mkdir(parents=True, exist_ok=True)
    with open(md / "missing.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["VolumeName", "reason"])
        w.writerows([f"{x}.nii.gz", r] for x, r in reasons.items())
    langs = {}
    if not errs:
        import gen as G
        for x, (t, _) in res.items():
            lg = G.lang(t)
            langs[lg] = langs.get(lg, 0) + 1
        order = [x for x in cohort if x in res]
        with open(md / "reports.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["VolumeName", "generated_report"])
            w.writerows([f"{x}.nii.gz", res[x][0]] for x in order)
        with open(md / "rate_arm.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["accnr", "generated_report"])
            w.writerows([x, res[x][0]] for x in order)
        rp = C.RUN / "reports" / "inhouse" / f"{stem}.csv"           # export_reports.py layout (sorted file order)
        with open(rp, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["accnr", "generated_report"])
            w.writerows([x, res[x][0]] for x in sorted(res))
        idx_p = C.RUN / "index.json"
        idx = C.read_json(idx_p, {}) or {}
        idx.setdefault("inhouse", {})[stem] = {
            "reports_csv": str(rp), "reports_dir": str(C.out_dir(stem)), "n_reports": len(res), "updated": C.now(),
            "display": info["display"], "replaces": info["replaces"], "kind": info["kind"], "lang": info["lang"],
            "worksheets": str(C.RECORDS_FIXED), "scoring_dir": str(md)}
        C.write_json(idx_p, idx)
        lines = ["# symbolic_zfix: the in-house symbolic arms re-run on orientation-corrected inputs", "",
                 "Written by baselines/inhouse_rerun/zfix/symbolic/merge.py (see the README there).", "",
                 "| arm | replaces | n | reports csv | scoring dir | updated |", "|---|---|---|---|---|---|"]
        for s, e in sorted(idx.get("inhouse", {}).items()):
            lines.append(f"| {s} | {e.get('replaces', '')} | {e['n_reports']} | `{e['reports_csv']}` | `{e.get('scoring_dir', '')}` "
                         f"| {e['updated']} |")
        (C.RUN / "README.md").write_text("\n".join(lines) + "\n")
    rec = {"time": C.now(), "stem": stem, "passed": not errs, "errors": errs, "n_expected": len(cohort),
           "n_present": len(res), "n_missing": len(miss), "allowed_missing": allowed, "missing": reasons,
           "n_empty": sum(1 for t, _ in res.values() if not t.strip()), "languages": langs,
           "flip_z_counts": {str(f): sum(1 for x in res if zt.get(x) == f) for f in (0, 1)},
           "batch1_isolated": sorted(x for x, (_, p) in res.items() if str(p.get("batch_size")) == "1"),
           "outputs_fingerprint": fingerprint(res), "zfix_sha256": C.zfix_sha(), "replaces": info["replaces"],
           "kind": info["kind"], "lang_expected": info["lang"]}
    C.write_json(md / "merge_check.json", rec)
    for e in errs:
        print("ERROR: " + e, file=sys.stderr)
    print(f"[zfix_sym.merge] {stem}: {len(res)}/{len(cohort)} present, {len(miss)} missing -> {md} "
          f"({'ok' if not errs else 'FAILED'})")
    return 0 if not errs else 1


def cmd_ok(a):
    md = C.inhouse_dir(a.stem)
    rec = C.read_json(md / "merge_check.json")
    try:
        ok = (rec and rec.get("passed") and (md / "rate_arm.csv").is_file() and (md / "reports.csv").is_file()
              and rec.get("zfix_sha256") == C.zfix_sha() and rec.get("outputs_fingerprint") == fingerprint(outputs(a.stem)))
    except OSError:
        ok = False
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("merge", "ok"):
        p = sp.add_parser(n)
        p.add_argument("--stem", choices=sorted(C.STEMS), required=True)
    a = ap.parse_args(argv)
    return {"merge": cmd_merge, "ok": cmd_ok}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
