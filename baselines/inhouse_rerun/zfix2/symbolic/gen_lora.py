"""Generation of the re-trained in-house writer (stem symbolic_lora_zfix) on phase 1's corrected TEST records
(runs/symbolic_zfix/inhouse/records_test_fixed): phase-1 gen.py (shards, provenance, failure isolation, done rules) with
one more writer kind "lora" whose command is the stored one (orchestrate_ofix.py ih_lora):

    inhouse_seg/symbolic/gen_german.py --base Qwen/Qwen3.5-2B-Base --adapter runs/symbolic_zfix/ckpt/lora2b_inhouse_de_fixed_zfix
        --records <records_test_fixed shard> --out runs/symbolic_zfix/reports/inhouse/symbolic_lora_zfix --skip-existing
        --batch-size 8 --max-new 768 --sample --no-repeat-ngram 3        (T 0.7 / top-p 0.9 / rep 1.1; no seed, as stored)

Shards: contiguous blocks of whole batches of 8 over the sorted records (744 / 744 / 744 / 721 for 4 shards), so a fresh
shard forms exactly the batches of the stored single-process run. Adapter binding: each shard stamps the adapter sha256
it generates with (<out>/parts/<i>ofN.adapter.json); if the adapter changes (re-training), the shard's outputs, provenance
and failure records are deleted and regenerated, and a shard is done only for the current adapter.

    <eval venv python> gen_lora.py run      --shard i/N            resumable; exit 0 = shard done, 3 = infrastructure
    <eval venv python> gen_lora.py done     --shard i/N [--quiet]
    <eval venv python> gen_lora.py progress --shard i/N
    <eval venv python> gen_lora.py smoke                             pick.smoke_volumes() -> runs/symbolic_zfix/smoke/<stem>
    <eval venv python> gen_lora.py smoke-ok

Smoke language rule (tolerant): every report non-empty and at least 2 of the 3 in German by phase-1 gen.lang() (stored
row: 2,947 de / 5 ? / 1 en of 2,953 by the same heuristic); flip_z of each worksheet == test table; phase-1 worksheet
gate passed for the current test records; adapter == training marker.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common2 as K  # noqa: E402

C = K.phase1("test")
import gen as G  # noqa: E402  (phase-1 gen.py, bound to the extended common)


def tag(shard: str) -> str:
    return G.tag(shard)


def stamp_path(shard: str) -> Path:
    return C.parts_dir(K.STEM) / f"{tag(shard)}.adapter.json"


def purge_shard(shard: str, why: str):
    """delete every output / provenance / failure record of this shard (adapter changed)"""
    vols = G.shard_vols(K.KIND, shard)
    out, pd, t = C.out_dir(K.STEM), C.parts_dir(K.STEM), tag(shard)
    n = 0
    for v in vols:
        o = out / f"{v}.json"
        if o.exists():
            o.unlink()
            n += 1
    for p in (pd / f"{t}.prov.tsv", pd / f"{t}.failed.tsv", pd / f"{t}.run.json"):
        p.unlink(missing_ok=True)
    K.say(f"shard {shard}: {why}; removed {n} outputs + provenance / failure records")


def cmd_run(a):
    os.umask(0o007)
    st = K.adapter_state()
    if not st["ok"]:
        K.say(f"FAIL: adapter not ready: {st['why']}")
        return 1
    sp = stamp_path(a.shard)
    have = K.read_json(sp) or {}
    if have and have.get("adapter_sha256") != st["adapter_sha256"]:
        purge_shard(a.shard, "adapter changed since these outputs were generated")
    K.write_json(sp, {"adapter_sha256": st["adapter_sha256"], "adapter_dir": str(K.CKPT), "time": K.now(),
                      "command": C.recipe_args(K.KIND, "<in>", "<out>")[0]})
    return G.cmd_run(argparse.Namespace(kind=K.KIND, shard=a.shard, quiet=False))


def shard_ok(shard: str, quiet=True) -> int:
    st = K.adapter_state()
    if not st["ok"] or (K.read_json(stamp_path(shard)) or {}).get("adapter_sha256") != st["adapter_sha256"]:
        if not quiet:
            print(f"adapter: {st['why']} / shard stamp {'matches' if st['ok'] else 'n/a'}")
        return 1
    return G.cmd_done(argparse.Namespace(kind=K.KIND, shard=shard, quiet=quiet))


def cmd_done(a):
    try:
        return shard_ok(a.shard, a.quiet)
    except Exception as e:  # noqa: BLE001
        if not a.quiet:
            print(f"done check failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


def cmd_progress(a):
    return G.cmd_progress(argparse.Namespace(kind=K.KIND, shard=a.shard, quiet=True))


# ---------------------------------------------------------------- smoke (phase-1 gen.cmd_smoke with a tolerant language rule)
def cmd_smoke(a):
    os.umask(0o007)
    C.require_recipe(["gen_german.py", "german.py", "writer.py"])
    from inhouse_rerun import pick
    sys.path[:0] = [str(C.MB), str(C.RW)]
    import writer as W
    import worksheets as WSm
    st = K.adapter_state()
    picked = pick.smoke_volumes()
    accs = [C.accnr_of(v) for v in picked]
    sd = K.SMOKE_GEN
    if sd.exists():
        shutil.rmtree(sd.with_name(sd.name + ".prev"), ignore_errors=True)
        os.replace(sd, sd.with_name(sd.name + ".prev"))
    out = sd / "reports"
    out.mkdir(parents=True)
    reasons, ok = [], True
    if not st["ok"]:
        ok = False
        reasons.append(f"FAIL adapter not ready: {st['why']}")
    miss = [x for x in accs if not (C.RECORDS_FIXED / f"{x}.json").is_file()]
    if miss:
        ok = False
        reasons.append(f"FAIL no record for smoke volumes {miss}")
    run_accs = [x for x in accs if x not in miss]
    G.link_dir(sd / "in", run_accs)
    rc, tail, peak = G.run_script(K.KIND, sd / "in", out, C.BATCH[K.KIND], sd / "gen.log")
    if rc:
        ok = False
        reasons.append(f"FAIL generation exit {rc}: {G.last_error(tail)}")
    zt = C.zfix_table()
    per, n_de = [], 0
    for x in run_accs:
        rec = json.loads((C.RECORDS_FIXED / f"{x}.json").read_text())
        wprov = C.read_json(C.RECORDS_PROV / f"{x}.json") or {}
        ws = W.build_informed_worksheet(rec)
        txt = C.report_text(out / f"{x}.json") or ""
        lg = G.lang(txt)
        n_de += lg == "de"
        r = {"accnr": x, "flip_z_table": zt.get(x), "flip_z_worksheet": wprov.get("flip_z"),
             "worksheet_ct_axcodes_raw": wprov.get("raw_axcodes"),
             "worksheet_ct_axcodes_corrected": wprov.get("corrected_axcodes"),
             "worksheet_masks_on_corrected_grid": all(m.get("on_corrected_grid") for m in wprov.get("masks", [])),
             "record_sha256": C.sha256_file(C.RECORDS_FIXED / f"{x}.json"), "worksheet_text_sha256": C.sha256_text(ws),
             "worksheet_signature": G.worksheet_signature(rec), "report_chars": len(txt), "report_lang": lg,
             "report_head": txt[:160]}
        good = bool(txt.strip()) and r["flip_z_worksheet"] == r["flip_z_table"]
        ok &= good
        reasons.append(f"{'ok' if good else 'FAIL'} {x}: flip_z {r['flip_z_worksheet']} (table {r['flip_z_table']}), "
                       f"{len(txt)} chars, lang {lg}")
        per.append(r)
    need_de = len(run_accs) // 2 + 1 if run_accs else 1
    good = n_de >= need_de
    ok &= good
    reasons.append(f"{'ok' if good else 'FAIL'} German reports {n_de}/{len(run_accs)} (need >= {need_de}; stored row "
                   f"{K.STORED['lang_counts']['de']}/2953 by the same heuristic)")
    if WSm.cmd_gate_ok(argparse.Namespace()) != 0:
        ok = False
        reasons.append("FAIL phase-1 worksheet gate (worksheets_check.json) not passed for the current test records")
    res = {"time": K.now(), "kind": K.KIND, "stem": K.STEM, "passed": bool(ok), "reasons": reasons, "picked": picked,
           "volumes": per, "gpu_peak_mib": peak, "command": C.recipe_args(K.KIND, "<in>", "<out>")[0],
           "zfix_sha256": C.zfix_sha(), "adapter_sha256": st.get("adapter_sha256")}
    C.write_json(sd / "smoke.json", res)
    for r in reasons:
        print("  " + r)
    print(f"[{K.GROUP}.smoke_lora] {'PASSED' if ok else 'FAILED'}; GPU peak {peak} MiB")
    return 0 if ok else 1


def cmd_smoke_ok(a):
    s = C.read_json(K.SMOKE_GEN / "smoke.json")
    if not s or not s.get("passed") or s.get("zfix_sha256") != C.zfix_sha():
        return 1
    try:
        st = K.adapter_state()
        if not st["ok"] or st["adapter_sha256"] != s.get("adapter_sha256"):
            return 1
        from inhouse_rerun import pick
        if s.get("picked") != pick.smoke_volumes():
            return 1
        return 0 if all(C.sha256_file(C.RECORDS_FIXED / f"{v['accnr']}.json") == v["record_sha256"]
                        for v in s["volumes"]) else 1
    except Exception:  # noqa: BLE001
        return 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("run", "done", "progress"):
        p = sp.add_parser(n)
        p.add_argument("--shard", required=True)
        p.add_argument("--quiet", action="store_true")
    sp.add_parser("smoke")
    sp.add_parser("smoke-ok")
    a = ap.parse_args(argv)
    return {"run": cmd_run, "done": cmd_done, "progress": cmd_progress, "smoke": cmd_smoke,
            "smoke-ok": cmd_smoke_ok}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
