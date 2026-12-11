"""Shared constants, layout and stdlib-only checks of the zfix imaging component (COLIPRI no-FT arms, job group zfix_img).

Everything the runners (prep.py, extract_tokens.py, build_sidecars.py, gate_*.py, gen_noft.py, merge.py) and the arms
module (../arms/zfix_img.py) must agree on lives here. Stdlib only: the done / progress checks run with the launcher's
python3 and must never create anything (in the sandbox, where <derived> is hidden, they exit 1 quietly).

    python3 zimg.py done-prep     --work W --zfix T
    python3 zimg.py done-tokens   --work W --derived D --zfix T (--shard i/n | --smoke)
    python3 zimg.py done-sidecars --work W --derived D --zfix T --version v2|v3 [--smoke]
    python3 zimg.py done-gen      --work W --derived D --arm global|anat|lesion [--smoke]
    python3 zimg.py done-gate     --work W --name tokens|v2|v3 [--zfix T]
    python3 zimg.py done-smoke    --work W --name smoke_tokens|smoke_sidecars_v2|smoke_sidecars_v3 [--zfix T]
    python3 zimg.py progress-tokens   --work W --derived D (--shard i/n | --smoke)      -> "<done>/<total>"
    python3 zimg.py progress-sidecars --work W --derived D --version v2|v3
    python3 zimg.py progress-gen      --work W --derived D --arm A                       (rows in the partial jsonl)

Layout (W = cfg["work"] = runs/external_baselines/inhouse_rerun, D = cfg["derived"]):
  W/zfix_img/                   text: prep.json, cohort.tsv, gen_order.txt, shards/, configs/, smoke/, tokens/ (provenance,
                                status, failure records), sidecars/<v>/ (status, failures), gates/*.json, gen/<arm>.json
  D/zfix_img/                   in-house image-derived data, group-only: tokens/test/<acc>.pt, weights_v2/test,
                                weights_v3/test, smoke/{tokens,weights_v2,weights_v3}, gen/ (the val reports CSV with the
                                German reference text and the raw jsonl that copies it), tmp/
  runs/external_baselines/inhouse/<stem>/   reports.csv, rate_arm.csv, merge_check.json, missing.tsv, gen_record.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent                    # .../inhouse_rerun/zfix/imaging
IM = HERE.parents[1]                                      # .../inhouse_rerun
EB = IM.parent                                            # .../external_baselines
REPO = EB.parent                                          # .../vlm_rrg
RUNS = REPO / "runs/external_baselines"
GROUP = "zfix_img"

# ---- stored recipe (read only) -------------------------------------------------------------------------------------
BR = Path("/workspace/code/image_route/inhouse")       # image_route/inhouse code copy: PYTHONPATH + cwd of jobs
PY = REPO / ".venv/bin/python"                                            # ofix_env.sh PY
HF_HOME = "/workspace/data/hf_cache"                                         # ofix_env.sh / img_lib.sh HF_HOME
ORIG_EXTRACTOR = BR / "scripts/extract_inhouse_colipri_embeddings.py"          # run through image_route/inhouse/extract_ofix.py
ORIG_SIDECAR = BR / "scripts/extract_inhouse_weights_v3.py"                    # built emb/inhouse_weights_v2 + v3
STORED = REPO / "image_route/inhouse"                                       # producer of the stored *_noft_imgfix rows
STORED_CONFIGS = STORED / "configs"
CHECK_ALIGN = STORED / "check_align.py"                                   # existing gate (tokens vs sidecars, 8 flips)
ALIGN_PROBE = STORED / "align_probe.npz"                                  # CT-RATE organ probes (check_align, z gate)
TEST_REPORTS = BR / "reports/inhouse_test_reports.csv"                        # val_reports_csv of the stored eval configs
STORED_TOKENS = BR / "emb/inhouse_ofix/test"                                  # imgfix tokens (flip_z=0 reproduction check)
STORED_WEIGHTS = {"v2": BR / "emb/inhouse_weights_v2/test", "v3": BR / "emb/inhouse_weights_v3/test"}
MANIFEST = Path(os.environ.get("ZIMG_MANIFEST",
                               "/workspace/code/text_route/report_writer/data/cohorts/"
                               "inhouse_seg_manifest.csv"))
CKPT_ROOT = Path("/workspace/data/checkpoints/vlm_rrg")
N_COHORT = 2953
PLACEHOLDER_REF = "(no reference text: volume not in inhouse_test_reports.csv; generation does not read this field)"
TOKEN_SEQ, TOKEN_DIM = 13824, 768
TOKEN_MIN_BYTES = 21_000_000            # stored imgfix token files are 21,235,333 bytes (13824 x 768 bf16 + zip)

# Arms: stored row -> new stem. cfg_stem = image_route/inhouse/configs/<cfg_stem>_inhouse_eval_ofix.yaml (the stored no-FT
# eval config), ckpt = ofix_env.sh ARM_CKPT (the CT-RATE checkpoint, unchanged), sidecar = weights version (None: global).
ARMS = {
    "global": dict(stem="global_noft_zfix", replaces="global_noft_imgfix", display="Global (Perceiver) no-FT [zfix]",
                   cfg_stem="perceiver_qwen3vl_2b", ckpt="perceiver_qwen3vl_2b_ddp4", sidecar=None),
    "anat": dict(stem="anat_noft_zfix", replaces="anat_noft_imgfix", display="Anatomical (MedARC) no-FT [zfix]",
                 cfg_stem="anatomical_medarc_selectmerge_qwen3_5_2b",
                 ckpt="anatomical_medarc_selectmerge_qwen3_5_2b", sidecar="v2"),
    "lesion": dict(stem="lesion_noft_zfix", replaces="lesion_noft_imgfix", display="Lesion v3 (MedARC) no-FT [zfix]",
                   cfg_stem="anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion",
                   ckpt="anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion", sidecar="v3"),
}
SIDECAR_YAML = {"v2": "configs/vlm_3d/anatomical_labels_v2.yaml", "v3": "configs/vlm_3d/anatomical_labels_v3.yaml"}
SIDECAR_FMT = {"v2": "anatomical_weights_v1", "v3": "anatomical_weights_v3"}      # extract_inhouse_weights_v3.py:83
SIDECAR_SLOTS = {"v2": 63, "v3": 64}
# decoding of the stored no-FT runs (run_arm_ofix.sh gen(): infer.py --n 999999 --split validation --max-new-tokens 512
# --batch-size ${INFER_BS:-32}, retried at 8 only if 32 fails; greedy = infer.py default without --do-sample)
GEN_ARGS = ["--n", "999999", "--split", "validation", "--max-new-tokens", "512"]
GEN_BATCH, GEN_FALLBACK_BATCH = 32, 8

# coverage rules (as inhouse_rerun/shard_failures.py): a shard tolerates max(1, 1%) recorded failures (2 attempts),
# a merge max(1, 0.5%) of the cohort missing (14 of 2,953; ZIMG_ALLOW_MISSING=<n> overrides)
ALLOW_ENV = "ZIMG_ALLOW_MISSING"


# ---- layout ----------------------------------------------------------------------------------------------------------
def wdir(work) -> Path:
    return Path(work) / GROUP


def ddir(derived) -> Path:
    return Path(derived) / GROUP


def tokens_dir(derived, smoke=False) -> Path:
    return ddir(derived) / ("smoke/tokens" if smoke else "tokens/test")


def sidecar_dir(derived, version, smoke=False) -> Path:
    return ddir(derived) / (f"smoke/weights_{version}" if smoke else f"weights_{version}/test")


def tok_rec_dir(work, smoke=False) -> Path:
    """token provenance / status / failure records (text)"""
    return wdir(work) / ("smoke/tokens" if smoke else "tokens")


def sc_rec_dir(work, version, smoke=False) -> Path:
    return wdir(work) / (f"smoke/sidecars_{version}" if smoke else f"sidecars/{version}")


def gen_dir(derived) -> Path:
    """val reports CSV (German reference text) + raw jsonl: restricted tree"""
    return ddir(derived) / "gen"


def val_csv(derived) -> Path:
    return gen_dir(derived) / "inhouse_test_reports_zfix.csv"


def jsonl_path(derived, arm, smoke=False) -> Path:
    return gen_dir(derived) / (f"smoke_{arm}_noft.jsonl" if smoke else f"{arm}_noft.jsonl")


def gen_rec(work, arm, smoke=False) -> Path:
    return wdir(work) / ("smoke" if smoke else "gen") / f"{arm}_noft.json"


def config_path(work, arm, smoke=False) -> Path:
    return wdir(work) / "configs" / f"{ARMS[arm]['cfg_stem']}_inhouse_eval_zfix{'_smoke' if smoke else ''}.yaml"


def stored_config(arm) -> Path:
    return STORED_CONFIGS / f"{ARMS[arm]['cfg_stem']}_inhouse_eval_ofix.yaml"


def ckpt(arm) -> Path:
    return CKPT_ROOT / ARMS[arm]["ckpt"]


def out_dir(arm) -> Path:
    """runs/external_baselines/inhouse/<stem> (== registry.RUNS / 'inhouse' / stem, without needing the registry entry)"""
    return RUNS / "inhouse" / ARMS[arm]["stem"]


def shard_csv(work, i, n) -> Path:
    return wdir(work) / "shards" / f"tok_{i}of{n}.csv"


def gate_json(work, name) -> Path:
    return wdir(work) / "gates" / f"{name}.json"


# ---- small io --------------------------------------------------------------------------------------------------------
def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_json(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, p)


def write_tsv(p, header, rows):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, p)


def read_tsv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def accnr_of(v: str) -> str:
    name = Path(str(v)).name
    return name[:-7] if name.endswith(".nii.gz") else name[:-4] if name.endswith(".nii") else name


def zfix_table(path) -> dict:
    """accnr -> 0/1 (stdlib twin of orient._table; the runners use orient.py itself)"""
    with open(path, newline="", encoding="utf-8") as f:
        return {r["accnr"]: int(r["flip_z"].strip() == "1") for r in csv.DictReader(f, delimiter="\t")}


def manifest_volumes(manifest=MANIFEST) -> list:
    with open(manifest, newline="", encoding="utf-8") as f:
        return [r["VolumeName"] for r in csv.DictReader(f)]


def cohort(work) -> list:
    """[(VolumeName, accnr, flip_z)] from prep's cohort.tsv (manifest order)"""
    return [(r["VolumeName"], r["accnr"], int(r["flip_z"])) for r in read_tsv(wdir(work) / "cohort.tsv")]


def shard_volumes(work, i, n) -> list:
    with open(shard_csv(work, i, n), newline="", encoding="utf-8") as f:
        return [r["VolumeName"] for r in csv.DictReader(f)]


def smoke_volumes(work) -> list:
    return [x for x in (wdir(work) / "smoke" / "volumes.txt").read_text().split("\n") if x]


def shard_tolerance(n):
    return max(1, int(0.01 * n))


def merge_allowed(n=N_COHORT):
    v = (os.environ.get(ALLOW_ENV) or "").strip()
    return int(v) if v else max(1, int(0.005 * n))


# ---- record readers shared by the checks -----------------------------------------------------------------------------
STATUS_COLS = ["accnr", "status", "flip_z", "zfix_sha256", "size", "mtime_ns", "input_r_up", "input_r_flip", "error"]


def read_status(rec_dir) -> dict:
    """accnr -> latest status row over every status/<tag>.tsv in rec_dir (tokens or sidecars)"""
    out = {}
    d = Path(rec_dir) / "status"
    for p in sorted(d.glob("*.tsv")) if d.is_dir() else []:
        for r in read_tsv(p):
            out[r["accnr"]] = r
    return out


def read_failed(rec_dir) -> dict:
    """accnr -> (attempts, error) over every failed/<tag>.tsv (same rule as shard_failures.py: >= 2 = recorded)"""
    out = {}
    d = Path(rec_dir) / "failed"
    for p in sorted(d.glob("*.tsv")) if d.is_dir() else []:
        for r in read_tsv(p):
            out[r["accnr"]] = (int(r.get("attempts") or 0), r.get("error") or "")
    return out


def file_matches(path: Path, row: dict) -> bool:
    try:
        st = path.stat()
    except OSError:
        return False
    return str(st.st_size) == row.get("size") and str(st.st_mtime_ns) == row.get("mtime_ns")


def items_state(accs, out_dir, rec_dir, table, zsha, min_bytes=0):
    """-> (ok, left, recorded_failed) for a list of accnrs: ok = status 'ok', file present with the recorded size/mtime,
    recorded flip_z == table and recorded table sha == current; recorded_failed = no ok item but >= 2 failed attempts."""
    st, fl = read_status(rec_dir), read_failed(rec_dir)
    ok, left, rf = [], [], []
    for a in accs:
        r = st.get(a)
        good = (r is not None and r["status"] == "ok" and r["zfix_sha256"] == zsha and r["flip_z"] == str(table.get(a))
                and file_matches(Path(out_dir) / f"{a}.pt", r) and int(r.get("size") or 0) >= min_bytes)
        if good:
            ok.append(a)
        else:
            left.append(a)
            if fl.get(a, (0, ""))[0] >= 2:
                rf.append(a)
    return ok, left, rf


# ---- checks ----------------------------------------------------------------------------------------------------------
def done_prep(work, zfix) -> bool:
    j = read_json(wdir(work) / "prep.json")
    if not j or not j.get("ok"):
        return False
    try:
        if j["zfix_sha256"] != sha256(zfix) or j["manifest_sha256"] != sha256(MANIFEST):
            return False
        for p, h in j["files"].items():
            if not Path(p).is_file() or sha256(p) != h:
                return False
        sys.path.insert(0, str(IM))
        import pick  # stdlib only
        return smoke_volumes(work) == pick.smoke_volumes(zfix, manifest=MANIFEST)
    except (OSError, KeyError):
        return False


def done_tokens(work, derived, zfix, shard=None, smoke=False, quiet=True) -> bool:
    try:
        table, zsha = zfix_table(zfix), sha256(zfix)
        if smoke:
            accs = [accnr_of(v) for v in smoke_volumes(work)]
        else:
            i, n = map(int, shard.split("/"))
            accs = [accnr_of(v) for v in shard_volumes(work, i, n)]
        ok, left, rf = items_state(accs, tokens_dir(derived, smoke), tok_rec_dir(work, smoke), table, zsha,
                                   TOKEN_MIN_BYTES)
    except (OSError, ValueError, KeyError):
        return False
    if smoke:
        res = not left
    else:
        res = set(left) == set(rf) and len(rf) <= shard_tolerance(len(accs))
    if not quiet:
        print(f"tokens {'smoke' if smoke else shard}: ok {len(ok)}/{len(accs)}, left {len(left)} "
              f"(recorded failures {len(rf)}, tolerated {shard_tolerance(len(accs))}) -> {'DONE' if res else 'not done'}")
    return res


def done_sidecars(work, derived, zfix, version, smoke=False, quiet=True) -> bool:
    try:
        table, zsha = zfix_table(zfix), sha256(zfix)
        vols = smoke_volumes(work) if smoke else [c[0] for c in cohort(work)]
        accs = [accnr_of(v) for v in vols]
        ok, left, rf = items_state(accs, sidecar_dir(derived, version, smoke), sc_rec_dir(work, version, smoke), table,
                                   zsha)
        summ = read_json(sc_rec_dir(work, version, smoke) / "summary.json") or {}
    except (OSError, ValueError, KeyError):
        return False
    res = bool(summ.get("ok")) and (not left if smoke else (set(left) == set(rf) and len(rf) <= merge_allowed()))
    if not quiet:
        print(f"sidecars {version}{' smoke' if smoke else ''}: ok {len(ok)}/{len(accs)}, left {len(left)} (recorded "
              f"failures {len(rf)}), summary ok={summ.get('ok')} -> {'DONE' if res else 'not done'}")
    return res


def done_json(path, zfix=None) -> bool:
    """a gate / smoke record passed, for the current table, and none of its input files changed since"""
    j = read_json(path)
    if not j or not j.get("passed"):
        return False
    try:
        if zfix and j.get("zfix_sha256") and j["zfix_sha256"] != sha256(zfix):
            return False
        return bool(j.get("inputs")) and all(Path(p).is_file() and sha256(p) == h for p, h in j["inputs"].items())
    except OSError:
        return False


def done_gate(work, name, zfix=None) -> bool:
    return done_json(gate_json(work, name), zfix)


def status_fingerprint(rec_dirs) -> str:
    """sha256 over the status files of the given record dirs: generation is stale when tokens / sidecars changed"""
    h = hashlib.sha256()
    for d in rec_dirs:
        s = Path(d) / "status"
        for p in sorted(s.glob("*.tsv")) if s.is_dir() else []:
            h.update(p.name.encode())
            h.update(sha256(p).encode())
    return h.hexdigest()


def gen_inputs(work, arm, smoke=False) -> list:
    v = ARMS[arm]["sidecar"]
    return [tok_rec_dir(work, smoke)] + ([sc_rec_dir(work, v, smoke)] if v else [])


def done_gen(work, derived, arm, smoke=False) -> bool:
    j = read_json(gen_rec(work, arm, smoke))
    if not j or not j.get("ok"):
        return False
    try:
        out = jsonl_path(derived, arm, smoke)
        cfgp = config_path(work, arm, smoke)
        return (out.is_file() and str(out.stat().st_size) == str(j["jsonl_size"]) and sha256(out) == j["jsonl_sha256"]
                and sha256(cfgp) == j["config_sha256"]
                and status_fingerprint(gen_inputs(work, arm, smoke)) == j["inputs_fingerprint"])
    except (OSError, KeyError):
        return False


def progress_tokens(work, derived, shard=None, smoke=False):
    try:
        if smoke:
            accs = [accnr_of(v) for v in smoke_volumes(work)]
        else:
            i, n = map(int, shard.split("/"))
            accs = [accnr_of(v) for v in shard_volumes(work, i, n)]
        d = tokens_dir(derived, smoke)
        k = sum(1 for a in accs if (d / f"{a}.pt").is_file())
        print(f"{k}/{len(accs)}")
    except OSError:
        print(f"?/{'3' if smoke else '?'}")


def progress_sidecars(work, derived, version):
    try:
        accs = [c[1] for c in cohort(work)]
        d = sidecar_dir(derived, version)
        print(f"{sum(1 for a in accs if (d / f'{a}.pt').is_file())}/{len(accs)}")
    except OSError:
        print(f"?/{N_COHORT}")


def progress_gen(work, derived, arm):
    """rows in the partial jsonl (infer.py flushes per batch) or the final one"""
    tot = "?"
    try:
        tot = str(len((wdir(work) / "gen_order.txt").read_text().split()))
    except OSError:
        pass
    for p in (gen_dir(derived) / "partial" / f"{arm}_noft.jsonl", jsonl_path(derived, arm)):
        try:
            with open(p, "rb") as f:
                print(f"{sum(1 for _ in f)}/{tot}")
            return
        except OSError:
            continue
    print(f"0/{tot}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd")
    ap.add_argument("--work")
    ap.add_argument("--derived")
    ap.add_argument("--zfix")
    ap.add_argument("--shard")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--version", choices=["v2", "v3"])
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--name")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    q = not a.verbose
    if a.cmd == "done-prep":
        return 0 if done_prep(a.work, a.zfix) else 1
    if a.cmd == "done-tokens":
        return 0 if done_tokens(a.work, a.derived, a.zfix, a.shard, a.smoke, q) else 1
    if a.cmd == "done-sidecars":
        return 0 if done_sidecars(a.work, a.derived, a.zfix, a.version, a.smoke, q) else 1
    if a.cmd == "done-gen":
        return 0 if done_gen(a.work, a.derived, a.arm, a.smoke) else 1
    if a.cmd == "done-gate":
        return 0 if done_gate(a.work, a.name, a.zfix) else 1
    if a.cmd == "done-smoke":          # --name smoke_tokens | smoke_sidecars_v2 | smoke_sidecars_v3
        return 0 if done_json(wdir(a.work) / "smoke" / f"{a.name}.json", a.zfix) else 1
    if a.cmd == "progress-tokens":
        progress_tokens(a.work, a.derived, a.shard, a.smoke)
        return 0
    if a.cmd == "progress-sidecars":
        progress_sidecars(a.work, a.derived, a.version)
        return 0
    if a.cmd == "progress-gen":
        progress_gen(a.work, a.derived, a.arm)
        return 0
    ap.error(f"unknown command {a.cmd}")


if __name__ == "__main__":
    sys.exit(main())
