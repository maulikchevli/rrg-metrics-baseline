"""Shared layout, the phase-1 patch and stdlib-only checks of the zfix2_mirror component: the in-house "image tokens
mirrored vs. aligned" control (last block of naacl/tables/app_paired.tex) re-run on the orientation-corrected test scans.

Aligned = the phase-1 arms global_noft_zfix / lesion_noft_zfix (zfix_img; nothing re-run). Mirrored = the SAME no-FT
CT-RATE checkpoints, eval configs and decoding as phase-1 zfix_img, the SAME phase-1 mask sidecars (v3, aligned,
z-corrected), but COLIPRI tokens extracted with the x/y half of the old bug put back:

    aligned (zfix_img):  affine = orient.fix_affine(diag(-1,-1,1,1) @ NPZ LPS affine, accnr)    x/y fix + z fix
    mirrored (here):     affine = orient.fix_affine(              NPZ LPS affine, accnr)    LPS read as RAS + z fix

i.e. extract_tokens.RAS_FROM_LPS = identity (the original extractor's _affine, as the pre-imgfix tokens emb/inhouse were
made), z still corrected by the test table. So the tokens are the x+y mirror of the aligned ones while the masks are
not: tokens and masks disagree exactly as in the original bug, minus its z error (which the original runs shared
between tokens and masks).

Phase-1 code (zfix/imaging: extract_tokens.py, gen_noft.py, merge.py, gate_tokens.py helpers) is reused unchanged. It
reads every path through its module `zimg`; patch_mirror() redirects that module in-process (never on disk):
  Z.GROUP = "zfix2_mirror"     W_m = <work>/zfix2_mirror (text), D_m = <derived>/zfix2_mirror (restricted): tokens,
                               token records, shards, smoke list, cohort, gen order, gates follow automatically
  Z.ARMS                       global / lesion only, mirror stems, the phase-1 checkpoints (unchanged)
  Z.config_path                W_m/configs/<cfg>_inhouse_eval_zfix_mirror[_smoke].yaml (phase-1 twin, embeddings_dir_val only)
  Z.sc_rec_dir / sidecar_dir   the PHASE-1 sidecars (<work|derived>/zfix_img/...): masks stay aligned
  Z.gen_dir / jsonl_path / gen_rec   D_m/gen/<arm>_noft_mirror.jsonl, W_m/gen/<arm>_noft_mirror.json

    python3 zm.py done-prep    --work W --zfix T
    python3 zm.py done-tokens  --work W --derived D --zfix T (--shard i/n | --smoke)
    python3 zm.py done-smoke   --work W --zfix T                (smoke mirror gate)
    python3 zm.py done-gate    --work W --zfix T                (full mirror gate)
    python3 zm.py done-gen     --work W --derived D --arm A
    python3 zm.py done-merge   --work W --derived D --arm A
    python3 zm.py done-loc     --work W --derived D --arm A
    python3 zm.py done-paired  --work W --derived D
    python3 zm.py progress-tokens --work W --derived D (--shard i/n | --smoke) | progress-gen --work W --derived D --arm A
Done checks never create anything; where the derived tree is hidden (the development sandbox) they exit 1 quietly.

Layout (W_m = <work>/zfix2_mirror, D_m = <derived>/zfix2_mirror):
  W_m/prep.json, cohort.tsv, gen_order.txt (copies of phase 1's), shards/tok_<i>of<n>.csv, smoke/volumes.txt,
     configs/ (twins), tokens/ + smoke/tokens/ (phase-1 provenance / status / failure records + mode.json),
     smoke/smoke_tokens.json, gates/tokens.json + tokens_per_volume.tsv, gen/<arm>_noft_mirror.json,
     out/<stem>/ (reports.csv, rate_arm.csv, merge_check.json, missing.tsv, gen_record.json),
     scoring/<stem>/ (staged.csv = rate_arm.csv padded like scoring.ih_<stem>.stage, staged.json),
     scoring/loc_<stem>/ (score_loc.py output: per_scan/inhouse_<stem>.json, bootstrap/loc_ci.json, .stamp.json),
     paired/misalign_paired.{json,_rows.tex} (the 4-row block)
  D_m/tokens/test/<acc>.pt, smoke/tokens/, gen/ (jsonl copying the German reference text + partial/), tmp/
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent                    # .../inhouse_rerun/zfix2/mirror
IM = HERE.parents[1]                                      # .../inhouse_rerun
EB = IM.parent
REPO = EB.parent
RUNS = REPO / "runs/external_baselines"
SCORES = RUNS / "ci/scores"
P1 = IM / "zfix" / "imaging"                              # phase-1 component (reused, never modified)
PAIRED = IM / "zfix2" / "paired" / "paired_zfix.py"
GROUP = "zfix2_mirror"
P1_GROUP = "zfix_img"

BR = Path("/workspace/code/image_route/inhouse")
PY = REPO / ".venv/bin/python"
HF_HOME = "/workspace/data/hf_cache"
STORED_ORIG_TOKENS = BR / "emb/inhouse/test"                  # the ORIGINAL bug's tokens (pre-imgfix: LPS read as RAS, raw z)
MANIFEST = Path(os.environ.get("ZMIRROR_MANIFEST", "/workspace/code/text_route/report_writer/data/"
                                                   "cohorts/inhouse_seg_manifest.csv"))
N_SHARDS = 4
ALLOW_ENV = "ZMIRROR_ALLOW_MISSING"
TOKEN_MODE = {"ras_from_lps": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
              "affine": "orient.fix_affine(NPZ LPS affine read as RAS, accnr): x/y mirrored vs the masks, z corrected"}
ARMS = {
    "global": dict(stem="global_noft_zfix_mirror", aligned="global_noft_zfix", replaces=None,
                   display="Global (Perceiver) no-FT [zfix, image tokens mirrored x+y]", cfg_stem="perceiver_qwen3vl_2b",
                   ckpt="perceiver_qwen3vl_2b_ddp4", sidecar=None),
    "lesion": dict(stem="lesion_noft_zfix_mirror", aligned="lesion_noft_zfix", replaces=None,
                   display="Lesion pool no-FT [zfix, image tokens mirrored x+y]",
                   cfg_stem="anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion",
                   ckpt="anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion", sidecar="v3"),
}


# ---- layout ----------------------------------------------------------------------------------------------------------
def wdir(work) -> Path:
    return Path(work) / GROUP


def ddir(derived) -> Path:
    return Path(derived) / GROUP


def p1_wdir(work) -> Path:
    return Path(work) / P1_GROUP


def tokens_dir(derived, smoke=False) -> Path:
    return ddir(derived) / ("smoke/tokens" if smoke else "tokens/test")


def tok_rec_dir(work, smoke=False) -> Path:
    return wdir(work) / ("smoke/tokens" if smoke else "tokens")


def p1_tokens_dir(derived) -> Path:
    """the aligned phase-1 test tokens (compared with in the gates)"""
    return Path(derived) / P1_GROUP / "tokens/test"


def p1_tok_rec_dir(work) -> Path:
    return p1_wdir(work) / "tokens"


def p1_sc_rec_dir(work, version, smoke=False) -> Path:
    return p1_wdir(work) / (f"smoke/sidecars_{version}" if smoke else f"sidecars/{version}")


def p1_sidecar_dir(derived, version, smoke=False) -> Path:
    return Path(derived) / P1_GROUP / (f"smoke/weights_{version}" if smoke else f"weights_{version}/test")


def config_path(work, arm, smoke=False) -> Path:
    return wdir(work) / "configs" / f"{ARMS[arm]['cfg_stem']}_inhouse_eval_zfix_mirror{'_smoke' if smoke else ''}.yaml"


def p1_config_path(work, arm, smoke=False) -> Path:
    return p1_wdir(work) / "configs" / f"{ARMS[arm]['cfg_stem']}_inhouse_eval_zfix{'_smoke' if smoke else ''}.yaml"


def gen_dir(derived) -> Path:
    return ddir(derived) / "gen"


def jsonl_path(derived, arm, smoke=False) -> Path:
    return gen_dir(derived) / (f"smoke_{arm}_noft_mirror.jsonl" if smoke else f"{arm}_noft_mirror.jsonl")


def gen_rec(work, arm, smoke=False) -> Path:
    return wdir(work) / ("smoke" if smoke else "gen") / f"{arm}_noft_mirror.json"


def out_dir(work, arm) -> Path:
    return wdir(work) / "out" / ARMS[arm]["stem"]


def stage_dir(work, arm) -> Path:
    return wdir(work) / "scoring" / ARMS[arm]["stem"]


def loc_dir(work, arm) -> Path:
    return wdir(work) / "scoring" / f"loc_{ARMS[arm]['stem']}"


def loc_records(work, arm) -> Path:
    return loc_dir(work, arm) / "per_scan" / f"inhouse_{ARMS[arm]['stem']}.json"


def aligned_loc_records(arm) -> Path:
    """per-study score_loc records of the aligned phase-1 arm (the launcher's scoring.ih_<stem>.loc stage)"""
    s = ARMS[arm]["aligned"]
    return SCORES / f"loc_inhouse_missing_{s}" / "per_scan" / f"inhouse_{s}.json"


def paired_dir(work) -> Path:
    return wdir(work) / "paired"


def mode_file(work, smoke=False) -> Path:
    return tok_rec_dir(work, smoke) / "mode.json"


def smoke_json(work) -> Path:
    return wdir(work) / "smoke" / "smoke_tokens.json"


def gate_json(work) -> Path:
    return wdir(work) / "gates" / "tokens.json"


# ---- small io (stdlib) -----------------------------------------------------------------------------------------------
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


def read_tsv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def allowed_missing(n=2953) -> int:
    v = (os.environ.get(ALLOW_ENV) or "").strip()
    return int(v) if v else max(1, int(0.005 * n))


# ---- phase-1 module + patch ------------------------------------------------------------------------------------------
def phase1():
    """the phase-1 zimg module under its own name, so that the phase-1 runners' `import zimg as Z` get this object"""
    if str(P1) not in sys.path:
        sys.path.insert(0, str(P1))
    import zimg  # noqa: PLC0415
    assert Path(zimg.__file__).resolve().parent == P1, zimg.__file__
    return zimg


def _no_default_out(arm):
    raise RuntimeError("zfix2_mirror: merge needs an explicit --out (W_m/out/<stem>); never runs/external_baselines/inhouse")


def patch_mirror(Z):
    """redirect phase-1 zimg to the mirror layout (module doc); idempotent"""
    Z.GROUP = GROUP
    Z.ARMS = {a: dict(A) for a, A in ARMS.items()}
    Z.config_path = config_path
    Z.sc_rec_dir = p1_sc_rec_dir
    Z.sidecar_dir = p1_sidecar_dir
    Z.gen_dir = gen_dir
    Z.jsonl_path = jsonl_path
    Z.gen_rec = gen_rec
    Z.out_dir = _no_default_out
    Z.ALLOW_ENV = ALLOW_ENV
    n = 2953
    Z.merge_allowed = lambda m=None, _n=n: allowed_missing(m or _n)
    Z.STORED_TOKENS = STORED_ORIG_TOKENS
    return Z


# ---- checks ----------------------------------------------------------------------------------------------------------
def done_prep(work, zfix) -> bool:
    j = read_json(wdir(work) / "prep.json")
    if not j or not j.get("ok"):
        return False
    try:
        if j["zfix_sha256"] != sha256(zfix):
            return False
        for p, h in list(j["files"].items()) + list(j["sources"].items()):
            if not Path(p).is_file() or sha256(p) != h:
                return False
        return True
    except (OSError, KeyError):
        return False


def mode_ok(work, smoke=False) -> bool:
    m = read_json(mode_file(work, smoke)) or {}
    return m.get("ras_from_lps") == TOKEN_MODE["ras_from_lps"]


def done_tokens(work, derived, zfix, shard=None, smoke=False, quiet=True) -> bool:
    Z = patch_mirror(phase1())
    return mode_ok(work, smoke) and Z.done_tokens(work, derived, zfix, shard, smoke, quiet)


def done_gate_json(path, zfix) -> bool:
    return phase1().done_json(path, zfix)


def done_gen(work, derived, arm) -> bool:
    Z = patch_mirror(phase1())
    return Z.done_gen(work, derived, arm)


def done_merge(work, derived, arm) -> bool:
    if not done_gen(work, derived, arm):
        return False
    Z = patch_mirror(phase1())
    import merge  # noqa: PLC0415  (phase 1, stdlib + zimg)
    assert merge.Z is Z
    return merge.check(work, arm, out_dir(work, arm))


def done_loc(work, derived, arm) -> bool:
    s = read_json(loc_dir(work, arm) / ".stamp.json")
    if not s or not s.get("ok"):
        return False
    try:
        if not all(Path(p).is_file() and sha256(p) == h for p, h in {**s["inputs"], **s["outputs"]}.items()):
            return False
    except OSError:
        return False
    return done_merge(work, derived, arm)


def done_paired(work, derived, name="misalign_paired") -> bool:
    j = read_json(paired_dir(work) / f"{name}.json")
    if not j or "_meta" not in j or not (paired_dir(work) / f"{name}_rows.tex").is_file():
        return False
    try:
        ins = j["_meta"]["inputs"]
        if {k: v["path"] for k, v in ins.items()} != {
                "global_mirror": str(loc_records(work, "global")), "lesion_mirror": str(loc_records(work, "lesion")),
                "global_aligned": str(aligned_loc_records("global")),
                "lesion_aligned": str(aligned_loc_records("lesion"))}:
            return False
        if not all(sha256(v["path"]) == v["sha256"] for v in ins.values()):
            return False
    except (OSError, KeyError, TypeError):
        return False
    return all(done_loc(work, derived, a) for a in ARMS)


def progress_gen(work, derived, arm):
    tot = "?"
    try:
        tot = str(len((wdir(work) / "gen_order.txt").read_text().split()))
    except OSError:
        pass
    for p in (gen_dir(derived) / "partial" / jsonl_path(derived, arm).name, jsonl_path(derived, arm)):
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
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    q = not a.verbose
    try:
        if a.cmd == "done-prep":
            return 0 if done_prep(a.work, a.zfix) else 1
        if a.cmd == "done-tokens":
            return 0 if done_tokens(a.work, a.derived, a.zfix, a.shard, a.smoke, q) else 1
        if a.cmd == "done-smoke":
            return 0 if done_gate_json(smoke_json(a.work), a.zfix) else 1
        if a.cmd == "done-gate":
            return 0 if done_gate_json(gate_json(a.work), a.zfix) else 1
        if a.cmd == "done-gen":
            return 0 if done_gen(a.work, a.derived, a.arm) else 1
        if a.cmd == "done-merge":
            return 0 if done_merge(a.work, a.derived, a.arm) else 1
        if a.cmd == "done-loc":
            return 0 if done_loc(a.work, a.derived, a.arm) else 1
        if a.cmd == "done-paired":
            return 0 if done_paired(a.work, a.derived) else 1
        if a.cmd == "progress-tokens":
            patch_mirror(phase1()).progress_tokens(a.work, a.derived, a.shard, a.smoke)
            return 0
        if a.cmd == "progress-gen":
            progress_gen(a.work, a.derived, a.arm)
            return 0
    except (OSError, ValueError, KeyError):
        if a.cmd.startswith("progress"):
            print("?/?")
            return 0
        return 1
    ap.error(f"unknown command {a.cmd}")


if __name__ == "__main__":
    sys.exit(main())
