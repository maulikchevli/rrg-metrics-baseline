"""Shared constants, layout, in-process patches and stdlib-only checks of the zfix3_nv component: the six in-house
NV-Reason-CT-encoder image-route arms (Global / Anatomy pool / Lesion pool, no-FT and FT12) re-run with the orientation
fix. Stdlib only at import (the done / progress checks run under the launcher's python3 and create nothing).

What is reused, unchanged, by patching module objects in-process (never on disk), as zfix2/imaging/z2img.py does:
  phase 1 (zfix/imaging): zimg (layout + checks), prep.py (test side), gate_tokens.py (with the NV signatures of
          gate_nv.py), gate_sidecars.py, gen_noft.py, merge.py, extract_tokens.record / purge_stale / latest_prov
  phase 2 (zfix2/imaging): z2img (train-side training layout), train_ft.py, gen_ft.py, merge_ft.py
New here: nvload.py (corrected affine inside the authors' ImageLoader3D), extract_nv.py, sidecars_nv.py, gate_nv.py,
prep_nv.py (train side), compare_nv.py.

  patch_side(Z, side, work, kind)   phase-1 zimg -> NV layout of one side ("test": 2,953 manifest scans; "train":
                                    3,089 report volumes for tokens / the 3,036 of them in the train manifest for sidecars)
  patch_ft(Z, derived, smoke)       phase-1 zimg -> NV FT generation / merge (test side, FT stems, FT checkpoint)
  patch_z2(Z2)                      phase-2 z2img -> NV training layout (train side) and NV FT generation

Layout (W3 = <work>/zfix3_nv/<side> text, D3 = <derived>/zfix3_nv/<side> restricted, group-only):
  W3/test : prep.json, cohort.tsv, gen_order.txt, shards/, configs/ (eval twins), smoke/, tokens/ (prov / status /
            failed), sidecars/{v2,v3}/, gates/, gen/<arm>_noft.json, gen/<arm>_ft12.json
  W3/train: prep.json, cohort.tsv (tokens), cohort_sidecars.tsv, shards/, configs/ (train twins + _bs2 + _smoke),
            smoke/, tokens/, sidecars/{v2,v3}/, gates/, train/train_<arm>.json
  D3/test : tokens/test/<acc>.pt, anatomical_weights/test (v2, 63 slots), anatomical_weights_v3/test (v3, 64 slots),
            smoke/{tokens,anatomical_weights,anatomical_weights_v3}, gen/ (val CSV with the German reference text,
            <arm>_noft.jsonl, <arm>_ft12.jsonl, partial/), tmp/
  D3/train: tokens/train, anatomical_weights/train, anatomical_weights_v3/train, smoke/, ckpt/<arm>_inhouse_ft12 (FT weights
            trained on in-house reports), smoke/ckpt/, tmp/
  <work>/zfix3_nv/compare/: compare.json, compare.md, per_study/ (job zfix3_nv.compare)

    python3 z3nv.py done-prep      --work W --side S --zfix T
    python3 z3nv.py done-tokens    --work W --derived D --side S --zfix T (--shard i/n | --smoke)
    python3 z3nv.py done-sidecars  --work W --derived D --side S --zfix T [--smoke]          (v2 and v3)
    python3 z3nv.py done-gate      --work W --side S --name tokens|v2|v3 --zfix T
    python3 z3nv.py done-smoke     --work W --side S --name smoke_tokens|smoke_sidecars_v2|smoke_sidecars_v3 --zfix T
    python3 z3nv.py done-gen       --work W --derived D --arm A (--noft | --ft) [--smoke]
    python3 z3nv.py done-train     --work W --derived D --arm A [--smoke]
    python3 z3nv.py done-merge     --work W --derived D --arm A (--noft | --ft) --out DIR
    python3 z3nv.py done-compare   --work W
    python3 z3nv.py progress-tokens | progress-sidecars | progress-train | progress-gen   (same args)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent                    # .../inhouse_rerun/zfix3/nv
IM = HERE.parents[1]                                      # .../inhouse_rerun
EB = IM.parent
REPO = EB.parent
RUNS = REPO / "runs/external_baselines"
P1 = IM / "zfix" / "imaging"                              # phase 1 (reused, never modified)
P2 = IM / "zfix2" / "imaging"                             # phase 2 (reused, never modified)
GROUP = "zfix3_nv"
SIDES = ("test", "train")
SPLIT = {"test": "test", "train": "train"}

# ---- stored recipe (runs/nvreason_ct_inhouse; read only, never written) ---------------------------------------------
NVR = REPO / "runs/nvreason_ct_inhouse"
NV_CONFIGS = NVR / "configs"
CHECK_ALIGN = NVR / "check_align.py"                      # stored gate (tokens vs NV mask weights, 8 flips)
CHECK_LESION = NVR / "check_lesion.py"                    # stored gate (lesion-slot firing, NV vs COLIPRI grid)
ALIGN_PROBE = NVR / "align_probe_nv.npz"                  # CT-RATE organ probes on NV tokens
BR = Path("/workspace/code/image_route/inhouse")
EMB = BR / "emb/inhouse_nvreason_ct"                          # stored NV tokens / weights (reproduction checks only)
NIFTI_EXTRA = EMB / "nifti_extra"                         # npz_extra.py: NIfTIs of report volumes outside the NIfTI set
NIFTI = {"test": Path("/workspace/data/inhouse"),
         "train": Path("/workspace/data/inhouse")}
PY = REPO / ".venv/bin/python"
HF_HOME = "/workspace/data/hf_cache"                        # scripts/env.sh, sourced by run_arm.sh / pipeline.sh
CKPT_ROOT = Path("/workspace/data/checkpoints/vlm_rrg")
EXTRACTOR = REPO / "scripts/extract_nvreason_ct_embeddings.py"
WEIGHTS = REPO / "scripts/extract_nvreason_ct_anatomical_weights.py"
TOKEN_SEQ, TOKEN_DIM = 13824, 864
TOKEN_MIN_BYTES = 23_800_000                              # 13824 x 864 bf16 = 23,887,872 bytes + torch.save zip
SIDECAR_SUB = {"v2": "anatomical_weights", "v3": "anatomical_weights_v3"}   # NV builder out dirs (63 / 64 slots)
COLIPRI_V3 = {"test": "zfix_img/weights_v3/test", "train": "zfix2_img/weights_v3/train"}   # corrected, under <derived>
ALLOW_ENV = "Z3NV_ALLOW_MISSING"

# env.sh ARM_STEM / ARM_CKPT; stems of the corrected rows; stored rows they re-run (OUTPUTS in env.sh)
ARMS = {
    "global": dict(cfg_stem="perceiver_qwen3vl_2b", ckpt="perceiver_qwen3_5_2b_nvreason_ct_ddp4", sidecar=None,
                   noft="nv_global_noft_zfix", ft="nv_global_ft_zfix", stored_noft="nv_global_noft",
                   stored_ft="nv_global_ft12", colipri_noft="global_noft_zfix", colipri_ft="global_ft_zfix",
                   name="NV Global (Perceiver)"),
    "anat": dict(cfg_stem="anatomical_medarc_selectmerge_qwen3_5_2b",
                 ckpt="anatomical_medarc_selectmerge_qwen3_5_2b_nvreason_ct", sidecar="v2",
                 noft="nv_anat_noft_zfix", ft="nv_anat_ft_zfix", stored_noft="nv_anat_noft", stored_ft="nv_anat_ft12",
                 colipri_noft="anat_noft_zfix", colipri_ft="anat_ft_zfix", name="NV Anatomy pool"),
    "lesion": dict(cfg_stem="anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion",
                   ckpt="anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion_nvreason_ct", sidecar="v3",
                   noft="nv_lesion_noft_zfix", ft="nv_lesion_ft_zfix", stored_noft="nv_lesion_noft",
                   stored_ft="nv_lesion_ft12", colipri_noft="lesion_noft_zfix", colipri_ft="lesion_ft_zfix",
                   name="NV Lesion pool"),
}
# stored NV ft12 runs (runs/nvreason_ct_inhouse/logs/arm_<arm>.log, ft_<arm>.log, 2026-11-06): "[data] train=N val=64",
# 12 epochs at 8 x 3 -> 123 / 121 optimizer steps per epoch; one H100 each
STORED_N_TRAIN = {"global": 2936, "anat": 2884, "lesion": 2884}
STORED_N_VAL = 64
STORED_STEPS = {"global": 1476, "anat": 1452, "lesion": 1452}
STORED_HOURS = {"global": 4.43, "anat": 2.00, "lesion": 3.70}
VARIANTS = ("bs8", "bs2")                 # run_arm.sh ft(): <stem>_inhouse_nvreason_ct.yaml, then the _bs2 twin
SMOKE_SAMPLES = 48


def display(arm, ft):
    return f"{ARMS[arm]['name']} {'FT' if ft else 'no-FT'} [zfix]"


def stem(arm, ft):
    return ARMS[arm]["ft" if ft else "noft"]


# ---- layout ----------------------------------------------------------------------------------------------------------
def wdir(work, side) -> Path:
    return Path(work) / GROUP / side


def ddir(derived, side) -> Path:
    return Path(derived) / GROUP / side


def tokens_dir(derived, side, smoke=False) -> Path:
    return ddir(derived, side) / ("smoke/tokens" if smoke else f"tokens/{SPLIT[side]}")


def sidecar_dir(derived, side, version, smoke=False) -> Path:
    return ddir(derived, side) / (f"smoke/{SIDECAR_SUB[version]}" if smoke else f"{SIDECAR_SUB[version]}/{SPLIT[side]}")


def tok_rec_dir(work, side, smoke=False) -> Path:
    return wdir(work, side) / ("smoke/tokens" if smoke else "tokens")


def sc_rec_dir(work, side, version, smoke=False) -> Path:
    return wdir(work, side) / (f"smoke/sidecars_{version}" if smoke else f"sidecars/{version}")


def cohort_tsv(work, side, kind="tokens") -> Path:
    return wdir(work, side) / ("cohort_sidecars.tsv" if (side == "train" and kind == "sidecars") else "cohort.tsv")


def shard_csv(work, side, i, n) -> Path:
    return wdir(work, side) / "shards" / f"tok_{i}of{n}.csv"


def gate_json(work, side, name) -> Path:
    return wdir(work, side) / "gates" / f"{name}.json"


def eval_config(work, arm, smoke=False) -> Path:
    """test-side eval twin (written by phase-1 prep.py under the NV layout; also the FT eval config, as run_arm.sh ftev)"""
    return wdir(work, "test") / "configs" / f"{ARMS[arm]['cfg_stem']}_inhouse_eval_zfix{'_smoke' if smoke else ''}.yaml"


def stored_eval_config(arm) -> Path:
    return NV_CONFIGS / f"{ARMS[arm]['cfg_stem']}_inhouse_eval_nvreason_ct.yaml"


def stored_train_config(arm, variant="bs8") -> Path:
    return NV_CONFIGS / f"{ARMS[arm]['cfg_stem']}_inhouse_nvreason_ct{'' if variant == 'bs8' else '_bs2'}.yaml"


def train_config(work, arm, variant="bs8", smoke=False) -> Path:
    suf = ("" if variant == "bs8" else "_bs2") + ("_smoke" if smoke else "")
    return wdir(work, "train") / "configs" / f"{ARMS[arm]['cfg_stem']}_inhouse_nvzfix3_ft12{suf}.yaml"


def ckpt_dir(derived, arm, smoke=False) -> Path:
    return ddir(derived, "train") / ("smoke/ckpt" if smoke else "ckpt") / f"{arm}_inhouse_ft12"


def train_rec(work, arm, smoke=False) -> Path:
    return wdir(work, "train") / ("smoke" if smoke else "train") / f"train_{arm}.json"


def gen_dir(derived) -> Path:
    return ddir(derived, "test") / "gen"


def jsonl_path(derived, arm, ft, smoke=False) -> Path:
    t = "ft12" if ft else "noft"
    return gen_dir(derived) / (f"smoke_{arm}_{t}.jsonl" if smoke else f"{arm}_{t}.jsonl")


def gen_rec(work, arm, ft, smoke=False) -> Path:
    return wdir(work, "test") / ("smoke" if smoke else "gen") / f"{arm}_{'ft12' if ft else 'noft'}.json"


def out_dir(arm, ft) -> Path:
    return RUNS / "inhouse" / stem(arm, ft)


def compare_dir(work) -> Path:
    return Path(work) / GROUP / "compare"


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


def read_tsv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def accnr_of(v: str) -> str:
    name = Path(str(v)).name
    return name[:-7] if name.endswith(".nii.gz") else name[:-4] if name.endswith(".nii") else name


def cohort(work, side, kind="tokens") -> list:
    """[(VolumeName, accnr, flip_z)] of the side's cohort file"""
    return [(r["VolumeName"], r["accnr"], int(r["flip_z"])) for r in read_tsv(cohort_tsv(work, side, kind))]


def allowed_missing(n) -> int:
    v = (os.environ.get(ALLOW_ENV) or "").strip()
    return int(v) if v else max(1, int(0.005 * n))


# ---- patches of the phase-1 / phase-2 module objects -----------------------------------------------------------------
def phase1():
    """the phase-1 zimg module under its own name (the phase-1 runners' `import zimg as Z` get this object)"""
    if str(P1) not in sys.path:
        sys.path.insert(0, str(P1))
    import zimg  # noqa: PLC0415
    assert Path(zimg.__file__).resolve().parent == P1, zimg.__file__
    return zimg


def phase2():
    """the phase-2 z2img module under its own name (train_ft / gen_ft / merge_ft get this object); P1 stays ahead of
    P2 on sys.path, so `import prep` / `merge` in a runner resolve to phase 1 as they would there"""
    phase1()
    if str(P2) not in sys.path:
        sys.path.append(str(P2))
    import z2img  # noqa: PLC0415
    assert Path(z2img.__file__).resolve().parent == P2, z2img.__file__
    return z2img


def _noft_arms():
    return {a: dict(stem=A["noft"], replaces=A["stored_noft"], display=display(a, False), cfg_stem=A["cfg_stem"],
                    ckpt=A["ckpt"], sidecar=A["sidecar"]) for a, A in ARMS.items()}


def patch_side(Z, side, work, kind="tokens"):
    """phase-1 zimg -> the NV layout of one side (see the module doc). kind: which cohort Z.cohort() returns (train)."""
    assert side in SIDES and kind in ("tokens", "sidecars"), (side, kind)
    Z.GROUP = f"{GROUP}/{side}"                      # wdir / ddir / rec dirs / shard_csv / gate_json / gen / configs
    Z.tokens_dir = lambda derived, smoke=False, _s=side: tokens_dir(derived, _s, smoke)
    Z.sidecar_dir = lambda derived, version, smoke=False, _s=side: sidecar_dir(derived, _s, version, smoke)
    Z.tok_rec_dir = lambda w, smoke=False, _s=side: tok_rec_dir(w, _s, smoke)
    Z.sc_rec_dir = lambda w, version, smoke=False, _s=side: sc_rec_dir(w, _s, version, smoke)
    Z.BR = REPO                                      # cwd + PYTHONPATH of the NV runs (run_arm.sh: cd $REPO)
    Z.PY, Z.HF_HOME = PY, HF_HOME
    Z.STORED, Z.STORED_CONFIGS, Z.CHECK_ALIGN, Z.ALIGN_PROBE = NVR, NV_CONFIGS, CHECK_ALIGN, ALIGN_PROBE
    Z.ORIG_EXTRACTOR, Z.ORIG_SIDECAR = EXTRACTOR, WEIGHTS
    Z.STORED_TOKENS = EMB / SPLIT[side]
    Z.STORED_WEIGHTS = {v: EMB / s / SPLIT[side] for v, s in SIDECAR_SUB.items()}
    Z.TOKEN_SEQ, Z.TOKEN_DIM, Z.TOKEN_MIN_BYTES = TOKEN_SEQ, TOKEN_DIM, TOKEN_MIN_BYTES
    Z.ARMS = _noft_arms()
    Z.stored_config = stored_eval_config
    Z.ckpt = lambda arm: CKPT_ROOT / ARMS[arm]["ckpt"]
    Z.out_dir = lambda arm: out_dir(arm, False)
    Z.ALLOW_ENV = ALLOW_ENV
    Z.jsonl_path = lambda derived, arm, smoke=False: jsonl_path(derived, arm, False, smoke)
    Z.gen_rec = lambda w, arm, smoke=False: gen_rec(w, arm, False, smoke)
    if side == "train":
        Z.cohort = lambda w, _k=kind: cohort(w, "train", _k)
        n = len(cohort(work, "train", kind)) if cohort_tsv(work, "train", kind).is_file() else 0
        Z.N_COHORT = n
        Z.merge_allowed = lambda m=None, _n=n: allowed_missing(m or _n)
    else:
        Z.N_COHORT = 2953
        Z.merge_allowed = lambda m=None: allowed_missing(m or 2953)
    Z._zfix3_side = side
    return Z


def patch_ft(Z, derived, smoke=False, work=None):
    """phase-1 zimg -> NV FT generation / merge on the test side (eval twins, test tokens / sidecars unchanged; FT stems,
    the train-side FT checkpoint, the _ft12 jsonl and record)"""
    patch_side(Z, "test", work or ".")
    Z.ARMS = {a: dict(stem=A["ft"], replaces=A["stored_ft"], display=display(a, True), cfg_stem=A["cfg_stem"],
                      ckpt=str(ckpt_dir(derived, a, smoke)), sidecar=A["sidecar"]) for a, A in ARMS.items()}
    Z.ckpt = lambda arm, _d=derived, _s=smoke: ckpt_dir(_d, arm, _s)
    Z.jsonl_path = lambda d, arm, smoke=False: jsonl_path(d, arm, True, smoke)
    Z.gen_rec = lambda w, arm, smoke=False: gen_rec(w, arm, True, smoke)
    Z.out_dir = lambda arm: out_dir(arm, True)
    return Z


def patch_z2(Z2):
    """phase-2 z2img -> the NV training layout and the NV FT generation (train_ft.py / gen_ft.py / merge_ft.py read
    every path through it)"""
    Z2.GROUP = f"{GROUP}/train"
    Z2.BR = REPO
    Z2.PY, Z2.HF_HOME = PY, HF_HOME
    Z2.ARMS = {a: dict(stem=A["ft"], replaces=A["stored_ft"], stored_key=None, display=display(a, True),
                       cfg_stem=A["cfg_stem"], sidecar=A["sidecar"], init=A["ckpt"]) for a, A in ARMS.items()}
    Z2.STORED_N_TRAIN, Z2.STORED_N_VAL = dict(STORED_N_TRAIN), STORED_N_VAL
    Z2.STORED_STEPS, Z2.STORED_HOURS = dict(STORED_STEPS), dict(STORED_HOURS)
    Z2.VARIANTS, Z2.SMOKE_SAMPLES, Z2.ALLOW_ENV = VARIANTS, SMOKE_SAMPLES, ALLOW_ENV
    Z2.STORED_CONFIGS = NV_CONFIGS
    Z2.CKPT_ROOT = CKPT_ROOT
    Z2.wdir = lambda work: wdir(work, "train")
    Z2.ddir = lambda derived: ddir(derived, "train")
    Z2.tokens_dir = lambda derived, smoke=False: tokens_dir(derived, "train", smoke)
    Z2.sidecar_dir = lambda derived, version, smoke=False: sidecar_dir(derived, "train", version, smoke)
    Z2.tok_rec_dir = lambda work, smoke=False: tok_rec_dir(work, "train", smoke)
    Z2.sc_rec_dir = lambda work, version: sc_rec_dir(work, "train", version)
    Z2.cohort_tsv = lambda work, kind="tokens": cohort_tsv(work, "train", kind)
    Z2.cohort = lambda work, kind="tokens": cohort(work, "train", kind)
    Z2.ckpt_dir = ckpt_dir
    Z2.train_config = train_config
    Z2.stored_train_config = stored_train_config
    Z2.train_rec = train_rec
    Z2.gen_rec = lambda work, arm, smoke=False: gen_rec(work, arm, True, smoke)
    Z2.gen_dir = gen_dir
    Z2.jsonl_path = lambda derived, arm, smoke=False: jsonl_path(derived, arm, True, smoke)
    Z2.out_dir = lambda arm: out_dir(arm, True)
    Z2.allowed_missing = allowed_missing
    Z2.patch_ft = lambda Z, derived, smoke=False: patch_ft(Z, derived, smoke)
    Z2.patch_train = None                            # never the COLIPRI train layout from here
    Z2._zfix3 = True
    return Z2


# ---- checks (stdlib; create nothing) ---------------------------------------------------------------------------------
def done_prep(work, side, zfix) -> bool:
    j = read_json(wdir(work, side) / "prep.json")
    if not j or not j.get("ok"):
        return False
    try:
        if j["zfix_sha256"] != sha256(zfix) or str(Path(j["zfix"])) != str(Path(zfix)):
            return False
        for p, h in list(j["files"].items()) + list((j.get("sources") or {}).items()):
            if not Path(p).is_file() or sha256(p) != h:
                return False
        return j.get("nv_side") == side
    except (OSError, KeyError):
        return False


def _Z(side, work, kind="tokens"):
    return patch_side(phase1(), side, work, kind)


def done_sidecars_both(work, derived, side, zfix, smoke=False, quiet=True) -> bool:
    Z = _Z(side, work, "sidecars")
    return all(Z.done_sidecars(work, derived, zfix, v, smoke, quiet) for v in ("v2", "v3"))


def done_gen(work, derived, arm, ft, smoke=False) -> bool:
    if not ft:
        return _Z("test", work).done_gen(work, derived, arm, smoke)
    Z2 = patch_z2(phase2())
    return Z2.done_gen(work, derived, arm, smoke)


def done_train(work, derived, arm, smoke=False, quiet=True) -> bool:
    Z2 = patch_z2(phase2())
    _Z("train", work, "tokens")                      # TOKEN_MIN_BYTES etc. for z2img.fingerprint's phase-1 calls
    return Z2.done_train(work, derived, arm, smoke, quiet)


def done_merge(work, derived, arm, ft, out) -> bool:
    if not ft:
        _Z("test", work)
        import merge  # noqa: PLC0415  (phase 1)
        return merge.check(work, arm, out)
    Z2 = patch_z2(phase2())
    try:
        cur = Z2.done_gen(work, derived, arm)
    except (OSError, ValueError, KeyError):
        cur = False
    Z = patch_ft(phase1(), derived)
    import merge  # noqa: PLC0415  (phase 1)
    assert merge.Z is Z
    return bool(cur and merge.check(work, arm, out))


def done_compare(work) -> bool:
    j = read_json(compare_dir(work) / "compare.json")
    if not j or not j.get("ok"):
        return False
    try:
        return all(Path(p).is_file() and sha256(p) == h for p, h in j["inputs"].items())
    except (OSError, KeyError):
        return False


def progress_train(derived, arm, smoke=False):
    try:
        print(f"{len(list(ckpt_dir(derived, arm, smoke).glob('checkpoint-*')))}/{1 if smoke else 12}")
    except OSError:
        print("?/12")


def progress_gen(work, derived, arm, ft):
    tot = "?"
    try:
        tot = str(len((wdir(work, "test") / "gen_order.txt").read_text().split()))
    except OSError:
        pass
    final = jsonl_path(derived, arm, ft)
    for p in (final.parent / "partial" / final.name, final):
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
    ap.add_argument("--side", choices=SIDES)
    ap.add_argument("--zfix")
    ap.add_argument("--shard")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--arm", choices=list(ARMS))
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--ft", action="store_true")
    g.add_argument("--noft", action="store_true")
    ap.add_argument("--name")
    ap.add_argument("--out")
    ap.add_argument("--version", choices=["v2", "v3"])
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    q = not a.verbose
    c = a.cmd
    try:
        if c == "done-prep":
            return 0 if done_prep(a.work, a.side, a.zfix) else 1
        if c in ("done-tokens", "progress-tokens"):
            Z = _Z(a.side, a.work, "tokens")
            if c == "done-tokens":
                return 0 if Z.done_tokens(a.work, a.derived, a.zfix, a.shard, a.smoke, q) else 1
            Z.progress_tokens(a.work, a.derived, a.shard, a.smoke)
            return 0
        if c == "done-sidecars":
            return 0 if done_sidecars_both(a.work, a.derived, a.side, a.zfix, a.smoke, q) else 1
        if c == "progress-sidecars":
            _Z(a.side, a.work, "sidecars").progress_sidecars(a.work, a.derived, a.version or "v3")
            return 0
        if c == "done-gate":
            return 0 if _Z(a.side, a.work).done_gate(a.work, a.name, a.zfix) else 1
        if c == "done-smoke":
            Z = _Z(a.side, a.work)
            return 0 if Z.done_json(Z.wdir(a.work) / "smoke" / f"{a.name}.json", a.zfix) else 1
        if c == "done-gen":
            return 0 if done_gen(a.work, a.derived, a.arm, a.ft, a.smoke) else 1
        if c == "done-train":
            return 0 if done_train(a.work, a.derived, a.arm, a.smoke, q) else 1
        if c == "done-merge":
            return 0 if done_merge(a.work, a.derived, a.arm, a.ft, a.out) else 1
        if c == "done-compare":
            return 0 if done_compare(a.work) else 1
        if c == "progress-train":
            progress_train(a.derived, a.arm, a.smoke)
            return 0
        if c == "progress-gen":
            progress_gen(a.work, a.derived, a.arm, a.ft)
            return 0
    except (OSError, ValueError, KeyError, AssertionError):
        if c.startswith("progress"):
            print("?/?")
            return 0
        return 1
    ap.error(f"unknown command {c}")


if __name__ == "__main__":
    sys.exit(main())
