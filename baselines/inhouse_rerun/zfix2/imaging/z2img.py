"""Shared layout, patches and stdlib-only checks of the phase-2 imaging component (COLIPRI FT12 arms re-trained on the
orientation-corrected TRAIN cohort, job group zfix2_img).

Phase-1 code (zfix/imaging/: extract_tokens.py, build_sidecars.py, gate_tokens.py, gate_sidecars.py, gen_noft.py,
merge.py) is reused unchanged. It reads every path through its module `zimg` (zfix/imaging/zimg.py). This module
redirects that module in-process, never on disk:

  patch_train(Z, work, kind)   train side: Z.GROUP = "zfix2_img" (so W2 = <work>/zfix2_img, D2 = <derived>/zfix2_img), token
                               dir D2/tokens/train, sidecars D2/weights_v*/train, coverage allowance from the phase-2 cohort
                               (kind "tokens": 3,089 report volumes; "sidecars": the 3,036 of them in the train manifest),
                               stored reference tokens = image_route/inhouse/emb/inhouse_ofix/train
  patch_ft(Z, derived, smoke)  test side (generation / merge): GROUP stays "zfix_img" (the phase-1 eval twins, test tokens
                               and sidecars are read as they are); only ARMS (FT stems), the checkpoint (the new FT dir),
                               the jsonl / partial dir (D2/gen) and the generation record (W2/gen) change

    python3 z2img.py done-prep     --work W --zfix T
    python3 z2img.py done-tokens   --work W --derived D --zfix T (--shard i/n | --smoke)
    python3 z2img.py done-sidecars --work W --derived D --zfix T --version v2|v3
    python3 z2img.py done-gate     --work W --name tokens|v2|v3 --zfix T
    python3 z2img.py done-smoke    --work W --name smoke_tokens --zfix T
    python3 z2img.py done-train    --work W --derived D --arm A [--smoke]
    python3 z2img.py done-gen      --work W --derived D --arm A [--smoke]
    python3 z2img.py progress-tokens | progress-sidecars | progress-train | progress-gen  (same args)
Done checks never create anything; in the sandbox (derived tree hidden) they exit 1 quietly.

Layout (W2 = <work>/zfix2_img text, D2 = <derived>/zfix2_img restricted, group-only):
  W2/prep.json, cohort.tsv (3,089 token volumes), cohort_sidecars.tsv (3,036), shards/, configs/ (train twins), smoke/,
     tokens/ + sidecars/<v>/ (phase-1 status / provenance / failure records), gates/, train/<arm>.json, gen/<arm>_ft12.json
  D2/tokens/train, weights_v2/train, weights_v3/train, smoke/{tokens,ckpt}, ckpt/<arm>_inhouse_ft12 (FT checkpoints),
     gen/ (<arm>_ft12.jsonl + partial/), tmp/
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent                    # .../inhouse_rerun/zfix2/imaging
IM = HERE.parents[1]                                      # .../inhouse_rerun
EB = IM.parent
REPO = EB.parent
RUNS = REPO / "runs/external_baselines"
P1 = IM / "zfix" / "imaging"                              # phase-1 component (reused, never modified)
GROUP = "zfix2_img"
P1_GROUP = "zfix_img"

BR = Path("/workspace/code/image_route/inhouse")
PY = REPO / ".venv/bin/python"
HF_HOME = "/workspace/data/hf_cache"
STORED = REPO / "image_route/inhouse"
STORED_CONFIGS = STORED / "configs"
STORED_TRAIN_TOKENS = BR / "emb/inhouse_ofix/train"           # stored imgfix train+dev tokens (reproduction check)
STORED_TRAIN_WEIGHTS = {"v2": BR / "emb/inhouse_weights_v2/train", "v3": BR / "emb/inhouse_weights_v3/train"}
STORED_FT_OUT = BR / "out_ofix"                           # stored FT checkpoints (never written; config check only)
CKPT_ROOT = Path("/workspace/data/checkpoints/vlm_rrg")      # CT-RATE checkpoints = init_from_ckpt (unchanged)

# The three FT rows (registry_img.py). cfg_stem: image_route/inhouse/configs/<cfg_stem>_inhouse_ofix_ft12[_bs2].yaml (train)
# and <cfg_stem>_inhouse_eval_ofix.yaml (FT eval = the phase-1 twin W/zfix_img/configs/<cfg_stem>_inhouse_eval_zfix.yaml).
ARMS = {
    "global": dict(stem="global_ft_zfix", replaces="global_ft12_imgfix", stored_key="inhouse_global_ft",
                   display="Global (Perceiver) FT [zfix]", cfg_stem="perceiver_qwen3vl_2b", sidecar=None,
                   init="perceiver_qwen3vl_2b_ddp4"),
    "anat": dict(stem="anat_ft_zfix", replaces="anat_ft12_imgfix", stored_key="inhouse_anat_ft",
                 display="Anatomy pool FT [zfix]", cfg_stem="anatomical_medarc_selectmerge_qwen3_5_2b", sidecar="v2",
                 init="anatomical_medarc_selectmerge_qwen3_5_2b"),
    "lesion": dict(stem="lesion_ft_zfix", replaces="lesion_ft12_imgfix", stored_key="inhouse_lesion_ft",
                   display="Lesion pool FT [zfix]", cfg_stem="anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion",
                   sidecar="v3", init="anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion"),
}
# stored ft12 runs (image_route/inhouse/logs/arm_<arm>.log, 2026-10-11): "[data] train=N val=64"; 12 epochs, 123 / 121
# optimizer steps per epoch (T=1476 / 1452); wall time on one H100 each (logs/ft12_<arm>.log)
STORED_N_TRAIN = {"global": 2936, "anat": 2884, "lesion": 2884}
STORED_N_VAL = 64
STORED_STEPS = {"global": 1476, "anat": 1452, "lesion": 1452}
STORED_HOURS = {"global": 4.40, "anat": 2.09, "lesion": 3.76}
VARIANTS = ("bs8", "bs2")                 # run_arm_ofix.sh ft(): <stem>_inhouse_ofix_ft12.yaml, then the _bs2 twin
SMOKE_SAMPLES = 48                        # train.py --max-samples for the smoke: 2 optimizer steps at 8 x 3
ALLOW_ENV = "Z2IMG_ALLOW_MISSING"         # coverage override (phase 1: ZIMG_ALLOW_MISSING)


# ---- layout ----------------------------------------------------------------------------------------------------------
def wdir(work) -> Path:
    return Path(work) / GROUP


def ddir(derived) -> Path:
    return Path(derived) / GROUP


def tokens_dir(derived, smoke=False) -> Path:
    return ddir(derived) / ("smoke/tokens" if smoke else "tokens/train")


def sidecar_dir(derived, version, smoke=False) -> Path:
    return ddir(derived) / (f"smoke/weights_{version}" if smoke else f"weights_{version}/train")


def tok_rec_dir(work, smoke=False) -> Path:
    return wdir(work) / ("smoke/tokens" if smoke else "tokens")


def sc_rec_dir(work, version) -> Path:
    return wdir(work) / "sidecars" / version


def cohort_tsv(work, kind="tokens") -> Path:
    return wdir(work) / ("cohort.tsv" if kind == "tokens" else "cohort_sidecars.tsv")


def ckpt_dir(derived, arm, smoke=False) -> Path:
    """FT checkpoint (train.py --output-dir): restricted tree, like the stored image_route/inhouse/out_ofix (group-only)"""
    return ddir(derived) / ("smoke/ckpt" if smoke else "ckpt") / f"{arm}_inhouse_ft12"


def train_config(work, arm, variant="bs8", smoke=False) -> Path:
    suf = ("" if variant == "bs8" else "_bs2") + ("_smoke" if smoke else "")
    return wdir(work) / "configs" / f"{ARMS[arm]['cfg_stem']}_inhouse_zfix2_ft12{suf}.yaml"


def stored_train_config(arm, variant="bs8") -> Path:
    return STORED_CONFIGS / f"{ARMS[arm]['cfg_stem']}_inhouse_ofix_ft12{'' if variant == 'bs8' else '_bs2'}.yaml"


def train_rec(work, arm, smoke=False) -> Path:
    return wdir(work) / ("smoke" if smoke else "train") / f"train_{arm}.json"


def gen_rec(work, arm, smoke=False) -> Path:
    return wdir(work) / ("smoke" if smoke else "gen") / f"{arm}_ft12.json"


def gen_dir(derived) -> Path:
    return ddir(derived) / "gen"


def jsonl_path(derived, arm, smoke=False) -> Path:
    return gen_dir(derived) / (f"smoke_{arm}_ft12.jsonl" if smoke else f"{arm}_ft12.jsonl")


def out_dir(arm) -> Path:
    return RUNS / "inhouse" / ARMS[arm]["stem"]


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


def cohort(work, kind="tokens") -> list:
    """[(VolumeName, accnr, flip_z)] of prep's cohort.tsv (kind tokens) / cohort_sidecars.tsv (kind sidecars)"""
    return [(r["VolumeName"], r["accnr"], int(r["flip_z"])) for r in read_tsv(cohort_tsv(work, kind))]


def allowed_missing(n) -> int:
    v = (os.environ.get(ALLOW_ENV) or "").strip()
    return int(v) if v else max(1, int(0.005 * n))


# ---- phase-1 module + patches ----------------------------------------------------------------------------------------
def phase1():
    """the phase-1 zimg module under its own name, so that the phase-1 runners' `import zimg as Z` get this object"""
    if str(P1) not in sys.path:
        sys.path.insert(0, str(P1))
    import zimg  # noqa: PLC0415
    assert Path(zimg.__file__).resolve().parent == P1, zimg.__file__
    return zimg


def patch_train(Z, work, kind="tokens"):
    """train-side redirect of phase-1 zimg (see module doc). kind: which cohort Z.cohort() returns."""
    assert kind in ("tokens", "sidecars"), kind
    Z.GROUP = GROUP                                       # wdir / ddir / tok_rec_dir / sc_rec_dir / shard_csv / gates
    Z.tokens_dir = tokens_dir
    Z.sidecar_dir = sidecar_dir
    Z.cohort = lambda w, _k=kind: cohort(w, _k)
    n = len(cohort(work, kind)) if cohort_tsv(work, kind).is_file() else 0
    Z.N_COHORT = n
    Z.ALLOW_ENV = ALLOW_ENV
    Z.merge_allowed = lambda m=None, _n=n: allowed_missing(m or _n)
    Z.STORED_TOKENS = STORED_TRAIN_TOKENS
    Z.STORED_WEIGHTS = dict(STORED_TRAIN_WEIGHTS)
    return Z


def patch_ft(Z, derived, smoke=False):
    """test-side redirect for the FT generation / merge (phase-1 eval twins, test tokens and sidecars unchanged)"""
    assert Z.GROUP == P1_GROUP, Z.GROUP
    Z.ARMS = {a: dict(stem=A["stem"], replaces=A["replaces"], display=A["display"], cfg_stem=A["cfg_stem"],
                      ckpt=str(ckpt_dir(derived, a, smoke)), sidecar=A["sidecar"]) for a, A in ARMS.items()}
    Z.ckpt = lambda arm, _d=derived, _s=smoke: ckpt_dir(_d, arm, _s)
    Z.gen_dir = gen_dir
    Z.jsonl_path = jsonl_path
    Z.gen_rec = gen_rec
    Z.out_dir = out_dir
    return Z


# ---- phase-2 checks --------------------------------------------------------------------------------------------------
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


def fingerprint(work, arm) -> str:
    """sha256 over the token (+ sidecar) status files the training read (phase-1 status_fingerprint rule)"""
    Z = phase1()
    v = ARMS[arm]["sidecar"]
    return Z.status_fingerprint([tok_rec_dir(work)] + ([sc_rec_dir(work, v)] if v else []))


def file_ok(p: Path, rec: dict) -> bool:
    try:
        st = p.stat()
    except OSError:
        return False
    return st.st_size == rec["size"] and st.st_mtime_ns == rec["mtime_ns"]


def done_train(work, derived, arm, smoke=False, quiet=True) -> bool:
    """train record ok, its config twin unchanged, every checkpoint file it lists unchanged (size, mtime), and the token /
    sidecar status it trained on unchanged; the record is written only after a complete train.py run"""
    j = read_json(train_rec(work, arm, smoke))
    why = None
    try:
        if not j or not j.get("ok"):
            why = "no ok record"
        elif j.get("config") not in {str(train_config(work, arm, v, smoke)) for v in VARIANTS}:
            why = "config is not one of this arm's twins"
        elif sha256(j["config"]) != j["config_sha256"]:
            why = "config twin changed"
        elif j["output_dir"] != str(ckpt_dir(derived, arm, smoke)):
            why = "output dir moved"
        elif not j["files"] or not all(file_ok(Path(j["output_dir"]) / k, r) for k, r in j["files"].items()):
            why = "checkpoint files changed / missing"
        elif fingerprint(work, arm) != j["inputs_fingerprint"]:
            why = "tokens / sidecars changed since training"
    except (OSError, KeyError, TypeError):
        why = "unreadable"
    if not quiet:
        print(f"train {arm}{' smoke' if smoke else ''}: {'DONE' if why is None else 'not done (' + why + ')'}")
    return why is None


def done_gen(work, derived, arm, smoke=False) -> bool:
    """phase-1 done-gen on the FT paths + the checkpoint it used is the current training's"""
    Z = patch_ft(phase1(), derived, smoke)
    if not Z.done_gen(work, derived, arm, smoke):
        return False
    g = read_json(gen_rec(work, arm, smoke)) or {}
    try:
        return done_train(work, derived, arm, smoke) and g.get("train_record_sha256") == sha256(train_rec(work, arm, smoke))
    except OSError:
        return False


def progress_train(derived, arm, smoke=False):
    try:
        n = len(list(ckpt_dir(derived, arm, smoke).glob("checkpoint-*")))
        print(f"{n}/{1 if smoke else 12}")           # save_strategy epoch: one checkpoint-<step> per finished epoch
    except OSError:
        print("?/12")


def progress_gen(work, derived, arm):
    tot = "?"
    try:
        tot = str(len((Path(work) / P1_GROUP / "gen_order.txt").read_text().split()))
    except OSError:
        pass
    for p in (gen_dir(derived) / "partial" / f"{arm}_ft12.jsonl", jsonl_path(derived, arm)):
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
    try:
        if a.cmd == "done-prep":
            return 0 if done_prep(a.work, a.zfix) else 1
        if a.cmd in ("done-tokens", "progress-tokens", "done-gate", "done-smoke"):
            Z = patch_train(phase1(), a.work, "tokens")
            if a.cmd == "done-tokens":
                return 0 if Z.done_tokens(a.work, a.derived, a.zfix, a.shard, a.smoke, q) else 1
            if a.cmd == "progress-tokens":
                Z.progress_tokens(a.work, a.derived, a.shard, a.smoke)
                return 0
            if a.cmd == "done-gate":
                return 0 if Z.done_gate(a.work, a.name, a.zfix) else 1
            return 0 if Z.done_json(wdir(a.work) / "smoke" / f"{a.name}.json", a.zfix) else 1
        if a.cmd in ("done-sidecars", "progress-sidecars"):
            Z = patch_train(phase1(), a.work, "sidecars")
            if a.cmd == "done-sidecars":
                return 0 if Z.done_sidecars(a.work, a.derived, a.zfix, a.version, False, q) else 1
            Z.progress_sidecars(a.work, a.derived, a.version)
            return 0
        if a.cmd == "done-train":
            return 0 if done_train(a.work, a.derived, a.arm, a.smoke, q) else 1
        if a.cmd == "done-gen":
            return 0 if done_gen(a.work, a.derived, a.arm, a.smoke) else 1
        if a.cmd == "progress-train":
            progress_train(a.derived, a.arm, a.smoke)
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
