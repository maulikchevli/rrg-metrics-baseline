"""Shared constants of the zfix2 symbolic component (group `zfix2_sym`, stdlib only at import): the in-house
fine-tuned symbolic writer ("Trained writer", FT = yes) re-trained on worksheets rebuilt from orientation-corrected TRAIN
segmentations, then generated on phase 1's corrected TEST records. See README.md next to this file.

The phase-1 modules (inhouse_rerun/zfix/symbolic/*, orient.py, vista_labels.py, zfix/seg/paths.py) read their paths from
the environment AT IMPORT. A process therefore works on exactly one side, chosen once by phase1(mode) before any of them
is imported:

  phase1("train")  train cohort: TRAIN_ENV of zfix2/train_env.py (train orientation table, train VISTA labels / index,
                   train seg root) + the train manifest; the phase-1 run-dir names are re-pointed to *_train* names
                   (records_train_v2, records_train_v2.prov/.fail, split_failures_train.tsv, worksheets_check_train.json,
                   manifest_train_zfix.csv, split_check_train.json) and the per-organ VISTA split to
                   <derived>/zfix2_sym/mask_split, so nothing train-side can touch a phase-1 (test) file.
  phase1("test")   phase-1 environment as exported by zfix/arms/zfix_sym.py (test table, test manifest, test records),
                   plus one more writer kind "lora" (stem symbolic_lora_zfix) in the phase-1 tables.

ZFIX2_SYM_TEST=1 (tests only) keeps the caller's environment instead of forcing TRAIN_ENV.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent                        # inhouse_rerun/zfix2/symbolic
IM = HERE.parents[1]                                          # inhouse_rerun
EB = IM.parent                                                # external_baselines
REPO = EB.parent
if str(EB) not in sys.path:
    sys.path.insert(0, str(EB))
SYM1 = IM / "zfix" / "symbolic"                               # phase-1 runners (imported, never modified)

from inhouse_rerun.zfix2 import train_env as TE  # noqa: E402  (stdlib only)

GROUP = "zfix2_sym"
STEM = "symbolic_lora_zfix"
REPLACES = "symbolic_lora_fixed_ofix"
KIND = "lora"
DISPLAY = "Trained writer (in-house FT, re-trained on corrected worksheets)"
TEST_MANIFEST = TE.COHORTS / "inhouse_seg_manifest.csv"

RUN = Path(os.environ.get("ZFIX_SYM_RUN", REPO / "runs" / "symbolic_zfix"))     # same run dir as phase 1
DERIVED_ROOT = Path(os.environ.get("IM_DERIVED", str(TE.DERIVED)))
DERIVED = DERIVED_ROOT / "zfix2_sym"                          # image-derived files of this component (VISTA split, tmp)
SPLIT_ROOT = DERIVED / "mask_split"                           # per-organ split of the TRAIN VISTA labels


def ih(*p) -> Path:
    return RUN.joinpath("inhouse", *p)


# ---------------------------------------------------------------- train side (text, runs/symbolic_zfix/inhouse)
MANIFEST_TRAIN_ZFIX = ih("manifest_train_zfix.csv")
RECORDS_TRAIN_V2 = ih("records_train_v2")                     # worksheets (stored: symbolic_ofix/inhouse/records_train_v2)
RECORDS_TRAIN_PROV = ih("records_train_v2.prov")
RECORDS_TRAIN_FAIL = ih("records_train_v2.fail")
SPLIT_FAIL_TRAIN = ih("split_failures_train.tsv")
SPLIT_CHECK_TRAIN = ih("split_check_train.json")
WS_CHECK_TRAIN = ih("worksheets_check_train.json")
RECORDS_TRAIN_FIXED = ih("records_train_fixed")               # + report-derived classifier block (populate_records_...)
FIXED_STAMP = ih("records_train_fixed.stamp.json")
SFT_DIR = ih("sft_de_fixed")                                  # train_de.jsonl / dev_de.jsonl
SFT_STAMP = ih("sft_de_fixed.stamp.json")
CKPT = RUN / "ckpt" / "lora2b_inhouse_de_fixed_zfix"              # stored: symbolic_ofix/ckpt/lora2b_inhouse_de_fixed_ofix
CKPT_TMP = RUN / "ckpt" / ".lora2b_inhouse_de_fixed_zfix.tmp"
MARKER = CKPT / "zfix2_train.json"                            # written last, after a complete training run
SMOKE_TRAIN = RUN / "smoke" / "train_lora_zfix"
SMOKE_GEN = RUN / "smoke" / STEM

# ---------------------------------------------------------------- stored run (read only) and external code
OFIX = REPO / "runs" / "symbolic_ofix"
STORED_TRAIN_V2 = OFIX / "inhouse" / "records_train_v2"       # positive control of the train worksheet gate
STORED_SFT = OFIX / "inhouse" / "sft_de_fixed"
STORED_CKPT = OFIX / "ckpt" / "lora2b_inhouse_de_fixed_ofix"
STORED_REPORTS = OFIX / "reports" / "inhouse" / REPLACES
RG = Path("/workspace/code")
RW = RG / "evaluation/report_writer"
PY_EVAL = RG / "evaluation/.venv/bin/python"
MS = Path("/workspace/code/shared/segmentation_inhouse")
SYM = MS / "symbolic"
POPULATE = SYM / "value_dump/populate_records_from_questions.py"
BUILD_SFT = SYM / "build_sft_pairs_de.py"
TRAIN_LORA = RW / "train/train_lora.py"
QUESTIONS = MS / "rate_de/rate_out/rate_symbolic_train_befund/questions.csv"
TARGETS = SYM / "data/targets_train.csv"
DEV_IDS = SYM / "data/dev_ids.csv"
BASE_2B = "Qwen/Qwen3.5-2B-Base"
HF_HOME = "/workspace/data/hf_cache"

# code the train side runs (sha256 pinned 2026-11-24; every mtime predates the stored ofix run of 2026-10-11, so these are
# the files the stored row ran; gen_german.py / german.py / writer.py / record.py / rebuild_records.py are pinned by
# phase-1 common.PINNED and checked through C.require_recipe)
PINNED2 = {
    POPULATE: "b1a10264ee4fe6fd87ff531aec3ea221dc4b597d5c5138a5d661ed826007827a",
    BUILD_SFT: "b8e862efc07eda0a9428f7963a6a3435e19f6e9a003f41b4a5bd519453d8369f",
    TRAIN_LORA: "9727e198c6b6921f582a214cee17e6120ca34019249a4b4d9164d4b7880a966d",
}
# data inputs of the stored recipe, pinned by (size, mtime) only (their content is in-house report text / RATE answers;
# the jobs record their sha256 in the stamps)
PINNED_DATA = {
    QUESTIONS: (17307873, "2026-10-05 19:29:06"),
    TARGETS: (3152472, "2026-09-27 21:42:29"),
    DEV_IDS: (1836, "2026-09-27 23:30:34"),
}

# ---------------------------------------------------------------- stored recipe numbers (logs of runs/symbolic_ofix)
STORED = {
    "records_train_v2": 3038,                                 # ih_records_train.log: WROTE 3038 records
    "populated": 3036, "pass_through": 2,                     # ih_train_fixed.log
    "sft_train": 2884, "sft_dev": 152, "sft_skipped": 2,      # ih_sft.log
    "train_used": 2844, "dev_used": 151,                      # ih_lora.log: [data] train 2844/2884 | dev 151/152
    "trainable_params": "16,819,200", "steps": 534, "train_runtime_s": 4100,
    "eval_loss": [1.215, 1.133, 1.121],                       # epochs 1-3
    "gen_s_per_report": 3.30,                                 # batch 8, one process alone on an H100
    "lang_counts": {"de": 2947, "?": 5, "en": 1},             # gen.lang() over the 2,953 stored outputs (2026-11-24)
}
TRAIN_ARGS = ["--r", "16", "--alpha", "32", "--epochs", "3", "--bs", "1", "--grad-accum", "16"]
GEN_BATCH = 8
N_SHARDS = 4
MIN_DE_SHARE = float(os.environ.get("ZFIX2_SYM_MIN_DE", "0.95"))   # stored 2947/2953 = 0.998; the no-FT base: ~0.86
MAX_EVAL_LOSS = 1.5                                           # stored final 1.121; NaN / above this = broken training
MIN_FLIP1_CHANGED = 0.5                                       # share of flip_z=1 SFT prompts that must differ from stored


# ---------------------------------------------------------------- helpers
def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str))
    os.replace(tmp, p)


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def say(msg: str):
    print(f"[{time.strftime('%F %T')}] [{GROUP}] {msg}", flush=True)


def records_fingerprint(rec_dir: Path, accs=None) -> tuple[str, dict]:
    """same as phase-1 common.records_fingerprint (sha256 over 'acc sha' lines of the *.json records)"""
    shas = {}
    d = Path(rec_dir)
    if d.is_dir():
        for p in sorted(d.glob("*.json")):
            a = p.name[:-5]
            if accs is None or a in accs:
                shas[a] = sha256_file(p)
    return sha256_text("".join(f"{a} {s}\n" for a, s in sorted(shas.items()))), shas


def check_recipe2() -> list:
    bad = []
    for p, want in PINNED2.items():
        if not p.is_file():
            bad.append((str(p), "missing"))
        elif sha256_file(p) != want:
            bad.append((str(p), "changed since 2026-11-24 (sha256 differs)"))
    for p, (size, mt) in PINNED_DATA.items():
        try:
            st = os.stat(p)
        except OSError:
            bad.append((str(p), "missing"))
            continue
        if st.st_size != size or time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(st.st_mtime)) != mt:
            bad.append((str(p), f"changed (size {st.st_size}, mtime "
                                f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(st.st_mtime))} UTC; pinned {size}, {mt})"))
    return bad


def require_recipe2():
    if os.environ.get("ZFIX2_SYM_TEST") == "1" and os.environ.get("ZFIX2_SYM_SKIP_PIN") == "1":
        return
    bad = check_recipe2()
    if bad:
        for p, why in bad:
            print(f"[{GROUP}] RECIPE DRIFT: {p}: {why}", file=sys.stderr)
        raise SystemExit(4)


def adapter_state() -> dict:
    """the trained adapter as the generation side sees it: {ok, why, adapter_sha256, marker} (stdlib; no train env
    needed): MARKER exists, says passed, its adapter sha256 equals the file, its SFT shas equal the current SFT files"""
    m = read_json(MARKER)
    ad = CKPT / "adapter_model.safetensors"
    if not m or not m.get("passed"):
        return {"ok": False, "why": f"no passed training marker {MARKER}"}
    if not ad.is_file():
        return {"ok": False, "why": f"{ad} missing"}
    sha = sha256_file(ad)
    if sha != m.get("adapter_sha256"):
        return {"ok": False, "why": "adapter_model.safetensors differs from the training marker"}
    for k, f in (("sft_train_sha256", SFT_DIR / "train_de.jsonl"), ("sft_dev_sha256", SFT_DIR / "dev_de.jsonl")):
        if not f.is_file() or sha256_file(f) != m.get(k):
            return {"ok": False, "why": f"{f.name} changed after training (re-train)"}
    return {"ok": True, "why": "ok", "adapter_sha256": sha, "marker": m}


def lora_recipe_args(records: str, out: str, batch: int | None = None) -> tuple[list, str]:
    """(argv after the interpreter, cwd) of the STORED generation command of orchestrate_ofix.py ih_lora:
    gen_german.py --base $MODEL2B --adapter <ckpt> --records <records_test_fixed> --out <dir> --skip-existing
    --batch-size 8 --max-new 768 --sample --no-repeat-ngram 3  (no seed; gen_german defaults T 0.7 / top-p 0.9 / rep 1.1);
    only --adapter (the re-trained adapter), --records, --out (and --batch-size 1 for an isolated retry) differ"""
    return ([str(SYM / "gen_german.py"), "--base", BASE_2B, "--adapter", str(CKPT), "--records", records, "--out", out,
             "--skip-existing", "--batch-size", str(batch or GEN_BATCH), "--max-new", "768", "--sample",
             "--no-repeat-ngram", "3"], str(SYM))


def train_argv(train: Path, dev: Path, out: Path, epochs: str | None = None) -> tuple[list, str]:
    """(argv after the interpreter, cwd) of the STORED training command (orchestrate_ofix.py ih_lora):
    cd $RW && $PY train/train_lora.py --model $MODEL2B --train sft_de_fixed/train_de.jsonl --dev sft_de_fixed/dev_de.jsonl
    --out <ckpt> --r 16 --alpha 32 --epochs 3 --bs 1 --grad-accum 16   (epochs differs only in the smoke)"""
    args = list(TRAIN_ARGS)
    if epochs is not None:
        args[args.index("--epochs") + 1] = epochs
    return (["train/train_lora.py", "--model", BASE_2B, "--train", str(train), "--dev", str(dev), "--out", str(out),
             *args], str(RW))


# ====================================================================================================================
# phase-1 modules on one side
# ====================================================================================================================
_MODE = []
TRAIN_NAME_MAP = {"split_check.json": "split_check_train.json"}


def _env_for(mode: str):
    test = os.environ.get("ZFIX2_SYM_TEST") == "1"
    if mode == "train":
        if not test:
            os.environ.update(TE.TRAIN_ENV)
            os.environ["ZFIX_SYM_MANIFEST"] = str(TE.MANIFEST_TRAIN)
        for k in ("INHOUSE_ZFIX_TABLE", "VISTA_ZFIX_INDEX", "ZFIX_SEG_ROOT", "ZFIX_SYM_MANIFEST"):
            if not os.environ.get(k):
                raise SystemExit(f"[{GROUP}] train side: {k} not set")
    elif mode == "test":
        if not test:
            os.environ.pop("ZFIX_SYM_MANIFEST", None)          # phase-1 default = the test manifest
            if not os.environ.get("INHOUSE_ZFIX_TABLE"):
                raise SystemExit(f"[{GROUP}] test side: INHOUSE_ZFIX_TABLE (phase-1 test table) not set")
        if Path(os.environ.get("INHOUSE_ZFIX_TABLE", "")) == TE.TRAIN_TABLE:
            raise SystemExit(f"[{GROUP}] test side started with the TRAIN orientation table")
    else:
        raise ValueError(mode)


def phase1(mode: str):
    """set the environment of `mode` ('train' / 'test'), import phase-1 common (+ worksheets, split_vista, seg paths for
    'train'; gen + merge for 'test'), re-point / extend them, check consistency; returns the phase-1 common module.
    Call once per process, before anything imports orient / vista_labels / zfix.seg.paths / zfix.symbolic.common."""
    if _MODE:
        if _MODE[0] != mode:
            raise RuntimeError(f"phase1({mode!r}) after phase1({_MODE[0]!r}) in one process")
        return sys.modules["common"]
    for m in ("common", "inhouse_rerun.orient", "inhouse_rerun.vista_labels", "inhouse_rerun.zfix.seg.paths"):
        if m in sys.modules:
            raise RuntimeError(f"{m} imported before phase1({mode!r}): its env-derived paths could be the wrong side")
    _env_for(mode)
    if str(SYM1) not in sys.path:
        sys.path.insert(0, str(SYM1))
    import common as C                                         # phase-1 common (reads the env now)
    _MODE.append(mode)
    if mode == "train":
        _patch_train(C)
    else:
        _patch_test(C)
    return C


def _patch_train(C):
    from inhouse_rerun import orient, vista_labels as VL
    from inhouse_rerun.zfix.seg import paths as ZP
    import worksheets as WS
    import split_vista as SV  # noqa: F401  (imported here so that it binds this C)
    if Path(C.RUN) != RUN:
        raise SystemExit(f"run dir mismatch: phase-1 {C.RUN} vs {RUN}")
    C.MANIFEST_ZFIX = MANIFEST_TRAIN_ZFIX
    C.RECORDS_V2 = RECORDS_TRAIN_V2
    C.RECORDS_PROV = RECORDS_TRAIN_PROV
    C.RECORDS_FIXED = RECORDS_TRAIN_FIXED
    C.SPLIT_FAIL = SPLIT_FAIL_TRAIN
    C.WS_CHECK = WS_CHECK_TRAIN
    C.CLS_STAMP = FIXED_STAMP
    WS.FAIL_DIR = RECORDS_TRAIN_FAIL
    ZP.SPLIT = SPLIT_ROOT                                     # split_dir() reads the module global at call time
    orig_ih = C.ih

    def ih_train(*p):
        p = tuple(TRAIN_NAME_MAP.get(x, x) for x in p)
        if any("test" in x for x in p):
            raise RuntimeError(f"train side asked for a test-side run-dir path {p}")
        return orig_ih(*p)

    C.ih = ih_train
    env = os.environ
    want = {"phase-1 manifest": (C.MANIFEST, Path(env["ZFIX_SYM_MANIFEST"])),
            "phase-1 table": (C.ZFIX, Path(env["INHOUSE_ZFIX_TABLE"])),
            "orient table": (orient.TABLE, Path(env["INHOUSE_ZFIX_TABLE"])),
            "VISTA index": (VL.INDEX, Path(env["VISTA_ZFIX_INDEX"])),
            "seg root": (ZP.ROOT, Path(env["ZFIX_SEG_ROOT"]))}
    if env.get("ZFIX2_SYM_TEST") != "1":
        want.update({"train table": (C.ZFIX, TE.TRAIN_TABLE), "train manifest": (C.MANIFEST, TE.MANIFEST_TRAIN),
                     "train VISTA index": (VL.INDEX, TE.VISTA_TRAIN_INDEX), "train seg root": (ZP.ROOT, TE.SEG_ROOT)})
    bad = [f"{k}: {a} != {b}" for k, (a, b) in want.items() if Path(a) != Path(b)]
    if bad:
        raise SystemExit(f"[{GROUP}] train-side environment inconsistent: {bad}")


def _patch_test(C):
    if Path(C.RUN) != RUN:
        raise SystemExit(f"run dir mismatch: phase-1 {C.RUN} vs {RUN}")
    if os.environ.get("ZFIX2_SYM_TEST") != "1" and Path(C.MANIFEST) != TEST_MANIFEST:
        raise SystemExit(f"[{GROUP}] test side: phase-1 manifest {C.MANIFEST} is not the test manifest")
    C.STEMS[STEM] = dict(kind=KIND, display=DISPLAY, replaces=REPLACES, lang="de")
    C.KIND2STEM[KIND] = STEM
    C.BATCH[KIND] = GEN_BATCH
    C.N_SHARDS[KIND] = N_SHARDS
    orig = C.recipe_args

    def recipe_args(kind, records, out, batch=None):
        if kind == KIND:
            return lora_recipe_args(records, out, batch)
        return orig(kind, records, out, batch)

    C.recipe_args = recipe_args
