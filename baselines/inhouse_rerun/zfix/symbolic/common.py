"""Shared constants and helpers of the zfix symbolic component (stdlib only: done / progress checks import this with the
launcher's python3). See README.md next to this file.

Layout
  text  (reports, worksheets, records, provenance, checks)   RUN = runs/symbolic_zfix            (env ZFIX_SYM_RUN)
  image-derived (COLIPRI embeddings, probe pool, smoke
  tensors, temp files)                                      DERIVED = <derived>/zfix_sym        (env IM_DERIVED)
  per-organ VISTA split                                     inhouse_rerun/zfix/seg/paths.py split_dir(acc)
  scoring hand-off                                          runs/external_baselines/inhouse/<stem>/{reports.csv, rate_arm.csv,
                                                            merge_check.json, missing.tsv}
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent                       # inhouse_rerun/zfix/symbolic


def _find_eb(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "inhouse_rerun" / "jobspec.py").is_file():
            return p
    raise RuntimeError(f"baselines/ not found above {start}")


EB = _find_eb(HERE)                                          # baselines/
IM = EB / "inhouse_rerun"
REPO = EB.parent
if str(EB) not in sys.path:
    sys.path.insert(0, str(EB))

RUNS = REPO / "runs" / "external_baselines"
RUN = Path(os.environ.get("ZFIX_SYM_RUN", REPO / "runs" / "symbolic_zfix"))
DERIVED_ROOT = Path(os.environ.get("IM_DERIVED", "/workspace/data/inhouse/derived_inhouse_rerun"))
DERIVED = DERIVED_ROOT / "zfix_sym"
MANIFEST = Path(os.environ.get(
    "ZFIX_SYM_MANIFEST", "/workspace/code/text_route/report_writer/data/cohorts/inhouse_seg_manifest.csv"))
ZFIX = Path(os.environ.get("INHOUSE_ZFIX_TABLE", RUNS / "inhouse_rerun/orientation/zfix.tsv"))

# ---------------------------------------------------------------- external code (read only) and interpreters
RG = Path("/workspace/code")
RW = RG / "evaluation/report_writer"
MB = RG / "evaluation/measurement_benchmark"
PY_EVAL = RG / "evaluation/.venv/bin/python"                  # ofix_lib.sh $PY: records, prompts, generation
MS = Path("/workspace/code/shared/segmentation_inhouse")
SYM = MS / "symbolic"
LEX = Path("/workspace/third_party/lexpert")
PY_LEX = LEX / ".venv/bin/python"                             # lexpert venv: COLIPRI extraction + probe pool
LOC = REPO / "runs/symbolic_loc"                              # rebuild_records.py, build_raw_loc.py (read only)
OFIX = REPO / "runs/symbolic_ofix"                            # stored rows + the reused CT-RATE adapter (read only)
HF_HOME = "/workspace/data/hf_cache"                             # ofix_lib.sh HF_HOME (Qwen3.5-2B-Base, microsoft/colipri)
BASE_2B = "Qwen/Qwen3.5-2B-Base"
CTRATE_ADAPTER = OFIX / "ckpt/lora2b_clf_n22914_ofix"
STORED_POOL = LEX / "results/paper/pools/colipri-crm_inhouse.npz"

# sha256 of every external file the recipe runs, pinned 2026-11-23 (all mtimes predate the stored ofix run of 2026-10-11,
# so these are the files the stored rows ran). check_recipe() refuses to run when one changed.
PINNED = {
    SYM / "gen_german.py": "a4f13d3b770ae2454da2361835b7047ff2a5f03b455597ab4f0d776ef5d8e103",
    SYM / "german.py": "93d7bac2d44b0ec2b10ded133a61112cdccb3e0e4f02c3592397bc42497f251a",
    RW / "writer.py": "cc2817141c4203ec6be18cad5a1938098256c00d1154c0396e355b361dd2de91",
    RW / "eval_lora_gate.py": "1822819b44ddaf26447e686fed1bfb943e4ea1a8bc396948f199bd3cb1fe80d2",
    RW / "record.py": "ef884b4e2fdc1aa8ea5b9ad6fa6136ddc0a4067c7ba10b2a37e57d726297d497",
    SYM / "value_dump/build_prompt_records.py": "c6caf64d7668697d256b6eb16c88a04d27f884ab0a8dc095830deec7c8685f58",
    LOC / "rebuild_records.py": "cf80dc21cba15ca716c5cd9851a0ed4616b156d7d25b0e191113e0e0e56435dc",
    LOC / "build_raw_loc.py": "9f81b004e11c02f6ef7a8bcdfa4fac16a1a2a927dec88dc1caa9ba57c71aac5c",
    LEX / "scripts/paper_save_pools.py": "e2f77818ef26e3d5dd2dd8fa596731f86ab7d933a7239c341330653c3a549719",
    LEX / "scripts/extract.py": "71278e6f43060f8cf7cb4c6a5aaa6ac6daf489e7a2c00e534e53a58038f9c175",
    LEX / "lexpert/datasets.py": "85c213e955ad5738f2feb09b6846283ae8b38a4b003bc8efd4c0d74da39945b6",
    LEX / "lexpert/embeddings.py": "b93b4f417619054d1a44a60970ae823490e7c2c664267a23382aadd234bbaabf",
    LEX / "configs/extract/colipri_inhouse.yaml": "509afcc4a03f5774cad4850c52e7ac1576ea420175420d705f6d95ba6ee95719",
    MB / "vista_adapter.py": "ccdfd709b43f03832f41f7ce96354386811eb0cb0c04a0ce4ef45615c747133d",
    RG / "evaluation/results/experiment_inhouse/inhouse_hospital_chest_ct_question_to_label.json":
        "d8f20189221a497144d37bdaf57dfcd3425412e07ce5980cc2200433f5f97935",
    CTRATE_ADAPTER / "adapter_model.safetensors": "2ff179023f283ec5642d67a5ad60f31578178de9eb5d3ce2b2d232a22a4a351d",
}
COLIPRI_BLOB = "97d66586507d1f48577b5149777d02e12d25787435a2a295cac5563df9291c14"   # microsoft/colipri model.safetensors

# ---------------------------------------------------------------- arms
STEMS = {
    "symbolic_raw_zfix": dict(kind="template", display="Template", replaces="symbolic_raw_fixed_ofix",
                              lang="en"),
    "symbolic_prompt_zfix": dict(kind="prompt", display="Prompted writer", replaces="symbolic_prompt_fixed_s_ofix",
                                 lang="de"),
    "symbolic_ctrate_noft_zfix": dict(kind="ctrate", display="Trained writer (CT-RATE adapter, no in-house FT)",
                                      replaces="symbolic_ctrate_noft_full_ofix", lang="en"),
}
KIND2STEM = {v["kind"]: k for k, v in STEMS.items()}
BATCH = {"prompt": 16, "ctrate": 16}                          # stored --batch-size of both writers
N_SHARDS = {"prompt": 4, "ctrate": 2}


def recipe_args(kind: str, records: str, out: str, batch: int | None = None) -> tuple[list, str]:
    """(argv after the interpreter, cwd) of the STORED generation command (orchestrate_ofix.py ih_prompt / ih_ctrate),
    with only --records / --out (and, for an isolated retry of a failing batch, --batch-size) replaced."""
    b = str(batch or BATCH[kind])
    if kind == "prompt":
        return ([str(SYM / "gen_german.py"), "--base", BASE_2B, "--adapter", "none", "--records", records, "--out", out,
                 "--skip-existing", "--batch-size", b, "--max-new", "1024", "--sample", "--no-repeat-ngram", "3"],
                str(SYM))
    if kind == "ctrate":
        return ([str(RW / "eval_lora_gate.py"), "--base", BASE_2B, "--adapter", str(CTRATE_ADAPTER), "--records", records,
                 "--all-records", "--batch-size", b, "--skip-existing", "--out", out], str(RW))
    raise ValueError(kind)


# ---------------------------------------------------------------- run-dir layout
def ih(*p) -> Path:
    return RUN.joinpath("inhouse", *p)


MANIFEST_ZFIX = ih("manifest_test_zfix.csv")
RECORDS_V2 = ih("records_test_v2")                            # worksheets (= stored records_test_v2 recipe)
RECORDS_PROV = ih("records_test_v2.prov")                     # one JSON per record: inputs, orientation, masks
RECORDS_FIXED = ih("records_test_fixed")                      # + probe-populated classifier block
SPLIT_FAIL = ih("split_failures.tsv")
WS_CHECK = ih("worksheets_check.json")
CLS_STAMP = ih("records_test_fixed.stamp.json")
POOL_DIR = DERIVED / "pools"
POOL = POOL_DIR / "colipri-crm_inhouse.npz"                       # paper_save_pools name inside our own dir
EMB_DIR = DERIVED / "embeddings"
EMB = EMB_DIR / "colipri-crm_inhouse.pt"
POOL_RUN = RUN / "pool"                                       # text records of the pool steps (no image data)


def out_dir(stem: str) -> Path:
    return RUN / "reports" / "inhouse" / stem


def parts_dir(stem: str) -> Path:
    """provenance / failure records / shard inputs: <out>/parts (like the other in-house arms; a subdir, so the per-study
    *.json glob of the exporters never sees these files)"""
    return out_dir(stem) / "parts"


def inhouse_dir(stem: str) -> Path:
    """scoring hand-off dir, computed like registry.out_dir for a dataset 'inhouse' entry (no registry entry needed)"""
    if os.environ.get("ZFIX_SYM_INHOUSE_OUT"):                    # tests only
        return Path(os.environ["ZFIX_SYM_INHOUSE_OUT"]) / stem
    from inhouse_rerun import registry
    return registry.RUNS / "inhouse" / stem


# ---------------------------------------------------------------- cohort / orientation
def accnr_of(v: str) -> str:
    n = Path(str(v)).name
    return n[:-7] if n.endswith(".nii.gz") else n[:-4] if n.endswith(".nii") else n[:-5] if n.endswith(".json") else n


def manifest_rows(path: Path = None) -> list:
    with open(path or MANIFEST, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cohort() -> list:
    """accnrs of the 2,953-scan in-house test cohort, manifest order"""
    return [accnr_of(r["VolumeName"]) for r in manifest_rows()]


def manifest_nifti() -> dict:
    """accnr -> in-house NIfTI path (the manifest; the raw, uncorrected header: always load it with orient.load)"""
    return {accnr_of(r["VolumeName"]): r["nifti_path"] for r in manifest_rows()}


def zfix_table() -> dict:
    with open(ZFIX, newline="", encoding="utf-8") as f:
        return {r["accnr"]: int(r["flip_z"].strip() == "1") for r in csv.DictReader(f, delimiter="\t")}


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def zfix_sha() -> str:
    return sha256_file(ZFIX)


def check_recipe(keys=None) -> list:
    """[(path, problem)] for pinned external files that are missing or changed (empty = the stored recipe's code)"""
    bad = []
    for p, want in PINNED.items():
        if keys and not any(k in str(p) for k in keys):
            continue
        if not p.is_file():
            bad.append((str(p), "missing"))
        elif sha256_file(p) != want:
            bad.append((str(p), "changed since 2026-11-23 (sha256 differs)"))
    return bad


def require_recipe(keys=None):
    bad = check_recipe(keys)
    if bad:
        for p, why in bad:
            print(f"[zfix_sym] RECIPE DRIFT: {p}: {why}", file=sys.stderr)
        raise SystemExit(4)


# ---------------------------------------------------------------- tolerances (shard_failures.py rules)
def shard_tolerance(n: int) -> int:
    return max(1, int(0.01 * n))


def merge_tolerance(n: int) -> int:
    v = (os.environ.get("ZFIX_SYM_ALLOW_MISSING") or "").strip()
    return int(v) if v else max(1, int(0.005 * n))


# ---------------------------------------------------------------- small io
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
    print(f"[{time.strftime('%F %T')}] [zfix_sym] {msg}", flush=True)


def records_fingerprint(rec_dir: Path, accs=None) -> tuple[str, dict]:
    """(sha256 over 'acc sha' lines, {acc: sha256 of the record file}) for the *.json records in rec_dir"""
    shas = {}
    for p in sorted(Path(rec_dir).glob("*.json")):
        a = p.name[:-5]
        if accs is None or a in accs:
            shas[a] = sha256_file(p)
    return sha256_text("".join(f"{a} {s}\n" for a, s in sorted(shas.items()))), shas


def report_text(p: Path):
    """the generated text of one per-study output (gen_german / eval_lora_gate JSON 'report', template .txt); None if
    unreadable (a file cut by a killed job)"""
    try:
        if p.suffix == ".txt":
            return p.read_text(encoding="utf-8")
        d = json.loads(p.read_text(encoding="utf-8"))
        return d.get("report") if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None
