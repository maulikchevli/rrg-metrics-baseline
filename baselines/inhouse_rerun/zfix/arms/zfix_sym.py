"""zfix symbolic component (job group "zfix_sym"): the three non-fine-tuned in-house symbolic arms re-run on
orientation-corrected inputs, each with its stored recipe; the single recipe change is the orientation of the inputs.

  stem (zfix/registry_sym.py)   replaces (stored row)            what
  symbolic_raw_zfix             symbolic_raw_fixed_ofix          Template: full re-render (template.py)
  symbolic_prompt_zfix          symbolic_prompt_fixed_s_ofix     Prompted writer: Qwen3.5-2B-Base, no adapter, sampled
                                                                 T 0.7 / top-p 0.9 / rep 1.1 / no-repeat-3, unseeded (German)
  symbolic_ctrate_noft_zfix     symbolic_ctrate_noft_full_ofix   Trained writer: CT-RATE adapter lora2b_clf_n22914_ofix
                                                                 (read only), greedy (English)

Runners: inhouse_rerun/zfix/symbolic/ (README.md there: recipe, orientation change, tests). Text outputs go to
runs/symbolic_zfix, image-derived data to <derived>/zfix_sym (+ the per-organ VISTA split in ZP.split_dir), the scoring
hand-off to runs/external_baselines/inhouse/<stem>/ (registry.RUNS / "inhouse" / stem; no registry.ARMS entry needed here).

Jobs
  zfix_sym.smoke_pool      GPU 12  COLIPRI extraction with the z + x/y fix on pick.smoke_volumes(); its input must equal
                                   an independent reference (NIfTI -> orient.load -> COLIPRI processor; r >= 0.999);
                                   records flip_z, axcodes, uncorrected best flip, input signature, GPU peak. Gates:
  zfix_sym.pool_extract    GPU 12  all 2,953 (lexpert extract recipe, 8 loader workers; 3,001 took 31:53 in 2026-05)
  zfix_sym.pool_fit        CPU+    paper_save_pools.one('colipri-crm','inhouse','group_kfold') -> <derived>/zfix_sym/pools
                                   (reproduces the stored pool exactly from the stored cache: 18 s)
  zfix_sym.split           CPU+    per-organ split of vista_labels.label_path -> ZP.split_dir (after vista_zfix.sanity)
  zfix_sym.worksheets      CPU+    rebuild_records.py (unchanged) with CT via orient.load, masks from ZP paths
                                   (after zfix_sym.split and the seg component's sanity gate: effusion + nodule masks)
  zfix_sym.ws_gate         CPU     anatomical gate per flip_z stratum (lobe vs third, aorta arch vs descending) + the
                                   stored ofix worksheets as positive control (must fail); retries 0
  zfix_sym.classifier      CPU     build_prompt_records.py with SRC/OUT/POOL swapped -> records_test_fixed
  zfix_sym.template        CPU     Template render (+ byte-exact regression of the stored render as precondition)
  zfix_sym.smoke_prompt    GPU 20  3 smoke volumes, stored command; flip_z + worksheet signature; gates gen_prompt.*
  zfix_sym.gen_prompt.s<i> GPU 20  4 block shards (752 = 47 batches of 16; last 697)
  zfix_sym.smoke_ctrate    GPU 20  likewise for the CT-RATE adapter; gates gen_ctrate.*
  zfix_sym.gen_ctrate.s<i> GPU 20  2 block shards (1,488 = 93 batches; 1,465)
  zfix_sym.merge_raw / merge_prompt / merge_ctrate   CPU   coverage (<= max(1, 0.5%) missing) + provenance / zfix
                                   consistency -> runs/external_baselines/inhouse/<stem>/; wait for vista_zfix.sanity

Memory (GiB = nvidia-smi MiB / 1024; no measured peak exists for these jobs, the smokes and shards record theirs):
  COLIPRI-CRM pooled extraction: fp32 Primus/EVA encoder (1.03 GB weights), batch 1, 192^3 input = 13,824 tokens with
    SDPA attention: a few GiB; budget 12 (the same encoder at 192^3 ran 3 processes per GPU next to generation for the
    imaging tokens on 2026-10-11, image_route/inhouse/logs/ext_*).
  Qwen3.5-2B-Base bf16 (4.3 GB weights; 6 of 24 layers full attention, 2 KV heads x 256 = 12 KiB KV per token), batch 16:
    measured prompt lengths of the stored worksheets (2,953): German prompt median 2,062 / p95 2,861 / max 8,374 (gen_german
    truncates at 8,192); CT-RATE adapter prompt median 2,894 / p95 3,693 / max 9,206 tokens. Worst batch 16 x (9,206 +
    1,024) tokens = 2 GiB KV + prefill activations ~2-4 GiB + weights ~4.5 GiB + context: budget 20 per process.
Time (measured, stored runs): prompt writer 4.25-4.39 s/report alone on a GPU (value_dump/logs/gen_symbolic_prompt_fixed_s_*),
  6.54 s/report under CPU contention (runs/symbolic_ofix/logs/ih_prompt.log); CT-RATE adapter 2.0-2.15 s/report
  (ih_ctrate.log, run_ctrate_full.log). With 2-3 processes per GPU (x1.5): prompt shards ~1.3 h, ctrate shards ~1.3 h.
cfg extras (optional): zfix_sym_seg_dep ("zfix_seg.sanity"), zfix_sym_run (runs/symbolic_zfix), zfix_sym_ws_workers (64),
  zfix_sym_split_workers (32), zfix_sym_gpu_gb_pool (12), zfix_sym_gpu_gb_gen (20), zfix_job / zfix_deps.
"""
from __future__ import annotations

import shlex
import sys
from pathlib import Path


def _find_eb(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "inhouse_rerun" / "jobspec.py").is_file():
            return p
    raise RuntimeError(f"baselines/ not found above {start}")


_EB = _find_eb(Path(__file__).resolve().parent)
if str(_EB) not in sys.path:
    sys.path.insert(0, str(_EB))
from inhouse_rerun.jobspec import Job  # noqa: E402

GROUP = "zfix_sym"
SYMDIR = _EB / "inhouse_rerun" / "zfix" / "symbolic"
PY_EVAL = "/workspace/code/.venv/bin/python"
PY_LEX = "/workspace/.venvs/lexpert/bin/python"
ORIENT_GATE = "vista_zfix.sanity"
SEG_DEP = "zfix_seg.sanity"
N_SHARDS = {"prompt": 4, "ctrate": 2}
GPU_GB_POOL, GPU_GB_GEN = 12.0, 20.0
STEMS = {"template": "symbolic_raw_zfix", "prompt": "symbolic_prompt_zfix", "ctrate": "symbolic_ctrate_noft_zfix"}
MERGE = {"template": "zfix_sym.merge_raw", "prompt": "zfix_sym.merge_prompt", "ctrate": "zfix_sym.merge_ctrate"}


def out_dir(stem: str) -> Path:
    """scoring hand-off dir: registry.RUNS / 'inhouse' / stem (same rule as registry.out_dir for dataset 'inhouse')"""
    from inhouse_rerun import registry
    return registry.RUNS / "inhouse" / stem


def jobs(cfg):
    q = lambda p: shlex.quote(str(p))  # noqa: E731
    work, derived = Path(cfg["work"]), Path(cfg["derived"])
    run = Path(cfg.get("zfix_sym_run") or Path(cfg["repo"]) / "runs" / "symbolic_zfix")
    seg = cfg.get("zfix_sym_seg_dep", SEG_DEP)
    zdeps = list(cfg.get("zfix_deps") or ([cfg["zfix_job"]] if cfg.get("zfix_job") else []))
    gb_pool = float(cfg.get("zfix_sym_gpu_gb_pool", GPU_GB_POOL))
    gb_gen = float(cfg.get("zfix_sym_gpu_gb_gen", GPU_GB_GEN))
    wsw = int(cfg.get("zfix_sym_ws_workers", 64))
    spw = int(cfg.get("zfix_sym_split_workers", 32))
    tmp = derived / "zfix_sym" / "tmp"
    exports = (f"export INHOUSE_ZFIX_TABLE={q(cfg['zfix'])} IM_DERIVED={q(derived)} ZFIX_SYM_RUN={q(run)} "
               f"VISTA_ZFIX_WORK={q(work / 'vista_zfix')} VISTA_ZFIX_INDEX={q(work / 'vista_zfix' / 'index.tsv')} "
               f"PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1")
    env = "\n".join([
        "set -euo pipefail",
        "unset PYTHONPATH PYTHONHOME",
        exports,
        f"export TMPDIR={q(tmp)}; export TEMP=\"$TMPDIR\" TMP=\"$TMPDIR\"   # in-house data: restricted tree",
        '(umask 007; mkdir -p "$TMPDIR" "$TMPDIR/mpl")',
        "umask 007",
        'export MPLCONFIGDIR="$TMPDIR/mpl" HF_HOME=/workspace/data/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1',
        'test -s "$INHOUSE_ZFIX_TABLE" || { echo "ERROR: orientation table $INHOUSE_ZFIX_TABLE missing" >&2; exit 2; }',
        f"cd {q(SYMDIR)}",
    ])
    chk = f"cd {q(SYMDIR)} && {exports}; {PY_EVAL}"              # done / progress checks (read only; orient needs numpy)

    # pool_extract is one process (lexpert's extractor): its progress is the last tqdm "<done>/<total> [" of its log
    plog = q(Path(cfg.get("logs") or work / "logs") / f"{GROUP}.pool_extract.log")
    pool_progress = (f"n=$( [ -f {plog} ] && tr '\\r' '\\n' < {plog} | grep -oE '[0-9]+/[0-9]+ \\[' | tail -n 1 "
                     f"| cut -d' ' -f1 ); echo \"${{n:-?/2953}}\"")

    def job(name, cmd, deps, done, progress=None, **kw):
        return Job(name=f"{GROUP}.{name}", group=GROUP, deps=deps, cmd="\n".join([env, cmd]), done=done,
                   progress=progress, **kw)

    J = [
        job("smoke_pool", f"OMP_NUM_THREADS=8 {PY_LEX} -u pool.py smoke", zdeps, f"{chk} pool.py smoke-ok",
            gpu_gb=gb_pool, retries=1,
            note="COLIPRI pool input on the 3 smoke volumes vs an orient.load NIfTI reference (r >= 0.999); gates the pool"),
        job("pool_extract", f"OMP_NUM_THREADS=8 {PY_LEX} -u pool.py extract", [f"{GROUP}.smoke_pool"],
            f"{chk} pool.py extract-ok", pool_progress, gpu_gb=gb_pool, retries=2,
            note="COLIPRI-CRM pooled embeddings of the 2,953 (stored lexpert recipe + z and x/y fix) -> <derived>/zfix_sym"),
        job("pool_fit", f"OMP_NUM_THREADS=8 {PY_LEX} -u pool.py fit", [f"{GROUP}.pool_extract"], f"{chk} pool.py fit-ok",
            cpu_heavy=True, retries=1, note="paper_save_pools.one (5-fold patient-grouped OOF probe) on the new embeddings"),
        job("split", f"OMP_NUM_THREADS=1 {PY_EVAL} -u split_vista.py run --workers {spw}", [ORIENT_GATE],
            f"{chk} split_vista.py check --quiet", f"{chk} split_vista.py progress", cpu_heavy=True, retries=1,
            note="per-organ split of the corrected VISTA labels -> ZP.split_dir (stamped; stale splits are redone)"),
        job("worksheets", f"OMP_NUM_THREADS=2 {PY_EVAL} -u worksheets.py run --workers {wsw}", [f"{GROUP}.split", seg],
            f"{chk} worksheets.py done --quiet", f"{chk} worksheets.py progress", cpu_heavy=True, retries=1,
            note="records_test_v2: rebuild_records.py unchanged; CT via orient.load, masks from ZP paths, stale-mask guard"),
        job("ws_gate", f"{PY_EVAL} -u worksheets.py gate", [f"{GROUP}.worksheets"], f"{chk} worksheets.py gate-ok",
            retries=0, note="gate: lobe vs third and aorta arch vs descending per flip_z stratum; stored ofix = control"),
        job("classifier", f"{PY_EVAL} -u classifier.py run", [f"{GROUP}.ws_gate", f"{GROUP}.pool_fit"],
            f"{chk} classifier.py ok", retries=1, note="records_test_fixed: build_prompt_records.py, SRC/OUT/POOL swapped"),
        job("template", f"{PY_EVAL} -u template.py render", [f"{GROUP}.classifier"], f"{chk} template.py done --quiet",
            retries=1, note="Template: full re-render (reconstructed stored renderer, regression-checked first)"),
    ]
    for kind in ("prompt", "ctrate"):
        n = int(cfg.get(f"zfix_sym_{kind}_shards", N_SHARDS[kind]))
        J.append(job(f"smoke_{kind}", f"OMP_NUM_THREADS=8 {PY_EVAL} -u gen.py smoke --kind {kind}",
                     [f"{GROUP}.classifier"], f"{chk} gen.py smoke-ok --kind {kind}", gpu_gb=gb_gen, retries=1,
                     note=f"{STEMS[kind]}: stored command on pick.smoke_volumes(); flip_z + worksheet signature"))
        for i in range(n):
            sh = f"{i}/{n}"
            J.append(job(f"gen_{kind}.s{i}", f"OMP_NUM_THREADS=8 {PY_EVAL} -u gen.py run --kind {kind} --shard {sh}",
                         [f"{GROUP}.smoke_{kind}"], f"{chk} gen.py done --kind {kind} --shard {sh} --quiet",
                         f"{chk} gen.py progress --kind {kind} --shard {sh}", gpu_gb=gb_gen, retries=2,
                         note=f"{STEMS[kind]} shard {sh} (block of whole batches; ~1.3 h at 2-3 processes per GPU)"))
    for kind, deps in (("template", [f"{GROUP}.template"]), ("prompt", [f"{GROUP}.gen_prompt.*"]),
                       ("ctrate", [f"{GROUP}.gen_ctrate.*"])):
        st = STEMS[kind]
        J.append(Job(name=MERGE[kind], group=GROUP, deps=deps + [ORIENT_GATE], retries=1,
                     cmd="\n".join([env, f"{PY_EVAL} -u merge.py merge --stem {st}"]),
                     done=f"{chk} merge.py ok --stem {st}",
                     note=f"{st}: coverage + provenance/zfix check -> {out_dir(st)} (reports.csv, rate_arm.csv)"))
    return J
