"""zfix2 symbolic component (job group "zfix2_sym"): the in-house FINE-TUNED symbolic writer ("Trained writer", FT = yes;
stored row symbolic_lora_fixed_ofix) re-trained on worksheets rebuilt from orientation-corrected TRAIN segmentations and
generated on phase 1's corrected TEST records. The stored recipe (text_route/pipeline/orchestrate_ofix.py jobs
ih_records_train, ih_train_fixed, ih_sft, ih_lora) is kept; the single change is the orientation of the train inputs.

  stem (zfix2/registry_sym.py)  replaces                   what
  symbolic_lora_zfix            symbolic_lora_fixed_ofix   Qwen3.5-2B-Base + LoRA (r 16, alpha 32, 3 epochs, bs 1 x 16) on
                                                           the German SFT pairs; sampled T 0.7 / top-p 0.9 / rep 1.1 /
                                                           no-repeat-3, unseeded, batch 8, max_new 768 (German)

Runners: inhouse_rerun/zfix2/symbolic/ (README.md there). Text outputs in runs/symbolic_zfix (train worksheets
inhouse/records_train_v2*, records_train_fixed, sft_de_fixed, ckpt/lora2b_inhouse_de_fixed_zfix, reports/inhouse/<stem>),
the per-organ VISTA split of the train labels in <derived>/zfix2_sym/mask_split, the scoring hand-off in
runs/external_baselines/inhouse/symbolic_lora_zfix/.

Jobs (train side: TRAIN_ENV of zfix2/train_env.py; test side: the phase-1 environment of zfix/arms/zfix_sym.py)
  zfix2_sym.split          CPU+    per-organ split of the train VISTA labels (phase-1 split_vista.py)  after VISTA_GATE
  zfix2_sym.worksheets     CPU+    records_train_v2 (phase-1 worksheets.py = rebuild_records.py unchanged; CT through
                                   orient.load, masks from the train seg root)                       after split, SEG_GATE
  zfix2_sym.ws_gate        CPU     lobe vs third + aorta arch vs descending per flip_z stratum; the stored (upside-down)
                                   train worksheets must fail (positive control); retries 0
  zfix2_sym.train_fixed    CPU     populate_records_from_questions.py (unchanged questions) -> records_train_fixed
  zfix2_sym.sft            CPU     build_sft_pairs_de.py (unchanged targets / dev ids) -> sft_de_fixed; gate: stems,
                                   splits, targets == stored (2,884 / 152) minus missing worksheets; >= 50% of the
                                   flip_z=1 prompts changed; retries 0
  zfix2_sym.smoke_train    GPU 40  2-step train_lora.py run on <= 32 pairs (8 long ones): adapter saved, trainable
                                   params == stored 16,819,200, finite loss, GPU peak
  zfix2_sym.train_lora     GPU 80  the stored training command -> ckpt/lora2b_inhouse_de_fixed_zfix + marker (stored: 68 min)
  zfix2_sym.smoke_lora     GPU 20  3 smoke volumes (pick.smoke_volumes) on records_test_fixed: non-empty, >= 2/3 German,
                                   flip_z == table, phase-1 worksheet gate passed       after train_lora, zfix_sym.classifier
  zfix2_sym.gen_lora.s<i>  GPU 20  4 block shards of whole batches of 8 (744 / 744 / 744 / 721)
  zfix2_sym.merge_lora     CPU     train chain current + shards on the current adapter + German share >= 0.95, then
                                   phase-1 merge.py -> runs/external_baselines/inhouse/symbolic_lora_zfix  (+ vista_zfix.sanity)

Memory: training is the stored single-GPU run (bs 1, max_len 4096, grad checkpointing; no peak was logged): gpu_gb 80 so
it owns a GPU as stored; the smoke records the peak at the longest prompts. Generation: Qwen3.5-2B bf16 batch 8 x (<= 8,192
+ 768) tokens: phase-1 measured 14-22 GiB for batch 16 x 1,024 new tokens; budget 20.
Time: stored training 4,100 s train_runtime (534 steps, ~7.7 s/step) + load; stored generation 3.30 s/report alone on a
GPU (162 min for 2,953 in one process); 744 per shard x ~6 s/report with 2-3 processes per GPU ~ 1.3 h.
cfg extras (optional): zfix2_sym_run, zfix2_sym_ws_workers (64), zfix2_sym_split_workers (32), zfix2_sym_shards (4),
zfix2_sym_gpu_gb_gen (20), zfix2_sym_gpu_gb_train (80), zfix2_sym_gpu_gb_smoke_train (40).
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
from inhouse_rerun.zfix2 import train_env as TE  # noqa: E402

GROUP = "zfix2_sym"
SYMDIR = _EB / "inhouse_rerun" / "zfix2" / "symbolic"
PY_EVAL = "/workspace/code/.venv/bin/python"
ORIENT_GATE = "vista_zfix.sanity"                 # phase-1 test-side orientation gate (as the phase-1 merges)
TEST_RECORDS_JOB = "zfix_sym.classifier"           # phase 1: records_test_fixed (corrected test worksheets + pool)
STEM = "symbolic_lora_zfix"
MERGE_JOB = f"{GROUP}.merge_lora"
N_SHARDS = 4
GPU_GB_GEN, GPU_GB_TRAIN, GPU_GB_SMOKE_TRAIN = 20.0, 80.0, 40.0

EST_HOURS = [
    (r"^zfix2_sym\.split$", 0.4),                  # phase-1 test split: 21 min for 2,953 at 32 workers
    (r"^zfix2_sym\.worksheets$", 0.6),             # phase-1 test worksheets: 29 min for 2,953 at 64 workers
    (r"^zfix2_sym\.smoke_train$", 0.1),
    (r"^zfix2_sym\.train_lora$", 1.3),             # stored: train_runtime 4,100 s + model load / tokenization
    (r"^zfix2_sym\.smoke_lora$", 0.05),
    (r"^zfix2_sym\.gen_lora\.", 1.3),              # 744 reports at ~6 s/report shared (3.30 alone)
    (r"^zfix2_sym\.", 0.03),                       # ws_gate, train_fixed, sft, merge_lora: about a minute each
]


def out_dir(stem: str = STEM) -> Path:
    """scoring hand-off dir: registry.RUNS / 'inhouse' / stem (same rule as registry.out_dir for dataset 'inhouse')"""
    from inhouse_rerun import registry
    return registry.RUNS / "inhouse" / stem


def jobs(cfg):
    q = lambda p: shlex.quote(str(p))  # noqa: E731
    work, derived = Path(cfg["work"]), Path(cfg["derived"])
    run = Path(cfg.get("zfix2_sym_run") or Path(cfg["repo"]) / "runs" / "symbolic_zfix")
    n = int(cfg.get("zfix2_sym_shards", N_SHARDS))
    wsw = int(cfg.get("zfix2_sym_ws_workers", 64))
    spw = int(cfg.get("zfix2_sym_split_workers", 32))
    gb_gen = float(cfg.get("zfix2_sym_gpu_gb_gen", GPU_GB_GEN))
    gb_train = float(cfg.get("zfix2_sym_gpu_gb_train", GPU_GB_TRAIN))
    gb_smoke = float(cfg.get("zfix2_sym_gpu_gb_smoke_train", GPU_GB_SMOKE_TRAIN))
    tmp = derived / "zfix2_sym" / "tmp"
    common = "PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1"
    # train side: the contract's TRAIN_ENV + the train manifest for the phase-1 symbolic runners
    x_train = (TE.export_line({"ZFIX_SYM_MANIFEST": str(TE.MANIFEST_TRAIN), "ZFIX_SYM_RUN": str(run)})
               + f" {common} ZFIX2_SYM_SIDE=train")
    # test side: exactly the phase-1 zfix_sym exports (test table, test VISTA index)
    x_test = (f"export INHOUSE_ZFIX_TABLE={q(cfg['zfix'])} IM_DERIVED={q(derived)} ZFIX_SYM_RUN={q(run)} "
              f"VISTA_ZFIX_WORK={q(work / 'vista_zfix')} VISTA_ZFIX_INDEX={q(work / 'vista_zfix' / 'index.tsv')} "
              f"{common} ZFIX2_SYM_SIDE=test")

    def env(exports):
        return "\n".join([
            "set -euo pipefail",
            "unset PYTHONPATH PYTHONHOME ZFIX_SYM_MANIFEST ZFIX2_SYM_TEST",
            exports,
            f"export TMPDIR={q(tmp)}; export TEMP=\"$TMPDIR\" TMP=\"$TMPDIR\"   # in-house data: restricted tree",
            '(umask 007; mkdir -p "$TMPDIR" "$TMPDIR/mpl")',
            "umask 007",
            'export MPLCONFIGDIR="$TMPDIR/mpl" HF_HOME=/workspace/data/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1',
            'test -s "$INHOUSE_ZFIX_TABLE" || { echo "ERROR: orientation table $INHOUSE_ZFIX_TABLE missing" >&2; exit 2; }',
            f"cd {q(SYMDIR)}",
        ])

    env_train, env_test = env(x_train), env(x_test)
    unset = "unset ZFIX_SYM_MANIFEST ZFIX2_SYM_TEST"
    chk_train = f"cd {q(SYMDIR)} && {unset}; {x_train}; {PY_EVAL}"        # done / progress checks (read only)
    chk_test = f"cd {q(SYMDIR)} && {unset}; {x_test}; {PY_EVAL}"

    def job(name, cmd, deps, done, side, progress=None, **kw):
        return Job(name=f"{GROUP}.{name}", group=GROUP, deps=deps,
                   cmd="\n".join([env_train if side == "train" else env_test, cmd]), done=done, progress=progress, **kw)

    G = f"{GROUP}."
    J = [
        job("split", f"OMP_NUM_THREADS=1 {PY_EVAL} -u ws_train.py split run --workers {spw}", [TE.TABLE_JOB, TE.VISTA_GATE],
            f"{chk_train} ws_train.py split check --quiet", "train", f"{chk_train} ws_train.py split progress",
            cpu_heavy=True, retries=1,
            note="per-organ split of the TRAIN VISTA labels (phase-1 split_vista.py) -> <derived>/zfix2_sym/mask_split"),
        job("worksheets", f"OMP_NUM_THREADS=2 {PY_EVAL} -u ws_train.py ws run --workers {wsw}", [G + "split", TE.SEG_GATE],
            f"{chk_train} ws_train.py ws done --quiet", "train", f"{chk_train} ws_train.py ws progress",
            cpu_heavy=True, retries=1,
            note="records_train_v2 (3,038): rebuild_records.py unchanged; CT via orient.load, train seg / VISTA masks"),
        job("ws_gate", f"{PY_EVAL} -u ws_train.py gate", [G + "worksheets"], f"{chk_train} ws_train.py gate-ok", "train",
            retries=0, note="gate: lobe vs third + aorta stations per flip_z stratum; stored train worksheets = control"),
        job("train_fixed", f"{PY_EVAL} -u sft_train.py fixed run", [G + "ws_gate"], f"{chk_train} sft_train.py fixed ok",
            "train", retries=1, note="records_train_fixed: populate_records_from_questions.py (unchanged questions)"),
        job("sft", f"{PY_EVAL} -u sft_train.py sft run", [G + "train_fixed"], f"{chk_train} sft_train.py sft ok", "train",
            retries=0, note="SFT pairs (build_sft_pairs_de.py); gate: stems/targets == stored 2,884/152 minus missing"),
        job("smoke_train", f"OMP_NUM_THREADS=8 {PY_EVAL} -u lora_train.py smoke", [G + "sft"],
            f"{chk_train} lora_train.py smoke-ok", "train", gpu_gb=gb_smoke, retries=1,
            note="2-step train_lora.py run on <= 32 pairs (8 long ones): adapter, trainable params == stored, GPU peak"),
        job("train_lora", f"OMP_NUM_THREADS=8 {PY_EVAL} -u lora_train.py run", [G + "smoke_train"],
            f"{chk_train} lora_train.py ok", "train", gpu_gb=gb_train, retries=1,
            note="stored ih_lora training command -> runs/symbolic_zfix/ckpt/lora2b_inhouse_de_fixed_zfix (~1.2 h alone)"),
        job("smoke_lora", f"OMP_NUM_THREADS=8 {PY_EVAL} -u gen_lora.py smoke", [G + "train_lora", TEST_RECORDS_JOB],
            f"{chk_test} gen_lora.py smoke-ok", "test", gpu_gb=gb_gen, retries=1,
            note=f"{STEM}: stored command on pick.smoke_volumes(); >= 2/3 German, flip_z + worksheet signature"),
    ]
    for i in range(n):
        sh = f"{i}/{n}"
        J.append(job(f"gen_lora.s{i}", f"OMP_NUM_THREADS=8 {PY_EVAL} -u gen_lora.py run --shard {sh}", [G + "smoke_lora"],
                     f"{chk_test} gen_lora.py done --shard {sh} --quiet", "test",
                     f"{chk_test} gen_lora.py progress --shard {sh}", gpu_gb=gb_gen, retries=2,
                     note=f"{STEM} shard {sh} (block of whole batches of 8; ~1.3 h at 2-3 processes per GPU)"))
    J.append(job("merge_lora", f"{PY_EVAL} -u merge_lora.py merge --shards {n}", [G + "gen_lora.*", ORIENT_GATE],
                 f"{chk_test} merge_lora.py ok --shards {n}", "test", retries=1,
                 note=f"{STEM}: train chain + adapter + German share, then phase-1 merge -> {out_dir()}"))
    return J
