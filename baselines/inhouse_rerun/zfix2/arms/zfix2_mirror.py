"""zfix2_mirror: the in-house "image tokens mirrored vs. aligned" control (last block of naacl/tables/app_paired.tex)
re-run on the orientation-corrected test scans (job group zfix2_mirror). Code: inhouse_rerun/zfix2/mirror/ (zm.py
docstring: recipe, layout, checks) and zfix2/paired/paired_zfix.py (the paired block). NOT paper-table rows: no registry
entries, no RATE / CT-FineBench, no files under runs/external_baselines/inhouse or ci/scores.

The stored control compared the original no-FT runs (COLIPRI tokens x/y-mirrored against the mask sidecars: NPZ LPS
affine read as RAS) with the imgfix re-runs; both were also upside down in z for the 2,449 flip_z=1 scans. Here:
  aligned  = phase-1 global_noft_zfix / lesion_noft_zfix (zfix_img; scored by scoring.ih_<stem>.loc): not re-run
  mirrored = the same no-FT CT-RATE checkpoints, phase-1 eval twins (only embeddings_dir_val changed), phase-1 v3
             sidecars (aligned, z-corrected), decoding (greedy, 512, batch 32 -> 8), merge rules; tokens extracted by the
             unchanged phase-1 extract_tokens.py with RAS_FROM_LPS = identity: affine = orient.fix_affine(NPZ LPS affine)
             = the original extractor's affine + the z fix. Stems global_noft_zfix_mirror, lesion_noft_zfix_mirror.

Jobs (W_m = <work>/zfix2_mirror text, D_m = <derived>/zfix2_mirror restricted; phase-1 TEST env: test table + VISTA index)
  zfix2_mirror.prep          CPU        copies of phase-1 cohort / gen order / smoke list, 4 token shards, eval twins
                                        (global, lesion) with only embeddings_dir_val changed, prep.json   dep zfix_img.prep
  zfix2_mirror.smoke_tokens  GPU 12     the 3 phase-1 smoke scans through the extractor (mirror affine) + gate_mirror
                                        --smoke: z upright by majority, flip_z = table, best of 8 flips vs the aligned
                                        token == 'xy-', original-bug token reproduced; gates the shards
                                        deps prep, zfix_img.gate_tokens (aligned tokens final)
  zfix2_mirror.tok.s<i>      GPU 12     4 shards of ~739 scans (~0.55 h each at the measured 0.37 scans/s); resumable;
                                        failing scans re-run once, then recorded (<= max(1, 1%))
  zfix2_mirror.gate_tokens   CPU heavy  coverage (<= 14 missing), z signatures per stratum (phase-1 thresholds), liver
                                        LEFT of spleen >= 95%, 8-flip pairing with the aligned tokens ('xy-' >= 95% per
                                        stratum, 40 + 40 scans), original-bug reproduction vs image_route/inhouse/emb/inhouse/test
  zfix2_mirror.gen_global    GPU 30     phase-1 gen_noft.py: Perceiver no-FT checkpoint on the 2,953 mirror tokens
                                        deps gate_tokens, zfix_img.prep (phase-1 val CSV)
  zfix2_mirror.gen_lesion    GPU 30     same, lesion pool, phase-1 v3 sidecars   deps gate_tokens, zfix_img.gate_v3
  zfix2_mirror.merge_<arm>   CPU        phase-1 merge.py -> W_m/out/<stem>/ (reports.csv, rate_arm.csv, merge_check.json,
                                        missing.tsv, gen_record.json)            deps gen_<arm>, vista_zfix.sanity
  zfix2_mirror.loc_<arm>     CPU heavy  tools.py stage + score_loc.py (the scoring.ih_<stem>.stage/.loc path) -> W_m/
                                        scoring/loc_<stem>/per_scan/inhouse_<stem>.json
  zfix2_mirror.paired        CPU        paired_zfix.py misalign -> W_m/paired/misalign_paired.json + _rows.tex: the 4 rows
                                        (Lesion - Global mirrored; Lesion - Global aligned; Global aligned - mirrored;
                                        Lesion aligned - mirrored), lobe F1, paired study bootstrap B=1000 seed 20261007
                                        deps loc_*, scoring.ih_global_noft_zfix.loc, scoring.ih_lesion_noft_zfix.loc
No dependency on any zfix2_seg / zfix2_img / zfix2_sym job (independent of phase 2).

GPU: smoke 0.05 h + 4 x 0.55 h tokens + 2 x ~0.6 h generation (phase 1: 33 / 36 min, peak 15.4 / 15.8 GiB reserved at
batch 32) ~= 3.5 GPU process-hours; wall ~1.6 h from start on free GPUs. cfg extras (optional): zfix2_mirror_shards (4),
zfix2_mirror_tok_gb (12), zfix2_mirror_gen_gb (30). Tests: zfix2/mirror/tests/ (test_dag.py, test_e2e_synthetic.py,
test_paired.py).
"""
from __future__ import annotations

import shlex
import sys
from pathlib import Path


def _eb():
    for p in Path(__file__).resolve().parents:
        if (p / "inhouse_rerun" / "jobspec.py").is_file():
            return p
    raise RuntimeError("baselines/ not found above " + __file__)


_EB = str(_eb())
if _EB not in sys.path:
    sys.path.insert(0, _EB)
from inhouse_rerun.arms import vista_zfix  # noqa: E402  (phase-1 test env: table + VISTA index)
from inhouse_rerun.jobspec import Job  # noqa: E402
from inhouse_rerun.zfix2.mirror import zm  # noqa: E402

GROUP = zm.GROUP
N_TOK_SHARDS = zm.N_SHARDS
TOK_GB = 12.0
GEN_GB = 30.0
P1 = "zfix_img"
ORIENT_GATE = "vista_zfix.sanity"
ALIGNED_LOC = {a: f"scoring.ih_{A['aligned']}.loc" for a, A in zm.ARMS.items()}
# orchestrate.EST_HOURS entries (load_jobs collects them; first match wins). Measured in phase 1: extraction 0.37 scans/s
# per process (1,477 scans in 1.1 h), generation 33 / 36 min, token gate 21 s, loc ~2 min.
EST_HOURS = [(r"^zfix2_mirror\.tok\.", 0.6), (r"^zfix2_mirror\.smoke_tokens$", 0.1),
             (r"^zfix2_mirror\.gate_tokens$", 0.1), (r"^zfix2_mirror\.gen_", 0.65), (r"^zfix2_mirror\.loc_", 0.05),
             (r"^zfix2_mirror\.", 0.02)]


def jobs(cfg):
    q = lambda p: shlex.quote(str(p))  # noqa: E731
    work, derived, zfix = cfg["work"], cfg["derived"], cfg["zfix"]
    comp = Path(cfg["eb"]) / "inhouse_rerun" / "zfix2" / "mirror"
    paired = Path(cfg["eb"]) / "inhouse_rerun" / "zfix2" / "paired" / "paired_zfix.py"
    n = int(cfg.get("zfix2_mirror_shards", N_TOK_SHARDS))
    tok_gb = float(cfg.get("zfix2_mirror_tok_gb", TOK_GB))
    gen_gb = float(cfg.get("zfix2_mirror_gen_gb", GEN_GB))
    W, D = zm.wdir(work), zm.ddir(derived)
    common = f"--work {q(work)} --derived {q(derived)}"
    zf = f"--zfix {q(zfix)}"
    env = "\n".join([
        "set -euo pipefail",
        "unset PYTHONPATH PYTHONHOME",
        "umask 007                                        # in-house image-derived outputs: group-only",
        vista_zfix.env_prefix(cfg).strip().rstrip(";") + f" IM_DERIVED={q(derived)}",
        f"export TMPDIR={q(D / 'tmp')}; export TEMP=\"$TMPDIR\" TMP=\"$TMPDIR\" MPLCONFIGDIR=\"$TMPDIR/mpl\"",
        'mkdir -p "$TMPDIR"',
        f"export HF_HOME={q(zm.HF_HOME)} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1",
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True       # run_arm_ofix.sh / img_lib.sh",
        f"PY={q(zm.PY)}; BR={q(zm.BR)}; ZM={q(comp)}",
        'test -s "$INHOUSE_ZFIX_TABLE" || { echo "orientation table $INHOUSE_ZFIX_TABLE missing" >&2; exit 2; }',
    ])
    chk = f"cd {q(comp)} && python3 zm.py"                # done / progress checks: stdlib only, create nothing
    p1m = '"$PY" "$ZM/p1m.py"'
    J = []

    J.append(Job(
        name=f"{GROUP}.prep", group=GROUP, deps=[f"{P1}.prep"], retries=1,
        cmd="\n".join([env, f'"$PY" "$ZM/prep.py" {common} {zf} --shards {n}']),
        done=f"{chk} done-prep --work {q(work)} {zf}",
        note="copies of the phase-1 cohort / gen order / smoke list, token shards, eval twins (embeddings_dir_val only)"))

    S, R = D / "smoke", W / "smoke"
    J.append(Job(
        name=f"{GROUP}.smoke_tokens", group=GROUP, deps=[f"{GROUP}.prep", f"{P1}.gate_tokens"], gpu_gb=tok_gb, retries=1,
        cmd="\n".join([env,
                       # fresh dirs each attempt (the done check failed)
                       f"rm -rf -- {q(S / 'tokens.prev')} {q(R / 'tokens.prev')}",
                       f"if [ -e {q(S / 'tokens')} ]; then mv -- {q(S / 'tokens')} {q(S / 'tokens.prev')}; fi",
                       f"if [ -e {q(R / 'tokens')} ]; then mv -- {q(R / 'tokens')} {q(R / 'tokens.prev')}; fi",
                       f'OMP_NUM_THREADS=8 PYTHONPATH="$BR" {p1m} extract_tokens -- {common} --smoke',
                       f'"$PY" "$ZM/gate_mirror.py" {common} --smoke --workers 3 {zf}']),
        done=f"{chk} done-tokens {common} {zf} --smoke && {chk} done-smoke --work {q(work)} {zf}",
        note="3 smoke scans through the extractor with the mirror affine; z upright, best flip vs aligned 'xy-', original "
             "bug reproduced; gates the shards"))
    for i in range(n):
        run = f'OMP_NUM_THREADS=8 PYTHONPATH="$BR" {p1m} extract_tokens -- {common} --shard {i}/{n}'
        J.append(Job(
            name=f"{GROUP}.tok.s{i}", group=GROUP, deps=[f"{GROUP}.smoke_tokens"], gpu_gb=tok_gb, retries=2,
            cmd="\n".join([env, f"tok() {{ {run}; }}", "rc=0; tok || rc=$?",
                           'if [ "$rc" = 1 ]; then echo "[zfix2_mirror] volumes failed: re-running them once"; rc=0; '
                           'tok || rc=$?; fi', 'exit "$rc"']),
            done=f"{chk} done-tokens {common} {zf} --shard {i}/{n}",
            progress=f"{chk} progress-tokens {common} --shard {i}/{n}",
            note=f"COLIPRI tokens x/y-mirrored against the masks, z corrected, shard {i}/{n} (~{-(-2953 // n)} scans)"))
    J.append(Job(
        name=f"{GROUP}.gate_tokens", group=GROUP, deps=[f"{GROUP}.tok.*", f"{P1}.gate_tokens"], cpu_heavy=True,
        retries=1,
        cmd="\n".join([env, f'"$PY" "$ZM/gate_mirror.py" {common} --workers 16 {zf}']),
        done=f"{chk} done-gate --work {q(work)} {zf}",
        note="mirror gate: coverage, z signatures per stratum, liver LEFT of spleen, 8-flip pairing with the aligned "
             "tokens ('xy-'), original-bug token reproduction"))

    def gen_loop(arm):
        return "\n".join([
            "for bs in 32 8; do       # run_arm_ofix.sh gen(): batch 32, batch 8 only if infer.py fails at 32",
            f'  rc=0; (cd "$BR" && OMP_NUM_THREADS=4 PYTHONPATH="$BR" {p1m} gen_noft -- {common} --arm {arm} '
            f'--batch-size "$bs") || rc=$?',
            '  [ "$rc" = 4 ] || exit "$rc"; echo "[zfix2_mirror] infer.py failed at batch $bs"',
            "done", "exit 4"])

    for arm, A in zm.ARMS.items():
        v = A["sidecar"]
        od = zm.out_dir(work, arm)
        J.append(Job(
            name=f"{GROUP}.gen_{arm}", group=GROUP,
            deps=[f"{GROUP}.gate_tokens", f"{P1}.prep"] + ([f"{P1}.gate_{v}"] if v else []),
            gpu_gb=gen_gb, retries=2, cmd="\n".join([env, gen_loop(arm)]),
            done=f"{chk} done-gen {common} --arm {arm}",
            progress=f"{chk} progress-gen {common} --arm {arm}",
            note=f"{A['display']}: infer.py no-FT, CT-RATE checkpoint {A['ckpt']}, batch 32, 512 new tokens, greedy"
                 + (f", phase-1 {v} sidecars" if v else "")))
        J.append(Job(
            name=f"{GROUP}.merge_{arm}", group=GROUP, deps=[f"{GROUP}.gen_{arm}", ORIENT_GATE], retries=1,
            cmd="\n".join([env, f'"$PY" "$ZM/p1m.py" merge -- {common} --arm {arm} --out {q(od)} {zf}']),
            done=f"{chk} done-merge {common} --arm {arm}",
            note=f"{A['stem']}: phase-1 merge -> {od} (<= 14 missing, current flip_z only)"))
        J.append(Job(
            name=f"{GROUP}.loc_{arm}", group=GROUP, deps=[f"{GROUP}.merge_{arm}"], cpu_heavy=True, retries=1,
            cmd="\n".join([env, f'"$PY" "$ZM/loc.py" {common} --arm {arm} --workers 16']),
            done=f"{chk} done-loc {common} --arm {arm}",
            note=f"{A['stem']}: staged like scoring.ih_<stem>.stage, score_loc.py -> {zm.loc_dir(work, arm)}"))
    J.append(Job(
        name=f"{GROUP}.paired", group=GROUP, deps=[f"{GROUP}.loc_{a}" for a in zm.ARMS] + list(ALIGNED_LOC.values()),
        retries=1,
        cmd="\n".join([env, f'"$PY" {q(paired)} misalign --out {q(zm.paired_dir(work))} --name misalign_paired '
                            f'--global-mirror {q(zm.loc_records(work, "global"))} '
                            f'--lesion-mirror {q(zm.loc_records(work, "lesion"))} '
                            f'--global-aligned {q(zm.aligned_loc_records("global"))} '
                            f'--lesion-aligned {q(zm.aligned_loc_records("lesion"))}']),
        done=f"{chk} done-paired {common}",
        note="app_paired.tex block 'In-house: lobe F1, image tokens mirrored vs. aligned' on the corrected scans "
             "(JSON + LaTeX rows)"))
    return J
