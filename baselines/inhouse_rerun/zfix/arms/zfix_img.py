"""zfix imaging component: the three COLIPRI no-FT in-house imaging arms re-run with the full orientation fix (job group
zfix_img). Code + README: inhouse_rerun/zfix/imaging/. Stems (registry_img.py): global_noft_zfix, anat_noft_zfix,
lesion_noft_zfix, replacing global_noft_imgfix, anat_noft_imgfix, lesion_noft_imgfix (image_route/inhouse, 2026-10-11).

Recipe = the stored rows' (image_route/inhouse: extract_ofix.py tokens, emb/inhouse_weights_v2 / v3 sidecars from
image_route/inhouse/scripts/extract_inhouse_weights_v3.py, run_arm_ofix.sh noft generation with the unchanged CT-RATE checkpoints,
to_csv.py), on the 2,953 manifest volumes, with ONE change: the in-house z orientation. Tokens: affine =
orient.fix_affine(diag(-1,-1,1,1) @ NPZ affine) (imgfix fixed only x/y). Sidecars: VISTA labels from
vista_labels.label_path (re-segmented on corrected input, corrected affine in the file) and lesion masks from
zfix/seg/paths.py lung_mask_dir (corrected affine in the file), both through the stored builder code.

Jobs (group zfix_img; W = <work>/zfix_img text, D = <derived>/zfix_img image-derived, group-only)
  zfix_img.prep            CPU        cohort.tsv, gen order, val CSV (D), token shards, smoke list, config twins, prep.json
  zfix_img.smoke_tokens    GPU 12     pick.smoke_volumes() through the real extractor (fresh dir) + gate_tokens --smoke:
                                      per volume flip_z applied, S-sign of the corrected axis 3, encoder-input bone
                                      z-profile vs CT-RATE, token template and organ-probe signatures; passes iff all
                                      3 are upright by majority (W/smoke/smoke_tokens.json). Gates the token shards.
  zfix_img.tok.s<i>        GPU 12     token extraction, 2 shards of ~1,477 volumes (~1.1 h each at the measured
                                      0.36-0.40 vol/s per process with 2-3 processes per GPU); resumable per volume;
                                      exit 1 (volumes failed, not tolerated) re-runs once; done = every shard volume ok
                                      (status + file size/mtime + flip_z/table) or a recorded failure (<= max(1, 1%))
  zfix_img.sidecar_v2      CPU heavy  v2 sidecars for 2,953 (24 workers)            deps prep, vista_zfix.sanity
  zfix_img.sidecar_v3      CPU heavy  v3 sidecars (lesion slots from zfix_seg)      deps + zfix_seg.sanity
  zfix_img.smoke_global    GPU 30     generation on the smoke tokens (one full batch of 32 = the 3 volumes repeated)
  zfix_img.smoke_anat      GPU 30     v2 smoke sidecars + their gate, then generation    (+ vista_zfix.sanity)
  zfix_img.smoke_lesion    GPU 30     v3 smoke sidecars + their gate, then generation    (+ zfix_seg.sanity)
  zfix_img.gate_tokens     CPU heavy  NEW z-direction gate on all tokens (input / token / probe signatures per flip_z
                                      stratum, coverage, flip_z=0 tokens == stored imgfix tokens, flip_z=1 tokens ==
                                      stored ones z-reversed)
  zfix_img.gate_v2 / v3    CPU        sidecar organ z-order + laterality per stratum, coverage, and the existing
                                      image_route/inhouse/check_align.py (tokens vs sidecars, 8 flips, n = 120)
  zfix_img.gen_<arm>       GPU 30     infer.py on the 2,953 (one process per arm, ~0.4 h alone / ~0.7 h shared: below the
                                      1-2 h shard size, so not sharded; identical batches to the stored unsharded run);
                                      deps gate_tokens (+ gate_v2 / gate_v3) + smoke_<arm>; batch 32, 8 only if 32 fails
  zfix_img.merge_<arm>     CPU        -> runs/external_baselines/inhouse/<stem>/{reports.csv, rate_arm.csv, merge_check.json,
                                      missing.tsv, gen_record.json}; deps gen_<arm> + vista_zfix.sanity (as the other
                                      in-house merges). registry merge_job.
Scoring jobs come from arms/scoring.py once registry_img.ARMS is merged into registry.ARMS.

GPU memory (gpu_gb): no imaging run ever logged GPU memory (image_route/inhouse, runs/nvreason_ct_inhouse). Budgets = the
stored scheduler's reservations, which held under measured co-location on 93 GiB H100 NVL cards (image_route/inhouse/
logs/orchestrator.log 2026-10-11): extraction 12 GB (2 extraction + 1 generation on GPU 0, 10:03-10:27), generation 30 GB
(noft_lesion + noft_anat + ext_train0 together on GPU 3, 09:54-10:22). The smoke generation runs one full batch of 32 and
records torch.cuda.max_memory_allocated / reserved (W/smoke/<arm>_noft.json); the launcher records each job's peak_mib.
cfg extras (optional): zfix_img_shards (2), zfix_img_tok_gb (12), zfix_img_gen_gb (30), zfix_img_sidecar_workers (24),
zfix_seg_gate ("zfix_seg.sanity"), zfix_job / zfix_deps (job(s) that rebuild cfg["zfix"]).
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
from inhouse_rerun import registry  # noqa: E402
from inhouse_rerun.arms import vista_zfix  # noqa: E402  (env_prefix: VISTA label index of this launch)
from inhouse_rerun.jobspec import Job  # noqa: E402
from inhouse_rerun.zfix.imaging import zimg as Z  # noqa: E402

GROUP = Z.GROUP
N_TOK_SHARDS = 2
TOK_GB = 12.0
GEN_GB = 30.0
SIDECAR_WORKERS = 24
ORIENT_GATE = "vista_zfix.sanity"
SEG_GATE = "zfix_seg.sanity"
# suggested orchestrate.EST_HOURS entries (the integrator adds them; first match wins)
EST_HOURS = [(r"^zfix_img\.tok\.", 1.1), (r"^zfix_img\.smoke_tokens$", 0.1), (r"^zfix_img\.smoke_", 0.15),
             (r"^zfix_img\.sidecar_", 0.8), (r"^zfix_img\.gate_tokens$", 0.15), (r"^zfix_img\.gate_", 0.1),
             (r"^zfix_img\.gen_", 0.7), (r"^zfix_img\.", 0.02)]


def out_dir(arm):
    return registry.RUNS / "inhouse" / Z.ARMS[arm]["stem"]


def jobs(cfg):
    q = lambda p: shlex.quote(str(p))  # noqa: E731
    work, derived, zfix = cfg["work"], cfg["derived"], cfg["zfix"]
    comp = Path(cfg["eb"]) / "inhouse_rerun" / "zfix" / "imaging"
    n = int(cfg.get("zfix_img_shards", N_TOK_SHARDS))
    tok_gb = float(cfg.get("zfix_img_tok_gb", TOK_GB))
    gen_gb = float(cfg.get("zfix_img_gen_gb", GEN_GB))
    workers = int(cfg.get("zfix_img_sidecar_workers", SIDECAR_WORKERS))
    seg_gate = cfg.get("zfix_seg_gate", SEG_GATE)
    zdeps = list(cfg.get("zfix_deps") or ([cfg["zfix_job"]] if cfg.get("zfix_job") else []))
    W, D = Z.wdir(work), Z.ddir(derived)
    common = f"--work {q(work)} --derived {q(derived)}"
    tmp = D / "tmp"
    env = "\n".join([
        "set -euo pipefail",
        "unset PYTHONPATH PYTHONHOME",
        "umask 007                                        # in-house image-derived outputs: group-only",
        vista_zfix.env_prefix(cfg).strip().rstrip(";") + f" IM_DERIVED={q(derived)}",
        f"export TMPDIR={q(tmp)}; export TEMP=\"$TMPDIR\" TMP=\"$TMPDIR\" MPLCONFIGDIR=\"$TMPDIR/mpl\"",
        'mkdir -p "$TMPDIR"',
        f"export HF_HOME={q(Z.HF_HOME)} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1",
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True       # run_arm_ofix.sh / img_lib.sh",
        f"PY={q(Z.PY)}; BR={q(Z.BR)}; ZI={q(comp)}",
        'test -s "$INHOUSE_ZFIX_TABLE" || { echo "orientation table $INHOUSE_ZFIX_TABLE missing" >&2; exit 2; }',
    ])
    chk = f"cd {q(comp)} && python3 zimg.py"               # done / progress checks: stdlib only, create nothing
    zf = f"--zfix {q(zfix)}"
    J = []

    J.append(Job(
        name=f"{GROUP}.prep", group=GROUP, deps=zdeps, retries=1,
        cmd="\n".join([env, f'"$PY" "$ZI/prep.py" {common} {zf} --shards {n}']),
        done=f"{chk} done-prep --work {q(work)} {zf}",
        note="cohort (2,953), gen order, val CSV, token shards, smoke list, config twins (only val keys changed)"))

    # ---- smoke: tokens (gates the shards), then one generation per arm (gates that arm's generation)
    S, R = D / "smoke", W / "smoke"
    J.append(Job(
        name=f"{GROUP}.smoke_tokens", group=GROUP, deps=[f"{GROUP}.prep"], gpu_gb=tok_gb, retries=1,
        cmd="\n".join([env,
                       # fresh dirs each attempt (the done check failed): never resume a smoke made under another table
                       f"rm -rf -- {q(S / 'tokens.prev')} {q(R / 'tokens.prev')}",
                       f"if [ -e {q(S / 'tokens')} ]; then mv -- {q(S / 'tokens')} {q(S / 'tokens.prev')}; fi",
                       f"if [ -e {q(R / 'tokens')} ]; then mv -- {q(R / 'tokens')} {q(R / 'tokens.prev')}; fi",
                       f'OMP_NUM_THREADS=8 PYTHONPATH="$BR" "$PY" "$ZI/extract_tokens.py" {common} --smoke',
                       f'"$PY" "$ZI/gate_tokens.py" {common} --smoke --workers 3']),
        done=(f"{chk} done-tokens {common} {zf} --smoke && {chk} done-smoke --work {q(work)} --name smoke_tokens {zf}"),
        note="3 smoke volumes through the real extractor; per volume flip_z + model-input orientation signatures; "
             "gates the token shards"))
    for i in range(n):
        run = f'OMP_NUM_THREADS=8 PYTHONPATH="$BR" "$PY" "$ZI/extract_tokens.py" {common} --shard {i}/{n}'
        J.append(Job(
            name=f"{GROUP}.tok.s{i}", group=GROUP, deps=[f"{GROUP}.smoke_tokens"], gpu_gb=tok_gb, retries=2,
            cmd="\n".join([env, f"tok() {{ {run}; }}", "rc=0; tok || rc=$?",
                           'if [ "$rc" = 1 ]; then echo "[zfix_img] volumes failed: re-running them once"; rc=0; '
                           'tok || rc=$?; fi',
                           'exit "$rc"']),
            done=f"{chk} done-tokens {common} {zf} --shard {i}/{n}",
            progress=f"{chk} progress-tokens {common} --shard {i}/{n}",
            note=f"COLIPRI tokens with the full orientation fix, shard {i}/{n} (~{-(-Z.N_COHORT // n)} volumes, ~1.1 h)"))
    for v, deps in (("v2", [f"{GROUP}.prep", ORIENT_GATE]), ("v3", [f"{GROUP}.prep", ORIENT_GATE, seg_gate])):
        run = (f'cd "$BR" && OMP_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=2 PYTHONPATH="$BR" "$PY" '
               f'"$ZI/build_sidecars.py" {common} --version {v} --workers {workers}')
        J.append(Job(
            name=f"{GROUP}.sidecar_{v}", group=GROUP, deps=deps, cpu_heavy=True, retries=1,
            cmd="\n".join([env, f"sc() {{ ( {run} ); }}", "rc=0; sc || rc=$?",
                           'if [ "$rc" = 1 ]; then echo "[zfix_img] sidecars failed: re-running them once"; rc=0; '
                           'sc || rc=$?; fi', 'exit "$rc"']),
            done=f"{chk} done-sidecars {common} {zf} --version {v}",
            progress=f"{chk} progress-sidecars {common} --version {v}",
            note=f"{v} mask sidecars of 2,953 from the corrected VISTA labels"
                 + (" + zfix_seg lesion masks (slots 61-63)" if v == "v3" else "")))

    def gen_loop(arm, smoke):
        s = " --smoke" if smoke else ""
        return "\n".join([
            "for bs in 32 8; do       # run_arm_ofix.sh gen(): batch 32, batch 8 only if infer.py fails at 32",
            f'  rc=0; (cd "$BR" && OMP_NUM_THREADS=4 PYTHONPATH="$BR" "$PY" "$ZI/gen_noft.py" {common} --arm {arm} '
            f'--batch-size "$bs"{s}) || rc=$?',
            '  [ "$rc" = 4 ] || exit "$rc"; echo "[zfix_img] infer.py failed at batch $bs"',
            "done", "exit 4"])

    for arm, A in Z.ARMS.items():
        v = A["sidecar"]
        sdeps = [f"{GROUP}.smoke_tokens"] + ([ORIENT_GATE] if v else []) + ([seg_gate] if v == "v3" else [])
        pre = []
        sdone = f"{chk} done-gen {common} --arm {arm} --smoke"
        if v:
            pre = [f"rm -rf -- {q(S / ('weights_' + v))} {q(R / ('sidecars_' + v))}",
                   f'(cd "$BR" && OMP_NUM_THREADS=1 PYTHONPATH="$BR" "$PY" "$ZI/build_sidecars.py" {common} --version {v} '
                   f'--smoke --workers 3)',
                   f'"$PY" "$ZI/gate_sidecars.py" {common} --version {v} --smoke']
            sdone = (f"{chk} done-sidecars {common} {zf} --version {v} --smoke && {chk} done-smoke --work {q(work)} "
                     f"--name smoke_sidecars_{v} {zf} && " + sdone)
        J.append(Job(
            name=f"{GROUP}.smoke_{arm}", group=GROUP, deps=sdeps, gpu_gb=gen_gb, retries=1,
            cmd="\n".join([env, *pre, gen_loop(arm, True)]), done=sdone,
            note=f"{A['display']}: smoke generation (3 volumes x one batch of 32; peak memory recorded)"
                 + (f" on {v} smoke sidecars (gated)" if v else "")))
    J.append(Job(
        name=f"{GROUP}.gate_tokens", group=GROUP, deps=[f"{GROUP}.tok.*"], cpu_heavy=True, retries=1,
        cmd="\n".join([env, f'"$PY" "$ZI/gate_tokens.py" {common} --workers 16']),
        done=f"{chk} done-gate --work {q(work)} --name tokens {zf}",
        note="NEW z-direction gate on all tokens (CT-RATE input / token / probe signatures per flip_z stratum, "
             "coverage, stored-token reproduction)"))
    for v in ("v2", "v3"):
        J.append(Job(
            name=f"{GROUP}.gate_{v}", group=GROUP, deps=[f"{GROUP}.tok.*", f"{GROUP}.sidecar_{v}"], retries=1,
            cmd="\n".join([env, f'"$PY" "$ZI/gate_sidecars.py" {common} --version {v}']),
            done=f"{chk} done-gate --work {q(work)} --name {v} {zf}",
            note=f"{v} sidecars: organ z-order per stratum + laterality + coverage + check_align.py (n=120)"))
    for arm, A in Z.ARMS.items():
        v = A["sidecar"]
        stem = A["stem"]
        merge_name = f"{GROUP}.merge_{arm}"
        J.append(Job(
            name=f"{GROUP}.gen_{arm}", group=GROUP,
            deps=[f"{GROUP}.gate_tokens", f"{GROUP}.smoke_{arm}"] + ([f"{GROUP}.gate_{v}"] if v else []),
            gpu_gb=gen_gb, retries=2, cmd="\n".join([env, gen_loop(arm, False)]),
            done=f"{chk} done-gen {common} --arm {arm}",
            progress=f"{chk} progress-gen {common} --arm {arm}",
            note=f"{A['display']}: infer.py no-FT, CT-RATE checkpoint {A['ckpt']}, batch 32, 512 new tokens, greedy"))
        J.append(Job(
            name=merge_name, group=GROUP, deps=[f"{GROUP}.gen_{arm}", ORIENT_GATE], retries=1,
            cmd="\n".join([env, f'"$PY" "$ZI/merge.py" {common} --arm {arm} --out {q(out_dir(arm))}']),
            done=f"cd {q(comp)} && python3 merge.py --check --work {q(work)} --arm {arm} --out {q(out_dir(arm))}",
            note=f"{stem}: reports.csv + rate_arm.csv (<= 14 missing, current flip_z only); waits for the orientation "
                 f"gate"))
    return J
