"""zfix2 imaging component: the three in-house COLIPRI FT12 rows re-trained on orientation-corrected TRAIN inputs and
generated on the phase-1 corrected TEST inputs (job group zfix2_img). Code + README: inhouse_rerun/zfix2/imaging/.
Stems (zfix2/registry_img.py): global_ft_zfix, anat_ft_zfix, lesion_ft_zfix, replacing global_ft12_imgfix,
anat_ft12_imgfix, lesion_ft12_imgfix (image_route/inhouse, 2026-10-11; story_checks IMGFIX inhouse_<arm>_ft with FT12_FINAL).

Recipe = the stored ft12 rows' (image_route/inhouse: train tokens emb/inhouse_ofix/train + sidecars emb/inhouse_weights_v2|v3/
train -> run_arm_ofix.sh ft with FT_TAG=ft12 -> ftev with the eval config), with ONE change: the in-house z orientation
on the train side (tokens: orient.fix_affine with the TRAIN table; sidecars: train VISTA labels / lesion masks of
zfix2_seg) and on the test side (phase-1 zfix_img tokens / sidecars / eval twins).

Jobs (W2 = <work>/zfix2_img text, D2 = <derived>/zfix2_img restricted; train_env.TRAIN_ENV on the train side, the
phase-1 test env on the generation side)
  zfix2_img.prep              CPU        cohorts (3,089 token / 3,036 sidecar volumes), 4 token shards, smoke list, train
                                         config twins (+ _bs2, + smoke twins), prep.json            dep TABLE_JOB
  zfix2_img.smoke_tokens      GPU 12     smoke volumes through the real extractor + gate_tokens --smoke; gates the shards
  zfix2_img.tok.s<i>          GPU 12     phase-1 extract_tokens.py on the train cohort, ~773 volumes each (~0.6 h)
  zfix2_img.gate_tokens       CPU heavy  phase-1 z gate (input / token / probe signatures per flip_z stratum, coverage,
                                         reproduction vs the stored imgfix TRAIN tokens)
  zfix2_img.sidecar_v2 / v3   CPU heavy  phase-1 build_sidecars.py on the 3,036 manifest volumes (corrected train VISTA
                                         labels; v3 + zfix2_seg lesion masks)        deps VISTA_GATE (+ SEG_GATE)
  zfix2_img.gate_v2 / v3      CPU        phase-1 sidecar gate (organ z order per stratum, laterality, check_align.py)
  zfix2_img.smoke_train_<arm> GPU 80     train.py on 48 samples, 1 epoch (smoke twin, bs8 -> bs2 fallback) + FT
                                         generation of the smoke checkpoint on the phase-1 smoke twin (3 scans x batch 32):
                                         gates the long training and the FT generation path
  zfix2_img.train_<arm>       GPU 80     the 12-epoch FT (bs8 twin, the _bs2 twin if it fails); clean start; done marker =
                                         the training record, written only after a complete run; retries 1
  zfix2_img.gen_<arm>         GPU 30     phase-1 gen_noft.py with the FT checkpoint on the 2,953 test scans (batch 32 -> 8)
  zfix2_img.merge_<arm>       CPU        -> runs/external_baselines/inhouse/<stem>/ (registry merge_job)
cfg extras (optional): zfix2_img_shards (4), zfix2_img_tok_gb (12), zfix2_img_gen_gb (30), zfix2_img_train_gb (80),
zfix2_img_sidecar_workers (24).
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
from inhouse_rerun.arms import vista_zfix  # noqa: E402  (test-side env: phase-1 table + VISTA index)
from inhouse_rerun.jobspec import Job  # noqa: E402
from inhouse_rerun.zfix2 import train_env as TE  # noqa: E402
from inhouse_rerun.zfix2.imaging import z2img as Z2  # noqa: E402

GROUP = Z2.GROUP
N_TOK_SHARDS = 4
TOK_GB = 12.0
GEN_GB = 30.0
TRAIN_GB = 80.0              # own a GPU: the stored lesion bs8 FT held 44.75 GiB and asked for 18.8 GiB more (OOM next to
                             # a 29.8 GiB process, arm_lesion.log 2026-10-11 10:56)
SIDECAR_WORKERS = 24
P1_GROUP = "zfix_img"        # phase 1 (zfix/arms/zfix_img.py): test-side tokens / sidecars / eval twins / smoke twins
TEST_ORIENT_GATE = "vista_zfix.sanity"
# suggested orchestrate.EST_HOURS entries (first match wins; measured: stored ft12 4.40 / 2.09 / 3.76 h on one H100 each,
# phase-1 token shards 0.37 vol/s, sidecars 8 min for 2,953, generation 0.55-1.2 h)
EST_HOURS = [(r"^zfix2_img\.train_global$", 4.5), (r"^zfix2_img\.train_anat$", 2.2),
             (r"^zfix2_img\.train_lesion$", 3.9), (r"^zfix2_img\.smoke_train_", 0.25),
             (r"^zfix2_img\.tok\.", 0.6), (r"^zfix2_img\.smoke_tokens$", 0.1), (r"^zfix2_img\.sidecar_", 0.3),
             (r"^zfix2_img\.gate_tokens$", 0.15), (r"^zfix2_img\.gate_", 0.1), (r"^zfix2_img\.gen_", 0.8),
             (r"^zfix2_img\.", 0.02)]


def out_dir(arm):
    return Z2.out_dir(arm)


def jobs(cfg):
    q = lambda p: shlex.quote(str(p))  # noqa: E731
    work, derived, zfix_test = cfg["work"], cfg["derived"], cfg["zfix"]
    comp = Path(cfg["eb"]) / "inhouse_rerun" / "zfix2" / "imaging"
    n = int(cfg.get("zfix2_img_shards", N_TOK_SHARDS))
    tok_gb = float(cfg.get("zfix2_img_tok_gb", TOK_GB))
    gen_gb = float(cfg.get("zfix2_img_gen_gb", GEN_GB))
    train_gb = float(cfg.get("zfix2_img_train_gb", TRAIN_GB))
    workers = int(cfg.get("zfix2_img_sidecar_workers", SIDECAR_WORKERS))
    W2, D2 = Z2.wdir(work), Z2.ddir(derived)
    common = f"--work {q(work)} --derived {q(derived)}"
    ztr = f"--zfix {q(TE.TRAIN_TABLE)}"
    base = [
        "set -euo pipefail",
        "unset PYTHONPATH PYTHONHOME",
        "umask 007                                        # in-house derived data + FT weights: group-only",
        f"export TMPDIR={q(D2 / 'tmp')}; export TEMP=\"$TMPDIR\" TMP=\"$TMPDIR\" MPLCONFIGDIR=\"$TMPDIR/mpl\"",
        'mkdir -p "$TMPDIR"',
        f"export HF_HOME={q(Z2.HF_HOME)} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1",
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True       # run_arm_ofix.sh",
        f"PY={q(Z2.PY)}; BR={q(Z2.BR)}; Z2D={q(comp)}",
    ]
    # train side: the TRAIN table / VISTA index / lesion masks (train_env contract)
    env_tr = "\n".join(base + [TE.export_line({"IM_DERIVED": str(derived)}),
                               'test -s "$INHOUSE_ZFIX_TABLE" || { echo "train table $INHOUSE_ZFIX_TABLE missing" >&2; '
                               'exit 2; }'])
    # test side (generation / merge): exactly phase 1's env (test table + test VISTA index)
    env_te = "\n".join(base + [vista_zfix.env_prefix(cfg).strip().rstrip(";") + f" IM_DERIVED={q(derived)}",
                               'test -s "$INHOUSE_ZFIX_TABLE" || { echo "test table $INHOUSE_ZFIX_TABLE missing" >&2; '
                               'exit 2; }'])
    chk = f"cd {q(comp)} && python3 z2img.py"             # done / progress checks: stdlib only, create nothing
    p1 = '"$PY" "$Z2D/p1.py"'
    J = []

    J.append(Job(
        name=f"{GROUP}.prep", group=GROUP, deps=[TE.TABLE_JOB], retries=1,
        cmd="\n".join([env_tr, f'"$PY" "$Z2D/prep.py" {common} {ztr} --shards {n}']),
        done=f"{chk} done-prep --work {q(work)} {ztr}",
        note="cohorts (3,089 token / 3,036 sidecar), token shards, smoke list, train config twins (only dirs / name)"))

    # ---- tokens: smoke (gates the shards), shards, z gate
    S, R = D2 / "smoke", W2 / "smoke"
    J.append(Job(
        name=f"{GROUP}.smoke_tokens", group=GROUP, deps=[f"{GROUP}.prep"], gpu_gb=tok_gb, retries=1,
        cmd="\n".join([env_tr,
                       f"rm -rf -- {q(S / 'tokens.prev')} {q(R / 'tokens.prev')}",
                       f"if [ -e {q(S / 'tokens')} ]; then mv -- {q(S / 'tokens')} {q(S / 'tokens.prev')}; fi",
                       f"if [ -e {q(R / 'tokens')} ]; then mv -- {q(R / 'tokens')} {q(R / 'tokens.prev')}; fi",
                       f'OMP_NUM_THREADS=8 PYTHONPATH="$BR" {p1} extract_tokens -- {common} --smoke',
                       f'{p1} gate_tokens -- {common} --smoke --workers 4 {ztr}']),
        done=f"{chk} done-tokens {common} {ztr} --smoke && {chk} done-smoke --work {q(work)} --name smoke_tokens {ztr}",
        note="train smoke volumes (incl. one report-only) through the real extractor + smoke z gate; gates the shards"))
    for i in range(n):
        run = f'OMP_NUM_THREADS=8 PYTHONPATH="$BR" {p1} extract_tokens -- {common} --shard {i}/{n}'
        J.append(Job(
            name=f"{GROUP}.tok.s{i}", group=GROUP, deps=[f"{GROUP}.smoke_tokens"], gpu_gb=tok_gb, retries=2,
            cmd="\n".join([env_tr, f"tok() {{ {run}; }}", "rc=0; tok || rc=$?",
                           'if [ "$rc" = 1 ]; then echo "[zfix2_img] volumes failed: re-running them once"; rc=0; '
                           'tok || rc=$?; fi', 'exit "$rc"']),
            done=f"{chk} done-tokens {common} {ztr} --shard {i}/{n}",
            progress=f"{chk} progress-tokens {common} --shard {i}/{n}",
            note=f"COLIPRI train tokens with the full orientation fix, shard {i}/{n} (~{-(-3089 // n)} volumes)"))
    J.append(Job(
        name=f"{GROUP}.gate_tokens", group=GROUP, deps=[f"{GROUP}.tok.*"], cpu_heavy=True, retries=1,
        cmd="\n".join([env_tr, f'{p1} gate_tokens -- {common} --workers 16 {ztr} '
                               f'--stored-tokens {q(Z2.STORED_TRAIN_TOKENS)}']),
        done=f"{chk} done-gate --work {q(work)} --name tokens {ztr}",
        note="phase-1 z gate on the 3,089 train tokens (strata, coverage, reproduction vs stored imgfix train tokens)"))

    # ---- sidecars (train VISTA labels / lesion masks of zfix2_seg) and their gates
    for v, deps in (("v2", [f"{GROUP}.prep", TE.VISTA_GATE]), ("v3", [f"{GROUP}.prep", TE.VISTA_GATE, TE.SEG_GATE])):
        run = (f'cd "$BR" && OMP_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=2 PYTHONPATH="$BR" {p1} '
               f'build_sidecars --cohort sidecars -- {common} --version {v} --workers {workers}')
        J.append(Job(
            name=f"{GROUP}.sidecar_{v}", group=GROUP, deps=deps, cpu_heavy=True, retries=1,
            cmd="\n".join([env_tr, f"sc() {{ ( {run} ); }}", "rc=0; sc || rc=$?",
                           'if [ "$rc" = 1 ]; then echo "[zfix2_img] sidecars failed: re-running them once"; rc=0; '
                           'sc || rc=$?; fi', 'exit "$rc"']),
            done=f"{chk} done-sidecars {common} {ztr} --version {v}",
            progress=f"{chk} progress-sidecars {common} --version {v}",
            note=f"{v} train sidecars of the 3,036 manifest volumes from the corrected train VISTA labels"
                 + (" + zfix2_seg lesion masks" if v == "v3" else "")))
        J.append(Job(
            name=f"{GROUP}.gate_{v}", group=GROUP, deps=[f"{GROUP}.tok.*", f"{GROUP}.sidecar_{v}"], retries=1,
            cmd="\n".join([env_tr, f'{p1} gate_sidecars --cohort sidecars -- {common} --version {v} {ztr}']),
            done=f"{chk} done-gate --work {q(work)} --name {v} {ztr}",
            note=f"{v} train sidecars: organ z order per stratum + laterality + coverage + check_align.py (n=120)"))

    def train_loop(arm, smoke):
        s = " --smoke" if smoke else ""
        return "\n".join([
            "for v in bs8 bs2; do      # run_arm_ofix.sh ft(): the bs8 twin, then the _bs2 twin (same effective batch 24)",
            f'  rc=0; (cd "$BR" && OMP_NUM_THREADS=4 PYTHONPATH="$BR" "$PY" "$Z2D/train_ft.py" {common} --arm {arm} '
            f'--variant "$v"{s}) || rc=$?',
            '  [ "$rc" = 4 ] || exit "$rc"; echo "[zfix2_img] fine-tune FAILED with $v"',
            "done", "exit 4"])

    def gen_loop(arm, smoke):
        s = " --smoke" if smoke else ""
        return "\n".join([
            "for bs in 32 8; do       # run_arm_ofix.sh gen(): batch 32, batch 8 only if infer.py fails at 32",
            f'  rc=0; (cd "$BR" && OMP_NUM_THREADS=4 PYTHONPATH="$BR" "$PY" "$Z2D/gen_ft.py" {common} --arm {arm} '
            f'--batch-size "$bs"{s}) || rc=$?',
            '  [ "$rc" = 4 ] || exit "$rc"; echo "[zfix2_img] infer.py failed at batch $bs"',
            "done", "exit 4"])

    for arm, A in Z2.ARMS.items():
        v = A["sidecar"]
        gates = [f"{GROUP}.gate_tokens"] + ([f"{GROUP}.gate_{v}"] if v else [])
        p1_gates = [f"{P1_GROUP}.gate_tokens"] + ([f"{P1_GROUP}.gate_{v}"] if v else [])
        # smoke: train (bs8 -> bs2) + FT generation of the smoke checkpoint on the phase-1 smoke twin (test smoke scans)
        J.append(Job(
            name=f"{GROUP}.smoke_train_{arm}", group=GROUP, deps=[f"{GROUP}.prep", *gates, f"{P1_GROUP}.smoke_{arm}"],
            gpu_gb=train_gb, retries=1,
            # train half in a subshell with the train env, so none of it leaks into the test-side generation
            cmd="\n".join(["(", env_tr, train_loop(arm, True), ")", env_te, gen_loop(arm, True)]),
            done=(f"{chk} done-train {common} --arm {arm} --smoke && {chk} done-gen {common} --arm {arm} --smoke"),
            note=f"{A['display']}: smoke FT ({Z2.SMOKE_SAMPLES} samples, 1 epoch, exact training-set check, peak memory) "
                 f"+ smoke FT generation (batch 32)"))
        J.append(Job(
            name=f"{GROUP}.train_{arm}", group=GROUP, deps=[f"{GROUP}.smoke_train_{arm}"], gpu_gb=train_gb, retries=1,
            cmd="\n".join([env_tr, train_loop(arm, False)]),
            done=f"{chk} done-train {common} --arm {arm}",
            progress=f"{chk} progress-train {common} --arm {arm}",
            note=f"{A['display']}: 12-epoch FT from {A['init']} on train={Z2.STORED_N_TRAIN[arm]} (stored count), "
                 f"~{Z2.STORED_HOURS[arm]:.1f} h on one H100"))
        J.append(Job(
            name=f"{GROUP}.gen_{arm}", group=GROUP, deps=[f"{GROUP}.train_{arm}", *p1_gates], gpu_gb=gen_gb, retries=2,
            cmd="\n".join([env_te, gen_loop(arm, False)]),
            done=f"{chk} done-gen {common} --arm {arm}",
            progress=f"{chk} progress-gen {common} --arm {arm}",
            note=f"{A['display']}: FT eval on the 2,953 corrected test scans (phase-1 eval twin), batch 32, greedy, 512"))
        J.append(Job(
            name=f"{GROUP}.merge_{arm}", group=GROUP, deps=[f"{GROUP}.gen_{arm}", TEST_ORIENT_GATE, TE.VISTA_GATE],
            retries=1,
            cmd="\n".join([env_te, f'"$PY" "$Z2D/merge_ft.py" {common} --arm {arm} --out {q(out_dir(arm))} '
                                   f'--zfix {q(zfix_test)}']),
            done=f"cd {q(comp)} && python3 merge_ft.py --check {common} --arm {arm} --out {q(out_dir(arm))}",
            note=f"{A['stem']}: reports.csv + rate_arm.csv (<= 14 missing) + training provenance; waits for the test and "
                 f"train orientation gates"))
    return J
