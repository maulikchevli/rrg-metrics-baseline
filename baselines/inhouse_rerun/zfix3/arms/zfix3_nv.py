"""zfix3_nv: the six in-house NV-Reason-CT-encoder image-route rows (CT-RATE-trained connector + Qwen3.5-2B LoRA on
NV-Reason-CT Primus-M tokens; Global / Anatomy pool / Lesion pool, no-FT and FT12) re-run with the in-house orientation
fix (job group zfix3_nv). Code + README: inhouse_rerun/zfix3/nv/ (z3nv.py docstring: layout, patches, checks).
Stems (zfix3/registry_nv.py): nv_{global,anat,lesion}_{noft,ft}_zfix, re-running the stored runs/nvreason_ct_inhouse
rows nv_{global,anat,lesion}_{noft,ft12} (appendix rows, not t3 rows).

Recipe = the stored rows' (runs/nvreason_ct_inhouse: extract_nvreason_ct_embeddings.py tokens, extract_nvreason_ct_
anatomical_weights.py sidecars, run_arm.sh noft / ft / ftev with configs/*_nvreason_ct*.yaml and env.sh ARM_CKPT), with
ONE change: the in-house z orientation, mirrored from phase 1 (zfix_img: test side, no-FT) and phase 2 (zfix2_img: train
side, ft12 re-train): the authors' ImageLoader3D gets the corrected affine (orient.fix_affine) inside its own LoadImaged
(nvload.py; no NIfTI copies), and the mask weights come from the corrected VISTA labels / lesion masks on the corrected
CT frame (sidecars_nv.py). Test side: test table, vista_zfix index, zfix_seg masks. Train side: train_env.TRAIN_ENV
(train table, zfix2_seg VISTA labels / masks).

Jobs (W3 = <work>/zfix3_nv/<side> text, D3 = <derived>/zfix3_nv/<side> restricted)
  zfix3_nv.prep_test / prep_train          CPU      cohorts, shards, smoke lists, eval / train config twins, prep.json
  zfix3_nv.smoke_tokens_<side>             GPU 12   pick.smoke_volumes() through the real NV extractor + smoke z gate
                                                    (per scan: flip_z applied == table, majority of input / token / probe
                                                    signatures upright); gates the token shard
  zfix3_nv.tok_<side>.s0                   GPU 12   all tokens of the side (~0.25 h: stored 3.5-4 scans/s per process)
  zfix3_nv.gate_tokens_<side>              CPU hvy  z gate per flip_z stratum + coverage + stored-NV-token reproduction
  zfix3_nv.sidecars_<side>                 CPU hvy  NV v2 + v3 sidecars (one pass) from the corrected labels / masks
  zfix3_nv.smoke_sidecars_test             CPU      smoke sidecars + their organ-order gates (v2, v3)
  zfix3_nv.gate_sidecars_<side>            CPU      phase-1 organ z order / laterality / coverage + stored NV
                                                    check_align.py (n=120), v3 + stored NV check_lesion.py vs the
                                                    corrected COLIPRI v3 sidecars
  zfix3_nv.smoke_<arm>                     GPU 30   no-FT generation on the smoke scans (one batch of 32)
  zfix3_nv.gen_<arm>_noft / merge_<arm>_noft        2,953 test scans, NV CT-RATE checkpoint -> inhouse/nv_<arm>_noft_zfix
  zfix3_nv.smoke_train_<arm>               GPU 80   48-sample 1-epoch train.py smoke (bs8 -> bs2) + FT smoke generation
  zfix3_nv.train_<arm>                     GPU 80   12-epoch FT on the corrected train tokens / sidecars
  zfix3_nv.gen_<arm>_ft / merge_<arm>_ft            FT eval on the 2,953 corrected test scans -> inhouse/nv_<arm>_ft_zfix
  zfix3_nv.compare                         CPU hvy  NV - COLIPRI (zfix rows) paired bootstrap per connector and FT setting
Scoring of the six stems: arms/scoring.py (scoring.ih_<stem>.*) once registry_nv.ARMS is merged into registry.ARMS.
cfg extras (optional): zfix3_nv_shards (1), zfix3_nv_tok_gb (12), zfix3_nv_gen_gb (30), zfix3_nv_train_gb (80),
zfix3_nv_sidecar_workers (24), zfix_seg_gate ("zfix_seg.sanity"), zfix_job / zfix_deps.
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
from inhouse_rerun.zfix3.nv import z3nv as N  # noqa: E402

GROUP = N.GROUP
N_TOK_SHARDS = 1             # NV extraction measured 3.5-4 scans/s per process (logs/tokens_*_<i>.log): ~0.25 h per side
TOK_GB = 12.0
GEN_GB = 30.0
TRAIN_GB = 80.0              # owns a GPU (the stored ft12 runs had one H100 each; the COLIPRI lesion bs8 FT OOMed next
                             # to a 29.8 GiB process)
SIDECAR_WORKERS = 24
ORIENT_GATE = "vista_zfix.sanity"
SEG_GATE = "zfix_seg.sanity"
P1_SIDECAR_V3 = "zfix_img.sidecar_v3"        # corrected COLIPRI v3 sidecars (check_lesion reference), test
P2_SIDECAR_V3 = "zfix2_img.sidecar_v3"       # same, train
EST_HOURS = [(r"^zfix3_nv\.train_global$", 4.5), (r"^zfix3_nv\.train_anat$", 2.1), (r"^zfix3_nv\.train_lesion$", 3.8),
             (r"^zfix3_nv\.smoke_train_", 0.25), (r"^zfix3_nv\.smoke_tokens_", 0.1), (r"^zfix3_nv\.tok_", 0.3),
             (r"^zfix3_nv\.gate_tokens_", 0.15), (r"^zfix3_nv\.sidecars_", 0.4), (r"^zfix3_nv\.smoke_sidecars_", 0.05),
             (r"^zfix3_nv\.gate_sidecars_", 0.15), (r"^zfix3_nv\.smoke_", 0.15), (r"^zfix3_nv\.gen_", 0.55),
             (r"^zfix3_nv\.compare$", 0.3), (r"^zfix3_nv\.", 0.02)]


def out_dir(arm, ft):
    return N.out_dir(arm, ft)


def scoring_stems():
    return [N.stem(a, ft) for ft in (False, True) for a in N.ARMS] + \
           [N.ARMS[a]["colipri_ft" if ft else "colipri_noft"] for ft in (False, True) for a in N.ARMS]


def jobs(cfg):
    q = lambda p: shlex.quote(str(p))  # noqa: E731
    work, derived, zfix_test = cfg["work"], cfg["derived"], cfg["zfix"]
    comp = Path(cfg["eb"]) / "inhouse_rerun" / "zfix3" / "nv"
    n = int(cfg.get("zfix3_nv_shards", N_TOK_SHARDS))
    tok_gb = float(cfg.get("zfix3_nv_tok_gb", TOK_GB))
    gen_gb = float(cfg.get("zfix3_nv_gen_gb", GEN_GB))
    train_gb = float(cfg.get("zfix3_nv_train_gb", TRAIN_GB))
    workers = int(cfg.get("zfix3_nv_sidecar_workers", SIDECAR_WORKERS))
    seg_gate = cfg.get("zfix_seg_gate", SEG_GATE)
    zdeps = list(cfg.get("zfix_deps") or ([cfg["zfix_job"]] if cfg.get("zfix_job") else []))
    repo = Path(cfg["repo"])
    common = f"--work {q(work)} --derived {q(derived)}"
    table = {"test": str(zfix_test), "train": str(TE.TRAIN_TABLE)}
    base = [
        "set -euo pipefail",
        "unset PYTHONPATH PYTHONHOME",
        "umask 007                                        # in-house derived data + FT weights: group-only",
        f"export TMPDIR={q(Path(derived) / N.GROUP / 'tmp')}; export TEMP=\"$TMPDIR\" TMP=\"$TMPDIR\" "
        f"MPLCONFIGDIR=\"$TMPDIR/mpl\"",
        'mkdir -p "$TMPDIR"',
        f"export VLM_RRG_ENV_QUIET=1; source {q(repo / 'scripts/env.sh')}     # HF_HOME etc. as run_arm.sh / pipeline.sh",
        "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1",
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        f"PY={q(N.PY)}; NV={q(comp)}",
        f"cd {q(repo)}; export PYTHONPATH={q(repo)}                # this repo's code (run_arm.sh), cwd for relative yaml",
    ]
    env = {
        "test": "\n".join(base + [vista_zfix.env_prefix(cfg).strip().rstrip(";") + f" IM_DERIVED={q(derived)}",
                                  'test -s "$INHOUSE_ZFIX_TABLE" || { echo "test table $INHOUSE_ZFIX_TABLE missing" >&2; '
                                  'exit 2; }']),
        "train": "\n".join(base + [TE.export_line({"IM_DERIVED": str(derived)}),
                                   'test -s "$INHOUSE_ZFIX_TABLE" || { echo "train table $INHOUSE_ZFIX_TABLE missing" '
                                   '>&2; exit 2; }']),
    }
    chk = f"cd {q(comp)} && python3 z3nv.py"              # done / progress checks: stdlib only, create nothing
    J = []

    def zt(side):
        return f"--zfix {q(table[side])}"

    # ---- prep
    J.append(Job(
        name=f"{GROUP}.prep_test", group=GROUP, deps=zdeps, retries=1,
        cmd="\n".join([env["test"], f'"$PY" "$NV/prep_nv.py" --side test {common} {zt("test")} --shards {n}']),
        done=f"{chk} done-prep --work {q(work)} --side test {zt('test')}",
        note="test side: phase-1 prep.py on the NV layout (2,953 cohort, gen order, val CSV, shards, smoke list, eval "
             "twins of the NV eval configs: only val keys changed)"))
    J.append(Job(
        name=f"{GROUP}.prep_train", group=GROUP, deps=[TE.TABLE_JOB], retries=1,
        cmd="\n".join([env["train"], f'"$PY" "$NV/prep_nv.py" --side train {common} {zt("train")} --shards {n}']),
        done=f"{chk} done-prep --work {q(work)} --side train {zt('train')}",
        note="train side: 3,089 token / 3,036 sidecar volumes, shards, smoke list, NV train twins (only dirs / name)"))

    for side in ("test", "train"):
        W, D = N.wdir(work, side), N.ddir(derived, side)
        S, R = D / "smoke", W / "smoke"
        sd = f"--side {side}"
        J.append(Job(
            name=f"{GROUP}.smoke_tokens_{side}", group=GROUP, deps=[f"{GROUP}.prep_{side}"], gpu_gb=tok_gb, retries=1,
            cmd="\n".join([env[side],
                           f"rm -rf -- {q(S / 'tokens.prev')} {q(R / 'tokens.prev')}",
                           f"if [ -e {q(S / 'tokens')} ]; then mv -- {q(S / 'tokens')} {q(S / 'tokens.prev')}; fi",
                           f"if [ -e {q(R / 'tokens')} ]; then mv -- {q(R / 'tokens')} {q(R / 'tokens.prev')}; fi",
                           f'OMP_NUM_THREADS=8 "$PY" "$NV/extract_nv.py" {sd} {common} --smoke',
                           f'"$PY" "$NV/gate_nv.py" tokens {sd} -- {common} --smoke --workers 4']),
            done=(f"{chk} done-tokens {common} {sd} {zt(side)} --smoke && "
                  f"{chk} done-smoke --work {q(work)} {sd} --name smoke_tokens {zt(side)}"),
            note=f"{side}: smoke scans through the real NV extractor (corrected loader) + smoke z gate; gates the shard"))
        for i in range(n):
            run = f'OMP_NUM_THREADS=8 "$PY" "$NV/extract_nv.py" {sd} {common} --shard {i}/{n}'
            J.append(Job(
                name=f"{GROUP}.tok_{side}.s{i}", group=GROUP, deps=[f"{GROUP}.smoke_tokens_{side}"], gpu_gb=tok_gb,
                retries=2,
                cmd="\n".join([env[side], f"tok() {{ {run}; }}", "rc=0; tok || rc=$?",
                               'if [ "$rc" = 1 ]; then echo "[zfix3_nv] volumes failed: re-running them once"; rc=0; '
                               'tok || rc=$?; fi', 'exit "$rc"']),
                done=f"{chk} done-tokens {common} {sd} {zt(side)} --shard {i}/{n}",
                progress=f"{chk} progress-tokens {common} {sd} --shard {i}/{n}",
                note=f"{side}: NV tokens with the orientation fix, shard {i}/{n}"))
        J.append(Job(
            name=f"{GROUP}.gate_tokens_{side}", group=GROUP, deps=[f"{GROUP}.tok_{side}.*"], cpu_heavy=True, retries=1,
            cmd="\n".join([env[side], f'"$PY" "$NV/gate_nv.py" tokens {sd} -- {common} --workers 16']),
            done=f"{chk} done-gate --work {q(work)} {sd} --name tokens {zt(side)}",
            note=f"{side}: z gate on all NV tokens (input / token / probe per flip_z stratum, coverage, stored-token "
                 f"reproduction)"))
        sc_deps = ([f"{GROUP}.prep_test", ORIENT_GATE, seg_gate] if side == "test"
                   else [f"{GROUP}.prep_train", TE.VISTA_GATE, TE.SEG_GATE])
        run = f'OMP_NUM_THREADS=1 "$PY" "$NV/sidecars_nv.py" {sd} {common} --workers {workers}'
        J.append(Job(
            name=f"{GROUP}.sidecars_{side}", group=GROUP, deps=sc_deps, cpu_heavy=True, retries=1,
            cmd="\n".join([env[side], f"sc() {{ {run}; }}", "rc=0; sc || rc=$?",
                           'if [ "$rc" = 1 ]; then echo "[zfix3_nv] sidecars failed: re-running them once"; rc=0; '
                           'sc || rc=$?; fi', 'exit "$rc"']),
            done=f"{chk} done-sidecars {common} {sd} {zt(side)}",
            progress=f"{chk} progress-sidecars {common} {sd} --version v3",
            note=f"{side}: NV v2 + v3 sidecars from the corrected VISTA labels / lesion masks on the corrected CT frame"))
        J.append(Job(
            name=f"{GROUP}.gate_sidecars_{side}", group=GROUP,
            deps=[f"{GROUP}.tok_{side}.*", f"{GROUP}.sidecars_{side}",
                  P1_SIDECAR_V3 if side == "test" else P2_SIDECAR_V3], retries=1,
            cmd="\n".join([env[side], "rc=0",
                           f'"$PY" "$NV/gate_nv.py" sidecars {sd} -- {common} --version v2 || rc=1',
                           f'"$PY" "$NV/gate_nv.py" sidecars {sd} -- {common} --version v3 || rc=1', 'exit "$rc"']),
            done=(f"{chk} done-gate --work {q(work)} {sd} --name v2 {zt(side)} && "
                  f"{chk} done-gate --work {q(work)} {sd} --name v3 {zt(side)}"),
            note=f"{side}: organ z order / laterality / coverage + stored NV check_align (n=120); v3 + check_lesion vs "
                 f"the corrected COLIPRI v3 sidecars"))

    # ---- test-side smoke sidecars (one pass builds v2 + v3) and the generation smokes
    J.append(Job(
        name=f"{GROUP}.smoke_sidecars_test", group=GROUP,
        deps=[f"{GROUP}.prep_test", f"{GROUP}.smoke_tokens_test", ORIENT_GATE, seg_gate], retries=1,
        cmd="\n".join([env["test"],
                       *[f"rm -rf -- {q(N.sidecar_dir(derived, 'test', v, True))} {q(N.sc_rec_dir(work, 'test', v, True))}"
                         for v in ("v2", "v3")],
                       f'OMP_NUM_THREADS=1 "$PY" "$NV/sidecars_nv.py" --side test {common} --smoke --workers 3',
                       f'"$PY" "$NV/gate_nv.py" sidecars --side test -- {common} --version v2 --smoke',
                       f'"$PY" "$NV/gate_nv.py" sidecars --side test -- {common} --version v3 --smoke']),
        done=(f"{chk} done-sidecars {common} --side test {zt('test')} --smoke && "
              f"{chk} done-smoke --work {q(work)} --side test --name smoke_sidecars_v2 {zt('test')} && "
              f"{chk} done-smoke --work {q(work)} --side test --name smoke_sidecars_v3 {zt('test')}"),
        note="smoke scans: NV v2 + v3 sidecars + organ-order gate (lungs above liver, liver right of spleen)"))

    def gen_loop(runner, arm, smoke):
        s = " --smoke" if smoke else ""
        return "\n".join([
            "for bs in 32 8; do       # run_arm.sh gen(): batch 32, batch 8 only if infer.py fails at 32",
            f'  rc=0; OMP_NUM_THREADS=4 "$PY" "$NV/nvrun.py" {runner} --side test -- {common} --arm {arm} '
            f'--batch-size "$bs"{s} || rc=$?',
            '  [ "$rc" = 4 ] || exit "$rc"; echo "[zfix3_nv] infer.py failed at batch $bs"',
            "done", "exit 4"])

    def train_loop(arm, smoke):
        s = " --smoke" if smoke else ""
        return "\n".join([
            "for v in bs8 bs2; do      # run_arm.sh ft(): the config, then its _bs2 twin (same effective batch 24)",
            f'  rc=0; OMP_NUM_THREADS=4 "$PY" "$NV/nvrun.py" train_ft --side train -- {common} --arm {arm} '
            f'--variant "$v"{s} || rc=$?',
            '  [ "$rc" = 4 ] || exit "$rc"; echo "[zfix3_nv] fine-tune FAILED with $v"',
            "done", "exit 4"])

    for arm, A in N.ARMS.items():
        v = A["sidecar"]
        g_te = [f"{GROUP}.gate_tokens_test"] + ([f"{GROUP}.gate_sidecars_test"] if v else [])
        g_tr = [f"{GROUP}.gate_tokens_train"] + ([f"{GROUP}.gate_sidecars_train"] if v else [])
        J.append(Job(
            name=f"{GROUP}.smoke_{arm}", group=GROUP,
            deps=[f"{GROUP}.smoke_tokens_test"] + ([f"{GROUP}.smoke_sidecars_test"] if v else []), gpu_gb=gen_gb,
            retries=1, cmd="\n".join([env["test"], gen_loop("gen_noft", arm, True)]),
            done=f"{chk} done-gen {common} --arm {arm} --noft --smoke",
            note=f"{N.display(arm, False)}: smoke generation (smoke scans x one batch of 32; peak memory recorded)"))
        J.append(Job(
            name=f"{GROUP}.gen_{arm}_noft", group=GROUP, deps=[*g_te, f"{GROUP}.smoke_{arm}"], gpu_gb=gen_gb,
            retries=2, cmd="\n".join([env["test"], gen_loop("gen_noft", arm, False)]),
            done=f"{chk} done-gen {common} --arm {arm} --noft",
            progress=f"{chk} progress-gen {common} --arm {arm} --noft",
            note=f"{N.display(arm, False)}: infer.py with the NV CT-RATE checkpoint {A['ckpt']}, batch 32, greedy, 512"))
        J.append(Job(
            name=f"{GROUP}.merge_{arm}_noft", group=GROUP, deps=[f"{GROUP}.gen_{arm}_noft", ORIENT_GATE], retries=1,
            cmd="\n".join([env["test"], f'"$PY" "$NV/nvrun.py" merge --side test -- {common} --arm {arm} '
                                        f'--out {q(out_dir(arm, False))} {zt("test")}']),
            done=f"{chk} done-merge {common} --arm {arm} --noft --out {q(out_dir(arm, False))}",
            note=f"{N.stem(arm, False)}: reports.csv + rate_arm.csv (<= 14 missing)"))
        J.append(Job(
            name=f"{GROUP}.smoke_train_{arm}", group=GROUP,
            deps=[f"{GROUP}.prep_train", *g_tr, f"{GROUP}.smoke_{arm}"], gpu_gb=train_gb, retries=1,
            cmd="\n".join(["(", env["train"], train_loop(arm, True), ")", env["test"], gen_loop("gen_ft", arm, True)]),
            done=f"{chk} done-train {common} --arm {arm} --smoke && {chk} done-gen {common} --arm {arm} --ft --smoke",
            note=f"{N.display(arm, True)}: smoke FT ({N.SMOKE_SAMPLES} samples, 1 epoch, exact training-set check, "
                 f"peak memory) + smoke FT generation (batch 32)"))
        J.append(Job(
            name=f"{GROUP}.train_{arm}", group=GROUP, deps=[f"{GROUP}.smoke_train_{arm}"], gpu_gb=train_gb, retries=1,
            cmd="\n".join([env["train"], train_loop(arm, False)]),
            done=f"{chk} done-train {common} --arm {arm}",
            progress=f"{chk} progress-train {common} --arm {arm}",
            note=f"{N.display(arm, True)}: 12-epoch FT from {A['ckpt']} on train={N.STORED_N_TRAIN[arm]} (stored), "
                 f"~{N.STORED_HOURS[arm]:.1f} h on one H100"))
        J.append(Job(
            name=f"{GROUP}.gen_{arm}_ft", group=GROUP, deps=[f"{GROUP}.train_{arm}", *g_te], gpu_gb=gen_gb, retries=2,
            cmd="\n".join([env["test"], gen_loop("gen_ft", arm, False)]),
            done=f"{chk} done-gen {common} --arm {arm} --ft",
            progress=f"{chk} progress-gen {common} --arm {arm} --ft",
            note=f"{N.display(arm, True)}: FT eval on the 2,953 corrected test scans (run_arm.sh ftev), batch 32"))
        J.append(Job(
            name=f"{GROUP}.merge_{arm}_ft", group=GROUP, deps=[f"{GROUP}.gen_{arm}_ft", ORIENT_GATE, TE.VISTA_GATE],
            retries=1,
            cmd="\n".join([env["test"], f'"$PY" "$NV/nvrun.py" merge_ft --side test -- {common} --arm {arm} '
                                        f'--out {q(out_dir(arm, True))} {zt("test")}']),
            done=f"{chk} done-merge {common} --arm {arm} --ft --out {q(out_dir(arm, True))}",
            note=f"{N.stem(arm, True)}: reports.csv + rate_arm.csv + training provenance"))

    st = scoring_stems()
    J.append(Job(
        name=f"{GROUP}.compare", group=GROUP,
        deps=[f"scoring.ih_{s}.{x}" for s in st for x in ("labels", "ctfb")], cpu_heavy=True, retries=1,
        cmd="\n".join([env["test"], f'OMP_NUM_THREADS=1 "$PY" "$NV/compare_nv.py" --work {q(work)} --workers 64']),
        done=f"{chk} done-compare --work {q(work)}",
        note="NV - COLIPRI (zfix rows) per connector and FT setting: paired bootstrap (score_ih.paired) -> "
             "<work>/zfix3_nv/compare/compare.{json,md}"))
    return J
