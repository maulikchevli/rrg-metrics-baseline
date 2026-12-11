"""AdaRAG-CT (8B) jobs for the in-house-missing launcher (see jobspec.py). Runner code: baselines/adaragct_8b/.

DAG (group "adaragct"):
  env (net) -- download (net) --+-- smoke (GPU): official generator on the authors' released CT-RATE embeddings vs
                                |               their released predictions -> gates every generation job
                                +-- calib.s0-3 (GPU): every feature variant on 100 CT-RATE val volumes
                                      -- calib_select (CPU): score vs released embeddings, choose the recipe
                                         +-- feat_ct.s0-7 -- index_ct -- gen_ct.s0-7 -- merge_ct
                                         |      CT-RATE 1,564 with our features = stem adaragct_8b_ours (fidelity check)
                                         +-- gate (CPU): abort the in-house branch unless the recipe reproduces the
                                               released embeddings (calibrate.py docstring) --+
  vista_zfix.* (Reg2RG builder: VISTA re-run on orientation-corrected in-house scans) -------+-- feat_inhouse.s0-11
                                               -- index_inhouse -- gen_inhouse.s0-11 -- merge_inhouse  (stem adaragct_8b)
  calib_select + vista_zfix.sanity -- smoke_inhouse (GPU): the pick.smoke_volumes() set (flip_z=1 L,P,I with a '-' name,
        flip_z=0 L,P,S, one odd header code) through in-house feature extraction (prod, selected recipe), index and
        generation into smoke dirs (adaragct_8b/smoke_inhouse.py); non-empty English reports without [RAG]/special tokens and
        a feature NPZ per volume -> gates every feat_inhouse shard. Deliberately not after the gate, so it runs as early
        as its inputs allow.
Outputs: registry out dirs (reports.csv; in-house also rate_arm.csv).
Data governance: in-house feature NPZs and the in-house index (embeddings + Stage-1 retrieval, computed from in-house
voxels) live under cfg["derived"]/adaragct_8b/{inhouse,smoke_inhouse}/{feat,index} (restricted tree, 0770); every in-house job
exports TMPDIR/TEMP/TMP=cfg["derived"]/adaragct_8b/tmp (umask 007) after sourcing env.sh (which points them at _work;
model / HF caches stay there). Text outputs stay in runs/external_baselines/inhouse_rerun/adaragct/: calibration,
CT-RATE features + index, coverage.json/.tsv of both cohorts (<work>/adaragct/<tag>/index/), smoke reports + verdict
(<work>/adaragct/smoke_inhouse/smoke_inhouse.json). In-house done/progress checks read derived and exit 1 quietly where it is
unreadable (the sandbox).
"""
from __future__ import annotations

import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inhouse_rerun.jobspec import Job  # noqa: E402
from inhouse_rerun import registry  # noqa: E402

N_CALIB, CALIB_SHARDS = 100, 4
FEAT_CT, FEAT_INHOUSE = 8, 12
GEN_CT, GEN_INHOUSE = 8, 12
GB_FEAT, GB_GEN = 20.0, 26.0
SMOKE_N = 48


def jobs(cfg: dict) -> list[Job]:
    q = shlex.quote
    eb = Path(cfg["eb"])
    arm = eb / "adaragct_8b"
    W = Path(cfg["work"]) / "adaragct"
    D = Path(cfg["derived"]) / "adaragct_8b"           # in-house image-derived data (features, index, temp files)
    out_inhouse = registry.out_dir("adaragct_8b")
    out_ct = registry.out_dir("adaragct_8b_ours@ct")
    st_ct = registry.stem("adaragct_8b_ours@ct")
    bundle = eb / "_work/hf_adaragct"
    sel = W / "calib" / "selection.json"
    env = f"source {q(str(arm / 'env.sh'))} && cd {q(str(arm))} && mkdir -p {q(str(W))} &&"
    tmp = q(str(D / "tmp"))                        # in-house jobs only (env.sh points TMPDIR at _work/tmp/adaragct_8b)
    env_ih = (f"source {q(str(arm / 'env.sh'))} && umask 007 && export TMPDIR={tmp} TEMP={tmp} TMP={tmp} && "
              f"mkdir -p {tmp} && cd {q(str(arm))} && mkdir -p {q(str(W))} &&")
    st = f"python3 {q(str(arm / 'status.py'))}"
    try:   # the VISTA label index / orientation table exports every vista_zfix consumer uses
        from inhouse_rerun.arms import vista_zfix
        zfix = vista_zfix.env_prefix(cfg)
    except Exception:  # noqa: BLE001
        zfix = f"export INHOUSE_ZFIX_TABLE={q(str(cfg['zfix']))} VISTA_ZFIX_INDEX={q(str(Path(cfg['work']) / 'vista_zfix/index.tsv'))}; "
    J = []

    def add(name, cmd, **kw):
        J.append(Job(name=f"adaragct.{name}", cmd=cmd, group="adaragct", **kw))

    add("env", f"bash {q(str(arm / 'build_env.sh'))}", net=True, done=f"bash {q(str(arm / 'build_env.sh'))} --check",
        note="uv venv _work/envs/adaragct_8b from requirements.lock.txt (already built 2026-11-22)")
    add("download", f"python3 {q(str(arm / 'download.py'))}", net=True, retries=3,
        done=f"test -f {q(str(bundle / '.download_ok'))} && python3 {q(str(arm / 'download.py'))} --check >/dev/null",
        progress=f"python3 {q(str(arm / 'download.py'))} --progress",
        note="HF LiangRenjie/AdaRAG-CT@b6a67a1 8B track (23.5 GB) + ViSD-Boost LFS ckpts (2.1 GB), hash-checked")
    base = ["adaragct.env", "adaragct.download"]

    sm = W / "smoke"
    add("smoke", f"{env} \"$PY\" -u infer.py --cohort ctrate --released --smoke {SMOKE_N} --out-dir {q(str(sm))} "
                 f"--arm adaragct_smoke && \"$PY\" smoke_check.py --run-dir {q(str(sm))} "
                 f"--released {q(str(bundle / 'results/adaragct_8b/infer_step_2000.jsonl'))} --out {q(str(sm / 'smoke.json'))}",
        deps=base, gpu_gb=GB_GEN,
        done=f"python3 -c \"import json,sys; sys.exit(0 if json.load(open('{sm / 'smoke.json'}'))['passed'] else 1)\" 2>/dev/null",
        progress=f"{st} rows {q(str(sm))} {SMOKE_N}",
        note="env/decoding check on the authors' own embeddings vs their released predictions (tolerance rule)")

    cf = W / "calib" / "feat"
    for i in range(CALIB_SHARDS):
        mark = cf / f".done_s{i}"
        add(f"calib.s{i}", f"{env} \"$PY\" -u extract_features.py --cohort ctrate --mode calib --calib-n {N_CALIB} "
                           f"--shard {i}/{CALIB_SHARDS} --out-dir {q(str(cf))} && touch {q(str(mark))}",
            deps=base, gpu_gb=GB_FEAT, done=f"test -f {q(str(mark))}",
            progress=f"{st} calib {q(str(cf))} {N_CALIB}",
            note="all organ x whole-CT feature variants on the CT-RATE calibration subset")
    add("calib_select", f"{env} \"$PY\" -u calibrate.py --calib-dir {q(str(cf))} --out-dir {q(str(W / 'calib'))}",
        deps=[f"adaragct.calib.s{i}" for i in range(CALIB_SHARDS)], cpu_heavy=True, done=f"test -f {q(str(sel))}",
        note="score variants vs released embeddings; writes selection.json (+ report, variants.tsv)")
    add("gate", f"{env} \"$PY\" calibrate.py --gate {q(str(sel))}", deps=["adaragct.calib_select"],
        done=f"python3 -c \"import json,sys; sys.exit(0 if json.load(open('{sel}'))['inhouse_gate']['passed'] else 1)\" 2>/dev/null",
        retries=0, note="ABORTS the in-house AdaRAG branch if our features do not reproduce the released ones")

    # in-house smoke: the shared smoke set through extraction -> index -> generation, before any feat_inhouse shard
    smd, smx = W / "smoke_inhouse", D / "smoke_inhouse"
    smk = f"--selection {q(str(sel))} --zfix {q(str(cfg['zfix']))} --out-dir {q(str(smd))}"
    add("smoke_inhouse", f"{zfix}{env_ih} \"$PY\" -u smoke_inhouse.py {smk} --feat-dir {q(str(smx / 'feat'))} "
                     f"--index-dir {q(str(smx / 'index'))}",
        deps=base + ["adaragct.calib_select", "vista_zfix.sanity"], gpu_gb=max(GB_FEAT, GB_GEN),
        done=f"python3 {q(str(arm / 'smoke_inhouse.py'))} --check {smk}",
        progress=f"{st} rows {q(str(smd))} 3",
        note="pick.smoke_volumes() in-house set: prod features + index + generation; English, no special tokens")

    # done checks read completion markers (adaragct_8b/markers.py): a job writes its marker only when it exits 0 under its
    # own tolerance (a few unreadable volumes), tied to its inputs (recipe digest / feature count / index stamp)
    def branch(tag, cohort, nfeat, ngen, out, stem, extra_deps, pre="", zfix_table=None, inhouse=False):
        root = D if inhouse else W                 # features + index: in-house -> restricted tree, CT-RATE -> runs/
        fd, ix, stats = root / tag / "feat", root / tag / "index", W / tag / "index"
        envp = f"{pre}{env_ih if inhouse else env}"   # exports first, so a failing `source`/`cd` stops the && chain
        zf = f" --zfix {q(str(zfix_table))}" if zfix_table else ""   # in-house: features of the current zfix.tsv
        for i in range(nfeat):
            add(f"feat_{tag}.s{i}", f"{envp} \"$PY\" -u extract_features.py --cohort {cohort} --mode prod "
                                    f"--selection {q(str(sel))} --shard {i}/{nfeat} --out-dir {q(str(fd))}",
                deps=["adaragct.calib_select"] + base + extra_deps, gpu_gb=GB_FEAT,
                done=f"{st} feat {cohort} {q(str(fd))} {i}/{nfeat} --selection {q(str(sel))}{zf} --done >/dev/null",
                progress=f"{st} feat {cohort} {q(str(fd))} {i}/{nfeat}",
                note=f"{cohort} organ + CT-CLIP features with the selected recipe")
        add(f"index_{tag}", f"{envp} \"$PY\" -u build_index.py --cohort {cohort} --features {q(str(fd))} --out {q(str(ix))} "
                            f"--stats-dir {q(str(stats))} --selection {q(str(sel))}",
            deps=[f"adaragct.feat_{tag}.s{i}" for i in range(nfeat)], cpu_heavy=True,
            done=f"{st} index {cohort} {q(str(ix))} {q(str(fd))} --selection {q(str(sel))} --done >/dev/null",
            note="authors-format NPZs, Stage-1 img2img top-20 vs released train embeddings, coverage stats")
        for j in range(ngen):
            add(f"gen_{tag}.s{j}", f"{envp} \"$PY\" -u infer.py --cohort {cohort} --index-dir {q(str(ix))} "
                                   f"--selection {q(str(sel))} --shard {j}/{ngen} --out-dir {q(str(out))} --arm {stem}",
                deps=[f"adaragct.index_{tag}", "adaragct.smoke"], gpu_gb=GB_GEN,
                done=f"{st} gen {cohort} {q(str(out))} {j}/{ngen} --index {q(str(ix))} --done >/dev/null",
                progress=f"{st} gen {cohort} {q(str(out))} {j}/{ngen}", note=f"{stem} generation")

    branch("ct", "ctrate", FEAT_CT, GEN_CT, out_ct, st_ct, [])
    add("merge_ct", f"cd {q(str(eb))} && python3 common/ctrate.py --merge {q(str(out_ct))} && "
                    f"python3 {q(str(arm / 'merge_check.py'))} ctrate {q(str(out_ct))}",
        deps=[f"adaragct.gen_ct.s{j}" for j in range(GEN_CT)],
        done=f"python3 {q(str(arm / 'merge_check.py'))} ctrate {q(str(out_ct))} --quiet",
        note="reports.csv (VolumeName,generated_report) for adaragct_8b_ours")

    branch("inhouse", "inhouse", FEAT_INHOUSE, GEN_INHOUSE, out_inhouse, "adaragct_8b", ["adaragct.gate", "vista_zfix.*", "adaragct.smoke_inhouse"],
           pre=zfix, zfix_table=cfg["zfix"], inhouse=True)
    add("merge_inhouse", f"umask 007 && export TMPDIR={tmp} TEMP={tmp} TMP={tmp} && mkdir -p {tmp} && cd {q(str(eb))} && "
                     f"python3 -m common.cohort --merge inhouse {q(str(out_inhouse))} && "
                     f"python3 {q(str(arm / 'merge_check.py'))} inhouse {q(str(out_inhouse))}",
        deps=[f"adaragct.gen_inhouse.s{j}" for j in range(GEN_INHOUSE)],
        done=f"python3 {q(str(arm / 'merge_check.py'))} inhouse {q(str(out_inhouse))} --quiet",
        note="reports.csv + rate_arm.csv (accnr,generated_report) for adaragct_8b; copy to rate_de is the scoring stage's")
    return J
