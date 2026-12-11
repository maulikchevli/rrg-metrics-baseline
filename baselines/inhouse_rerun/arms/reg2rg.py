"""Reg2RG (official code @ 7d94b34, self-contained Trusure/Reg2RG checkpoint) in-house + two CT-RATE calibration runs.

Recipe (all three arms): infer.py's model side unchanged -- official RadGenomeDataset_Test item, DataCollator, strict
checkpoint load, Reg2RG.generate (Llama-2 generation_config sampling T 0.6 / top-p 0.9, top_k 30, max_new_tokens 500),
official region-prefix stripping -- with ONE recipe fix: setup_seed((20 + crc32(VolumeName)) % 2**32) per volume
(reg2rg/infer_inhouse.py). Our first CT-RATE run re-seeded every volume with the same seed (infer.py:387): 553 distinct
reports of 1,564 vs the authors' 1,492.

  reg2rg_vistamask         in-house 2,953: orientation-corrected image (orient.py) -> RadGenome grid (radgenome_preproc
                           equivalent, reg2rg/radgenome_preproc_inhouse.py, under cfg["derived"]) + 10 RadGenome region masks
                           mapped from the vista_zfix labels (reg2rg/region_masks.py; breast empty -> dropped as in the
                           official code; trachea only; 255 = background)
  reg2rg_pvseed            CT-RATE 1,564, RadGenome masks (= our earlier run's inputs) -> reproduction vs reg2rg_authors
  reg2rg_pvseed_vistamask  CT-RATE 1,564, VISTA-mapped masks on RadGenome's grid -> size of the SAT->VISTA mask swap

Jobs (group reg2rg)
  reg2rg.prep_ct_vista        CPU heavy  CT-RATE VISTA labels -> region masks on RadGenome's grid
  reg2rg.dice_ct              CPU        Dice vs RadGenome's SAT masks (all 1,564; paper number) + gate (lung >= .90,
                                         heart >= .75, bone >= .75 = no misalignment; planning value .95/.85/.85); a
                                         HARD gate for gen_ct_vista only
  reg2rg.prep_inhouse             CPU heavy  in-house grid images (cfg["derived"]/reg2rg_grid) + region masks
                                         (cfg["derived"]/reg2rg/inhouse_region_mask_vistazfix); after vista_zfix.*; summary
                                         copy (text) <work>/reg2rg/prep_inhouse_summary.json
  reg2rg.smoke                GPU 20 GB  2 CT-RATE volumes (RadGenome masks) -> <work>/reg2rg/smoke_ct; >= 20 words each
  reg2rg.gen_ct_radgenome.s*  GPU 20 GB  6 shards -> ctrate/reg2rg_pvseed
  reg2rg.merge_ct_radgenome   CPU        reports.csv (registry merge job)
  reg2rg.gate_ct              CPU        SOFT gate (verdict, nothing waits on it): >= 1,550 reports, >= 1,200 distinct,
                                         >= 99% prompts equal to the authors' logged prompts (identical inputs); also
                                         reports measurement emission vs the authors (653 reports with mm/cm). Writes
                                         <work>/reg2rg/gate_ct_radgenome.json (top-level passed + reasons) and exits 0 once
                                         a verdict exists (fails only if it cannot compute one): a failed verdict FLAGS the
                                         in-house row (reg2rg_vistamask) in the results, it does not block its generation
  reg2rg.gen_ct_vista.s*      GPU 20 GB  6 shards -> ctrate/reg2rg_pvseed_vistamask (after dice_ct)
  reg2rg.merge_ct_vista       CPU        reports.csv + diversity stats
  reg2rg.smoke_inhouse            GPU 20 GB  the pick.smoke_volumes() set (flip_z=1 L,P,I with a '-' name, flip_z=0 L,P,S, one
                                         odd header code): prepared inside the job into its own smoke grid/mask dirs
                                         (cfg["derived"]/reg2rg/smoke_inhouse; never the production ones, so it needs only
                                         vista_zfix + reg2rg.smoke, not prep_inhouse) -> reports <work>/reg2rg/smoke_inhouse; each
                                         volume >= 20 words, made under the current orientation table
  reg2rg.gen_inhouse.s*           GPU 20 GB  12 shards -> inhouse/reg2rg_vistamask (after smoke_inhouse and prep_inhouse; NOT gate_ct)
  reg2rg.merge_inhouse            CPU        reports.csv + rate_arm.csv (common.cohort --merge inhouse) + diversity stats

Data governance (in-house): grid images, region masks, the smoke's inputs and every in-house job's temp files live under
cfg["derived"] (restricted tree, 0770): in-house jobs export TMPDIR/TEMP/TMP=<derived>/reg2rg/tmp (umask 007) after
sourcing reg2rg/env.sh (which points them at _work/tmp/reg2rg); model / HF caches stay where env.sh puts them. Done and
progress checks keep the env.sh TMPDIR and fail quietly (exit 1) where the derived tree is unreadable (the sandbox).
Guards (reviewer): prep_inhouse also gates on label-vs-image agreement (VISTA liver voxels must be soft tissue in the grid
image for >= 95% of volumes; catches labels that do not belong to the current NIfTI). gen_inhouse shards fail (and --check
fails) if a skipped volume is not an accepted prep failure (e.g. orientation table changed after prep), and REFUSE to
resume (exit 3, parts/<tag>.stale.tsv) when reports under the out dir were generated under a different flip_z than the
current table -> move the out dir away / new stem.
Resources: 13.1 GiB allocated after load, 16-18 GB peak (CT-RATE logs) -> 20 GB per process, 3-4 per H100 NVL.
Host RAM ~28 GB per process while the fp32 Llama is built (first ~60 s). infer_inhouse.py serialises model builds per GPU
with a flock (_work/tmp/reg2rg/locks/model_load_gpu<CUDA_VISIBLE_DEVICES>.lock) among Reg2RG processes; the launcher
should still stagger starts >= 120 s per GPU against OTHER arms' free-memory checks. Loader workers
(--num-workers 2): CT-RATE rebuilds volumes on the fly (up to ~10 GB per worker); in-house reads precomputed grid files.
DataLoader worker sockets live under $TMPDIR (107-byte path limit) -> a short /tmp symlink per TMPDIR (r2r-<uid> for
CT-RATE, r2r-ih-<uid> for in-house, so concurrent runs never re-point each other's link).
~24.5 s/volume -> ~20 process-h in-house, ~11 process-h per CT-RATE run. prep_inhouse: ~16 workers x <= 8 GB RAM.
cfg extras (optional): reg2rg_inhouse_shards (12), reg2rg_ct_shards (6), reg2rg_gpu_gb (20), reg2rg_prep_workers (16).
"""
from __future__ import annotations

import shlex
import sys
from pathlib import Path

_EB = str(Path(__file__).resolve().parents[2])
if _EB not in sys.path:
    sys.path.insert(0, _EB)
from inhouse_rerun import registry  # noqa: E402
from inhouse_rerun.jobspec import Job  # noqa: E402
from inhouse_rerun.arms.vista_zfix import env_prefix  # noqa: E402

GROUP = "reg2rg"
N_INHOUSE, N_CT, GPU_GB, PREP_WORKERS = 12, 6, 20.0, 16
SMOKE_CHECK = ("import csv, glob, sys; csv.field_size_limit(10**9); "
               "r = [x['generated_report'] for p in glob.glob(sys.argv[1] + '/parts/*.csv') "
               "for x in csv.DictReader(open(p, encoding='utf-8'))]; "
               "print(len(r), 'smoke reports, words:', [len(x.split()) for x in r]); "
               "sys.exit(0 if len(r) >= 2 and all(len(x.split()) >= 20 for x in r) else 1)")


def jobs(cfg):
    q = lambda p: shlex.quote(str(p))  # noqa: E731
    eb, work = Path(cfg["eb"]), Path(cfg["work"]) / "reg2rg"
    n_inhouse = int(cfg.get("reg2rg_inhouse_shards", N_INHOUSE))
    n_ct = int(cfg.get("reg2rg_ct_shards", N_CT))
    gb = float(cfg.get("reg2rg_gpu_gb", GPU_GB))
    pw = int(cfg.get("reg2rg_prep_workers", PREP_WORKERS))
    data = eb / "_work" / "data" / "reg2rg"
    der = Path(cfg["derived"]) / "reg2rg"                       # in-house IMAGE data (masks, smoke inputs, temp files)
    ct_masks, inhouse_masks = data / "ctrate_region_mask_vista", der / "inhouse_region_mask_vistazfix"
    grid = Path(cfg["derived"]) / "reg2rg_grid"                 # in-house grid images (~100 GB)
    sm_grid, sm_masks = der / "smoke_inhouse" / "grid", der / "smoke_inhouse" / "masks"
    out_inhouse = registry.out_dir("reg2rg_vistamask")
    out_rg = registry.out_dir("reg2rg_pvseed@ct")
    out_vm = registry.out_dir("reg2rg_pvseed_vistamask@ct")
    for k in ("reg2rg_vistamask", "reg2rg_pvseed@ct", "reg2rg_pvseed_vistamask@ct"):
        assert registry.ARMS[k]["module"] == "reg2rg"
    m_inhouse = registry.ARMS["reg2rg_vistamask"]["merge_job"]           # reg2rg.merge_inhouse
    m_rg = registry.ARMS["reg2rg_pvseed@ct"]["merge_job"]            # reg2rg.merge_ct_radgenome
    m_vm = registry.ARMS["reg2rg_pvseed_vistamask@ct"]["merge_job"]  # reg2rg.merge_ct_vista

    py = "$PY"                                                       # set by reg2rg/env.sh (_work/envs/reg2rg)
    pre = (f"cd {q(eb)} && source reg2rg/env.sh && " + env_prefix(cfg)
           + "export PYTHONUTF8=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; ")          # as run.sh:83 (self-contained)
    # in-house jobs: temp files may hold image data -> restricted tree (env.sh:19 points TMPDIR at _work/tmp/reg2rg).
    # Only jobs get this prefix; done/progress checks keep `pre` (they write nothing, and must not mkdir in derived).
    tmp = der / "tmp"
    ih = pre + f"umask 007 && export TMPDIR={q(tmp)} TEMP={q(tmp)} TMP={q(tmp)} && mkdir -p {q(tmp)} || exit 1; "

    # DataLoader workers pass tensors over AF_UNIX sockets under $TMPDIR (107-byte limit) -> short symlink (run.sh:41-44).
    # Only (re)create it when it does not already point at $TMPDIR: re-pointing it while other Reg2RG processes use it
    # would open a window in which their worker-socket connects fail. One link name per TMPDIR (CT-RATE vs in-house).
    def gpu_env(prefix, link):
        return prefix + (f's="{link}"; if [ "$(readlink "$s" 2>/dev/null)" = "$TMPDIR" ] || '
                         '{ { [ -L "$s" ] || [ ! -e "$s" ]; } && ln -sfn "$TMPDIR" "$s" 2>/dev/null; }; '
                         'then export TMPDIR="$s"; fi; export PYTHONUNBUFFERED=1; ')
    gpu, gpu_ih = gpu_env(pre, "/tmp/r2r-$(id -u)"), gpu_env(ih, "/tmp/r2r-ih-$(id -u)")
    prep_ct = f"{py} reg2rg/prepare_inhouse.py --cohort ctrate --mask-dir {q(ct_masks)}"
    prep_inhouse = f"{py} reg2rg/prepare_inhouse.py --cohort inhouse --grid-dir {q(grid)} --mask-dir {q(inhouse_masks)}"
    dice = f"{py} reg2rg/prepare_inhouse.py --cohort ctrate --mask-dir {q(ct_masks)} --dice {q(work / 'dice_ctrate_vista.json')}"
    inf_rg = f"{py} -u reg2rg/infer_inhouse.py --cohort ctrate --masks radgenome"
    inf_vm = f"{py} -u reg2rg/infer_inhouse.py --cohort ctrate --masks vista --mask-dir {q(ct_masks)}"
    inf_inhouse = f"{py} -u reg2rg/infer_inhouse.py --cohort inhouse --masks vistazfix --grid-dir {q(grid)} --mask-dir {q(inhouse_masks)}"
    smoke_ct, smoke_inhouse = work / "smoke_ct", work / "smoke_inhouse"
    sm_vols = smoke_inhouse / "volumes.txt"
    inf_sm = (f"{py} -u reg2rg/infer_inhouse.py --cohort inhouse --masks vistazfix --grid-dir {q(sm_grid)} --mask-dir {q(sm_masks)} "
              f"--volumes-file {q(sm_vols)} --out-dir {q(smoke_inhouse)}")
    gate_json = work / "gate_ct_radgenome.json"
    gate = f"{py} reg2rg/calib_check.py --run {q(out_rg)} --out {q(gate_json)} --gate --soft"

    J = [
        Job(name="reg2rg.prep_ct_vista", group=GROUP, cpu_heavy=True, retries=1,
            cmd=pre + f"PREP_TORCH_THREADS=2 {prep_ct} --workers {pw}", done=pre + f"{prep_ct} --check",
            progress=pre + f"{prep_ct} --status", note="CT-RATE VISTA labels -> RadGenome-grid region masks"),
        Job(name="reg2rg.dice_ct", group=GROUP, deps=["reg2rg.prep_ct_vista"], retries=1,
            cmd=pre + f"{dice} --gate --workers 8", done=pre + f"{dice} --check",
            note="Dice VISTA-mapped vs RadGenome SAT masks (paper) + misalignment gate (gates gen_ct_vista only)"),
        Job(name="reg2rg.prep_inhouse", group=GROUP, deps=["vista_zfix.*"], cpu_heavy=True, retries=1,
            cmd=ih + f"PREP_TORCH_THREADS=2 {prep_inhouse} --workers {pw} --stats {q(work / 'prep_inhouse_summary.json')}",
            done=pre + f"{prep_inhouse} --check", progress=pre + f"{prep_inhouse} --status",
            note="in-house: corrected image -> RadGenome grid + VISTA-zfix region masks (both under derived)"),
        Job(name="reg2rg.smoke", group=GROUP, gpu_gb=gb, retries=1,
            cmd=gpu + f"rm -rf {q(smoke_ct)} && {inf_rg} --shard 0/{n_ct} --limit 2 --out-dir {q(smoke_ct)} && "
                      f"{py} -c {q(SMOKE_CHECK)} {q(smoke_ct)}",
            done=pre + f"{py} -c {q(SMOKE_CHECK)} {q(smoke_ct)}", note="model load + 2 CT-RATE generations"),
        Job(name=m_rg, group=GROUP, deps=["reg2rg.gen_ct_radgenome.*"], retries=1,
            cmd=pre + f"{py} common/ctrate.py --merge {q(out_rg)}",
            done=pre + f"{inf_rg} --out-dir {q(out_rg)} --check-merged"),
        Job(name="reg2rg.gate_ct", group=GROUP, deps=[m_rg], retries=1, cmd=pre + gate,
            done=pre + f"{py} reg2rg/calib_check.py --run {q(out_rg)} --out {q(gate_json)} --check --soft",
            note="soft CT-RATE reproduction gate: verdict flags the in-house row, blocks nothing"),
        Job(name=m_vm, group=GROUP, deps=["reg2rg.gen_ct_vista.*"], retries=1,
            cmd=pre + f"{py} common/ctrate.py --merge {q(out_vm)} && "
                      f"{py} reg2rg/calib_check.py --run {q(out_vm)} --out {q(work / 'stats_ct_vistamask.json')}",
            done=pre + f"{inf_vm} --out-dir {q(out_vm)} --check-merged"),
        # smoke set = pick.smoke_volumes(), prepared in the job into its own derived dirs (never the production ones)
        Job(name="reg2rg.smoke_inhouse", group=GROUP, deps=["vista_zfix.*", "reg2rg.smoke"], gpu_gb=gb, retries=1,
            cmd=gpu_ih + f"rm -rf {q(smoke_inhouse)} {q(der / 'smoke_inhouse')} && mkdir -p {q(smoke_inhouse)} && "
                         f"V=$({py} inhouse_rerun/pick.py --zfix {q(cfg['zfix'])}) && [ -n \"$V\" ] && "
                         f"printf '%s\\n' \"$V\" | tr ',' '\\n' > {q(sm_vols)} && "
                         f"PREP_TORCH_THREADS=4 {py} reg2rg/prepare_inhouse.py --cohort inhouse --grid-dir {q(sm_grid)} "
                         f"--mask-dir {q(sm_masks)} --volumes-file {q(sm_vols)} --workers 3 && "
                         f"{inf_sm} --num-workers 0 && {inf_sm} --smoke-check",
            done=pre + f"{inf_sm} --smoke-check", progress=pre + f"{inf_sm} --status",
            note="pick.smoke_volumes() set: prep + generation, >= 20 words each"),
        Job(name=m_inhouse, group=GROUP, deps=["reg2rg.gen_inhouse.*"], retries=1,
            cmd=ih + f"{py} -m common.cohort --merge inhouse {q(out_inhouse)} && "
                     f"{py} reg2rg/calib_check.py --run {q(out_inhouse)} --out {q(work / 'stats_inhouse.json')}",
            done=pre + f"{inf_inhouse} --out-dir {q(out_inhouse)} --check-merged"),
    ]
    for i in range(n_ct):
        sh = f"--shard {i}/{n_ct} --num-workers 2"
        J.append(Job(name=f"reg2rg.gen_ct_radgenome.s{i}", group=GROUP, deps=["reg2rg.smoke"], gpu_gb=gb, retries=1,
                     cmd=gpu + f"{inf_rg} {sh} --out-dir {q(out_rg)}",
                     done=pre + f"{inf_rg} {sh} --out-dir {q(out_rg)} --check",
                     progress=pre + f"{inf_rg} {sh} --out-dir {q(out_rg)} --status"))
        J.append(Job(name=f"reg2rg.gen_ct_vista.s{i}", group=GROUP, deps=["reg2rg.smoke", "reg2rg.dice_ct"], gpu_gb=gb,
                     retries=1, cmd=gpu + f"{inf_vm} {sh} --out-dir {q(out_vm)}",
                     done=pre + f"{inf_vm} {sh} --out-dir {q(out_vm)} --check",
                     progress=pre + f"{inf_vm} {sh} --out-dir {q(out_vm)} --status"))
    for i in range(n_inhouse):
        sh = f"--shard {i}/{n_inhouse} --num-workers 2"
        J.append(Job(name=f"reg2rg.gen_inhouse.s{i}", group=GROUP, deps=["reg2rg.smoke_inhouse", "reg2rg.prep_inhouse"], gpu_gb=gb,
                     retries=1, cmd=gpu_ih + f"{inf_inhouse} {sh} --out-dir {q(out_inhouse)}",
                     done=pre + f"{inf_inhouse} {sh} --out-dir {q(out_inhouse)} --check",
                     progress=pre + f"{inf_inhouse} {sh} --out-dir {q(out_inhouse)} --status"))
    return J
