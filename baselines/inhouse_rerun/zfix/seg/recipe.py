"""The stored recipe of the old in-house effusion / nodule masks, pinned (single source for runners, jobs and checks).

Producers of /workspace/data/inhouse/<acc>/ (test cohort, 2,953 scans; the inhouse_seg toolkit):
  * effusion  run_effusion_fast.py via scripts/run_effusion_fast.sh, chain stage D (logs/inhouse_seg/chain_20260924_232127.log,
              2026-09-24 23:56:51 -> 2026-09-25 00:15:39, 8 workers = 2 per GPU): --skip-existing --tile-step 0.5
              --sw-batch 8, defaults --pre-mm 1.5, model $MB/.totalseg/.../Dataset315_thoraxCT (TotalSegmentator
              thoraxCT nnU-Net, labels 2 pleural / 3 pericardial effusion), .venv_unified python, cwd $MB.
  * nodules   run_nodule_fast.py via scripts/run_nodule_fast.sh with the LUNA16 knobs of inhouse_seg/inhouse_seg_env.sh
              (/workspace/data/measurect_cache/.tmp/luna_nodules.out, 2026-09-25 07:51:44 -> 09:46:45, 8 workers = 2 per
              GPU): weights luna16_monai.ts, --norm scale01 --clip=-1024,300 --roi 512,512,192 --dets-per-img 300
              --sw-batch 1 --overlap 0.25 --seg-score 0.1 --mask-name lung_nodules.nii.gz --json-name
              luna_detections.json --skip-existing; defaults --score-thresh 0.02 --nms 0.22 --seg-hu -400 --seg-pad 2, no
              --amp. (The CT-RATE val luna_detections.json files record the same knobs; the JSON's "model" field says
              "DLCSD-mD" for every run, a hard-coded string in the runner, kept as is.)
Both runner files predate those runs (mtimes 2026-09-07 08:16 and 2026-09-09 10:01) and are pinned by sha256 below: a
changed file is refused (recipe drift), never silently run.
"""
from __future__ import annotations

MB = "/workspace/code/evaluation/measurement_benchmark"
VPY = "/workspace/code/evaluation/.venv_unified/bin/python"
ORIG = {"eff": f"{MB}/run_effusion_fast.py", "nod": f"{MB}/run_nodule_fast.py"}
ORIG_SHA256 = {"eff": "c82fdc47cb5badb8fe76d970faf0aafff178708abe84614fec25d8b6b3877a8f",
               "nod": "25fe3711608c55a9e417c9ec876204bfcb61aac3e6940172755ea4d09f10d470"}
EFF_MODEL = f"{MB}/.totalseg/nnunet/results/Dataset315_thoraxCT/nnUNetTrainer__nnUNetPlans__3d_fullres"
LUNA_WEIGHTS = "/workspace/data/measurect_cache/nodule_models/luna16_monai.ts"
SRC_MANIFEST = "/workspace/code/text_route/report_writer/data/cohorts/inhouse_seg_manifest.csv"
OLD_MASK_ROOT = "/workspace/data/inhouse"        # old masks (read only, smoke comparison on the host)
# environment of run_effusion_fast.sh / run_nodule_fast.sh (TMPDIR / MPLCONFIGDIR go to the restricted derived tree)
# PYTORCH_CUDA_ALLOC_CONF: inhouse_seg/inhouse_seg_env.sh (sourced by run_inhouse_seg_chain.sh, whose stage D made the effusions;
# the LUNA16 run used that file's NODULE_* knobs) exports expandable_segments:True; allocator only, no numeric effect.
RECIPE_ENV = {"TOTALSEG_HOME_DIR": f"{MB}/.totalseg", "HF_HOME": "/workspace/data/measurect_cache/.hf_cache",
              "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}

# argv after --manifest/--gpu/--shard (exactly what run_*_fast.sh passed; --skip-existing is added by the driver)
ARGS = {
    "eff": ["--tile-step", "0.5", "--sw-batch", "8"],
    "nod": ["--weights", LUNA_WEIGHTS, "--sw-batch", "1", "--overlap", "0.25", "--seg-score", "0.1",
            "--norm", "scale01", "--clip=-1024,300", "--roi", "512,512,192", "--dets-per-img", "300",
            "--mask-name", "lung_nodules.nii.gz", "--json-name", "luna_detections.json"],
}
# parsed argparse values every run must have (checked inside the runner, hook.ready); None = not checked
EXPECT = {
    "eff": dict(model_dir=EFF_MODEL, pre_mm=1.5, tile_step=0.5, sw_batch=8, gate_tol=0.999, no_prefetch=False,
                limit=None),
    "nod": dict(weights=LUNA_WEIGHTS, roi="512,512,192", sw_batch=1, overlap=0.25, score_thresh=0.02, norm="scale01",
                clip="-1024,300", nms=0.22, dets_per_img=300, seg_score=0.1, seg_hu=-400.0, seg_pad=2, amp=False,
                mask_name="lung_nodules.nii.gz", json_name="luna_detections.json", no_prefetch=False, limit=None),
}
# luna_detections.json recipe fields (every new JSON; on the host also compared with the old JSON of the smoke volumes)
JSON_KNOBS = {"spacing_resampled_xyz": [0.703125, 0.703125, 1.25], "clip_hu": [-1024.0, 300.0], "norm": "scale01",
              "seg_hu": -400.0, "seg_score": 0.1, "score_thresh_selector": 0.02, "nms_thresh": 0.22,
              "roi": [512, 512, 192], "model": "DLCSD-mD"}
EFF_PRE_MM = 1.5
EFF_LABELS = {"pleural_effusion.nii.gz": 2, "pericardial_effusion.nii.gz": 3}
