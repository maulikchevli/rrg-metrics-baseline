# zfix3_nv: the in-house NV-Reason-CT-encoder rows with the orientation fix

Job group `zfix3_nv`, arms module `../arms/zfix3_nv.py`, registry fragment `../registry_nv.py`. The six appendix rows of
the NV-encoder comparison (image route: CT-RATE-trained connector + Qwen3.5-2B LoRA on NV-Reason-CT Primus-M tokens
instead of COLIPRI's), re-run with the in-house z fix, mirroring phase 1 (`zfix/imaging`, test side, no-FT) and phase 2
(`zfix2/imaging`, train side, ft12 re-train).

| new stem | re-runs (runs/nvreason_ct_inhouse, 2026-11-06) | checkpoint / init (env.sh ARM_CKPT) | sidecar |
|---|---|---|---|
| `nv_global_noft_zfix` / `nv_global_ft_zfix` | `nv_global_noft` / `nv_global_ft12` | `perceiver_qwen3_5_2b_nvreason_ct_ddp4` | none |
| `nv_anat_noft_zfix` / `nv_anat_ft_zfix` | `nv_anat_noft` / `nv_anat_ft12` | `anatomical_medarc_selectmerge_qwen3_5_2b_nvreason_ct` | `anatomical_weights` (v2, 63) |
| `nv_lesion_noft_zfix` / `nv_lesion_ft_zfix` | `nv_lesion_noft` / `nv_lesion_ft12` | `anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion_nvreason_ct` | `anatomical_weights_v3` (v3, 64) |

## The orientation change, and only that

The stored rows read the in-house NIfTIs through `scripts/extract_nvreason_ct_embeddings.py` (the authors'
`ImageLoader3D`: LoadImaged -> Orientationd(LPS) -> Spacingd 2 mm -> pad -> lung chest crop -> transpose) and built the
mask weights with `scripts/extract_nvreason_ct_anatomical_weights.py` from the OLD VISTA labels and lesion masks. For the
2,449 L,P,I-header test scans (and their train counterparts) the header z is wrong, so the encoder saw them upside down
and the masks shared the same wrong frame (the stored `check_align.py` could not see it).

- **Corrected affine without NIfTI copies (`nvload.py`).** The authors' own `LoadImaged` instance gets its class
  swapped to a subclass that, after loading, sets the MetaTensor affine to `orient.fix_affine(affine, accnr)`
  (direction column 3 negated iff the table says flip_z=1; voxel data and origin unchanged; flip_z=0 bit-identical).
  MONAI reads `.nii.gz` with its NibabelReader (itk is not installed), so this is nibabel's RAS affine, the convention
  `orient.fix_affine` documents. Everything after it is the authors' code on the corrected geometry. Checked on a
  synthetic L,P,I-header copy of CT-RATE `valid_1000_a_1`: corrected input == the CT-RATE input bit for bit; the stored
  path gives the z-reversed input (r 0.998 flipped, 0.638 as is).
- **Tokens (`extract_nv.py`).** The ORIGINAL extractor `main()` (DataLoader workers, Primus-M under bf16 autocast,
  resume, `{"tokens": (13824, 864) bf16}`) with `load_nvreason_ct_loader` returning the corrected loader. Around it, as
  phase 1: provenance per volume (flip_z applied by the loader, S sign of the corrected axis 3, input bone z-profile
  signature, computed in the worker, written by the main process before the token is saved), stale guard, failure
  record, status rows (phase-1 `extract_tokens.Run / purge_stale / record`).
- **Sidecars (`sidecars_nv.py`).** The ORIGINAL weight builder's `_init_worker` / `_process_one` in spawned workers, both
  caches in one pass, every 25th scan verified against `ImageLoader3D.load_image`. Swapped: the CT through the
  corrected `LoadImaged` and `orient.load`; VISTA labels via `vista_labels.label_path` (checked against the corrected
  NIfTI header first); lesion masks from `zfix/seg/paths.LUNG_MASKS` (test: phase-1 `zfix_seg`; train: `zfix2_seg`), each
  checked to lie in the corrected world box (phase-1 `check_lesion_box`) or the volume fails.
- **Everything else is reused unchanged** by patching module objects in-process (`z3nv.py`): phase-1 `prep.py` (test
  side), `gate_tokens.py`, `gate_sidecars.py`, `gen_noft.py`, `merge.py`; phase-2 `train_ft.py`, `gen_ft.py`,
  `merge_ft.py`. The NV-specific parts of the recipe come from the stored run: configs (`runs/nvreason_ct_inhouse/
  configs/*_nvreason_ct*.yaml`, twinned with only the dir / name keys changed, asserted), checkpoints, this repo's
  `infer.py` / `train.py` (cwd = PYTHONPATH = repo, `scripts/env.sh` sourced, as `run_arm.sh`), decoding (greedy, 512,
  batch 32 -> 8), FT (bs8 -> `_bs2`), the stored gates `check_align.py` / `check_lesion.py` / `align_probe_nv.npz`.

Cohorts: test = the 2,953 manifest scans (as the COLIPRI zfix rows; the stored NV no-FT rows also had the 48 NPZ-converted
non-manifest rows of `inhouse_test_reports.csv`). Train tokens = the 3,089 train + dev report volumes (stored `scans=3089`),
the 53 report-only ones read from the stored `emb/inhouse_nvreason_ct/nifti_extra/train` (read only); train sidecars = the
3,036 in the train manifest (stored training counts 2,936 / 2,884 / 2,884, checked exactly by `train_ft.py`).

## Gates

- **Token z gate** (phase-1 `gate_tokens.py`, thresholds unchanged, NV geometry from `gate_nv.py`): NV tokens are the
  (S, P, L) grid of the transposed loader output (z = idx // 576, x = idx % 24 toward the patient's left). Input
  signature vs `templates/nv_ctrate_input_bone_zprofile.npy`, token z-profile vs `nv_ctrate_token_zprofile.npy`, organ
  probe = the stored `align_probe_nv.npz`. Stored-token reproduction: 40 flip_z=0 scans cosine >= 0.99 vs the stored NV
  tokens, 40 flip_z=1 scans match them reversed along S in >= 95%. Calibration on held-out CT-RATE NV data
  (`templates/meta.json`, `build_templates_nv.py`): input 297/300 upright (z-flipped 3/300), token 300/300 (0/300), probe
  lungs above liver 98.7% (1.3%), liver right of spleen 100%. Not calibrated on in-house NV tokens (sandbox).
- **Smokes:** `pick.smoke_volumes()` (test; train: pick over the sidecar cohort + one report-only volume) through the
  real extractor + smoke z gate before the shard; smoke sidecars + organ gate; smoke generation (one batch of 32) before
  each generation; 48-sample train smoke (bs8 -> bs2) + smoke FT generation before each training.
- **Sidecar gates** (phase-1 `gate_sidecars.py`): coverage vs ok tokens, lungs above liver >= 97% per stratum (gap <= 3
  points), liver right of spleen >= 95%, stored NV `check_align.py --n 120`; v3 also stored NV `check_lesion.py` against
  the corrected COLIPRI v3 sidecars of the same scans (`zfix_img` / `zfix2_img`).

## Jobs (W3 = `<work>/zfix3_nv/<side>`, D3 = `<derived>/zfix3_nv/<side>`)

| job | GPU GB | deps | est h |
|---|---|---|---|
| `prep_test` / `prep_train` | CPU | (zfix deps) / `zfix2_seg.table` | 0.02 |
| `smoke_tokens_<side>` | 12 | prep_<side> | 0.1 |
| `tok_<side>.s0` | 12 | smoke_tokens_<side> | 0.3 |
| `gate_tokens_<side>` | CPU heavy | tok_<side>.* | 0.15 |
| `sidecars_test` / `sidecars_train` | CPU heavy | prep + `vista_zfix.sanity`, `zfix_seg.sanity` / `zfix2_seg.vista_sanity`, `zfix2_seg.sanity` | 0.4 |
| `smoke_sidecars_test` | CPU | prep_test, smoke_tokens_test, `vista_zfix.sanity`, `zfix_seg.sanity` | 0.05 |
| `gate_sidecars_<side>` | CPU | tok_<side>.*, sidecars_<side>, `zfix_img.sidecar_v3` / `zfix2_img.sidecar_v3` | 0.15 |
| `smoke_<arm>` | 30 | smoke_tokens_test (+ smoke_sidecars_test) | 0.15 |
| `gen_<arm>_noft` | 30 | gate_tokens_test (+ gate_sidecars_test), smoke_<arm> | 0.55 |
| `merge_<arm>_noft` | CPU | gen_<arm>_noft, `vista_zfix.sanity` | 0.02 |
| `smoke_train_<arm>` | 80 | prep_train, gate_tokens_train (+ gate_sidecars_train), smoke_<arm> | 0.25 |
| `train_<arm>` | 80 | smoke_train_<arm> | 4.5 / 2.1 / 3.8 |
| `gen_<arm>_ft` | 30 | train_<arm>, gate_tokens_test (+ gate_sidecars_test) | 0.55 |
| `merge_<arm>_ft` | CPU | gen_<arm>_ft, `vista_zfix.sanity`, `zfix2_seg.vista_sanity` | 0.02 |
| `compare` | CPU heavy | `scoring.ih_<s>.labels` + `.ctfb` for the 6 NV and 6 COLIPRI zfix stems | 0.3 |

Scoring: `arms/scoring.py` makes `scoring.ih_<stem>.{stage,rate87,labels,ctfb,loc,paper}` (36 jobs) once the registry is
merged. `compare` (`compare_nv.py`) imports `runs/nvreason_ct_inhouse/score_ih.py` and calls its `paired()` unchanged on
the 12 arms (its PER dir re-pointed to `<work>/zfix3_nv/compare/per_study`): macro-F1, CRG, side / lobe / segment F1,
lobe F1 given detection, size P / R / F1, CT-FineBench, NV minus COLIPRI on the same bootstrap draws ->
`<work>/zfix3_nv/compare/compare.{json,md}`.

Done checks (`python3 z3nv.py ...`, stdlib, create nothing): prep.json shas + side; phase-1 token / sidecar / gate /
smoke checks on the NV layout (status + size/mtime + flip_z + table sha); phase-1 / phase-2 generation, training and
merge checks; compare.json input shas. A changed table makes everything downstream stale.

Wall clock (launcher packing, `tests/test_dag.py` simulation with phase 1 / 2 done): ~0.6 h to the gates, trainings
0.8-5.3 h (global is the critical path), FT generations until ~5.9 h; then the exclusive RATE-87 / CT-FineBench stages
of the 6 stems one at a time (~5.1 h; the launcher starts none while any GPU job runs), compare at ~11.3 h. GPU
process-hours ~15.7 (training 10.4, generation 3.3, smokes 1.4, tokens 0.6).

## Tests

```bash
cd baselines/inhouse_rerun/zfix3/nv
PYTHONDONTWRITEBYTECODE=1 python3 tests/test_dag.py                      # self-check incl. run.sh-equivalent dry, ~6 min
HF_HOME=/workspace/data/hf_cache HF_HUB_OFFLINE=1 PYTHONPATH=$REPO PYTHONDONTWRITEBYTECODE=1 \
  $REPO/.venv/bin/python tests/test_e2e_synthetic.py                      # CPU e2e on synthetic CT-RATE copies, ~6 min
```

Both pass (2026-11-24). Not exercised in the sandbox: a multi-worker DataLoader (even a trivial one hangs there on IPC),
so the e2e test runs the extractor with `--num-workers 0` (the patched collate and the provenance writer then run in one
process; on the host the collate runs in the 16 forked workers, the provenance in the main process); GPU, generation and
training (phase-1 / phase-2 runners, unchanged); `compare_nv.py` beyond its import (it reads report text). The e2e
test sets `Z3NV_LESION_MIN_COUNT=1` (check_lesion's 20-scans-per-slot default needs a real cohort); jobs never set it.

## Integration (lead)

1. `ln -s ../zfix3/arms/zfix3_nv.py baselines/inhouse_rerun/arms/zfix3_nv.py`
2. `orchestrate.py`: add `"zfix3_nv"` to `INHOUSE_GROUPS`.
3. `registry.py`: `ARMS.update(...)` with `zfix3/registry_nv.ARMS` (or paste the six `ZFIX3_NV` tuples into `_ZFIX`).
4. Start: `bash run.sh start only zfix3_nv 'scoring.ih_nv_*'` (`only zfix3_nv` alone pulls in the labels / ctfb
   scoring stages through `compare`, but not `.loc` / `.paper` of the new stems).
