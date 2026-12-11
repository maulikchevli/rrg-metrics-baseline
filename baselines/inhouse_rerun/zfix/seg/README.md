# zfix_seg: effusion + nodule masks on orientation-corrected in-house scans

Phase 1, test cohort only (2,953 scans of `inhouse_seg_manifest.csv`). This component re-makes the TotalSegmentator
pleural + pericardial effusion masks and the LUNA16 nodule masks + detections for **all 2,953** scans, on
orientation-corrected input.

The stored masks in `/workspace/data/inhouse/<acc>/` came from runners that reorient by the NIfTI
header. That header is wrong in z for the 2,449 `flip_z=1` scans (`orientation/zfix.tsv`, confirmed against DICOM), so
those scans went into both models upside down. The same is true of the masks' world placement.

VISTA is not re-run here: `vista_labels.py` already covers all 2,953. No training-cohort work is done here.

## What runs

| job | kind | what |
|---|---|---|
| `zfix_seg.plan` | CPU | `<work>/zfix_seg/manifest.csv`: the 2,953 rows of `inhouse_seg_manifest.csv`, with `mask_dir` set to `paths.lung_mask_dir(acc)`. Also writes the patched runner sources and diffs (`<work>/zfix_seg/patched/{eff,nod}.{py,diff}`) for review. Pinned to the sha256 of the orientation table and of the runners. |
| `zfix_seg.smoke_eff`, `zfix_seg.smoke_nod` | GPU | The volumes of `pick.smoke_volumes()` through the runner, into `<derived>/zfix_seg/smoke/<kind>/`. This is the gate for that runner's shards (see Gates). |
| `zfix_seg.eff.s0`..`s1` | GPU 16 GiB | Effusion shard i/2: `rows[i::2]` of the manifest, the runner's own partition. About 1,477 volumes, about 1.3 h. |
| `zfix_seg.nod.s0`..`s9` | GPU 24 GiB | LUNA16 shard i/10. About 295 volumes, about 1.5 h. |
| `zfix_seg.sanity` | CPU (cpu_heavy) | The gate the imaging (lesion) and symbolic components depend on. Deps: every shard plus `vista_zfix.sanity`. |

All 16 jobs come from `zfix/arms/zfix_seg.py`. There is no report row or stem here, so `zfix/registry_seg.py` has an
empty `ARMS` dict. Its `PRODUCTS` dict names the gate job and the interface.

## Recipe, and the single change

`recipe.py` pins the stored recipe:
- **Effusion.** `run_effusion_fast.py` as `scripts/run_effusion_fast.sh` ran it in chain stage D
  (`logs/inhouse_seg/chain_20260924_232127.log`): `--tile-step 0.5 --sw-batch 8 --skip-existing`, with the defaults
  `--pre-mm 1.5` and the Dataset315 thoraxCT model.
- **Nodules.** `run_nodule_fast.py` with the LUNA16 knobs of `inhouse_seg/inhouse_seg_env.sh`
  (`/workspace/data/measurect_cache/.tmp/luna_nodules.out`, 2026-09-25): weights `luna16_monai.ts`, `--norm scale01`,
  `--clip=-1024,300`, `--roi 512,512,192`, `--dets-per-img 300`, `--sw-batch 1`, `--overlap 0.25`, `--seg-score 0.1`,
  mask/json names `lung_nodules.nii.gz` / `luna_detections.json`, plus the runner's defaults (`--score-thresh 0.02`,
  `--nms 0.22`, `--seg-hu -400`, `--seg-pad 2`, no `--amp`).
- **Shared.** Same interpreter (`.venv_unified`), same cwd (`$MB`), same `TOTALSEG_HOME_DIR` / `HF_HOME`, and
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` as exported by `inhouse_seg/inhouse_seg_env.sh` (allocator only, no
  numeric effect). The CT-RATE val `luna_detections.json` files record the same knobs.

**Wrap, never copy.** `patchrun.py` reads the original runner files and refuses them unless their sha256 matches the
pin. Both files predate the stored runs (mtimes 2026-09-07 and 2026-09-09). It inserts these lines, asserting that each
anchor occurs exactly once, and execs the result with `__file__` set to the original path, so `HERE`, `DEF_MODEL` and
`sys.path` resolve as in the stored runs:

```diff
         else:
             img = nib.load(nifti)
+        img = _ZFIX.fix_image(img, nifti)   # [zfix] corrected affine (inhouse_rerun/orient.py), then the runner's own reorientation
         oaff = img.affine                                           # (nodules: reo = img.as_reoriented(...))
         reo = img.as_reoriented(io_orientation(oaff))
         data = reo.get_fdata(dtype=np.float32).transpose((2, 1, 0))[None]
+        _ZFIX.observe(nifti, img, reo, data[0], "zyx")   # [zfix] provenance + model-input signature
 ...
+    _ZFIX.ready(locals())   # [zfix] recipe guard + run record
     rows = list(csv.DictReader(open(a.manifest)))
```

What the three calls do (`hook.py`):
- **`fix_image`** is `orient.load` for an image already in memory, which matters because the ISA-L branch builds it
  from bytes. For `flip_z=1` it negates the third direction column; voxel data and sform/qform codes are handled as in
  `orient.load`. It covers both read branches. A volume outside `zfix.tsv` raises, and the runner records that volume
  as failed.
- **`observe`** only records: a provenance row per volume. It changes nothing.
- **`ready`** refuses any argument that differs from `recipe.EXPECT`.

That makes the orientation fix the only change to the computation. The full diff is printed by
`python3 patchrun.py diff eff|nod`.

## Outputs (the old tree's contract, corrected world frame)

`paths.lung_mask_dir(acc)` = `<derived>/zfix_seg/lung_masks/<acc>/`, with the same file names as the old tree
(`paths.LUNG_MASK_FILES`):

| file | content |
|---|---|
| `pleural_effusion.nii.gz`, `pericardial_effusion.nii.gz` | uint8 0/1. On the 1.5 mm grid of `rescale_affine(reo affine, ...)`, put back into the image's own axis order by nnU-Net `NibabelIOWithReorient.write_seg`. |
| `lung_nodules.nii.gz` | uint8 labels: label i = the detection whose `seg_label` is i. Native voxel size, on the RAS-reoriented grid of the image. |
| `luna_detections.json` | The runner's record: boxes in that RAS voxel frame, scores, `seg_label`, knobs, and `reoriented_affine`. `"model": "DLCSD-mD"` is a hard-coded string in the runner and is kept. |

**The image is the CORRECTED image.** For `flip_z=0` scans nothing changes: same grids and affines as the old masks.
For `flip_z=1` scans:
- shapes are the same as the old masks;
- the affines are the corrected ones;
- the voxel content is new, because the models now see the scan the right way up.

`grids.py` gives the expected grid of every file from the NIfTI header alone. It is checked against the real writers in
the tests: the corrected formula for new masks, the raw-header formula for old ones.

**Consumers:** combine these masks only with images loaded through `orient.load`, as for the VISTA zfix labels.
`orient.fix_affine` keeps the world position of slice 0, so a CT read by its raw header would sit mirrored against the
masks. This includes the per-volume `ref` grid in `rebuild_records.py`-style loaders.

Text outputs go to `<work>/zfix_seg/` (`runs/external_baselines/inhouse_rerun/zfix_seg/`):
- `manifest.csv` and `.meta.json`;
- `patched/`;
- `<kind>/shard_<i>of<n>.json`;
- `<kind>/parts/<i>of<n>.failed.tsv`;
- `<kind>/prov/*.tsv`: flip_z, header / corrected / model-input axis codes and shapes;
- `<kind>/runs/*` (run records with the GPU peak, failures);
- `smoke/<kind>.json`, `sanity.{json,tsv}`, `missing.tsv`.

In-house image data goes only under `<derived>/zfix_seg/`: the masks, smoke masks and `tmp/`. Jobs export
`TMPDIR/TEMP/TMP=<derived>/zfix_seg/tmp` (and `MPLCONFIGDIR` under it) with `umask 007`.

## Gates

**Smoke** (`seg_zfix.py smoke --kind eff|nod`, record `<work>/zfix_seg/smoke/<kind>.json`). For every
`pick.smoke_volumes()` volume, all of these are hard checks:
1. outputs valid on the corrected grid (`grids.validate`: grid, dtype, values, JSON knobs);
2. recorded `flip_z` equals the table;
3. the model input is RAS;
4. for `flip_z=1`, header z differs from corrected z;
5. **anatomical signature of the model input**: the volume's VISTA label (`vista_labels.load_checked` against the
   corrected image) goes through the runner's own reorientation and transpose. Liver must lie below lungs and trachea
   along the model's superior axis (`sig_upright`; lobe order recorded);
6. against the OLD masks, which are readable on the host:
   - the old grid equals the raw-header formula, which confirms we understand the stored grid;
   - the shape is unchanged;
   - the `flip_z=0` volume reproduces its old masks (Dice ≥ 0.90 effusion, ≥ 0.70 nodules, nodule count within
     max(3, 20%));
   - the old and new LUNA16 JSON knobs are equal.

   This is an end-to-end recipe-fidelity check on real data.

The record also holds `torch.cuda.max_memory_reserved`. Done means the record passed under the current table, the
current pins and the current pick.

**Sanity** (`zfix_seg.sanity`, record `<work>/zfix_seg/sanity.json`). Per volume (`sanity_metrics.py`), every lesion
voxel is mapped through its own affine into the VISTA label grid, in world coordinates. Three hard checks:
- **coverage:** at most max(1, 0.5%) = 14 of 2,953 missing, and only as recorded failures (listed in `missing.tsv`
  with reasons);
- every present output passes the header-grid check and has 0/1 values;
- **per `flip_z` group**, each criterion applied when the group has ≥ 20 volumes with that lesion. These thresholds
  come from `calibration_ctrate.json`: `seg_zfix.py calibrate` on 300 public CT-RATE val scans with the same LUNA16
  runner and knobs, TS Dataset315 effusions and VISTA labels.

| statistic | CT-RATE value | z-mirrored control | bootstrap (n=500) | gate per group | max gap flip_z=1 vs 0 |
|---|---|---|---|---|---|
| nodule voxels inside VISTA lungs (+~3 mm), pooled | 0.769 | 0.463 | 0.739-0.797 | ≥ 0.60, ≥ control + 0.10 | 0.10 |
| pleural effusion within ~9 mm of the lungs, median (≥ 10 mL) | 0.787 | 0.636 | 0.701-0.835 | ≥ 0.60, ≥ control + 0.05 | 0.15 |
| pleural effusion height in the lung z-extent (0 = base), median | 0.221 | (~0.78 upside down) | 0.161-0.304 | ≤ 0.45 | 0.20 |
| pericardial effusion within ~9 mm of the heart, median (≥ 5 mL) | 0.844 | 0.490 | 0.730-0.883 | ≥ 0.65, ≥ control + 0.15 | 0.15 |

For orientation only: the audit's token-level numbers for the OLD masks were nodule in-lung 0.645 (L,P,I) vs 0.748
(L,P,S). The sidecar metric there was z-flipped 0.476 / 0.480. That is a different metric from this one, though
CT-RATE's 0.769 / 0.463 lands close to the old L,P,S pair.

`sanity.json` also reports:
- the same statistics by (header code, flip_z);
- liver below lungs per group;
- per-criterion value, threshold and margin (the `vista_zfix.sanity` format).

The job log ends with a one-line verdict. Done means the gate passed under the current table and manifest, and no shard
record changed since it ran.

**Shard done** means:
- the shard record says ok under the current table, manifest and runner pins;
- every shard volume has all its files, unchanged since the record (mtime), or is a recorded failure, at most
  max(1, 1%) of the shard.

The shard job, in order:
1. removes partial or stale outputs (header grid wrong, a file missing, JSON unreadable) and this kind's own runner
   temp files. Effusion and nodule shards write into the same `lung_mask_dir(acc)`, so a shard never touches the other
   kind's files or temp files;
2. runs the runner with `--skip-existing`;
3. fully validates what the runner wrote and removes it if invalid;
4. re-runs once right away for failed volumes;
5. records failures with `shard_failures.py` (2 attempts; CUDA OOM never counts).

A runner exit ≠ 0 (model load, CUDA, the runners' vol-1 gates, the recipe guard, a pin mismatch) is an infrastructure
failure: no failure record is written and the launcher retries.

Note: the per-shard allowances add up to more than the sanity gate accepts. Nodules allow 10 × 2 = 20 and effusion
2 × 14 = 28, against 14 for the gate. If that happens, every shard finishes, sanity fails and lists the volumes.

## Memory and time

The GPU peaks of these runners were never logged. Evidence used:
- **Sept 2026 runs.** The stored runs on this cohort used 8 workers at 2 per 93 GiB H100 without OOM, so each process
  needed ≤ ~46 GiB.
- **CPU-measured peaks** (`tests/measure_mem_cpu.py`, real networks, fp32, peak RSS growth over the loaded model):

  | part | peak | time |
  |---|---|---|
  | LUNA16 RetinaNet forward of one 512×512×192 window (sw_batch 1: one window on the GPU at a time) | 6.56 GiB | 95 s on 8 CPU threads |
  | LUNA16 prep tensors of the largest in-house geometry (512×512×1184 native + 495×495×568 resample) | 1.67 GiB | |
  | Dataset315 forward of one 128³ patch + the 1.5 mm logits accumulator of the largest geometry | 1.59 GiB | |
  | effusion native-volume upload | +1.24 GiB | |

- **Budgets.** Adding CUDA context, cuDNN workspace and allocator slack (about 2×) gives **nodules 24 GiB, effusion 16
  GiB** per process. 3 nodule processes fit per GPU.
- **Every smoke and shard record** carries the real `torch.cuda.max_memory_reserved` (`gpu_peak_reserved_gib`). The
  launcher packs by max(gpu_gb, measured use, measured peak), so a low budget corrects itself after the first start.

**Time.** Measured on the same code (Sept 2026, 8 workers at 2 per GPU). The test-cohort totals come from the chain
log / `luna_nodules.out`; the per-worker rates come from `logs/efffast_w*.log` / `nodfast_w*.log`, which the
train-cohort run of the same hospital overwrote (380 volumes per worker), and they agree with the test totals:
- effusion: 3.06 s per volume per worker (test: 2,953 in 18.9 min), so **2.5 GPU process-hours**;
- LUNA16: 18.1 s per volume per worker (test: 2,953 in 115 min), so **14.8 GPU process-hours**;
- smokes: about 0.1 h each.

This gives about 17.5 GPU process-hours. The wall clock, with GPUs free, is about 1.5-2 h of shards plus about 0.3-0.5 h
of sanity. Sanity costs about 5 s per CT-RATE-sized volume on one CPU, with 16 workers.

`zfix/arms/zfix_seg.py` defines these as its module-level `EST_HOURS` (`orchestrate.load_jobs` collects it for
priorities and the dry-run simulation): plan 0.02, smokes 0.1 / 0.15, effusion shards 1.3, LUNA16 shards 1.5,
sanity 0.4 h.

## Tests (CPU, sandbox; synthetic in-house-like copies of public CT-RATE `valid_1001_a_1`)

`tests/synth.py` builds three volumes:
- `REF`: the CT-RATE NIfTI itself;
- `OK`: the same pixels through the in-house NPZ→NIfTI converter (`flip_z 0`);
- `IH`: `OK` with the third direction column negated (header L,P,I, slices still inferior→superior: the in-house bug).

It also builds a flip_z-0 control table, which reproduces what the stored runs did.

```bash
cd baselines/inhouse_rerun/zfix/seg; P=/workspace/code/evaluation/.venv_unified/bin/python
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 $P tests/test_seg_orientation.py   # 71 checks, ~13 min
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 $P tests/test_seg_driver.py        # 45 checks, ~2 min
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 $P tests/test_seg_e2e_real_cpu.py  # real networks, 12 checks, ~21 min
python3 tests/test_seg_jobs.py                                              # DAG, 18 checks, ~1 min
$P tests/measure_mem_cpu.py                                                 # memory proxies, ~2 min
```

**`test_seg_orientation.py`** checks the real `read_vol` and `prep_gpu` of the patched runners, in both read branches
(ISA-L and nibabel), captured from `main()`:
- `IH` and `OK` reproduce the CT-RATE reference tensor exactly (sha256 equal, r = 1.000), and the reference matches an
  independent nibabel computation;
- positive controls: the unmodified runner code, and the patched runner with the control table, both give the
  reference exactly z-reversed (r = 0.603 unflipped);
- the full `main()` of both runners (entry scripts, CPU, network forward faked as a function of the model input):
  - exact file names, dtypes and values;
  - `IH`/`OK` masks and JSON equal `REF` voxel for voxel;
  - corrected outputs pass `grids.validate`; control outputs fail it and match the raw-header grid formula
    (world Dice vs `REF` 0.000);
  - provenance flip_z is 0/0/1, and the anatomical signature is upright, but upright 0 in the control;
  - failures are captured (missing NIfTI, a volume not in the table);
  - the recipe guard and the sha pin refuse changes.

**`test_seg_driver.py`** runs plan → smokes → shards → sanity:
- done and progress checks under `python3`;
- the smoke's old-mask comparison: the `flip_z=0` volume reproduces the header-based "old" masks, and a tampered old
  mask fails the smoke;
- a replaced (stale) output gets the shard re-made;
- recorded and tolerated failures;
- an infrastructure exit;
- sanity passes, then fails on a header-oriented mask.

**`test_seg_e2e_real_cpu.py`** runs the real nnU-Net and LUNA16 networks, no fakes. Input: CT-RATE `valid_1126_c_1`,
which has a 2.9 L pleural effusion; slices 0-119 at full field of view.
- the corrected `IH` equals `REF` voxel for voxel: 648,311 pleural, 16,505 pericardial and 6,809 nodule voxels, the
  same 23 LUNA16 boxes and scores;
- the control (header-based, the stored runs' path) differs, with world Dice 0.000 against `REF` for all three masks
  and 20 different boxes.

**`test_seg_jobs.py`**:
- builds `jobs(cfg)` from `orchestrate.build_cfg(dry=True)` and resolves it against the existing DAG;
- runs `orchestrate.py dry --no-check --no-preflight` with `IM_ARMS_DIR` set to a scratch dir of symlinks and
  `IM_WORK` set to scratch.

Artifacts go to `baselines/_work/tmp/zfix_seg/` and are deleted unless `--keep`.

## Not verified here (sandbox: no GPU, no in-house data)

- Real GPU peaks and in-house speed. The smoke and shard records will show them.
- The smoke's old-mask comparison on real data. It needs the host, where `/workspace/data/inhouse` is
  readable; here it is only tested on synthetic "old" masks.
- The in-house values of the sanity statistics. Thresholds are calibrated on CT-RATE, and the in-house population
  differs. A failing anatomy criterion with good grids and smokes should be read before it is overridden, never
  silently.

**GPU budget caveat.** 16 / 24 GiB rest on CPU-measured peaks and the Sept 2-per-GPU runs, not on a GPU measurement
(none exists). Both runners run with `cudnn.benchmark` on (the nodule runner sets it; nnU-Net's predictor does too), whose trial workspaces can raise the reserved peak above the
forward's own need. The smoke records give the first real GPU number: if `gpu_peak_reserved_gib` in
`smoke/nod.json` is above about 20 GiB, raise `cfg["zfix_seg_nod_gpu_gb"]` before the shards start (same for
effusion at about 13 GiB). A CUDA OOM never counts as a volume failure, so an OOM shard fails and is retried; it does
not produce a tolerated gap.

