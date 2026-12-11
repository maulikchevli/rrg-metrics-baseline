# zfix2_seg: train-cohort orientation table, VISTA labels and effusion / nodule masks (phase 2)

Phase 2 of the in-house orientation re-runs. The four fine-tuned in-house rows were trained on train-cohort inputs with
the same z bug as the test cohort: L,P,I-header scans store slices inferior -> superior. This component rebuilds the
segmentation side of those inputs on orientation-corrected scans, so the imaging (COLIPRI ft12, `zfix2_img`) and
symbolic (LoRA, `zfix2_sym`) re-trains can rebuild theirs. Contract: `zfix2/train_env.py`. This group provides
`TABLE_JOB`, `VISTA_GATE` and `SEG_GATE`, and the files behind `TRAIN_TABLE`, `VISTA_TRAIN_*`, `SEG_WORK` and
`SEG_ROOT/lung_masks/<acc>/`.

Phase-1 code is reused unchanged. It is imported by the wrappers here, which export the train env first; nothing in
`zfix/`, `vista_zfix.py`, `make_zfix.py` or `vista_content_table.py` is modified.

## Jobs (`zfix2/arms/zfix2_seg.py`, 33 jobs)

| job | kind | deps | est h | what |
|---|---|---|---|---|
| `zfix2_seg.table` (= `TABLE_JOB`) | CPU, cpu_heavy | none | 0.3 | `train_table.py build`: `TRAIN_TABLE` for all 3,091 `train_cohort()` accnrs, with a gate (below) |
| `zfix2_seg.vista_plan` | CPU | table | 0.05 | `vista_train.py plan`: `VISTA_TRAIN_INDEX` for the 3,038 `MANIFEST_TRAIN` scans. Re-segment flip_z=1 and missing / off-grid original labels. Pinned to the sha256 of `TRAIN_TABLE`. |
| `zfix2_seg.vista.s0..s7` | GPU 28 GiB, retries 2 | vista_plan | 0.6 | `vista_train.py seg --shard i/8`: VISTA everything-mode on corrected input, written to `VISTA_TRAIN_ZFIX` (~315 volumes per shard) |
| `zfix2_seg.vista_sanity` (= `VISTA_GATE`) | CPU, cpu_heavy | vista.* | 0.6 | `vista_train.py sanity`: the phase-1 criteria on the 3,038 train labels in use |
| `zfix2_seg.plan` | CPU | table | 0.02 | `seg_train.py plan`: 3,038-row manifest (`mask_dir` set to `SEG_ROOT/lung_masks/<acc>`), patched runner sources. Pinned to `TRAIN_TABLE` and the runner shas. |
| `zfix2_seg.smoke_eff` / `smoke_nod` | GPU 16 / 24 GiB | plan, VISTA_GATE | 0.05 / 0.3 | phase-1 smoke on the train smoke volumes. Gates that runner's shards. |
| `zfix2_seg.eff.s0..s5` | GPU 16 GiB, retries 2 | plan, smoke_eff | 0.8 | TotalSegmentator effusion, `rows[i::6]` (~507) |
| `zfix2_seg.nod.s0..s11` | GPU 24 GiB, retries 2 | plan, smoke_nod | 1.0 | LUNA16 nodules, `rows[i::12]` (~253) |
| `zfix2_seg.sanity` (= `SEG_GATE`) | CPU, cpu_heavy | eff.*, nod.*, VISTA_GATE | 0.25 | phase-1 seg sanity: coverage, grids, lesion-vs-VISTA anatomy per flip_z group |

`run.sh dry ... only zfix2_seg.sanity` simulates **3.7 h** for the whole chain, from an empty tree with free GPUs.

Estimates come from the phase-1 runs (`state.json`, 2026-11-22/23):
- VISTA: 306 volumes per shard in about 30 min;
- vista sanity: 33 min;
- effusion: 1,477 volumes per shard in about 2.2 h;
- LUNA16: 296 volumes per shard in about 1.1 h;
- smokes: 1.5 min (effusion) and 16 min (nodules);
- seg sanity: 13 min.

They are scaled here to the train shard sizes. The 6 x 16 + 12 x 24 + 8 x 28 GiB budgets come from the brief. Measured
phase-1 peaks: effusion 2.5-3.1 GiB, LUNA16 14-16 GiB. VISTA's nvidia-smi peaks were 37-76 GiB per process, because it
runs with `VISTA_NO_EMPTY_CACHE`, which keeps the allocator cache. Phase 1 ran 7 VISTA processes on 4 GPUs at the
28 GiB budget without a failure. The launcher then packs by the measured peak.

cfg overrides: `zfix2_seg_{vista,eff,nod}_shards`, `zfix2_seg_{vista,eff,nod}_gpu_gb`, `zfix2_seg_table_workers`.

## The orientation table (`train_table.py`)

**Rule.** Phase 1 ran `vista_content_table.py` on the original test labels, then `make_zfix.py`. Both scripts hardcode
the test cohort, so this module does two things:
- it runs `vista_content_table.one` itself, with its module-level `VISTA` pointed at the original **train** labels
  (`VISTA_TRAIN_ORIG`);
- it applies `make_zfix.py`'s rule (`decide`, a parameterized copy of its loop) to `train_cohort()`.

Sources, in order:
1. `vista_content`: the label's organ order contradicts the header's third axis, so flip_z = 1; if it agrees, flip_z = 0.
2. `majority_<code>`: no clear vote. flip_z is the majority over the confidently voted train volumes with the same
   header code.
3. `majority_k<S|I>` (**extension**): a header code with no voted volume at all. Phase 1 would have kept the header
   (`unknown_header_kept`, flip_z 0). Here flip_z is the majority over the voted volumes whose header has the same
   third-axis letter. Phase 1 never needed this.
4. `unknown_header_kept`: the header code is known but non-axial (third axis not S or I), and there is no vote.
   flip_z is 0, as in phase 1. The accnr counts as covered and is listed in the summary (`kept_nonaxial`).
5. `no_header`: no header code at all, because the label, NIfTI and NPZ are all unreadable. The accnr counts as not
   covered, so the job fails.

**Header code.** The code is taken from the first source available:
1. the original label (as in phase 1);
2. the NIfTI (`nifti_path` in the manifest);
3. the NPZ: `aff2axcodes(diag(-1,-1,1) @ LPS affine)` of `/workspace/data/inhouse/preprocessed/<acc>.npz`. These
   are the files the stored train COLIPRI tokens were extracted from (`extract_inhouse_colipri_embeddings.py --npz-dir`
   default; `image_route/inhouse/logs/ext_train*.log`: err=0). The NIfTIs were written from the same NPZs by
   `npz_or_dicom_to_nifti._sitk_from_npz`.

**The 53 report-only accnrs** are exactly the broken-geometry exclusions (`lexpert/results/inhouse_dataset/
excluded_accnrs_train.txt`: non-uniform slice spacing). They have no NIfTI and no label, so their flip_z comes from the
header-code majority on the NPZ code.

**Gate.** If the gate fails, the job fails. It then writes `zfix_train.candidate.tsv` and leaves `zfix_train.tsv`
untouched. After review, run `train_table.py build --force` by hand to accept the table.

| criterion | threshold | test-cohort value |
|---|---|---|
| coverage (rows not `no_header` / cohort, no duplicates) | = 1 | 1 |
| L,P,I flip rate | ≥ 0.95 | 2,444 / 2,445 = 0.9996 |
| L,P,S flip rate | ≤ 0.05 | 0 / 499 |
| manifest scans decided by their own label's vote | ≥ 0.90 | 2,935 / 2,953 = 0.994 |
| label code = NIfTI code; NPZ code = label or NIfTI code | ≥ 0.99 each (with ≥ 50 pairs) | not measured |

**Outputs**, in `runs/external_baselines/inhouse_rerun/orientation/`:
- `zfix_train.tsv`: `accnr, flip_z, source`, in `train_cohort()` order. The output is deterministic, so a rebuild keeps
  the sha256, and the VISTA index and seg plan pinned to it stay fresh.
- `zfix_train.vista_content.tsv`: the content columns plus `header` (the code used), `header_src`, and the NIfTI and NPZ
  codes.
- `zfix_train.summary.{json,txt}`, which holds:
  - the criteria (value, threshold, op, pass, margin);
  - counts by header code x flip_z x source;
  - flip rate per header code, for train and the phase-1 test table;
  - header agreement;
  - the report-only block.

**Done check** (`python3 train_table.py check`, stdlib only), which passes when all of these hold:
- the summary is accepted for the current table sha;
- the table rows equal the cohort;
- the table is newer than every input: the cohort CSVs, the original labels, the report-only NPZs,
  `vista_content_table.py`, `make_zfix.py` and `train_table.py`.

## Phase-1 constants overridden, and how

| where | test-cohort value | train override |
|---|---|---|
| `vista_content_table.py` `VISTA`, `OUT`, `__main__` | `inhouse_test`, test output path | `train_table.py` imports the module by path, sets `VISTA = VISTA_TRAIN_ORIG`, calls `one()` |
| `make_zfix.py` `MANIFEST`, `D`, I/O | test manifest, `orientation/zfix.tsv` | rule re-implemented over `train_cohort()` (`train_table.decide`) |
| `orient.TABLE` | `orientation/zfix.tsv` | env `INHOUSE_ZFIX_TABLE` = `TRAIN_TABLE` |
| `vista_labels.ORIG_DIR` / `ZFIX_DIR` / `INDEX` | `inhouse_test`, `inhouse_test_zfix`, `vista_zfix/index.tsv` | env `VISTA_ORIG_DIR` / `VISTA_ZFIX_DIR` / `VISTA_ZFIX_INDEX` (TRAIN_ENV) |
| `vista_zfix.py` `MANIFEST`, `WORK`, `STAGE_ROOT` | test manifest, `vista_zfix/`, `inhouse_test_zfix_stage` | env `VISTA_ZFIX_MANIFEST` / `VISTA_ZFIX_WORK` / `VISTA_ZFIX_STAGE` (`/workspace/data/vista_multilabels/inhouse_train_zfix_stage`, also its default) |
| `vista_zfix.header_codes` | `orientation/vista_content_table.tsv` (test) | monkeypatched in `vista_train.py`: `zfix_train.vista_content.tsv`, phase-1 function (NIfTI header) for the rest; report only |
| `seg_zfix.py` `WORK`, `SRC_MANIFEST`, `N_COHORT` | `zfix_seg/`, test manifest, 2953 | env `ZFIX_SEG_WORK` = `SEG_WORK`, `ZFIX_SEG_SRC_MANIFEST` = `MANIFEST_TRAIN`, `ZFIX_SEG_N` = 3038 (phase-1 jobs unset these two as test hooks; ours export them) |
| `zfix/seg/paths.py` `ROOT`, `DERIVED` | `<derived>/zfix_seg` | env `ZFIX_SEG_ROOT` = `SEG_ROOT`, `IM_DERIVED` |
| `seg_zfix.header_codes` | test content table, so train accnrs would become '?' in `by_header_flip` | monkeypatched in `seg_train.py` to read the train content table |
| `seg_zfix.smoke_volumes` / `pick.smoke_volumes` | header codes from the test content table next to the table | monkeypatched: `pick.smoke_volumes` on a temp view `{zfix.tsv -> TRAIN_TABLE, vista_content_table.tsv -> train content}`, so pick's own rule picks: flip_z=1 L,P,I preferring a '-' name, then flip_z=0 L,P,S, then one odd code |
| smoke old-mask comparison | `mask_dir` of the test manifest | `mask_dir` of `MANIFEST_TRAIN`: `/workspace/data/inhouse`, the Sept train run of the same runners with the same `inhouse_seg_env.sh` LUNA16 knobs |

Not overridden, because they are cohort-independent:
- `recipe.py` (runners, weights, knobs, venv);
- `sanity_metrics` thresholds (calibrated on CT-RATE);
- `COVERAGE_TOL` (0.5%, which gives 15 of 3,038);
- `FAIL_TOLERANCE`;
- the VISTA gate thresholds.

`recipe.SRC_MANIFEST` / `OLD_MASK_ROOT` are only defaults or documentation.

**Guard.** Both wrappers refuse to start unless every env value equals `common.SEG_ENV` / `common.VISTA_ENV`, so a
missing export can never write into the phase-1 test outputs. `ZFIX2_SEG_TEST=1` relaxes this for the tests, which
instead must not equal the phase-1 defaults.

## What consumers get

All of it is reached with `export TRAIN_ENV`.

| accnrs | `orient.flip_z` | `vista_labels.label_path` | `zfix/seg/paths.lung_mask_dir` (4 files) |
|---|---|---|---|
| 3,038 `MANIFEST_TRAIN` | yes | yes. Flip_z=1, or a bad original, gives the `inhouse_train_zfix` label (corrected header). Otherwise the original `inhouse_train` label. | `SEG_ROOT/lung_masks/<acc>/`. At most 15 recorded failures, listed in `SEG_WORK/missing.tsv`. |
| 53 report-only | yes (`majority_<NPZ code>`) | `KeyError` (not in the index) | none |

The report-only gaps are the same as in the stored train data: the excluded series never had a NIfTI, a label or
masks. Combine masks and labels only with images loaded through `orient.load` (corrected affine), as in phase 1.

## Integration (lead)

1. Symlink the arms module: `ln -s ../zfix2/arms/zfix2_seg.py baselines/inhouse_rerun/arms/zfix2_seg.py`.
2. Add `"zfix2_seg"` to `orchestrate.INHOUSE_GROUPS`. This only affects preflight: the derived dir must exist, and the
   test table / manifest checks become FAIL instead of WARN. The jobs do not use `cfg["zfix"]`.
3. There is no registry file: this group produces no report row.
4. Launch after phase 1 exits. The group has no dependency on any phase-1 job.

## Tests (CPU, synthetic; no in-house data)

```bash
cd baselines/inhouse_rerun/zfix2/seg
python3 tests/test_jobs.py                       # DAG / commands self-check, 26 checks, ~5 s
/workspace/code/evaluation/.venv_vista/bin/python tests/test_train_table.py   # 19 checks, ~5 s
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 python3 tests/test_wrappers.py   # phase-1 synth volumes + fakes, 15 checks, ~1 min
```

- **`test_jobs.py`** covers:
  - names, budgets, retries and `EST_HOURS`;
  - that deps resolve in the merged launcher DAG, with the contract ancestry;
  - `bash -n` on every command;
  - quiet done checks and progress output;
  - that the commands export the train env exactly and name no test-cohort path;
  - that the wrappers refuse outside the train env;
  - `orchestrate.py dry` (full, and `only zfix2_seg.sanity`).
- **`test_train_table.py`** covers:
  - the rule (vista_content, majority, the k extension, NPZ codes for report-only accnrs, a non-axial code kept);
  - the summary;
  - the done check, including when an input is newer, the table is edited, or a row is missing;
  - the gate failures: an L,P,I flip rate below 0.95, and a missing NPZ, which gives coverage < 1;
  - `--force`.
- **`test_wrappers.py`** covers:
  - VISTA `plan`, `seg --check` and `sanity`;
  - seg `plan`, smokes, shards and `sanity` on a non-default table / manifest / work dir, with a decoy test content
    table next to the table, which proves the patched `header_codes` and `smoke_volumes` read the train codes.

## Open points

- The VISTA 28 GiB budget is below phase-1's nvidia-smi peaks (see above). It worked in phase 1; raise
  `zfix2_seg_vista_gpu_gb` if other phase-2 jobs pack the GPUs tighter.
- The smoke's old-mask comparison assumes the stored train masks used the same recipe. `inhouse_seg_env.sh` says they did
  (`COHORT=train`, same `NODULE_*` knobs). If they did not, `smoke_*` fails before any shard runs; read the record
  before overriding.
- The report-only accnrs have broken geometry. Their header-code majority is the best available decision, but their
  stacks may not be monotone in z.
