# zfix2 imaging: the in-house COLIPRI FT12 rows, re-trained on orientation-corrected train inputs

Phase 2 of the in-house orientation re-runs. Job group `zfix2_img`, arms module `../arms/zfix2_img.py`, registry
fragment `../registry_img.py`. The train cohort contract is in `../train_env.py`.

| new stem | replaces (image_route/inhouse, 2026-10-11) | stored_key (story_checks IMGFIX, FT12_FINAL) | init_from_ckpt (unchanged) | sidecar |
|---|---|---|---|---|
| `global_ft_zfix` | `global_ft12_imgfix` | `inhouse_global_ft` | `perceiver_qwen3vl_2b_ddp4` | none |
| `anat_ft_zfix` | `anat_ft12_imgfix` | `inhouse_anat_ft` | `anatomical_medarc_selectmerge_qwen3_5_2b` | v2 |
| `lesion_ft_zfix` | `lesion_ft12_imgfix` | `inhouse_lesion_ft` | `anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion` | v3 |

The `replaces` / `stored_key` mapping matches `evaluation/story_checks/common.py`: `FT12_FINAL = True`, so
`IMGFIX["inhouse_<arm>_ft"] = "<arm>_ft12_imgfix"`. `tests/test_dag.py` asserts this.

## What changes, what stays

The stored rows came from `image_route/inhouse`:
- train tokens `image_route/inhouse/emb/inhouse_ofix/train`;
- train sidecars `emb/inhouse_weights_v2|v3/train`;
- `run_arm_ofix.sh <gpu> <arm> ft` with `FT_TAG=ft12`, which runs `train.py --config <stem>_inhouse_ofix_ft12.yaml`, then
  the `_bs2` twin if that fails;
- `ftev`, which runs `infer.py` with `<stem>_inhouse_eval_ofix.yaml --checkpoint out_ofix/<arm>_inhouse_ft12`;
- `to_csv.py`.

They read the L,P,I-header train and test scans upside down, together with their sidecars.

Changed here:
- **Train tokens.** Phase-1 `zfix/imaging/extract_tokens.py` runs unchanged: the original extractor `main()` with
  `orient.fix_affine(diag(-1,-1,1,1) @ NPZ affine)`. The table comes from `INHOUSE_ZFIX_TABLE` = `train_env.TRAIN_TABLE`.
- **Train sidecars.** Phase-1 `build_sidecars.py` runs unchanged. It reads the VISTA label through
  `vista_labels.label_path`, with `TRAIN_ENV`: `VISTA_TRAIN_INDEX`, `inhouse_train_zfix` for flip_z=1 and `inhouse_train`
  otherwise. Lesion masks come through `zfix/seg/paths.lung_mask_dir`, i.e. `ZFIX_SEG_ROOT` = `SEG_ROOT` from
  zfix2_seg. Both go through the stored `extract_inhouse_weights_v3.py` code.
- **Training.** The stored ft12 recipe with config twins. Only these keys change:
  - `embeddings_dir_train/_val` -> `D2/tokens/train`;
  - `weights_dir_train/_val` -> `D2/weights_v*/train`;
  - `output_dir` -> `D2/ckpt/<arm>_inhouse_ft12`;
  - `run_name` -> `<arm>_inhouse_ft12_zfix2`.

  `prep.py` asserts that every other key equals the stored config, for both the bs8 config and its `_bs2` twin.
- **Generation.** Phase-1 `gen_noft.py` runs unchanged on the phase-1 eval twins
  (`W/zfix_img/configs/<cfg>_inhouse_eval_zfix.yaml`: zfix test tokens and sidecars, 2,953 scans). The only difference is
  `--checkpoint` = the new FT dir. The stored FT eval also used the eval config plus the FT dir. Decoding is greedy,
  512 new tokens, batch 32, with batch 8 only if 32 fails.
- **Merge.** Phase-1 `merge.py` runs unchanged and writes to `runs/external_baselines/inhouse/<stem>/`.

Phase-1 code is reused by import, never copied or edited. `z2img.py` redirects the shared phase-1 module `zimg`
in-process:
- `patch_train` sets the group dir `zfix2_img`, the `tokens/train` and `weights_v*/train` dirs, the phase-2 cohort and
  its allowance, and the stored train tokens for the reproduction check;
- `patch_ft` changes only the FT stems, the checkpoint, the jsonl and the record. The test-side twins, tokens and
  sidecars stay phase 1's.

The wrappers `p1.py`, `gen_ft.py` and `merge_ft.py` call the phase-1 `main()` after the patch.

## Cohorts (decision)

- **Tokens: the union of `inhouse_train_reports.csv` (2,936) and `inhouse_dev_reports.csv` (153), 3,089 volumes.**
  - This is the stored `emb/inhouse_ofix/train` set exactly: listing it gives 3,089 files, all in the two CSVs.
  - It equals `train_cohort()` (3,091) minus the 2 manifest-only accnrs, which have no report: the trainer never reads
    them and they were never extracted.
  - Order: train rows, then dev rows (`image_route/inhouse/prep.py`). The 4 shards are interleaved.
- **Sidecars: the 3,036 of those in the train manifest.**
  - The stored `emb/inhouse_weights_v2/train` and `v3/train` hold exactly those 3,036 files (listing).
  - The 53 report-only volumes (52 train, 1 dev) have no VISTA label. The stored builder returned `no-vista` and wrote
    nothing, and `CTRateDataset` drops rows without a sidecar. So the stored anat and lesion trainings ran on
    `train=2884`, while global ran on `train=2936`; val was 64 in all three (`logs/arm_<arm>.log`).
  - Here it is the same: no sidecar for report-only volumes. A missing lesion mask file gives a zero row, as in the
    stored `_lesion_row`.
- **The trainer checks the training set exactly** (`train_ft.py`). Before the first step, the VolumeNames that
  `CTRateDataset` kept must equal the report rows whose token (and sidecar) is a current ok item. The record keeps the
  stored counts for comparison. A token or sidecar recorded as failed (tolerated by the gates, at most about 15) lowers
  the count, and the record shows by how much.

## Jobs (W2 = `<work>/zfix2_img` text, D2 = `<derived>/zfix2_img` restricted, group-only)

| job | GPU GB | deps | est h | what |
|---|---|---|---|---|
| `zfix2_img.prep` | CPU | `zfix2_seg.table` | 0.02 | cohorts, 4 shards, smoke list (pick.smoke_volumes on the train table + 1 report-only volume), train twins `_bs2` / `_smoke`, prep.json |
| `zfix2_img.smoke_tokens` | 12 | prep | 0.1 | smoke volumes through the real extractor + `gate_tokens --smoke` (majority of input / token / probe signatures upright, flip_z applied = table); gates the shards |
| `zfix2_img.tok.s0..s3` | 12 | smoke_tokens | 0.6 | ~773 volumes each (0.37 vol/s measured); resume per volume, failing volume re-run once then recorded (<= 1%) |
| `zfix2_img.gate_tokens` | CPU heavy | tok.* | 0.15 | phase-1 z gate (strata >= 95%, gap <= 4 pts, laterality, coverage <= 15 missing, flip_z=0 == stored imgfix TRAIN tokens, flip_z=1 == stored z-reversed) |
| `zfix2_img.sidecar_v2` | CPU heavy | prep, `zfix2_seg.vista_sanity` | 0.3 | 3,036 v2 sidecars (24 workers), NIfTI header check against the corrected train NIfTI |
| `zfix2_img.sidecar_v3` | CPU heavy | + `zfix2_seg.sanity` | 0.3 | v3; lesion masks must lie in the corrected world box (else the scan fails) |
| `zfix2_img.gate_v2` / `gate_v3` | CPU | tok.*, sidecar_v* | 0.1 | organ z order per stratum, laterality, coverage, `check_align.py --n 120` |
| `zfix2_img.smoke_train_<arm>` | 80 | prep, gate_tokens (+ gate_v2 / gate_v3), `zfix_img.smoke_<arm>` | 0.25 | train.py smoke twin: 48 samples, 1 epoch, eval_steps 1 for global; bs8 with bs2 fallback. Exact training-set check, peak memory. Then the FT generation of the smoke checkpoint on the phase-1 smoke twin (3 test smoke scans x one batch of 32, non-empty reports). Gates the long training and the FT generation path |
| `zfix2_img.train_<arm>` | 80 | smoke_train_<arm> | 4.5 / 2.2 / 3.9 | the 12-epoch FT: bs8 twin, then the `_bs2` twin if train.py fails; retries 1 |
| `zfix2_img.gen_<arm>` | 30 | train_<arm>, `zfix_img.gate_tokens` (+ `zfix_img.gate_v2` / `gate_v3`) | 0.8 | gen_noft on the 2,953 test scans with the FT checkpoint (batch 32, 8 on failure) |
| `zfix2_img.merge_<arm>` | CPU | gen_<arm>, `vista_zfix.sanity`, `zfix2_seg.vista_sanity` | 0.02 | `runs/external_baselines/inhouse/<stem>/{reports.csv, rate_arm.csv, merge_check.json, missing.tsv, gen_record.json}` (registry merge_job) |

Scoring: `arms/scoring.py` makes `scoring.ih_<stem>.*` (18 jobs) once the registry entries are merged.

The critical path from the end of `zfix2_seg.table` is about 6 h for global:
prep, then smoke_tokens (0.1), shards (0.6), gate (0.15), smoke_train (0.25), train (4.4), gen (0.5-0.8), merge.

For anat / lesion, the path also waits for `VISTA_GATE` / `SEG_GATE`, then sidecars (0.3) and their gate (0.1).

GPU process-hours: about 2.5 for tokens, 0.75 for smokes, 10.5 for training, 2 for generation.

## Training details (`train_ft.py`)

- **Recipe.** It calls `vlm_rrg.models.vlm_3d.train.main()` in-process with exactly the stored arguments:
  `--config <twin> --output-dir <D2/ckpt/<arm>_inhouse_ft12> --run-name <arm>_inhouse_ft12_zfix2 --no-wandb`, and for the smoke
  also `--max-samples 48`. It runs with `cwd = PYTHONPATH = image_route/inhouse`, `OMP_NUM_THREADS=4`, `expandable_segments`, and the
  repo `.venv`.
- **Clean start.** train.py cannot resume: there is no `resume_from_checkpoint`, and its `_save` writes
  `projector.pt` + `adapter/` only, with no HF-loadable model weights. So every attempt removes the output dir and the
  record, then trains from `init_from_ckpt` again, as the stored recipe did. The epoch `checkpoint-<step>` dirs stay
  (save_total_limit 12): the stored global run used about 22 GB, anat and lesion about 1.3 GB each.
- **Done marker.** `W2/train/train_<arm>.json` is written only after a complete run that passes all of these:
  - train.py returned;
  - `projector.pt` and `adapter/` (with `adapter_config.json` and weights) exist; without them infer.py would silently
    use the base LLM;
  - every logged loss is finite;
  - global_step == max_steps;
  - the token / sidecar status did not change during the run.

  The record holds: the config used and its sha256, train / val counts against the stored ones, eval losses, steps
  (stored: 1476 / 1452 / 1452), peak GPU memory, and size / mtime / sha256 of every checkpoint file.

  `done-train` checks that the record is ok, that the config twin is unchanged, that the files are unchanged
  (size + mtime), and that the status fingerprint is unchanged.
- **Exit codes.**
  - 4: train.py failed. The bash loop then tries the `_bs2` twin, as `run_arm_ofix.sh ft()` did, and the launcher
    retries the job once more from a clean start.
  - 2: a precondition or output check failed. No `_bs2` run follows: it would fail the same way.
- **Smoke.** The smoke twins use epochs 1, eval_steps 1 for eval_strategy steps, and a smoke output dir; they are
  otherwise the train twins. With 48 samples this is 2 optimizer steps at 8 x 3.

## Done checks (stdlib, create nothing; `z2img.py`, `merge_ft.py --check`)

| stage | done when |
|---|---|
| prep | prep.json ok; same train table sha; written files, report CSVs, manifest and stored configs unchanged |
| tokens, sidecars, gates, smoke | the phase-1 checks on the phase-2 layout: per item status ok + file size / mtime + flip_z / table sha, or a recorded failure within the allowance; gate JSON passed with unchanged inputs |
| train | see above |
| gen | phase-1 done-gen on the FT paths (jsonl sha, eval twin sha, test token / sidecar status fingerprint); the generation record carries the training record's sha256, so re-training makes it stale |
| merge | `merge_check.json` ok with unchanged CSVs, and the generation current for the current training |

## Memory and time (measured, stored runs)

- **Training.** Each stored ft12 run had one H100 to itself: global 4h24m, anat 2h05m, lesion 3h45m (16:22-20:46,
  2026-10-11). The stored lesion bs8 FT (4-epoch) went OOM next to a 29.8 GiB process: it held 44.75 GiB and asked for
  18.8 GiB more. So training sets `gpu_gb=80`, i.e. it owns a GPU. The smoke records the peak at bs8. Check
  `W2/smoke/train_<arm>.json` `peak_gpu` and the launcher's `peak_mib` in the first hour.
- **Extraction.** Phase-1 shards measured a peak of 2 GiB. The 12 GB budget is kept as in phase 1.
- **Generation.** Phase-1 measured 15.4 / 8.7 / 14.8 GiB peak at batch 32, taking 33 / 73 / 36 min. The budget is 30 GB
  (`zfix2_img_gen_gb`).
- **Disk** (D2, restricted tree, 7.2 TB free on the data disk):
  - tokens 3,089 x 21.2 MB = 66 GB;
  - sidecars about 11 GB;
  - checkpoints about 25 GB, plus about 4 GB of smokes.

## Outputs

- `runs/external_baselines/inhouse/<stem>/`:
  - `reports.csv` and `rate_arm.csv` (2,953 test cohort, at most 14 missing, no padding);
  - `merge_check.json`, which adds `stored_key` and `train` (variant, config, n_train vs stored, eval_loss, peak,
    checkpoint files) to the phase-1 fields;
  - `missing.tsv` and `gen_record.json`.
- `W2/` (text): prep.json, cohorts, shards, configs, smoke/, tokens/ + sidecars/ records, gates/, train/, gen/.
- `D2/` (restricted): tokens/train, weights_v2|v3/train, ckpt/<arm>_inhouse_ft12 (FT weights trained on in-house reports:
  group-only like the stored `out_ofix`), smoke/, gen/ (jsonl with the test reference text), tmp/.

Nothing is written under `image_route/inhouse`, `image_route/inhouse` or any phase-1 dir (`W/zfix_img`, `D/zfix_img`). Those are
only read: the stored configs, the stored train tokens for the reproduction check, the phase-1 eval / smoke twins,
tokens and sidecars.

## Tests (CPU, sandbox; scratch `baselines/_work/tmp/zfix2_img/`)

```bash
cd baselines/inhouse_rerun/zfix2/imaging; P=/workspace/code/.venv/bin/python
PYTHONDONTWRITEBYTECODE=1 python3 tests/test_dag.py                                                # self-check, ~3 min
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 $P tests/test_e2e_synthetic.py    # ~3 min
```

**`test_dag.py`** checks the module against the launcher:
- `jobs(cfg)` with `orchestrate.build_cfg(dry=True)`: names, budgets, done / progress, umask / TMPDIR;
- the train env on the train side and the test env on generation / merge;
- every dep is ours, an existing / phase-1 job, or a contract name; `orchestrate.resolve` passes with contract stubs;
- structure: which gates sit upstream of each training;
- registry tuples == the brief + story_checks; scoring jobs for our stems;
- `bash -n`; done checks exit 1 quietly and create nothing;
- `orchestrate.py dry` with `IM_ARMS_DIR` symlinks, plain and with the registry merged.

**`test_e2e_synthetic.py`** uses the phase-1 synthetic world (`zfix/imaging/tests/synth.py`) plus a report-only volume.
It runs the real phase-1 runners through `p1.py` on the phase-2 layout:
- corrected scans reach the encoder upright, and the uncorrected control comes out z-reversed;
- the smoke z gate fails on the control;
- sidecars are built only for manifest volumes;
- the full gates run.

Then `train_ft.py` runs with a stand-in for `train.main()` (the real `build_datasets` / `CTRateDataset` under the
hook). It checks:
- the exact training sets (global 3 incl. the report-only volume, anat 2);
- the record and `done-train`;
- exit 4 on failure, then the `_bs2` twin;
- exit 2 when a token file has no current ok status.

Then `gen_ft.py` and `merge_ft.py` (fake LLM inside the real `infer.main`) run on the phase-1 test world with the FT
checkpoint. Re-training makes the generation and the merge stale.

## Not verified (no GPU; in-house data hidden in the sandbox)

- real training / generation memory and time with the new inputs;
- whether TRAIN_TABLE covers the 53 report-only accnrs (the contract says every train-cohort accnr; prep fails loudly
  otherwise, through orient's KeyError);
- the real-data margins of the token / sidecar gates on the train cohort;
- that the train VISTA index (`VISTA_TRAIN_INDEX`) has rows for all 3,036 sidecar volumes (a missing row makes that
  volume a recorded failure).
