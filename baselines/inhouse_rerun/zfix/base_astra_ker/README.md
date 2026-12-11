# zfix phase 1, component base_astra_ker: Astra and Ker-VLJEPA-3B (224 px) on the in-house test cohort

This component re-runs two stored in-house rows on all 2,953 test scans (`inhouse_seg_manifest.csv`). The only change is the
orientation fix. The 2,449 scans whose header says L,P,I but whose pixels run inferior to superior now reach each model in
the CT-RATE anatomical layout. Everything else is the stored recipe of each row. No train-cohort work and no fine-tuned
arms are part of this phase.

| new stem | replaces (stored row) | runner | jobs |
|---|---|---|---|
| `astra_zfix` | `astra` (2026-10-10, `run_inhouse_baselines.sh`) | `astra_zfix.py` | `zfix_base.astra.*` |
| `ker_vljepa_3b_zfix` | `ker_vljepa_3b_size224` (2026-10-12, `rerun_fix/run_all.sh ARMS=jepa_inhouse`) | `ker_zfix.py` | `zfix_base.ker.*` |

**MedARC (4B) needs nothing.** Its stored run reads the raw voxel order and ignores the header. That order is upright
for 2,943 of the 2,953 scans; at most 10 (0.34%) differ.

Files:
- `astra_zfix.py`, `ker_zfix.py`: the runners. Each wraps the stored runner's code, imported unchanged.
- `zb_check.py`: the checks used by the jobs. It is stdlib only.
- `zb_common.py`: guards and signatures shared by both runners.
- `tests/`: CPU tests, described below.
- Jobs: `../arms/zfix_base_astra_ker.py`. Registry entries: `../registry_base_astra_ker.py`.

Out dirs are `registry.RUNS/inhouse/<stem>`. The module computes them itself, so the registry entry is not needed yet.

## What changes, and only that

**Astra.** `astra/infer.py` and the official clone `_work/third_party/astra` @ `42061d5` stay untouched. The wrapper
replaces the official module's `LoadImaged` global, which `build_preprocess` looks up at call time, with
`LoadImaged(keys, reader=OrientNibabelReader())`.
- `OrientNibabelReader` is MONAI 1.3.0's own `NibabelReader`. Its `read()` is MONAI's body with a single change:
  `nib.load(name)` becomes `inhouse_rerun/orient.load(name, VolumeName)`. MONAI's `correct_nifti_header_if_necessary`
  and `get_data` run as before.
- The image therefore carries the corrected affine. Column 3 is negated when `flip_z=1`; nothing changes otherwise.
- The official `Orientationd(RAS)`, `CropForegroundd`, `Resized(224,224,160)` and windowing then run unchanged.
- The official `LoadImaged` picks `NibabelReader` for `.nii.gz`: itk is not installed, and nibabel is the last reader
  registered.

**Ker-VLJEPA-3B.** The stored `ker_vljepa_3b/infer_inhouse.py` patches `nib.load` and reorients every volume to L,P,S from
the raw header. `ker_zfix.py` patches `nib.load` the same way: a wrapper around the saved original loader, which never
calls `orient.load`, so nothing recurses.
- `get_fdata()` reorients from the header of `orient.load(path, VolumeName)`, which is the zfix-corrected affine.
  Inside `orient.load`, the `nib.load` call gets the wrapper, whose header, affine and dataobj are the raw image's.
- `infer.py` and `infer_size.py` (`KER_SIZE=224`) are unchanged.

**Unchanged in both rows:**
- the stored defaults of each runner:
  - Astra: greedy, min/max new tokens 2/600, bf16, `repetition_penalty` 1.05, prefetch 2, 16 CPU threads, the HF
    cache, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`;
  - Ker: T 0.6, top-p 0.9, rep 1.1, no-repeat 4-gram, 384 tokens, TF32 encoder, bf16 slice-count fix, seed
    `20261010 + crc32(VolumeName)`, arm field `ker_vljepa_3b_size224`;
- the venvs and weights: Astra `_work/envs/astra`; Ker `_work/envs/clinfusion_8b` + peft overlay, `_work/hf_ker`;
- the cohort: `common/cohort.py` manifest, 2,953 volumes only; the merge keeps manifest volumes only.

The runners refuse recipe flags (`--max-new-tokens`, `--dtype`, `--source`, `--seed`, `--strict-fp32`,
`--slice-batch`, ...), any `KER_SIZE` other than 224, `--cohort ctrate`, a missing `--out-dir`, and the stored rows'
dirs. Without `--out-dir` the default of the arm's own runner would be the stored row itself.

Sharding (3 / 12 shards vs 8 / 10 stored) does not change outputs: decoding is per volume, Astra is greedy, and Ker
seeds per volume. `OMP_NUM_THREADS=8` for Ker only affects element-wise and nearest-neighbour CPU steps.

## Jobs (group `zfix_base`)

| job | kind | deps | what | done check |
|---|---|---|---|---|
| `zfix_base.<a>.dryrun` | CPU (cpu_heavy) | (zfix job if any) | `--pick dryrun --orient-check`; result below | `zb_check dryrun-ok` |
| `zfix_base.<a>.smoke` | GPU | dryrun | `--pick smoke` into a fresh dir, then `zb_check smoke-check` | smoke-check |
| `zfix_base.astra.gen.s0-2` | GPU 22 GiB | smoke | `--shard i/3` into `runs/external_baselines/inhouse/astra_zfix` | `zb_check done` |
| `zfix_base.ker.gen.s0-11` | GPU 12 GiB | smoke | `--shard i/12` into `runs/external_baselines/inhouse/ker_vljepa_3b_zfix` | `zb_check done` |
| `zfix_base.<a>.merge` | CPU | all shards + `vista_zfix.sanity` | `complete` -> `python3 -m common.cohort --merge inhouse` -> `merged` | `zb_check merged` |

**Dry run.** It covers `pick.smoke_volumes(extra=True)`: one volume per (header code, flip_z) combination, 11 volumes
today. For each volume the model input goes through the zfix loader and through the stored header-only route.
- `flip_z=1` must give exactly the stored input reversed along the slice axis; `flip_z=0` must give the identical
  input.
- It writes `<work>/zfix_base/<stem>/orient_check.json`, with per volume: `flip_z`, header and used axcodes, and the
  zfix-route sha256. It holds no pixels.

**Smoke.** It runs `pick.smoke_volumes()`: a flip_z=1 L,P,I scan with a `-` name (`<scan-id>`), a flip_z=0 L,P,S scan
and an odd header code. The output goes to `<work>/zfix_base/<stem>/smoke`. `smoke-check` then requires:
- a report of at least 5 words;
- recorded `flip_z` == the table;
- the recipe fields are the stored ones;
- the model-input sha recorded on the GPU == the dry run's zfix-route sha, which proves the corrected tensor was fed.

It also reports, without gating:
- peak VRAM against the budget (a warning if less than 1 GiB is left);
- whether the flip_z=0 report equals the stored row (information).

**Shards.** When a run exits 1 (volumes failed and are not yet tolerated), the job re-runs the runner once. A volume
that fails in 2 completed runs is a recorded failure (`parts/<i>of<n>.failed.tsv`, `shard_failures.py`). A shard is done
only when all of these hold:
- every volume has a row or is a recorded failure, and those are at most max(1, 1%) of the shard;
- no row in the out dir fails the provenance check. Otherwise the runner exits 3;
- no row of the shard lacks its raw.jsonl record. Such a row comes from a job killed inside `ReportWriter.write`
  (the CSV row is flushed before the raw record). At its next start the shard's runner drops these rows from its own
  part (and terminates a cut-off last raw.jsonl line), then regenerates them. Rows of other shards are left to their
  own shard, so one interrupted write never blocks the other shards. The merge still refuses any row without a
  record.

**Merge.** It depends on all shards and on `vista_zfix.sanity`. `complete` requires at least 99.5% of the 2,953 written,
every row with `route=zfix`, the current `flip_z`, the stored recipe fields, and no row outside the cohort. It writes
`merge_check.json` and `missing.tsv`.

**Exit codes of the runners:**
- 0: done, or every volume left is a tolerated recorded failure;
- 1: volumes failed and are not yet tolerated;
- 2: five consecutive failures, an infrastructure problem;
- 3: stale out dir.

`ZFIX_BASE_ALLOW_MISSING=<n>` gives an explicit count of missing volumes the shards and the merge accept.

**Environment of every job.** `ZFIX_BASE_MANIFEST` (the tests' cohort override) is unset in every job and check, so
it can never be inherited from the shell that ran `start`. The arm's `env.sh` is sourced first. Then `TMPDIR`, `TEMP` and `TMP` are set to
`<derived>/zfix_base_astra_ker/tmp`, with `umask 007`, and `INHOUSE_ZFIX_TABLE` is set to `cfg["zfix"]`.
- The Astra jobs also check the venv and the clone commit, with `safe.directory` appended.
- The Ker jobs also check that the weights exist.
- Done and progress checks run `python3 zb_check.py`, which is stdlib only.
- Jobs write text only: reports, raw.jsonl with axcodes and sha256 signatures, and JSON checks under `runs/`.

## Memory and time

These budgets come from logged numbers. No peak was measured directly. The smokes record
`torch.cuda.max_memory_reserved` per volume (`peak_reserved_gib`), and `run.sh status` shows the measured peaks.

**Astra: 22 GiB per process.**
- Memory:
  - after load: `CUDA allocated 15.8 GiB` in all 8 stored shard logs (`runs/external_baselines/logs/inhouse/astra/shard*.log`);
  - estimated peak: 19-20 GB (`astra/PREPROCESSING.md` section 5);
  - the stored run had 2 processes per GPU.
- Time:
  - stored run: 8 x 370 in-house volumes in 22.7-24.8 min, 3.9 s per volume at 2 per GPU, 3.24 process-hours;
  - here: 3 shards of about 985 volumes, about 1.1 h at 2 per GPU and 1.3-1.5 h at 3 per GPU;
  - host RAM: about 35 GB per process while loading.

**Ker: 12 GiB per process.**
- Memory:
  - after load: `GPU memory 7.8 GiB` in every stored shard log (`logs/rerun_fix/jmri_s*.log`);
  - with 18 processes on 4 GPUs (about 4.5 per GPU), the CTFB judge found no GPU with 49.9 GB free
    (`driver_jepa_inhouse.log`, 09:58-10:46). That is a lower bound of about 9-10 GiB per process, not an upper one: no
    peak was logged directly;
  - rerun_fix started each process at 10 GB free;
  - 224-px slice batches of 32 through the ViT-L and 384-token decoding of the 3B bf16 model add well under 1 GiB to
    the 7.8 GiB after load, so 12 GiB leaves about 2 GiB of headroom. Once a job runs, the orchestrator books
    max(`gpu_gb`, measured use, measured peak), and the smoke warns when a peak leaves less than 1 GiB.
- Time:
  - stored run: 22-24 s per volume per process at 2.5 per GPU, 31-35 s at about 4.5 per GPU;
  - here: 12 shards of about 246 volumes, about 1.6-1.8 h at 2-3 per GPU, about 20-22 process-hours.

**Totals.** About 25 GPU process-hours. On 4 free GPUs the simulated wall time is about 2 h with these EST_HOURS
(`tests/test_dag.py`). It assumes the VISTA gate is already done, which is true after the current launch.

## Tests (CPU, sandbox; synthetic in-house-like copies of public CT-RATE volumes)

```bash
cd external_baselines; W=$PWD/_work/tmp/zfix_base_astra_ker; export TMPDIR=$W/tmp; mkdir -p $TMPDIR
T=inhouse_rerun/zfix/base_astra_ker/tests
# inputs: valid_1001_a_1 (correct L,P,S / in-house-like L,P,I / odd P,L,I / odd0 P,L,S) + valid_1003_a_1 (2 copies)
/workspace/code/.venv/bin/python $T/make_inputs.py $W --odd valid_1001_a_1.nii.gz \
    valid_1001_a_1.nii.gz valid_1003_a_1.nii.gz
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 _work/envs/astra/bin/python $T/test_astra_orient.py $W      # 58 checks, ~3 min
bash -c 'source ker_vljepa_3b/env.sh; CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 "$PY" '$T'/test_ker_orient.py '$W   # 51, ~2 min
python3 $T/test_dag.py $W/dag                                                                     # 25 checks, ~10 s
rm -f $W/in/*.nii.gz; rm -rf $W/astra $W/ker                                                      # big copies
```

The input builder writes the copies with the in-house NIfTI writer (the `npz_or_dicom_to_nifti._convert_one`). It
also writes a test zfix table and header-code table, so `pick.py` works on the test cohort.

Results (2026-11-23): all pass.
- **Corrected path matches CT-RATE.** For every copy, the corrected path through each new runner's real loader gives
  exactly the CT-RATE reference input (`max|d| = 0`, `r = 1.000000`). This holds for the in-house-like copies and for
  odd in-plane headers.
- **Uncorrected path is reversed (positive control).** Two routes give the in-house-like and odd copies exactly
  z-reversed (r as is 0.58-0.62, r after flip 1.000000):
  - `--no-zfix`;
  - the stored route itself (`astra/infer.py --cohort inhouse`, `ker_vljepa_3b/infer_inhouse.py`).

  The two routes agree bit for bit.
- **Orientation check.** It passes. `orient.load`'s affine equals the affine the Ker loader reorients from.
- **End to end with a stub model.** It checks:
  - the raw-record fields;
  - Ker seeds `20261010 + crc32`;
  - the generation sha equals the dry-run sha;
  - progress, done, complete, merge and merged;
  - resume;
  - stale out dir: exit 3, and the done check fails;
  - failure record: exit 1, then the volume is recorded and the next run exits 0;
  - smoke-check, which fails on a tampered sha;
  - the refusals;
  - a job killed inside `ReportWriter.write` (raw record cut off): only its shard is not done, the merge refuses,
    and the re-run drops and regenerates the row.
- **Independent review re-check (2026-11-23).** Own nibabel-made copies of `valid_1003_a_1` (correct L,P,S;
  in-house-like L,P,I; odd P,L,I; and the in-house-like file with `flip_z=0` in the table) through both runners'
  dry runs, compared with a direct official `load_ct` / `infer_size.preprocess` call on the public file: corrected
  = reference exactly (r = 1.000000), `--no-zfix` and the `flip_z=0` row exactly z-reversed (r 0.578 Astra,
  0.566 Ker as is; 1.000000 after the flip). Scripts and logs: `_work/tmp/zfix_base_astra_ker/results/review_*`.
- **DAG.** The DAG test resolves this module together with the existing arms. With the registry merged, scoring emits
  `scoring.ih_<stem>.*` (`stage -> zfix_base.<a>.merge`, `rate87 -> scoring.canary_ih`). `orchestrate dry`
  (`IM_ARMS_DIR` symlinks, scratch work dir, `--no-check --no-preflight`) schedules all 21 jobs, and
  `only zfix_base` pulls in exactly `vista_zfix.*`.

## Outputs

- `runs/external_baselines/inhouse/<stem>/`:
  - `parts/<i>of<n>.{csv,raw.jsonl,run_config.jsonl}` (+ `failed.tsv`);
  - `reports.csv`, `rate_arm.csv` (`accnr,generated_report`, what `scoring/score.sh ih_stage` reads);
  - `merge_check.json` (coverage, provenance problems, `stored_identity`: flip_z=0 rows identical to the stored row,
    information only), `missing.tsv`.
- `runs/external_baselines/inhouse_rerun/zfix_base/<stem>/`:
  - `orient_check.json` (dry run);
  - `smoke/` (reports + `smoke_check.json`).
- `raw.jsonl` fields added to the stored ones:
  - `route` = `zfix`;
  - `flip_z`, `axcodes_header`, `axcodes_used`;
  - `input_sha16`, `input_shape`;
  - `peak_reserved_gib`, `peak_alloc_gib`;
  - Astra: `max_new_tokens`, `min_new_tokens`, `dtype`;
  - Ker: `ker_size`.

## Not verified here

- Nothing here has run on a GPU or on the real in-house NIfTIs; the sandbox has neither.
- Real peak memory and throughput are first measured by the smokes and the first shards.
- The 9 odd-header scans go through the corrected affine, so their in-plane header is trusted. Synthetic odd headers
  pass, but the real ones are unverified.
- For Astra, the flip_z=0 reports should mostly reproduce the stored ones: identical input and greedy decoding. Ker
  samples, so GPU nondeterminism may change them. `merge_check.json` shows the share.
