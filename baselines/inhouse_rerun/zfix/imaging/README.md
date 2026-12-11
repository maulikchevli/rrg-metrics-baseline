# zfix imaging: COLIPRI no-FT in-house arms with the full orientation fix

Phase-1 re-run of the three in-house image-token rows on the 2,953-scan test cohort (no train-cohort work, no fine-tuned
arms). Job group `zfix_img`, arms module `../arms/zfix_img.py`, registry entries `../registry_img.py`.

| new stem | replaces (image_route/inhouse, 2026-10-11) | CT-RATE checkpoint (unchanged) | sidecar |
|---|---|---|---|
| `global_noft_zfix` | `global_noft_imgfix` (2,999 rows) | `perceiver_qwen3vl_2b_ddp4` | none |
| `anat_noft_zfix` | `anat_noft_imgfix` (2,951 rows) | `anatomical_medarc_selectmerge_qwen3_5_2b` | v2 (63 VISTA slots) |
| `lesion_noft_zfix` | `lesion_noft_imgfix` (2,951 rows) | `anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion` | v3 (61 VISTA + 3 lesion slots) |

## The single orientation change

The stored rows were made by `image_route/inhouse`: tokens from `extract_ofix.py`, which fixed only the x/y mirror of the
NPZ affine (LPS read as RAS), and mask sidecars `emb/inhouse_weights_v2` / `v3` from VISTA labels and lesion masks that went
through the same wrong header. So the 2,449 flip_z=1 scans (L,P,I header, data inferior to superior) reached the encoder
upside down, together with their sidecars. The imgfix gate (`check_align.py`) could not see this, because tokens and
sidecars were flipped together.

Here everything is the stored recipe except:
- **Tokens.** The affine is `orient.fix_affine(diag(-1,-1,1,1) @ _affine_lps(z), accnr)`. This is the x/y fix of imgfix
  plus the z fix of `inhouse_rerun/orient.py`, which negates direction column 3 when `zfix.tsv` says flip_z=1. For
  flip_z=0 it is exactly imgfix's affine. `extract_tokens.py` runs the original
  `image_route/inhouse/scripts/extract_inhouse_colipri_embeddings.py` `main()` unchanged: NPZ read, `tio.ScalarImage`, `preprocess_ct`
  (192^3 at 2 mm), frozen `ColipriEncoder` under bf16 autocast, resume logic, output `<acc>.pt = {"tokens": (13824, 768)
  bf16}`. Only `_affine` is swapped, and it gets the accnr from the NpzFile being read. The NPZ axes are the NIfTI axes
  (`inhouse_seg/npz_or_dicom_to_nifti.py`), so the NIfTI-based table applies to NPZ direction column 3.
- **Sidecars.** The masks come from the corrected sources:
  - VISTA labels come from `vista_labels.label_path(acc)`. That is the vista_zfix re-segmentation for flip_z=1, which
    already carries the corrected affine and is never flipped twice, and the original label for flip_z=0.
  - Lesion masks (v3 slots 61-63) come from `zfix/seg/paths.py` `lung_mask_dir(acc)`, with the corrected affine in the
    files.
  - Both go through the original `extract_inhouse_weights_v3.py` code: its `_init`, `build_mask_transform`,
    `mask_to_patch_weights` and `_lesion_row`, with the same payload format and labels-yaml stamp.
- **Cohort restriction.** All 2,953 manifest scans are used.
  - The 48 non-manifest rows of `inhouse_test_reports.csv` are dropped (the stored global arm had them).
  - The 2 manifest scans that file lacks (`<scan-id>`, `<scan-id>`; the stored arms had no row for them) are
    appended at the end of the generation order, with a placeholder reference text. Generation reads vision inputs only.

Unchanged: the eval configs. Each twin `W/configs/<cfg>_inhouse_eval_zfix.yaml` differs from
`image_route/inhouse/configs/<cfg>_inhouse_eval_ofix.yaml` only in `val_reports_csv`, `embeddings_dir_val` and
`weights_dir_val`; prep.py asserts this. Also unchanged:
- checkpoints;
- decoding: greedy, 512 new tokens, batch 32, with batch 8 only if infer.py fails at 32 (as `run_arm_ofix.sh gen()`);
- the venv (repo `.venv`), `PYTHONPATH=image_route/inhouse`, `cwd=image_route/inhouse`, `HF_HOME=/workspace/data/hf_cache`,
  `OMP_NUM_THREADS=4` and `expandable_segments`;
- the stored order of `inhouse_test_reports.csv`, so the anat/lesion batches equal the stored ones up to the appended scans;
- the `to_csv.py` rule for `rate_arm.csv`.

Generation is not sharded: one process per arm, as stored.

## Jobs (W = `<work>/zfix_img` text, D = `<derived>/zfix_img` image-derived, group-only)

| job | kind | deps | what |
|---|---|---|---|
| `zfix_img.prep` | CPU | (zfix job) | `cohort.tsv`, `gen_order.txt`, val CSV (D/gen, German reference text), 2 token shards, smoke list (`pick.smoke_volumes()`), config twins, `prep.json` (shas incl. checkpoints) |
| `zfix_img.smoke_tokens` | GPU 12 | prep | the 3 smoke scans through the real extractor (fresh dirs) + `gate_tokens.py --smoke` -> `W/smoke/smoke_tokens.json`: per scan flip_z applied vs table, S-sign of the corrected axis 3, and 3 orientation signatures of the model input; passes iff every scan is upright by majority. Gates the shards |
| `zfix_img.tok.s0`, `.s1` | GPU 12 | smoke_tokens | ~1,477 scans each; resume per scan; a failing scan re-runs once, then is a recorded failure (<= max(1, 1%)) |
| `zfix_img.sidecar_v2` | CPU heavy | prep, `vista_zfix.sanity` | 2,953 v2 sidecars, 24 workers, NIfTI-header check `vista_labels.load_checked(acc, orient.load(nifti))` |
| `zfix_img.sidecar_v3` | CPU heavy | + `zfix_seg.sanity` | v3; each lesion mask must lie in the corrected world box of the scan (IoU >= 0.6 and above the raw-header box), otherwise the scan fails |
| `zfix_img.smoke_global` | GPU 30 | smoke_tokens | generation over one full batch of 32 (the 3 smoke scans repeated); records peak GPU memory |
| `zfix_img.smoke_anat` / `smoke_lesion` | GPU 30 | + `vista_zfix.sanity` (+ `zfix_seg.sanity`) | smoke v2 / v3 sidecars + their gate, then generation |
| `zfix_img.gate_tokens` | CPU heavy | tok.* | new z gate (below), coverage, reproduction of the stored tokens |
| `zfix_img.gate_v2` / `gate_v3` | CPU | tok.*, sidecar_v* | sidecar organ z order + laterality, coverage, `image_route/inhouse/check_align.py --n 120` unchanged |
| `zfix_img.gen_<arm>` | GPU 30 | gate_tokens (+ gate_v2 / v3), smoke_<arm> | `infer.main()` on the 2,953 -> `D/gen/<arm>_noft.jsonl` + `W/gen/<arm>_noft.json` |
| `zfix_img.merge_<arm>` | CPU | gen_<arm>, `vista_zfix.sanity` | `runs/external_baselines/inhouse/<stem>/{reports.csv, rate_arm.csv, merge_check.json, missing.tsv, gen_record.json}` |

Scoring comes from `arms/scoring.py` once `registry_img.ARMS` is merged into `registry.ARMS` (18 jobs, `scoring.ih_<stem>.*`).

**Done checks** (`zimg.py`, stdlib only, read only):
- token shard: every scan has a status row `ok` whose file size and mtime match, with the table's flip_z and the table's
  sha256, or is a recorded failure;
- sidecars: the same, plus `summary.json` ok;
- gates and smokes: `passed`, current table, input status files unchanged;
- generation: jsonl sha, config sha, and the fingerprint of the token / sidecar status files it ran on;
- merge: `merge_check.json` ok and the CSV shas.

A changed table, re-extracted tokens or rebuilt sidecars therefore make everything downstream re-run. Tokens and
sidecars made under another table are deleted before reuse (provenance stale guard).

## Gates

- **Token z gate (new; `gate_tokens.py`).** It checks three header-free signatures, each upright when the scan matches
  CT-RATE better as is than z-flipped:
  - encoder input: the bone (>= 400 HU) z-profile vs the CT-RATE template;
  - tokens: the token z-profile vs the CT-RATE token template;
  - probe: CT-RATE organ probes, lungs above liver.

  It passes only if all of these hold:
  - the token and probe signatures are upright in >= 95% of each flip_z stratum, and the strata differ by <= 4 points
    (both calibrated on real in-house tokens, see below);
  - the input signature is upright in >= 80% of each stratum. It is calibrated on CT-RATE only, because the in-house
    encoder inputs are unreadable in the sandbox. So it is a backstop against gross errors (an upside-down stratum scores
    about 0-5%), and its stratum gap is recorded but not gated: a field-of-view difference between in-house scanners must
    not block a correct run. It adds no detection power, since the token signatures come from the same encoder input.
    (Reviewer change, 2026-11-23: the builder had the 95% / 4-point rule for all three.)
  - laterality (liver right of spleen) >= 95%;
  - coverage: at most 14 missing, all recorded;
  - real-data reproduction: 40 flip_z=0 scans equal the stored imgfix tokens (median cosine >= 0.99), and for 40 flip_z=1
    scans the new tokens match the stored ones z-reversed in >= 95%.
    - The encoder is not exactly flip-equivariant at the patch level. A real-data analog shows the rule still holds: the
      pre-imgfix tokens (`emb/inhouse`, x/y-mirrored input) against the imgfix tokens (`emb/inhouse_ofix`), 30 scans, with the
      same rule using an x+y flip, matched in 30/30 (median r 0.918 flipped vs 0.699 as stored).

  Calibration (sandbox, 2026-11-23):

  | input | input signature | token signature | probe |
  |---|---|---|---|
  | held-out CT-RATE validation | 297/300 | 295/300 | 99% |
  | stored imgfix tokens, flip_z=0 | | 99% | 99% |
  | stored imgfix tokens, flip_z=1 | | 0.5% | 0.0% |
  | the same flip_z=1 tokens, z-flipped in memory | | 99.5% | 100% |

  So the gate fails on the stored tokens, which is what it is for.
- **Sidecar z-order gate (new; `gate_sidecars.py`).** The lung occupancy centroid must lie above the liver's on the RAS
  grid in >= 97% of each stratum, the strata may differ by <= 3 points, and the liver must lie right of the spleen in
  >= 95%. Stored v2 sidecars: L,P,S 99.8%, L,P,I 0.08%.
- **check_align.py.** The existing gate, unchanged; it does not use `--require-like` (the 48 dropped scans would trip
  it). Coverage is checked against the cohort instead.
- **Smokes.** Per scan, the majority of the 3 token signatures must say upright and flip_z must match the table. The
  smoke sidecars must have the lungs above the liver. Each generation smoke needs a non-empty report per scan.

## Memory and time

- **GPU memory.** No imaging run ever logged GPU memory (`image_route/inhouse`, `runs/nvreason_ct_inhouse`). The budgets
  are the stored scheduler's reservations, which held under the co-location measured in
  `image_route/inhouse/logs/orchestrator.log` (2026-10-11) on 93 GiB H100 NVL cards:
  - extraction 12 GB: 2 extraction processes + 1 generation on GPU 0, 10:03-10:27;
  - generation 30 GB: noft_lesion + noft_anat + ext_train0 together on GPU 3, 09:54-10:22.

  The smoke generations run one full batch of 32 and record `torch.cuda.max_memory_allocated/reserved`, and the launcher
  records `peak_mib`. Check both in the first hour.
  - Risk: the co-location record only shows two generations plus one extraction fitting in 93 GiB, so each generation is
    at most about 40 GiB. If a generation needs more than 30 GiB and the launcher packs three on one GPU, the batch-32 run
    can OOM. The job then falls back to batch 8, as `run_arm_ofix.sh` did. That changes batching but not decoding, and
    `merge_check.json` records `batch_size`. If the smoke peak is above about 28 GiB, raise `zfix_img_gen_gb` in cfg.
- **Time.** All of it is measured in `image_route/inhouse`:
  - extraction: 0.36-0.40 scans/s per process with 2-3 processes per GPU, so ~1.1 h per shard and 2.2 process-hours;
  - generation: 0.37-0.43 h alone, 0.70 h with 3 processes per GPU;
  - sidecars: CPU, ~0.5-1 h with 24 workers (no measured timing for the pooled builder);
  - gates: a few minutes.

  From start to the 3 merges: about 2 h (prep -> smoke ~5 min -> shards 1.1 h -> gate -> generation 0.4-0.7 h). The lesion
  branch also waits for `zfix_seg.sanity`. GPU process-hours: ~4.2.
- **Suggested `orchestrate.EST_HOURS` entries:** `zfix_img.EST_HOURS` in the arms module.

## Outputs

- `runs/external_baselines/inhouse/<stem>/`:
  - `reports.csv` (VolumeName, manifest order) and `rate_arm.csv` (accnr): the scoring format, at most 14 missing, no
    padding;
  - `merge_check.json`: coverage, missing scans with reasons from the token / sidecar failure records, flip_z counts,
    batch size, peak GPU memory, config / checkpoint / jsonl shas;
  - `missing.tsv` and `gen_record.json`.
- `W/` (text): `prep.json`, `gates/*.json`, `gates/tokens_per_volume.tsv` (per-scan signatures), `smoke/*.json`,
  `tokens/` (`prov/`, `status/`, `failed/`), `sidecars/<v>/`, `gen/*.json`.
- `D/` (restricted): tokens, sidecars, smoke data, val CSV + raw jsonl (both carry the German reference text), `tmp/`.

Nothing is written under `image_route/inhouse` or `image_route/inhouse`. Both are only read: code, configs, stored tokens / sidecars
for the reproduction checks, and `check_align.py` / `align_probe.npz`.

## Tests (CPU, sandbox; scratch under `baselines/_work/tmp/zfix_img/`)

```bash
cd baselines/inhouse_rerun/zfix/imaging; P=/workspace/code/.venv/bin/python
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 $P tests/test_e2e_synthetic.py   # ~3-5 min
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 $P tests/test_real_data.py      # ~1 min
PYTHONDONTWRITEBYTECODE=1 python3 tests/test_dag.py                                             # ~1 min
```

- **`test_e2e_synthetic.py`.** Synthetic in-house-like copies of CT-RATE `valid_1000_a_1` (`tests/synth.py`: same
  pixels, direction column 3 negated) go through every real runner. Only the encoder is a shim: it records its input and
  answers with the CT-RATE tokens in that orientation. The LLM is a CPU fake inside the real `infer.main()`. Results:
  - the corrected encoder input reproduces the CT-RATE reference tensor: r = 1.000000, best unflipped, mean|diff|
    3.1e-4;
  - the uncorrected path, i.e. the stored imgfix pipeline, comes out z-reversed (positive control: best '--z', unflipped
    r = 0.625);
  - the sidecars equal the stored builder's output on the true-header label bit for bit, and the raw-header label gives
    the liver above the lungs;
  - a lesion mask on the raw header fails its scan;
  - the smoke and organ-order gates fail the control scan, while `check_align.py` passes with it (it cannot see the
    shared header error);
  - stale guard and resume, failure record, `merge` == `to_csv.py`, and the done checks all work.
- **`test_real_data.py`** (stored data, read only, in memory):
  - `compute()` reproduces the stored v2 sidecars and the v3 slots 0-60 bit for bit for flip_z=0 scans;
  - the corrected flip_z=1 sidecars from the vista_zfix labels are 100% upright, against 0% for the stored ones;
  - the token gate passes on CT-RATE, fails on the stored imgfix tokens, and passes once the flip_z=1 tokens are flipped.
- **`test_dag.py`.** `jobs(cfg)` against the 188 existing jobs, with a stub `zfix_seg.sanity` and the registry merged in
  memory; `bash -n`; done checks create nothing; `orchestrate.py dry --no-check --no-preflight` with `IM_ARMS_DIR`
  symlinks.

## Not verified (no GPU, in-house NPZ / NIfTI / lung masks hidden in the sandbox)

- real peak memory;
- in-house throughput;
- whether the 2 appended scans have an NPZ (if not, they are recorded failures and the merge lists them as missing);
- the zfix_seg lesion masks' headers (the world-box check decides on the host);
- the real-data reproduction margins of `gate_tokens` (cosine vs stored imgfix tokens).
