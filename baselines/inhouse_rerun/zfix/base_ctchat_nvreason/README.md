# zfix base_ctchat_nvreason: CT-CHAT and NV-Reason-CT on the in-house test cohort, orientation-corrected

Phase 1 (test cohort only, no train-cohort work, no fine-tuned arms). Two stored in-house rows are re-run on all 2,953
volumes of `inhouse_seg_manifest.csv`. The only change is the z orientation; NV-Reason-CT also takes the paper's CT-RATE
generation recipe (user decision, 2026-11-23).

| new stem | replaces | runner (unchanged, imported) | venv |
|---|---|---|---|
| `ct_chat_zfix` | `ct_chat` | `/workspace/code/evaluation/inference/run_ct_chat_inhouse.py` (encode, then generate) | `evaluation/.venv` |
| `nvreason_ct_zfix` | `nvreason_ct` | `/workspace/third_party/lexpert/scripts/nvreasonct_report_gen.py` (`main`) | `lexpert/.venv` |

The job group is `zfix_base`, defined in `../arms/zfix_base_ctchat_nvreason.py`. The registry entries are in
`../registry_base_ctchat_nvreason.py`; the integrator merges them into `registry.ARMS`.

## The orientation change

Both runners read the NPZ cache `/workspace/data/inhouse/preprocessed/<accnr>.npz` (image int16 [X,Y,Z], LPS
`direction`, `spacing`, `origin`). Both build `affine = direction @ diag(spacing) | origin`, tag it as LPS, and reorient by
it. For the 2,449 scans with `flip_z=1` in `orientation/zfix.tsv`, the header's third axis is wrong, so the stored rows saw
those scans upside down.

The fix is a runtime patch of the function that builds the affine. The affine goes through
`inhouse_rerun/orient.fix_affine(affine, accnr)`, which negates column 3 when `flip_z=1`. DataLoader workers fork, so
they inherit the patch.

- **CT-CHAT** (`ct_chat_zfix.py`): `MRIVolumeDataset.__getitem__`, whose affine is built at `run_ct_chat_inhouse.py:111-113`.
  The rest is the stored recipe:
  - preprocessing: LPS MetaTensor → `Orientation('SLP')` → `Spacing(1.5, 0.75, 0.75)` → [-1000, 1000] → [-1, 1] →
    crop/pad 240×480×480;
  - encoding: CTViT with `clip_visual_encoder.pth`, 8 loader workers;
  - generation: CT-CHAT `llama_3.1_8b` LoRA on `Meta-Llama-3.1-8B-Instruct`, the runner's prompt, batch 4, greedy
    (temperature 0), `max_new_tokens` 512.

  These are `run_inhouse_eval.sh` stages 3-4. The embeddings are image-derived, so they go under `<derived>`.
- **NV-Reason-CT** (`nvreason_zfix.py`): `lexpert.datasets._LoadMRINpz.__call__`, whose affine is built at
  `datasets.py:463-465`. The rest is lexpert's own path: `MRIHospitalDataset` over the parquet + `npz_dir` → MetaTensor
  with space LPS → the author's ImageLoader3D compose (`Orientationd('LPS')`, 2 mm, pad, chest anatomy crop, normalisation)
  → batched greedy `model.generate` from `nvidia/NV-Reason-CT` @ 386b93e.
  - Generation comes from the paper's CT-RATE row, as run by `rerun_fix/run_all.sh nv()`: `--config-name
    nvreasonct_report_ctrate_think ++max_new_tokens=2048`. That means thinking on, prompt `write a structured chest CT
    report`, `report_batch` 4, 6 loader workers and the same model block.
  - The dataset block is replaced by the one in `nvreasonct_report_inhouse.yaml` (name `inhouse`, parquet
    `/workspace/data/inhouse/explore/cohort_test.parquet`, `npz_dir`, `max_samples` 0). `hydra_argv()` builds this
    from both YAML files: it deletes the keys that only the CT-RATE dataset block has and copies the inhouse block. The
    composed config is in `raw/hydra/<tag>/.hydra/config.yaml`.
  - Extraction: Findings+Impression with `report()` in `tools.py`, a verbatim copy from `run_all.sh merge_nv`. Applied to
    the paper's CT-RATE JSONL, it reproduces `ctrate/nvreason_ct_fix/reports.csv` 1,564/1,564 rows exactly.
  - The stored in-house row used thinking off, 1,024 tokens and findings-only extraction. Those settings are not used here.

**Cohort restriction.** Volumes come from `inhouse_seg_manifest.csv` (2,953 volumes); the zfix table must cover all of them.
The CT-CHAT manifests are `experiment_inhouse/volume_manifest.csv` rows (accnr, PatientID, npz_path) in cohort order. For
NV-Reason-CT, the parquet's 3,001 scans are filtered in `_build_dataset`. The filter keeps parquet order, asserts that this
equals the cohort manifest order (so shard i/n is `cohort[i::n]`), and asserts that the NPZ paths match the volume
manifest. The 48 non-manifest scans of the old runs are dropped.

**Recording only** (tensors and text are not affected):
- Provenance per volume: the flip_z applied in the worker, plus the header and used axis codes. CT-CHAT writes
  `parts/encode_<tag>.jsonl`; NV writes `raw/shards/zfix_prov_shard<i>_of<n>.jsonl`.
- Failure records follow `shard_failures.py`. A DataLoader or host error that says nothing about the volume (dead
  worker, shared memory, too many open files, disk full: `tools.infra_error`) is never recorded as that volume's
  failure. The runner exits 2 (infrastructure) and the job retries, so NV-Reason-CT never marks a readable scan as
  permanently skipped because of a host problem.
- Run records go to `parts/<tag>.runs.jsonl`. Each holds the recipe, the sha256 of the code and the zfix table, package
  versions, and the GPU peak (torch `max_memory_reserved`/`allocated` plus nvidia-smi per-process samples).

Nothing is written into the trees. `output_dir` and `hydra.run.dir` point into the new out dir, python runs with `-B`,
and the test checks that `lexpert/outputs` stays unchanged.

## Jobs

| job | gpu_gb | deps | what |
|---|---|---|---|
| `zfix_base.ctchat.smoke` | 22 | (cfg `zfix_job`) | 3 `pick.smoke_volumes()`: probe + encode + generate (strict) + `smoke-check` |
| `zfix_base.ctchat.encode.s{0,1}` | 14 | smoke | CTViT embeddings of `cohort[i::2]` (1,477 / 1,476) |
| `zfix_base.ctchat.gen.s{0,1}` | 22 | encode.s<i> | CT-CHAT reports → `parts/<i>of2.csv` |
| `zfix_base.ctchat.merge` | CPU | gen.*, `vista_zfix.sanity` | `tools.py merge --arm ctchat` |
| `zfix_base.nvreason.smoke` | 22 | (cfg `zfix_job`) | 3 smoke volumes: probe + generation + extraction + `smoke-check` (recipe too) |
| `zfix_base.nvreason.gen.s{0..5}` | 22 | smoke | `++shard=i ++num_shards=6` (493/492 scans) |
| `zfix_base.nvreason.merge` | CPU | gen.*, `vista_zfix.sanity` | `scripts.nvreasonct_report_merge`, then `tools.py merge --arm nvreason` |

- **Shard done check** (`tools.py done`): every volume of `cohort[i::n]` has its output, made under the current flip_z
  decision of the table (checked against the provenance), or it is a tolerated recorded failure. A recorded failure has
  2 failed runs and there are at most max(1, 1%) of them; `ZFIX_BASE_ALLOW_MISSING=<n>` raises the cap. A volume that was
  never attempted keeps its shard not done. `progress` prints `<done>/<total>`. Done checks exit 1 quietly where the
  derived tree is unreadable.
- **Retries:** 2 for shards, 1 for smokes and merges.
- **Re-runs inside a job:** CT-CHAT re-runs its runner once right away when it exits 1 (volumes failed). NV-Reason-CT
  runs up to 3 times: a volume that failed twice gets a marker line `{"zfix_failed": ...}` in the shard JSONL. The
  generator's own resume skips it, and the patched loader gives it a 2×2×2 placeholder instead of reading it again.
- **Runner exit codes:** 0 done, 1 volumes failed (not yet tolerated), 2 infrastructure, 3 outputs made under another
  zfix decision (move the out dir away).
- **Unreadable NPZ in CT-CHAT:** the runner's own try/except covers only preprocessing and encoding. A DataLoader
  exception would end the whole shard, so it is attributed to the volume that the in-order loader was about to deliver,
  recorded, and skipped.
- **EST_HOURS lines** for `orchestrate.EST_HOURS`: `zfix_base_ctchat_nvreason.EST_HOURS` (smokes 0.25/0.3, encode 0.5, CT-CHAT gen
  1.0, NV gen 1.3).

## Memory and time

No GPU peak of these runners was ever logged. The stored runs, the CT-RATE re-runs and lexpert's logs hold none. The
budgets therefore combine the launch reservations this code already ran under with weight and KV arithmetic. Every smoke
records the real peak in `<work>/zfix_base/smoke/<stem>/smoke.json` (`gpu_peak`), and `run.sh status` shows each job's
measured peak.

| process | gpu_gb | evidence |
|---|---|---|
| CT-CHAT generate | 22 | Llama-3.1-8B fp16, 16.1 GB, plus the non-LoRA / projector weights (1.1 GB file). KV: batch 4 × (256 pooled image tokens + ~40 + 512) × 128 KiB = 0.4 GB. `run_inhouse_eval.sh` budgets "CT-CHAT ~20 GB" (1 CT-CHAT + 1 Merlin per GPU ran on 2026-05-24). `run_all.sh` reserved 32 GB for encode+generate. |
| CT-CHAT encode | 14 | CTViT weights are 120 MB. The 240×480×480 fp32 input is 221 MB; attention runs over 24 frames × 576 tokens; MONAI resampling on the GPU. The estimator's 12 GB plus margin. |
| NV-Reason-CT | 22 | 10.6 GB bf16 checkpoint (5.32 B parameters, loaded offline in the test). KV: 8 full-attention layers × 4 KV heads × 256 dims = 32 KiB/token; × 4 × (13,824 + ~40 + 2,048) = 2.1 GB. Prefill activations 2-4 GB. `run_all.sh` ran this exact recipe with 22 GB per shard, 2 per GPU, on 2026-10-12. |

Measured rates:
- **CT-CHAT encode:** 0.69 s per volume per process (2,999 embeddings in 8.6 min with 4 processes, 2026-05-24).
- **CT-CHAT generate:** 5.3 s per batch of 4 alone, 9.5-10 s shared (2026-10-12 CT-RATE re-run, 1,564 reports in 53 min).
- **NV-Reason-CT, thinking on:** 5.51 s per scan alone (2026-10-08) and 8.2-9.2 s per scan with 2 per GPU (2026-10-12).

Per shard:
- CT-CHAT encode: about 0.3 h alone, about 0.6 h shared.
- CT-CHAT generate: about 0.55 h alone, about 1.0 h shared.
- NV-Reason-CT: about 0.75 h alone, 1.1-1.6 h shared.

Total: about 2.3 GPU process-hours for CT-CHAT and 5-7.5 for NV-Reason-CT. The dry simulation, with the EST_HOURS lines,
4 GPUs and `only zfix_base`, gives 2.1 h from scratch, including vista_zfix.

## Gates

- **Smoke** (gates every shard). Each smoke runs on `pick.smoke_volumes()`: a flip_z=1 L,P,I scan with a '-' name, a
  flip_z=0 L,P,S scan and one odd header code.
  1. The probe records each volume's orientation signature in `orientation.json`: flip_z, header and used axis codes, and
     the corrected vs the header-based input. For flip_z=0 the two must be identical (the fix is a no-op). For flip_z=1
     they must differ while the S mirror matches (`mean_abs_mirror < 0.25 * mean_abs_same`).
     - CT-CHAT compares at the CT-CLIP input.
     - NV-Reason-CT compares at the oriented, 2 mm, padded stage, because the chest anatomy crop may pick a different
       window on an upside-down scan. The mirror relation of the model input itself is recorded as `model_*`.
     - The content cue compares the S profile with the CT-RATE path of the same model on valid_1001_a_1. It is
       information only.
     - Coronal PNGs and profiles go to `<derived>/zfix_base_ctchat_nvreason/<stem>/smoke/probe/`.
  2. Strict generation of the 3 volumes.
  3. `tools.py smoke-check` requires 3 English reports, provenance flip_z equal to the table, the mirror relation, and the
     recipe (NV). It writes `smoke.json` with the GPU peaks and `smoke.ok`, which is stamped with the table's sha256 and
     the pick.
- **Orientation gate:** both merges wait for `vista_zfix.sanity`, like the existing in-house merges. Generation does not
  wait for it.
- **Merge** (`tools.py merge`):
  - at most max(1, 0.5%) of 2,953 volumes missing (14), listed with their reasons in `missing.tsv` and
    `merge_check.json`; there is no padding (scoring pads);
  - no rows outside the cohort;
  - every row's input recorded under the table's current flip_z;
  - every generation run record carries the stored recipe (CT-CHAT) or the CT-RATE recipe (NV);
  - CT-CHAT: duplicates keep the first shard's row (= `run_inhouse_eval.sh`), and empty rows count as missing;
  - NV: the merged JSONL must match the shard files.

  `merged` (the done check) re-verifies the sha256 of the outputs, the parts and the table.

## Outputs

- **Text:** `runs/external_baselines/inhouse/<stem>/`, holding `reports.csv` (VolumeName, generated_report, cohort order),
  `rate_arm.csv` (accnr, generated_report: what `scoring.ih_<stem>.stage` reads), `merge_check.json`, `missing.tsv`,
  `manifests/`, `parts/` and (NV) `raw/`.
- **Smoke records (text):** `<work>/zfix_base/smoke/<stem>/`.
- **In-house image-derived files:** only under `<derived>/zfix_base_ctchat_nvreason/`: `ct_chat_zfix/embeddings`, `*/smoke/`, and
  `tmp/` (TMPDIR/TEMP/TMP of every job, umask 007).

The reports are English, as in the stored rows. Scoring is the standard in-house path (`arms/scoring.py`) and needs no
flags.

## Tests (CPU; synthetic in-house-like copies of the public CT-RATE volume valid_1001_a_1)

```bash
B=/workspace/code/baselines/inhouse_rerun/zfix/base_ctchat_nvreason
W=/workspace/code/baselines/_work/tmp/zfix_base_ctchat_nvreason
/workspace/.venvs/lexpert/bin/python -B $B/tests/make_inputs.py          # rebuilds $W/inputs (~190 MB; delete after)
(cd /workspace/code/evaluation && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 TMPDIR=$W/tmp \
   .venv/bin/python -B $B/tests/test_ctchat_orient.py)                         # ~6 min (real CTViT on CPU), 27 checks
(cd /workspace/third_party/lexpert && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 TMPDIR=$W/tmp HF_HOME=/workspace/.cache/huggingface \
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_MODULES_CACHE=$W/hfmod .venv/bin/python -B $B/tests/test_nvreason_orient.py)  # 25
python3 -B $B/tests/test_tools.py      # 26 checks
python3 -B $B/tests/test_dag.py        # 27 checks (scratch IM_ARMS_DIR / IM_WORK under $W/dag)
# offline weights (HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1): test_offline_cache.py nv (lexpert venv) | ctchat (evaluation venv)
```

`make_inputs.py` builds these volumes:
- `zt_ok`: the header agrees with the data (flip 0).
- `-zt_ih`: the same pixels with direction column 3 negated, i.e. an L,P,I header over inferior→superior data (flip 1).
- `zt_ihraw`: a link to the `-zt_ih` file with flip 0, which is the stored rows' header-based path through the same code
  (the positive control).
- `zt_bad`: a corrupt file.
- `zt_extra`: not in the cohort.

Results:
- **`test_ctchat_orient.py`** runs through the wrapper's main, the real `MRIVolumeDataset` / `_gpu_preprocess_inhouse` and
  the real CTViT on CPU. The CT-RATE reference is `run_ct_chat.CTVolumeDataset` + `_gpu_preprocess` with slope 1 and
  intercept 0.
  - Corrected `-zt_ih` and `zt_ok` match the reference without a flip: r = 1.0000, mean|diff| 0.0002.
  - `zt_ihraw` is best matched by the D flip (r = 1.0000; unflipped r 0.66), and the unpatched runner gives exactly that
    input.
  - Embeddings: corrected = `zt_ok` bit-identical; r vs the reference embedding is 0.986 corrected vs 0.613 header-based.
  - Also covered: provenance and axis codes, failure record and tolerance, probe (mirror and content cue), and generate
    with a stub LLaVA (re-generation of empty rows, failure record), merge, merged, a changed table, and refusal of
    stale embeddings (exit 3).
  - The test uses 0 loader workers because the sandbox forbids torch's worker sockets. CTViT hardcodes `cuda`, so the
    test gives its modules a CPU torch proxy.
- **`test_nvreason_orient.py`** runs lexpert's real generator main loop with the real author compose, a stub extractor
  without the 10 GB model, and a stub scorer. There are two references: the paper row's CT-RATE path (`G.main` +
  `nvreason_gen_fixed.py`) and `loader.load_image`.
  - Corrected `-zt_ih` and `zt_ok` match without a flip: r = 1.0000, mean|diff| 0.0000.
  - `zt_ihraw` is an exact S flip (positive control).
  - The scorer received thinking on, 2,048 tokens and the prompt.
  - `zt_bad`: the runs exit 1, 1, 0, then it gets a marker.
  - Also covered: the cohort restriction, provenance, done checks, the merge with Findings+Impression extraction, merged,
    a changed table, probe, smoke-check and smoke-done, the composed config, and that nothing was written into lexpert.
- **`test_tools.py`:** extraction parity 1,564/1,564 with the paper's CT-RATE CSV, the real cohort (2,953; 48 excluded;
  shards partition), and the done and merge semantics.
- **`test_dag.py`:** the job structure, `bash -n`, the full DAG resolve with the running launcher's arms (202 jobs),
  scoring jobs for both stems with the registry merged in memory, `orchestrate.py dry --no-check --no-preflight` (full and
  `only zfix_base`), and the done and progress commands.
- **`test_offline_cache.py`:**
  - `nv`: `NVReasonCTExtractor` (processor + 5.32 B-parameter model) loads offline from `/workspace/.cache/huggingface`
    (snapshot 386b93e = refs/main), and the thinking prompt renders.
  - `ctchat`: CT-CHAT `load_pretrained_model` on CPU, offline, with the run's local paths (8.05 B parameters after
    the LoRA merge, 86 s).

Large test files are in `_work/tmp/zfix_base_ctchat_nvreason/inputs` (two 112 MB NPZ copies of the public volume). Delete them when
they are no longer needed.

## Not verified (needs the GPU host and the in-house data)

- Real GPU peaks and in-house throughput: the smoke records them.
- The probe on the real smoke volumes. NV-Reason-CT's anatomy crop can move the model-input window on upside-down scans;
  the gate therefore uses the pre-crop stage.
- That the parquet order filtered to the cohort equals the manifest order. This is true for the stored JSONL's id order
  and asserted at run time.
- The evaluation venv (transformers 5.5.4, installed 2026-04-20) and the lexpert code (embeddings.py / extract.py edited
  2026-09-30 13:50) are the current versions. The paper's CT-RATE rows ran on them; the stored in-house rows ran before
  those code edits.
