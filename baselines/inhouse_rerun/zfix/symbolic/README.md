# zfix symbolic component (job group `zfix_sym`)

Re-runs the three non-fine-tuned in-house symbolic rows on all 2,953 test scans. Each row keeps its stored recipe.
There is one change: the orientation of the inputs. For the 2,449 scans whose NPZ/NIfTI header has a wrong third axis
(L,P,I header, data running inferior to superior), every image, mask and label now reaches the pipeline the right way
up. Phase 1 only: no train cohort, no fine-tuned arm (the in-house-FT trained writer comes later).

| new stem | replaces (stored row) | paper row | output language |
|---|---|---|---|
| `symbolic_raw_zfix` | `symbolic_raw_fixed_ofix` | Template | English |
| `symbolic_prompt_zfix` | `symbolic_prompt_fixed_s_ofix` | Prompted writer | German (BEFUND) |
| `symbolic_ctrate_noft_zfix` | `symbolic_ctrate_noft_full_ofix` | Trained writer, FT = no | English |

Files:
- `zfix/arms/zfix_sym.py`: `jobs(cfg)` for the launcher.
- `zfix/registry_sym.py`: the entries to merge into `registry.ARMS`.
- This directory: the runners, the README and `tests/`.

All external code is imported or run unchanged and read only: `runs/symbolic_loc`, the `report_writer`,
`measurement_benchmark`, `inhouse_seg/symbolic` and `lexpert`. `common.PINNED` stores the sha256 of every external file the
recipe runs. Every job refuses to start if one of them changed. All of them predate the stored ofix run of 2026-10-11.

## Where things go

| what | where |
|---|---|
| worksheets, records, provenance, gate records, per-study reports, run-dir CSVs, `index.json` (text) | `runs/symbolic_zfix/` |
| COLIPRI embeddings, probe pool, smoke embeddings, temp files (in-house image-derived) | `<derived>/zfix_sym/` (`embeddings/`, `pools/`, `smoke/`, `tmp/`) |
| per-organ VISTA split | `ZP.split_dir(acc)` = `<derived>/zfix_seg/mask_split/<acc>/` |
| scoring hand-off | `runs/external_baselines/inhouse/<stem>/{reports.csv, rate_arm.csv, merge_check.json, missing.tsv}` |

Nothing is ever written into `runs/symbolic_ofix`, `runs/symbolic_loc`, `rate_de`, the repos or the old mask tree.
Every job exports `TMPDIR/TEMP/TMP=<derived>/zfix_sym/tmp` and runs with umask 007.

## The pipeline and the orientation change

1. **VISTA split** (`split_vista.py`, job `split`). Same call as the stored split
   (`split_vista_all.py` -> `vista_adapter.split_vista_multilabel(label, dir, TS_TO_VISTA)`: 25 uint8 masks).
   - Change: the label comes from `vista_labels.label_path`. For flip_z=1 that is the vista_zfix re-segmentation with the
     corrected affine; otherwise it is the original label.
   - The label is checked against the corrected CT grid before splitting.
   - Each split is stamped with the label, the zfix sha256 and the index sha256. A stale split is redone. The old
     `split_vista_all.py` skipped any dir that already had `aorta.nii.gz`.
2. **Worksheets** (`worksheets.py`, jobs `worksheets` + `ws_gate`). Same recipe as the stored worksheets:
   `text_route/pipeline/rebuild_records.py` (= `record.py` main with every array reoriented to closest canonical on the CT
   grid), with record.py's default COLIPRI/ext npz and OMP 2. It is imported unchanged. The changes:
   - The CT is read through `orient.load` at both places rebuild_records reads it: the reference grid and `load_ct_hu`.
     This uses a nibabel shim local to rebuild_records' namespace. `nibabel.load` itself is never patched.
   - Masks: the manifest's `mask_dir` is `ZP.lung_mask_dir(acc)` (effusion and nodule masks from the zfix seg component,
     same file names). The 25 VISTA organ names are routed to `ZP.split_dir(acc)` through `mio.ts_mask_path`.
   - Stale-mask guard: if a mask sits on the canonical grid of the uncorrected header (flip_z=1), the volume fails with
     "stale mask". Any other off-grid mask is resampled as rebuild_records always did, and counted.
   - Provenance per record goes to `records_test_v2.prov/<acc>.json`: flip_z, raw and corrected axcodes, the CT reads,
     every mask with its grid status, and the input stats.
   - A record is current only if its inputs are unchanged. Failures go to `records_test_v2.fail/`.
   - Done check: every worksheet is current, or its volume is a recorded failure (`records_test_v2.fail/<acc>.json`,
     cleared before each rebuild, so a killed run is never done), at most max(1, 0.5%) = 14 of them. A stale-mask
     failure is never tolerated: it means a seg or VISTA product still sits on the uncorrected header.
   - `ws_gate` (retries 0) checks each flip_z stratum separately:
     - share of upper-lobe nodules in the upper third >= 0.85, and of lower-lobe nodules in the lower third >= 0.85;
     - median aorta arch minus median descending >= +1.5 mm.
   - `ws_gate` also runs a positive control: the stored ofix worksheets must fail in their flip_z=1 stratum. Measured on
     them: flip_z=0 passes with 0.94 / 0.93 / +4.5 mm; flip_z=1 fails with 0.72 / 0.75 / −6.8 mm, because the "arch" of an
     upside-down worksheet is the lowest 20 mm.
3. **Classifier block**, COLIPRI probe pool (`pool.py`, jobs `smoke_pool`, `pool_extract`, `pool_fit`). Same recipe:
   lexpert `scripts/extract.py` with `configs/extract/colipri_inhouse.yaml` (`_build_extractor` / `_build_dataset` /
   `extract_embeddings`, 8 loader workers), then `scripts/paper_save_pools.py one('colipri-crm','inhouse','group_kfold')`
   (5-fold patient-grouped OOF, kNN k=5 + balanced LR, SEED 42). Both are imported unchanged. The changes:
   - z: `_LoadMRINpz`'s LPS affine goes through `orient.fix_affine`.
   - x/y: the torchio worker gets `diag(-1,-1,1,1) @ affine`. torchio reads affines as RAS, and lexpert handed it the LPS
     one, which mirrored L/R and A/P for every in-house scan.
   - With both fixes, the model input equals COLIPRI's own preprocessing of the CT-RATE NIfTI.
   - Cohort: the dataset is built from the full parquet, so the 87 stored label columns are kept. It is then restricted
     to the 2,953 volumes in the table. The 48 non-manifest scans have no flip decision. The OOF folds are redrawn over the
     2,953 with the same code and seed.
   - Outputs are new files: `<derived>/zfix_sym/{embeddings,pools}/colipri-crm_inhouse.{pt,npz}`.
4. **records_test_fixed** (`classifier.py`, job `classifier`). Same recipe as `ih_prep_ofix.py fixed`:
   `build_prompt_records.py` with SRC and OUT swapped (per-class 5-fold OOF operating point, KFold(5, rs 0)).
   - Here POOL is swapped too, to the new pool, with the same assert-once guard.
5. **Template** (`template.py`, job `template`).
   - The stored row was not a fresh render. The producer of `rate_de/arms/symbolic_raw_fixed.csv` (2026-09-30) was not
     kept; the ofix run then spliced the nodule, pleural and pericardial sentences into that CSV and kept the 87-label and
     aorta sentences.
   - `template.py` reconstructs the original renderer exactly: `build_valuedump.statement` for the OOF-present labels,
     then the `build_raw_loc._item_sentence` blocks (nodules, parenchyma, pleural, aorta, pericardial). It is
     byte-identical on 2,953/2,953 stored reports. The job re-checks this before rendering.
   - On the ofix records, a full render differs from the stored spliced row only in 32 splice artifacts: 28 reports keep
     a leftover nodule sentence, and 4 have their sentences reordered.
   - zfix: every report is re-rendered in full from the new records.
6. **Prompted writer / Trained writer** (`gen.py`, jobs `smoke_*`, `gen_*`). The stored commands run unchanged as
   subprocesses. Only `--records` and `--out` change.
   - Prompted writer: `gen_german.py --base Qwen/Qwen3.5-2B-Base --adapter none --skip-existing --batch-size 16
     --max-new 1024 --sample --no-repeat-ngram 3`. The script's defaults give T 0.7, top-p 0.9 and repetition penalty
     1.1. No seed is set, as in the stored run, so outputs are not reproducible run to run.
   - Trained writer: `eval_lora_gate.py --adapter runs/symbolic_ofix/ckpt/lora2b_clf_n22914_ofix --all-records
     --batch-size 16 --skip-existing`. Greedy decoding, max_new 1024. The adapter is read only; its sha256 is pinned.
   - Shards are contiguous blocks of whole batches of 16 over the sorted records: prompt 752/752/752/697, ctrate
     1,488/1,465. A fresh shard therefore forms exactly the batches of the stored single-process run.
7. **Merges** (`merge.py`, jobs `merge_raw`, `merge_prompt`, `merge_ctrate`; each waits for `vista_zfix.sanity`).
   - Coverage: at most max(1, 0.5%) = 14 missing volumes (`ZFIX_SYM_ALLOW_MISSING=<n>` overrides). No padding.
   - Every output must come from the current record (record sha256 stored at generation), and the flip_z recorded at
     generation must equal the table.
   - The worksheet gate and the classifier stamp must be current.
   - Writes `reports.csv` (VolumeName), `rate_arm.csv` (accnr), `merge_check.json` and `missing.tsv` (with reasons).
     Also writes the run-dir CSV (export_reports layout) and `runs/symbolic_zfix/index.json` + `README.md`.

## Jobs, gates, memory, time

| job | kind | deps | est. | notes |
|---|---|---|---|---|
| `zfix_sym.smoke_pool` | GPU 12 | (zfix_job) | 0.15 h | gate: on `pick.smoke_volumes()` the fixed input must equal an independent reference (NIfTI -> `orient.load` -> COLIPRI processor), r >= 0.999; records flip_z, axcodes, the uncorrected input's best flip, an anatomical signature, GPU peak |
| `zfix_sym.pool_extract` | GPU 12 | smoke_pool | 0.6 h | 3,001 took 31:53 (lexpert/logs/inhouse_colipri_inhouse.log); progress = the last tqdm `<done>/<total>` of its log; writes signatures of every input (`<derived>/zfix_sym/pool/input_signatures.tsv`: per-scan image statistics stay in the derived tree) |
| `zfix_sym.pool_fit` | CPU+ | pool_extract | ~0.05 h | 435 LR fits: 18 s on the stored 3,001-scan cache |
| `zfix_sym.split` | CPU+ | vista_zfix.sanity | ~0.8 h | 32 workers; ~6 MB of gz masks per volume (512x512x213 test volume: 25 x ~250 KB), so plan 20-40 GB under `<derived>/zfix_seg/mask_split` |
| `zfix_sym.worksheets` | CPU+ | split, **zfix_seg.sanity** | ~1.4 h | stored run: 4,790 s at 96 workers (oversubscribed); here 64 x OMP 2 |
| `zfix_sym.ws_gate` | CPU | worksheets | 1 min | gate (retries 0) |
| `zfix_sym.classifier` | CPU | ws_gate, pool_fit | 1-2 min | stored: 70 s |
| `zfix_sym.template` | CPU | classifier | 1 min | regression precondition |
| `zfix_sym.smoke_prompt` / `smoke_ctrate` | GPU 20 | classifier | 0.15 h | gate: 3 non-empty reports in the expected language, flip_z of the worksheet == table, worksheet gate passed; records the worksheet signature (aorta stations, nodule lobe/third, effusion side), the sha256 of the worksheet text the model saw, GPU peak |
| `zfix_sym.gen_prompt.s0-3` | GPU 20 | smoke_prompt | ~1.3 h | 4.25-4.39 s/report alone on a GPU, 6.54 contended (stored logs), x1.5 for 2-3 per GPU |
| `zfix_sym.gen_ctrate.s0-1` | GPU 20 | smoke_ctrate | ~1.3 h | 2.0-2.15 s/report (stored logs) |
| `zfix_sym.merge_*` | CPU | arm jobs, vista_zfix.sanity | 1 min | |

Total GPU: about 0.15 + 0.6 + 2 x 0.15 + 4 x 1.3 + 2 x 1.3 ≈ 8.9 process-hours. The critical path after
`zfix_seg.sanity` is about 3 h (worksheets 1.4 h, then generation 1.3 h).

GPU budgets are not measured peaks. No peak was ever logged for these jobs. The budgets come from model sizes plus the
prompt lengths measured on the 2,953 stored worksheets:
- German prompt: median 2,062, p95 2,861, max 8,374 tokens (gen_german truncates at 8,192).
- CT-RATE adapter prompt: median 2,894, p95 3,693, max 9,206 tokens.
- Qwen3.5-2B: 4.3 GB bf16 weights; 6 of 24 layers use full attention, with 2 KV heads x 256 dims = 12 KiB of KV per token.
  The worst batch of 16 x (9,206 + 1,024) tokens needs about 2 GiB of KV. Budget: 20 per process.
- COLIPRI: 1.03 GB fp32 weights, batch 1, 13,824 tokens. Budget: 12. The same encoder ran 3 per GPU next to generation
  on 2026-10-11.

Every smoke and shard records its peak: `gen.py` polls nvidia-smi for the generator's PID, and `pool.py` records
`torch.cuda.max_memory_allocated`. The launcher's `status` shows peaks too. Check the budgets in the first hour.

Failures follow the `shard_failures.py` rules:
- The generators write every finished batch, so a crash inside the generation loop is attributed to the next batch of
  the sorted list.
- After two failures, each member of that batch is retried alone (`--batch-size 1`, noted in the provenance). A volume
  that also fails alone becomes a recorded failure and is not retried again. Each shard tolerates max(1, 1%).
- A crash outside the loop (model load, CUDA, out of memory) exits 3 without a record, and the launcher retries.
- A shard is done only if every volume has a valid output from its current record, or is a tolerated recorded failure.
  Outputs made from older records are deleted and regenerated.

## Scoring notes (for the integrator)

- Language: `scoring/paper_metrics.py` (`fam_lexical`) detects each arm's report language. It computes BLEU-4/ROUGE-L only
  when that language equals the references' (German). Result: only `symbolic_prompt_zfix` gets lexical scores; the
  Template and the CT-RATE-adapter writer report `lexical: {"lang": "en"}`. No flag or field has to be set. `registry_sym.py`
  carries `lang` for information only. German RATE-87 and German CT-FineBench take English reports, as they did for the
  stored rows.
- Measurement ground truth: `scoring/score.sh` sets `RECORDS=runs/symbolic_ofix/inhouse/records_test_v2` as the
  measurement GT for every in-house row. Those are the upside-down worksheets. The corrected worksheets will be at
  `runs/symbolic_zfix/inhouse/records_test_v2`. Whether phase-1 rows switch their GT is the scoring owner's decision.
  If nothing changes, the zfix Template is scored against sizes from upside-down masks.

## Tests (CPU, sandbox)

```bash
S=baselines/inhouse_rerun/zfix/symbolic/tests; EV=/workspace/code/.venv/bin/python
python3 $S/test_dag.py                                    # DAG: 19 jobs, deps resolve with the real arms/*.py, dry simulation
$EV $S/test_recipe_regression.py                          # template / classifier / commands / shards / gate power on stored data
OMP_NUM_THREADS=4 $EV $S/test_worksheets_orientation.py   # synthetic L,P,I copy through split + worksheet runners (~3 min)
OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= /workspace/.venvs/lexpert/bin/python $S/test_pool_orientation.py   # ~5 min
OMP_NUM_THREADS=8 /workspace/.venvs/lexpert/bin/python $S/test_pool_fit_regression.py   # stored pool reproduced
$EV $S/test_components.py                                 # shard failure handling, template, merge, scoring stage
```

The synthetic tests use the public CT-RATE volume valid_1001_a_1 and in-house-like copies of it: identical pixels, with
direction column 3 negated. They run the real runner code. In each, the corrected path reproduces the CT-RATE reference
(r = 1, no flip), and the uncorrected path comes out z-reversed (positive control). Large files go to
`baselines/_work/tmp/zfix_sym/` and are deleted.

## Test results (2026-11-23, sandbox CPU)

- `test_dag.py`: 123 checks ok.
  - 19 jobs; every dependency resolves against the real `arms/*.py` plus a `zfix_seg.sanity` stub.
  - `registry_sym` merged into `registry.ARMS` gives `scoring.ih_<stem>.*` behind our merges, with the canary before RATE.
  - `orchestrate.py dry --no-check --no-preflight` schedules every job.
  - With the EST_HOURS below and the seg stub at 3 h, the group finishes at 7.0 h.
  - Every done and progress command was run in the sandbox: all exit cleanly (1, or `?/2953`) and write nothing.
  - With the real modules of every zfix component (base_astra_ker, base_ctchat_nvreason, img, seg, sym): 294 jobs, no DAG errors,
    and `zfix_seg.sanity` is the real seg gate.
- `test_recipe_regression.py`: 14 checks ok.
  - Template: 2,953/2,953 byte-identical; ofix differences are 28 + 4 splice artifacts.
  - Classifier: 2,953/2,953 records byte-identical.
  - Generation: commands and sampling defaults match the stored run; shard batches equal the stored batches.
  - Gate power: flip_z=0 passes, flip_z=1 fails.
- `test_pool_fit_regression.py`: the stored pool is reproduced exactly (labels, knn, probe, ids, label_columns; max|diff| 0).
- `test_pool_orientation.py`: 19 checks ok.
  - The corrected model input equals COLIPRI's own preprocessing of the CT-RATE volume (max|diff| 0, no flip) for the
    header-correct copy, the in-house-like L,P,I copy, and the copy with the moved origin.
  - The independent smoke route agrees (r = 1.000000).
  - Positive control: the stored lexpert path matches the reference only after an x+y flip (correct copy) or an x+y+z flip
    (L,P,I copies): r 0.976 / 0.959, against 0.33 unflipped.
  - Forked workers inherit both patches. `pool.py smoke` end to end passes.
  - The sandbox forbids torch's DataLoader-worker sockets, so the loader ran in-process there.
- `test_worksheets_orientation.py`: 25 checks ok (A-D above).
  - The corrected L,P,I worksheet equals the reference item for item: lobes, thirds, aorta 29.4 / 30.0 / 23.2 mm, right
    effusion 45 mm / 254.6 mL.
  - Positive control: all thirds are reversed and the arch reads 17.7 mm instead of 30.0; the canonical CT is z-reversed.
  - The stale guard fires. Split stamps detect a changed label.
- `test_components.py`: 25 checks ok (failure attribution / isolation / infra exit 3 / stale outputs, template, merges,
  `tools.py stage`).

Recommended `EST_HOURS` entries for orchestrate.py: `zfix_sym.smoke_pool` 0.15, `pool_extract` 0.6, `pool_fit` 0.05,
`split` 0.8, `worksheets` 1.4, `smoke_*` 0.15, `gen_prompt.*` 1.3, `gen_ctrate.*` 1.3, other `zfix_sym.*` 0.05.

Finding outside this component: lexpert's CT-RATE COLIPRI path (`_LoadCTRateNii` + the torchio worker) hands torchio
the same LPS affine. Its input equals COLIPRI's own preprocessing only after an x+y flip (r 0.976, against 0.33
unflipped). The paper's CT-RATE probe pools are therefore L/R- and A/P-mirrored relative to the COLIPRI recipe as well.
This component does not change them.

## Not verified here

The sandbox has no GPU and cannot read the in-house data. The following is still unknown:
- real GPU peaks;
- the zfix seg component's masks: until `zfix_seg.sanity` exists, the worksheets job is blocked;
- whether the real smokes pass;
- the new pool's macro-F1 at its operating point (the stored one was 24.2).
