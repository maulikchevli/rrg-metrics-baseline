# zfix2 symbolic component (job group `zfix2_sym`)

Re-trains the in-house fine-tuned symbolic writer ("Trained writer", FT = yes) on worksheets rebuilt from
orientation-corrected TRAIN segmentations, then generates it on phase 1's corrected TEST records. The stored recipe is
kept. The single change is the orientation of the train inputs (phase 1 already fixed the test inputs).

| new stem | replaces (stored row) | stored_key | paper row (t3_results_ih.tex) | language |
|---|---|---|---|---|
| `symbolic_lora_zfix` | `symbolic_lora_fixed_ofix` | `symbolic_lora_fixed_ofix` (story_checks/common.py: "lora-fixed (2B FT)") | Ours: text route / Trained writer / FT yes | German |

Why: 2,449 of the in-house scans store slices inferior to superior under an L,P,I header. The stored train worksheets
(`runs/symbolic_ofix/inhouse/records_train_v2`) were built from VISTA labels, effusion and nodule masks made on
upside-down input, so the stored adapter learned from worksheets whose lobes, thirds and aorta stations were wrong for
the flip_z=1 scans.

Files:
- `zfix2/arms/zfix2_sym.py`: `jobs(cfg)` and `EST_HOURS`.
- `zfix2/registry_sym.py`: `ROWS` (the `_ZFIX` tuple) and `ARMS`.
- This directory: `common2.py`, `ws_train.py`, `sft_train.py`, `lora_train.py`, `gen_lora.py`, `merge_lora.py`, and `tests/`.

## Stored recipe and what changes

The stored recipe is `text_route/pipeline/orchestrate_ofix.py` (read only). Logs are in `runs/symbolic_ofix/logs`.

| stored job | stored command | zfix2 |
|---|---|---|
| `ih_records_train` | `rebuild_records.py --manifest inhouse_seg_manifest_train.csv` (3,038 records; default `--colipri-npz` covers CT-RATE only, so no probe block) | `ws_train.py`. This is phase-1 `split_vista.py` + `worksheets.py` with the train environment: CT via `orient.load`, train VISTA labels (`VISTA_TRAIN_INDEX`), train effusion/nodule masks (`SEG_ROOT/lung_masks`). The stale-mask guard is the same as phase 1. |
| `ih_train_fixed` | `populate_records_from_questions.py --questions rate_symbolic_train_befund/questions.csv` (3,036 populated + 2 pass-through) | `sft_train.py fixed`: the same script and the same questions on the new worksheets. |
| `ih_sft` | `build_sft_pairs_de.py --targets data/targets_train.csv --dev-ids data/dev_ids.csv` (train 2,884 / dev 152 / skipped 2) | `sft_train.py sft`: the same script and inputs. Gated against the stored pairs (see below). |
| `ih_lora` (train) | `cd report_writer && train/train_lora.py --model Qwen/Qwen3.5-2B-Base --r 16 --alpha 32 --epochs 3 --bs 1 --grad-accum 16` (2,844/2,884 used, 534 steps, 4,100 s, eval loss 1.215 / 1.133 / 1.121) | `lora_train.py run`: the same command into `runs/symbolic_zfix/ckpt/lora2b_inhouse_de_fixed_zfix`. |
| `ih_lora` (generate) | `gen_german.py --adapter <ckpt> --records records_test_fixed --skip-existing --batch-size 8 --max-new 768 --sample --no-repeat-ngram 3` (no seed; 3.30 s/report) | `gen_lora.py`: phase-1 `gen.py` with a "lora" kind. Records = phase-1 `runs/symbolic_zfix/inhouse/records_test_fixed`. |

Every command string is checked against the stored `orchestrate_ofix.py` text in `tests/test_components.py`. The
external code is pinned by sha256: `common2.PINNED2` holds populate, build_sft_pairs_de and train_lora, and phase-1
`common.PINNED` holds gen_german, german, writer, record and rebuild_records. All of it predates 2026-10-11. The data
inputs (questions.csv, targets_train.csv, dev_ids.csv) are pinned by size and mtime only. Their sha256 goes into the
stamps at run time. Any drift makes the job exit 4.

One process works on one side only (`common2.phase1(mode)`), because the phase-1 modules read their paths from the
environment at import.

- Train side: the jobs export `TRAIN_ENV` plus the train manifest. The phase-1 run-dir names are re-pointed:
  - `records_train_v2[.prov|.fail]`
  - `worksheets_check_train.json`
  - `split_failures_train.tsv`
  - `split_check_train.json`
  - `manifest_train_zfix.csv`
  - `records_train_fixed`

  The per-organ VISTA split goes to `<derived>/zfix2_sym/mask_split`. `ih()` refuses any name containing "test".
  Nothing train-side can touch a phase-1 file.
- Test side: the jobs export exactly the phase-1 `zfix_sym` environment (test table, test VISTA index). `common2` adds
  the stem/kind `symbolic_lora_zfix`/`lora` to the phase-1 tables (`STEMS`, `KIND2STEM`, `BATCH`, `recipe_args`).

## Where things go

| what | where |
|---|---|
| train worksheets, provenance, gate record, records_train_fixed, SFT pairs, stamps, logs | `runs/symbolic_zfix/inhouse/*train*`, `sft_de_fixed`, `logs/` |
| adapter + marker `zfix2_train.json` (+ HF checkpoints, tensorboard) | `runs/symbolic_zfix/ckpt/lora2b_inhouse_de_fixed_zfix` (failed sanity: `ckpt/zfix2_train.failed.json`) |
| smokes | `runs/symbolic_zfix/smoke/{train_lora_zfix,symbolic_lora_zfix}` |
| per-study reports, shard provenance / adapter stamps | `runs/symbolic_zfix/reports/inhouse/symbolic_lora_zfix[/parts]` |
| per-organ split of the train VISTA labels, temp files (image-derived) | `<derived>/zfix2_sym/{mask_split,tmp}` |
| scoring hand-off | `runs/external_baselines/inhouse/symbolic_lora_zfix/{reports.csv, rate_arm.csv, merge_check.json, missing.tsv, zfix2_check.json}` |

The merge also adds `symbolic_lora_zfix` to `runs/symbolic_zfix/index.json` and `README.md`, through phase-1
`merge.py`.

## Jobs

| job | kind | deps | est. h | done check | gate / notes |
|---|---|---|---|---|---|
| `zfix2_sym.split` | CPU+ | `zfix2_seg.table`, `zfix2_seg.vista_sanity` | 0.4 | every split stamped from the current train label, or ≤ max(1, 1%) recorded failures | phase 1: 21 min for 2,953 |
| `zfix2_sym.worksheets` | CPU+ | split, `zfix2_seg.sanity` | 0.6 | every worksheet current, or ≤ 15 recorded failures (never a stale mask) | 64 workers × OMP 2; phase 1: 29 min |
| `zfix2_sym.ws_gate` | CPU, retries 0 | worksheets | 0.03 | gate record passed for the current records + train table | see the gate rules below |
| `zfix2_sym.train_fixed` | CPU | ws_gate | 0.03 | stamp == current records_train_v2 + output; gate ok | all 3,038 present → must be 3,036 + 2 as stored |
| `zfix2_sym.sft` | CPU, retries 0 | train_fixed | 0.03 | stamp == current records_train_fixed + files | see the SFT gate below |
| `zfix2_sym.smoke_train` | GPU 40 | sft | 0.1 | smoke passed for the current train_de.jsonl | see the smoke rules below |
| `zfix2_sym.train_lora` | GPU 80, retries 1 | smoke_train | 1.3 | marker passed, adapter sha256 == marker, SFT files == marker, SFT stamp current | see the training sanity below |
| `zfix2_sym.smoke_lora` | GPU 20 | train_lora, `zfix_sym.classifier` | 0.05 | smoke passed for the current adapter, test table, picks, record sha256s | see the smoke rules below |
| `zfix2_sym.gen_lora.s0-3` | GPU 20, retries 2 | smoke_lora | 1.3 | phase-1 `gen.py done` (744/744/744/721) and the shard's adapter stamp == current adapter | phase-1 failure rules (batch isolation, max(1, 1%) recorded failures, exit 3 = infrastructure) |
| `zfix2_sym.merge_lora` | CPU | gen_lora.*, `vista_zfix.sanity` | 0.03 | `zfix2_check.json` passed for the current adapter + outputs, phase-1 `merge.py ok`, train chain ok | see the merge gates below |

Gate rules:
- **`ws_gate`** runs phase-1 `worksheets.py gate` per flip_z stratum:
  - upper-lobe nodules in the upper third ≥ 0.85, and lower-lobe nodules in the lower third ≥ 0.85;
  - aorta arch minus descending ≥ +1.5 mm;
  - positive control: the stored train worksheets must fail their flip_z=1 stratum.
- **`sft`** checks the new SFT pairs against `runs/symbolic_ofix/inhouse/sft_de_fixed`:
  - the stems and splits must equal the stored ones, minus the volumes without a new worksheet;
  - every German target must be byte-identical to the stored one;
  - at least 50% of the flip_z=1 prompts must differ from the stored ones;
  - all 3,038 worksheets present → there must be exactly 2,884 / 152 pairs;
  - the job compares sha256 digests only, so no text is printed.
- **`smoke_train`** runs a 2-step `train_lora.py` on up to 32 pairs (8 long ones included: length ranks 0, 1 and 40-90). It needs an adapter, trainable
  params == 16,819,200 (stored), finite losses, and records the GPU peak.
- **`train_lora`** trains into a fresh temp dir, then swaps it in and writes the marker last. Exit 3 on a crash lets the
  launcher retry. The run fails if:
  - the eval loss is NaN or > 1.5 (stored final: 1.121);
  - fewer than 90% of the pairs are used;
  - the trainable params differ from the stored count.
- **`smoke_lora`** runs the stored command on `pick.smoke_volumes()`. Every report must be non-empty, and at least 2 of
  the 3 must be German (`gen.lang`). flip_z must equal the table, and the phase-1 worksheet gate must have passed.
- **`merge_lora`** checks four things, then runs the phase-1 merge (coverage ≤ 14 missing; record sha256 and flip_z
  current):
  - `lora_train.py chain-ok` in a train-mode process;
  - every shard stamped with the current adapter;
  - German share ≥ 0.95 (`ZFIX2_SYM_MIN_DE`).

Language: by the phase-1 word heuristic `gen.lang()`, the stored `symbolic_lora_fixed_ofix` outputs are 2,947 de, 5 ?
and 1 en of 2,953 (0.998). This count is the only use of their text. The no-FT prompted writer (same base model,
unseeded sampling) wrote about 14% English. That is why the smoke tolerates one non-German report of 3, and why the
merge gate sits at 0.95: below it, the adapter did not act.

Retries are honest:
- The ws gate and the SFT gate are deterministic, so they have retries 0.
- The training restarts from scratch: train_lora.py cannot resume.
- An adapter change (re-training) purges and regenerates every shard.

## Memory and time

- **Training:** batch size 1 × ≤ 4,096 tokens, bf16, gradient checkpointing, LoRA r 16. No peak was ever logged for
  it. gpu_gb is 80, so the job owns a GPU as the stored run did. The smoke records the peak at the longest prompts.
- **Generation:** batch 8 × (≤ 8,192 + 768) tokens. Phase 1 measured 14-22 GiB for batch 16 × 1,024 new tokens, so the
  budget is 20.
- **Time:**
  - stored training: 68 min (train_runtime 4,100 s);
  - stored generation: 162 min for 2,953 in one process (3.30 s/report alone);
  - here: 744 per shard at about 6 s/report shared ≈ 1.3 h.
- **Critical path after `zfix2_seg.sanity`:** about 3.5 h (worksheets 0.6 + gate/fixed/sft 0.1 + smoke 0.1 + training
  1.3 + smoke 0.05 + generation 1.3 + merge), then scoring.

## Integration (lead)

1. Symlink the module: `ln -s ../zfix2/arms/zfix2_sym.py baselines/inhouse_rerun/arms/zfix2_sym.py`.
2. Add `"zfix2_sym"` to `orchestrate.INHOUSE_GROUPS`. `EST_HOURS` comes from the module through `add_module_est_hours`,
   so there is nothing to add to orchestrate.py.
3. Add the registry row to `registry.py`: `_ZFIX += zfix2.registry_sym.ROWS`, or paste the tuple. arms/scoring.py then
   generates `scoring.ih_symbolic_lora_zfix.*` behind `zfix2_sym.merge_lora`.
4. Contract names used: `TABLE_JOB`, `VISTA_GATE`, `SEG_GATE`, `TRAIN_ENV`, `MANIFEST_TRAIN`, `TRAIN_TABLE`,
   `VISTA_TRAIN_INDEX`, `SEG_ROOT`. Phase-1 jobs used: `zfix_sym.classifier` (records_test_fixed) and
   `vista_zfix.sanity`. No new shared names.
5. Measurement GT: `scoring/score.sh` still points every in-house row at the upside-down
   `runs/symbolic_ofix/inhouse/records_test_v2`. This is the same open decision as for phase 1.

## Tests (CPU, sandbox)

```bash
S=baselines/inhouse_rerun/zfix2/symbolic/tests; EV=/workspace/code/.venv/bin/python
python3 $S/test_dag.py                                   # self-check: jobs, deps, bash -n, done/progress run here, dry runs
$EV $S/test_components.py                                # train + test side runners on a synthetic world (real scripts)
OMP_NUM_THREADS=4 $EV $S/test_ws_train.py                # real split + worksheet runners in train mode (~1 min)
```

## Test results (2026-11-24, sandbox CPU)

**`test_dag.py`: 158 checks ok.**
- 13 jobs. Every dep resolves to one of our jobs, a phase-1 job, or a contract name.
- `scoring.ih_symbolic_lora_zfix.stage` waits for our merge.
- No cycles. `bash -n` passes on every command.
- Every done/progress check exits cleanly and writes nothing. Real shard sizes: 744/744/744/721.
- The full DAG with the real `zfix2_seg` / `zfix2_img` modules has 411 jobs and no errors.
- Dry simulation: `zfix2_sym` finishes at 5.3 h. The seg stub is optimistic.

**`test_components.py`: 48 checks ok.**
- Routing and the test-name guard work.
- Commands match the stored ones, and the pins are unchanged.
- The real populate and SFT scripts ran on synthetic data. The SFT gate passes and fails as designed: lost stem,
  changed target, unchanged flip_z=1 prompts.
- The parser reproduces the stored training numbers from `ih_lora.log` and `checkpoint-534`.
- Smoke, run, marker, crash (exit 3) and chain-ok all work, using a fake trainer.
- Shards produce whole batches of 8. An adapter change triggers purge and regeneration.
- The smoke language rule works: 2 of 3 German passes, 0 of 3 fails.
- The merge works: the train chain is checked in a subprocess, the German-share gate catches English outputs, and the
  ok check goes stale on a change.

**`test_ws_train.py`: 16 checks ok.**
- In train mode, the corrected L,P,I copy of the CT-RATE volume gives the same worksheet as the reference, item for
  item: lobes and thirds, aorta 29.4 / 30.0 / 23.2 mm, right effusion 45 mm.
- Provenance: CT read through `orient.load` (LPI → LPS). All 14 masks are on the corrected grid and come from the train
  seg root and the zfix2_sym split.
- The records, gate and split records carry `_train` names. No test-side file is written.

## Not verified here

The sandbox has no GPU and no access to the in-house data or the train table. The following is still unknown:
- whether the train gate and its positive control pass on the real train worksheets (the control was measured on test
  only: stored flip_z=1 fails with 0.72 / 0.75 / −6.8 mm);
- the real SFT counts and changed-prompt shares;
- GPU peaks and the training time on a shared node;
- the new eval loss and German share.
