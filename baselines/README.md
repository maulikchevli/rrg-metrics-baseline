# External 3D-CT report-generation baselines on CT-RATE

Six published systems, run on the 1,564-study CT-RATE validation set (one reconstruction
per patient/study; the same set as the CT-CHAT / Merlin / RadAgent / NV-Reason-CT rows).
Preprocessing, prompts and decoding follow each work's official code. Details and
provenance (official file:line) per arm are in `<arm>/PREPROCESSING.md`; the runner
contract is in `CONTRACT.md`.

## Run

```
bash /workspace/code/baselines/launch_ctrate.sh   # detaches
bash /workspace/code/baselines/status.sh          # progress
bash /workspace/code/baselines/stop.sh            # stop all
```

Per arm the scheduler runs `prepare` (CPU: download and hash-check weights/data, up to three
arms at once), a 2-volume smoke test on one GPU, then four shards on whichever GPUs are free.
One job per GPU; a GPU in use by another process (>4 GB) is waited on. An arm whose prepare
or smoke test fails is skipped; failed shards are retried once. Re-running resumes per volume
and skips finished arms. Overrides: `GPUS=0,1 ARMS=astra SHARDS=4 EXTRA="--limit 20"`.

Output: `runs/external_baselines/ctrate/<arm>/reports.csv` (`VolumeName,generated_report`),
raw model output per volume in `parts/*.raw.jsonl`. Logs: `runs/external_baselines/logs/`.

## Arms

| arm | model | input (official route) | decoding | download | est. time, 4 GPUs |
|---|---|---|---|---|---|
| `medgemma15_4b` | MedGemma 1.5 4B-it (gated, auto-approve) | CT notebook: 85 slices, 3 HU windows as RGB | greedy, 2,000 tokens | 8.6 GB | 1.3-3 h |
| `btb3d` | BTB3D 16x16x8 tokenizer + Llama-3.1-8B LLaVA | resample 0.75x0.75x1.5 mm, 512x512x241 | greedy, 512 tokens | 3 GB (Llama local) | 1.3-2 h |
| `reg2rg` | Reg2RG (Llama-2-7B, self-contained ckpt) | RadGenome volumes (rebuilt locally) + region masks | sampling T 0.6 / top-p 0.9 / top-k 30 | 16 GB | 1.5-2 h |
| `clinfusion_8b` | ClinFusion-8B (Qwen3-VL-8B base) | RAS, 1 mm, 32x256x256 + 4 anchor slices | sampling T 0.7 / top-p 0.8 / top-k 20 (what the official eval does) | 44 GB | 1.2-2.3 h |
| `astra` | Astra (Merlin + Qwen2.5-VL-7B, LoRA merged) | RadGenome `valid_preprocessed` files | greedy, 600 tokens | 108 GB | 0.7-1.3 h |
| `ct_agrg` | CT-AGRG (CT-Net + 18 heads + GPT-2) | CT-CLIP/CT2Rep preprocessing, 240x480x480 | beam 4, 60 tokens per finding | 2.2 GB | 0.3-0.5 h |
| `reg2rg_authors` | the Reg2RG authors' released predictions (no GPU) | `authors_outputs.py` | - | - | done |

Times are estimates from model size and token counts, not measurements.

## Choices and caveats

- **HU.** The CT-RATE NIfTIs on disk are already in HU. Official scripts written for the
  original release re-apply the metadata intercept (-1024 / -8192); every runner skips that.
- **MedGemma prompt.** No official report-generation prompt exists for the IT model; the
  notebook's layout is kept and the request reads "write a radiology report for this chest
  CT, including findings and impression".
- **ClinFusion prompt.** The official CT-RATE protocol puts a GPT-4.1 extraction of the
  *reference report* into the prompt (ground-truth leakage). We use the same template with
  the official fallback text ("General radiological evaluation."). The official eval config
  says temperature 0 but its adapter never passes it, so generation samples with the model's
  shipped settings; we reproduce that, seeded per volume. `--decoding greedy` exists.
- **Astra.** The released weights are LoRA-merged; the demo's default (`use_lora=True`,
  `strict=False`) would silently run base Qwen2.5-VL. The runner loads merged weights with
  a strict key check and casts image embeddings to bf16 as the authors' offload script does.
- **BTB3D.** The released loader lacks CT-CHAT's `resize_token_embeddings` line; restored so
  the checkpoint loads. The tokenizer stage is gated on the first GPU job: teacher-forced
  NLL on 6 CT-RATE training reports must be lowest for the 3rd-stage codes and below 0.5,
  otherwise the arm stops (exit 3) before writing reports.
- **Reg2RG.** Sampling as in the official config, seeded per volume. 32% of volumes sit on
  RadGenome's older z grid; the runner keeps that grid because the masks and training used
  it. Compare with `reg2rg_authors` to check the reproduction.
- **CT-AGRG.** The official code is not released (the repo is a README). The runner rebuilds
  the model from the components the paper names, sized against the published checkpoint,
  and refuses to run if any checkpoint tensor is unexplained or if a self-check on CT-RATE
  training labels falls below micro-F1 0.35. Report it as a re-implementation with the
  released weights. HF access (`theodpzz/ct-agrg`) is manual and was pending on 2026-10-10;
  normal studies get an empty report by design.

## After the run

Add each arm to `scripts/ci_arms.py` as a `csv_baseline` pointing at its `reports.csv`.
Check that empty `generated_report` strings (CT-AGRG) survive the CSV loaders.
