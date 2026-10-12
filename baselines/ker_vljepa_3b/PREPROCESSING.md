# Ker-VLJEPA-3B — provenance

Bumgardner et al., *Curriculum-Driven 3D CT Report Generation via Language-Free Visual Grafting and
Zone-Constrained Compression*, arXiv 2603.23308 (Mar 2026). Official release = Hugging Face model card +
`model.py` + `generate_report.py`; there is no separate GitHub repo.

## Weights (snapshot_download into `_work/hf_ker/`, pinned)

| component | repo @ revision | notes |
|---|---|---|
| report model (`model.py`, LoRA r=64, Z-zoned perceiver, cross-attn bridge) | `Kentucky-Open-Science/Ker-VLJEPA-3B` @ `7c8780c1` | the card's `IBI-CAAI/Ker-VLJEPA-3B` now redirects here |
| slice encoder (ViT-L/14, LeJEPA) | `IBI-CAAI/Guided-Chest-CT-LeJEPA` @ `3907b992` | loads with 0 missing / 0 unexpected keys (checked) |
| LLM base | `unsloth/Llama-3.2-3B` @ `d4446454` | ungated re-upload of `meta-llama/Llama-3.2-3B` (the card's base); Meta access request still pending on 2026-10-10 |

## Pipeline (official source -> ours -> deviation)

| step | official | ours | deviation |
|---|---|---|---|
| volume load | README end-to-end: `nib.load(...).get_fdata()`, slices `vol[:, :, i]` | same (`infer.py:preprocess`) | none (no reorientation, as in the README) |
| HU | file values are HU | same | shared deviation: CT-RATE NIfTIs on disk are already HU, metadata intercept not re-applied (CONTRACT) |
| intensity | clip [-997, 888] -> [0,1] -> z-score (mean -142.39, std 360.97 in HU) | same constants | none |
| resize | nearest to the largest multiple of 14 per side (512 -> 504, 1024 -> 1022) | same | none |
| slice embedding | `backbone(slice)` = CLS (`global_pool="token"`), fp32, one slice per forward | 32 slices per forward, TF32 matmuls (`--strict-fp32` restores fp32) | batching; TF32 (~1e-3 relative error, ~3-4x faster: fp32 took 0.23 s per 1022^2 slice, ~70 s per 1024^2 volume) |
| report model | `model.py` `load_model` (Llama bf16 + LoRA + bridge, flash-attention-2) | imported unmodified, plus the slice-count fix below | bug fix only |
| slice count | `generate()` casts the mask to bf16; `ZonedCrossAttention` counts slices with `mask[b].sum()` in bf16, inexact above 256 | count taken in fp32 (`infer.py:patch_slice_count`, otherwise verbatim copies of `_add_z_pos` / `forward`) | bug fix: without it 98/1,564 volumes crash (`_add_z_pos` size mismatch, count rounded up) and 110 silently drop their last 1-2 slices (rounded down); identical results for <=256 slices |
| prompt | `KerVLJEPA.generate` (system + user prompt + 32 `<|visual_region|>`) | same | none |
| decoding | sampling T 0.6, top-p 0.9, repetition penalty 1.1, no-repeat 4-gram, 384 new tokens; stop on eos / eot / start_header; `_clean_text` | same; seed = 20261010 + crc32(VolumeName) per volume | per-volume seed (ours, for reproducibility) |

## Not reproduced

- The paper's evaluation also strips negation suffixes before RadBERT and truncates degenerate text. Those
  are scoring-side steps; every arm here is scored by the same pipeline, so they are not applied.
- The paper reports on all 2,984 validation volumes; we generate for the 1,564-study set.

## Environment

No env of its own: `_work/envs/clinfusion_8b` (Python 3.11, torch 2.8.0+cu128, transformers 4.57.0,
timm 1.0.28, flash-attn 2.8.3) plus `peft==0.18.1` (the adapter's `peft_version`) installed with `--no-deps`
into the overlay `_work/overlays/ker_vljepa_3b` (on `PYTHONPATH` via `env.sh`).

## Checks

- `bash run.sh check` (CPU, SDPA instead of FA2): all weights load, 8-token generation on valid_1000_a_1
  gives "There is an effusion reaching 4".
- `bash run.sh infer 0 --dry-run --limit 2`: 1024x1024x194 -> 194 x 1022x1022 slices; 512x512x213 -> 213 x 504x504.

## Run

```
bash run.sh infer 0 --limit 2                                  # smoke test
for i in 0 1 2 3 4 5 6 7; do bash run.sh infer $((i % 4)) --shard $i/8 & sleep 20; done; wait   # 2 jobs per GPU
bash run.sh merge
```
Generation is latency-bound (~15 s for ~300 words), so two shards per GPU roughly double throughput;
~8 GiB per job. The first launch (4 shards, fp32, before the slice-count fix) was stopped after ~60
volumes; its parts were moved to `parts_aborted_<HHMM>/` and are not used.
