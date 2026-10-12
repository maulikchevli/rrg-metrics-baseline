# ClinFusion-8B (arm `clinfusion_8b`): provenance, prompt, decoding, deviations

ClinFusion (Alibaba DAMO, arXiv 2607.24743, July 2026): Qwen3-VL-8B-Instruct plus DINOv2-L, OpenCLIP ConvNeXt-L-d-320
and a native 3D ViT (PE-3D), fused by cascaded local cross-attention ("CaSL Fusion").

Sources, all pinned:

| what | where | version |
|---|---|---|
| code | github.com/alibaba-damo-academy/ClinFusion -> `_work/third_party/clinfusion_8b` | `2db9d00` (HEAD, 2026-08-31; `custom_model/` and `eval/` unchanged since the 2026-07-27 release `f0555b0`) |
| checkpoint | `Alibaba-DAMO-Academy/ClinFusion-8B` | `884c6ad` |
| official CT-RATE eval | `eval/Evaluation/datasets/3d_eval_data_ct-rate_amos_3d-rad.jsonl` (`source=ct_rate_vqa`, `eval_method=report_generation`: 3,039 records, every CT-RATE validation volume), `eval/Evaluation/evaluators/evaluator_3d.py`, `eval/Evaluation/config_templates/clinfusion/config_3d_clinfusion.yaml`, `eval/InferenceEngine/rollout.py`, `custom_model/medevalkit_adapter_qwen3_vl.py` | same commit |
| secondary | paper v2 text; HF Space `Alibaba-DAMO-Academy/clinfusion-medical-vlm` `app.py` (2D demo) | - |

Where sources disagree, the official evaluation path (rollout -> `MedEvalKitAdapter`) wins.

## Data

All 1,564 eval volumes are the files ClinFusion-Eval reads (`mm_data/CT-RATE6/dataset/valid_fixed/...`): byte sizes
match CT-RATE `dataset/valid_fixed` for 1,564/1,564 (Hub tree listing) and sha256 matches for `valid_2_a_2`. All are
int16, already HU, `scl_slope/inter` NaN, LPS, in-plane 512 or 1024, 122-708 slices. The official chain never reads
`validation_metadata.csv`, so the shared HU deviation is moot here: nothing is rescaled, as in the official code.

## How the official code is called

`infer.py` imports the official modules from the clone (package `custom_model`, repo root as CWD, exactly like
`eval/InferenceEngine/models/custom.py`), builds the official `MedEvalKitAdapter` (`__init__` unchanged) and calls the
official `MedEvalKitAdapter.generate([{"messages": {"prompt": ..., "nifti": [<nibabel image>]}}])` per volume, as
`RolloutWorker.process_batch` does. Weights sit in `$HF_HOME`; `run.sh prepare` symlinks the snapshots to
`<clone>/cache/models/<name>`, the relative paths hardcoded in the adapter (README "Model Download").
One change to the call graph: the CPU preprocessing (same official function, same input) runs one volume ahead in a
thread, and `_process_nifti_object` returns that precomputed tensor (`patch_prefetched_volumes`).

## Preprocessing provenance (official file:line @ 2db9d00 -> ours)

| # | step | official | ours | deviation |
|---|---|---|---|---|
| 1 | read volume | `RolloutDataset.__getitem__` `read_nifti` = `nib.load` (`eval/InferenceEngine/rollout.py:119`, `models/utils.py:24-31`) | same function (`Preprocessor`) | none |
| 2 | in-plane size guard | `nifti_resize(img, min 32, max 1024)` (`rollout.py:120`; limits = `CustomWrapper` defaults `models/custom.py:61-62`; `utils.py:94-146`) | called only when its own arithmetic says it would resample (`nifti_resize_changes`); never on CT-RATE (512/1024 in-plane) | none: dry run asserts the official call returns the same object |
| 3 | voxel data | `get_fdata(dtype=float32)` + `MetaTensor(affine)` (`medevalkit_adapter_qwen3_vl.py:118-125`, in-memory branch used by the rollout) | same function `_ct_preprocessing_flexible(img, target_size)` | none |
| 4 | orientation | `EnsureChannelFirst(no_channel)`, `Orientation("RAS")` (`:110-111`) | same | none |
| 5 | resampling | `Spacing(pixdim=(1,1,1), bilinear)` (`:112`, default `:65`) | same | none |
| 6 | intensity | `ScaleIntensityRange(-1000, 1000 -> 0, 1, clip)` (`:113`, default `:66`) | same | none |
| 7 | resize | `Resize((32, 256, 256), trilinear)` (`:114`); size = checkpoint `preprocessor_config.json` `merlin_volume_depth=32`, `merlin_image_size=256` (`:553-559`) | same | none |
| 8 | 3D input | the (1, 32, 256, 256) MetaTensor -> `pixel_values_pe_3d` (1, 1, 32, 256, 256) (`image_processing_multi_enc_qwen2_vl.py:150-166`) | same (official processor) | none |
| 9 | 2D anchors | `sample_slices_from_volume_to_pil_fast(vol, num_slices=4, random=False)` (`adapter:505-509`, `medical_image_preprocessing.py:448-545`): `linspace(0, 31, 4).round()` = indices 0, 10, 21, 31 of tensor dim 2, clamp, x255, round -> uint8 "L" 256x256 | same (inside official `generate`) | none |
| 10 | per-encoder transforms | `ImageMultiProcessor` via `Qwen3VLProcessor` (`adapter:338-357`): Qwen2VLImageProcessorFast from the base model (L->RGB, 256x256 kept, /255, mean=std=0.5, patch 16, merge 2 -> grid 1x16x16 = 64 tokens/slice); DINOv2 BitImageProcessorFast (shortest edge 256, center crop 224, ImageNet norm); OpenCLIP `transform_val` (resize 320 bicubic, crop 320, OpenAI norm) | same | none |
| 11 | chat template | base Qwen3-VL-8B-Instruct processor (`adapter:340`); user turn = 4 image placeholders + prompt text, `add_generation_prompt=True`, no system turn (`adapter:399-407`) | same | none |
| 12 | post-processing | `batch_decode(skip_special_tokens=True)` (`adapter:454`); the evaluator takes `split("</think>")[-1].strip()` then truncates to 200 words for its GPT judge (`evaluator_3d.py:321-322`) | `generated_report` = split + strip; `raw` = untouched decode | no 200-word truncation (judge input only) |

Orientation note (official behaviour, reproduced as is): `Resize((32, 256, 256))` acts on the RAS axes (x, y, z), so
the 32-voxel "depth" of the PE-3D input is the left-right axis and the 4 anchor slices are **sagittal** y-z planes at
x = 0, 10, 21, 31 of 32. The outer two are the lateral FOV edges (arms, air). The paper calls the axes
"depth x height x width" and says anchors are "randomly sampled"; the eval code samples uniformly with `random=False`.
We follow the code. Dry-run PNGs: `_work/tmp/clinfusion_8b/dryrun/`.

Model construction (`adapter:269-364`, unchanged): base `Qwen3-VL-8B-Instruct` (bf16, `flash_attention_2`,
`device_map={"": "cuda:0"}`), DINOv2-L and OpenCLIP ConvNeXt-L-d-320 from their pretrained weights, PE-3D built from
scratch (`pe_3d` path `""`), wrapped in `Qwen3VL_VisionWrapper`; then the ClinFusion-8B checkpoint via
`load_sharded_checkpoint(strict=False)`. Checked without weights (dry run, meta device): the official construction
path yields 1,957 tensors = the 1,957 tensors in the checkpoint index, 0 missing / 0 unexpected, 0 shape mismatches
against the shard headers (fetched by HTTP range requests), all bf16. Nothing stays at random init.

## Prompt

The official CT-RATE report protocol ("RoI-grounded", `evaluator_3d.py:198-305`, paper Sec. 4.2.3) first asks GPT-4.1
to extract a "Clinical Indication" and "Areas of Focus" **from the reference report** and puts them into the prompt.
That conditions generation on the ground truth and needs a proprietary API, so it cannot be used for a comparison
in which no other model sees the reference. Two GT-free options are implemented:

* `--prompt official_fallback` (default): the official template filled with the official fallback values the same
  function uses when no context can be extracted (`indication_part` default, `evaluator_3d.py:259`; `focus_part`
  fallback, `:280`; template `:283-292`). The text is re-derived from the official source at run time (AST) and
  asserted equal to the copy in `infer.py`:

```
You are an expert radiologist. Your task is to analyze a medical image and write a report based on the provided clinical context.

**Clinical Indication:** General radiological evaluation.

Based on this indication, you are asked to evaluate the following key areas. Your report must focus on these topics.

**Areas of Focus:**
General evaluation of all visible structures.

**CRITICAL INSTRUCTION:** Your generated report MUST ONLY describe findings related to the **Areas of Focus** listed above. Do NOT include any findings, observations, or comments about areas or structures NOT mentioned in the list. Your response will be evaluated based on how accurately you perform a focused examination based on the clinical context.

Generate a complete report with two sections, 'Findings' and 'Impression'. Your output must follow this format EXACTLY:
Findings: [Text of your findings here, covering ONLY the focus areas]

Impression: [Text of your impression here, summarizing ONLY the focus areas]
```

  Rendered input (468 tokens, 256 of them image tokens):
  `<|im_start|>user\n` + 4 x `<|vision_start|><|image_pad|>x64<|vision_end|>` + prompt + `<|im_end|>\n<|im_start|>assistant\n`.

* `--prompt ctrate_question`: the CT-RATE-VQA report question that the official eval jsonl assigns to each volume
  (42 templates, e.g. `Generate radiology report for the CT.`; 280 input tokens). The official evaluator ignores
  this field, but CT-Rate-VQA is part of ClinFusion's stage-5 training mix (paper, Extended Data Table 1).

The paper's own context-free ablation ("w/o Context", Suppl. Table 6: CT-RATE judge-F1 4.71 vs 21.6 with GT context)
removed the indication / focus lines; its exact wording is not released.

## Decoding

Official config (`config_3d_clinfusion.yaml:41-46`): `temperature 0.0, top_p 1.0, max_new_tokens 4096, seed 42,
batch_size 2`. The adapter forwards `do_sample/temperature/top_p` only when `temperature > 0` (`adapter:440-448`), so
`generate()` falls back to the model's `generation_config`, which the adapter loads from the base
`Qwen3-VL-8B-Instruct` dir: `do_sample=True, temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.0`. The
official evaluation therefore samples.

* `--decoding official` (default): exactly that (official `generate()` unchanged): nucleus/top-k sampling T 0.7,
  top-p 0.8, top-k 20, repetition_penalty 1.0, max_new_tokens 4096, eos `<|im_end|>` (151645), torch seed 42.
* `--decoding greedy`: `do_sample=False`, what the official HF Space `app.py:270-274` does for temperature 0 (the
  intent of `temperature: 0.0`).

## Deviations (complete list)

1. Prompt: official template + official no-context fallback instead of GPT-4.1-extracted GT context (above).
2. Batch size 1 instead of 2 left-padded pairs (no padding / batch-composition effects).
3. Seed: `transformers.set_seed(42)` before every volume instead of `torch.manual_seed(42 + worker_id)` once per Ray
   worker (`rollout.py:166-171`); the official RNG stream depends on sharding and batch order anyway. Outputs become
   independent of shard count, order and resume.
4. CPU preprocessing one volume ahead in a thread (same function, same input); dry run asserts the volume and the
   anchor slices are bit-identical to the full official chain `read_nifti -> nifti_resize -> _pre_sample_slices_from_volume`.
5. `nifti_resize` skipped when it would be a no-op (all CT-RATE volumes): identical output, saves a float64 copy.
6. Errors: the adapter's file-path branch silently substitutes a zero volume on preprocessing errors
   (`adapter:545-548`); the rollout's in-memory branch, which we use, raises. We log, skip, and retry on resume;
   plus an HU sanity check (`common.ctrate.hu_sanity`).
7. Attention: `flash_attention_2` as in the adapter; if flash-attn is unusable at run time (e.g. pre-Ampere GPU) the
   runner falls back to `sdpa` with a warning, recorded per row (`attn_implementation` in `raw.jsonl`).
8. No 200-word truncation of the output (judge-only step).
9. Environment: no vllm / ray (orchestration and other models only). Versions = the full official
   `requirements.txt` resolved as of the release date 2026-07-27 (`official.lock.txt`), our subset constrained to it
   (`requirements.lock.txt`): python 3.11.13, torch 2.8.0+cu128, torchvision 0.23.0, transformers 4.57.0,
   tokenizers 0.22.2, monai 1.6.0, open_clip_torch 3.3.0, timm 1.0.28, numpy 2.2.6, nibabel 5.4.2, deepspeed 0.19.3,
   accelerate 1.14.0, flash_attn 2.8.3 (prebuilt wheel `flash_attn-2.8.3+cu128torch2.8-cp311-cp311-linux_x86_64.whl`
   named in the official README, sha256-pinned).

## Weights (`bash run.sh prepare`, ~44.3 GB into `$HF_HOME`, none gated, access checked as jawbra)

| repo @ revision | files | size | used for |
|---|---|---|---|
| `Alibaba-DAMO-Academy/ClinFusion-8B` @ `884c6ad` | all | 24.2 GB (5 bf16 shards) | fine-tuned weights (all 1,957 tensors) |
| `Qwen/Qwen3-VL-8B-Instruct` @ `0c351dd` | all | 17.6 GB | base init (fully overwritten), processor, tokenizer, chat template, generation_config |
| `facebook/dinov2-large` @ `47b73ee` | config, preprocessor_config, model.safetensors | 1.2 GB | DINOv2 init (overwritten) + its image processor |
| `laion/CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup` @ `654d0f8` | open_clip_config.json, open_clip_pytorch_model.bin | 1.4 GB | ConvNeXt init (overwritten) + its transform |

`prepare` is idempotent and resumable (HF cache), checks sizes and sha256 of every LFS file once (recorded in
`_work/hf_small/clinfusion_8b/prepare_ok.json`), checks every ClinFusion shard is readable, and symlinks the snapshots
into `<clone>/cache/models/`. `--check-access` only queries the Hub.

## Resources (estimates; no GPU in the build sandbox)

* VRAM: 12.08 B bf16 parameters = 24.2 GB of weights; KV cache <= 0.7 GB at 4.5k tokens; ~26-28 GB peak during
  loading. Any 40/80 GB GPU.
* CPU: preprocessing 3-11 s per volume (read 1-6 s, MONAI 2-5 s; largest volumes measured: 1024x1024x365 and
  512x512x708 at <= 11 s, peak RSS 12 GB), hidden behind generation by the prefetch thread.
* Time: model load ~2-5 min per job. Generation is HF `generate`, batch 1, FA2: assuming ~25-40 tok/s on an H100 and
  ~300-500 new tokens per report, ~10-20 s per volume, i.e. ~4.5-9 GPU-hours for 1,564 volumes (~1.2-2.3 h on 4 GPUs
  with `--shard i/4`). Reports that run to `max_new_tokens=4096` take ~2-3 min each.

## Run

```
bash setup_env.sh                       # done once (idempotent)
bash run.sh prepare                     # CPU, ~44 GB
bash run.sh dryrun --limit 3            # optional: preprocessing + equality + prompt + meta-model checks
for g in 0 1 2 3; do nohup bash run.sh infer $g --shard $g/4 >/dev/null 2>&1 & done
bash run.sh merge                       # -> runs/external_baselines/ctrate/clinfusion_8b/reports.csv
```

Logs: `_work/logs/clinfusion_8b/`. Per job: `parts/<tag>.csv`, `<tag>.raw.jsonl` (raw text, token counts, timings,
seed, attention), `<tag>.run_config.json` (prompt, effective generation config, revisions).
