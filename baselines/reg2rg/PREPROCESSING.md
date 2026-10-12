# Reg2RG on CT-RATE validation: preprocessing, weights, provenance

Reg2RG: Chen, Bie, Jin, Chen, "Large Language Model with Region-Guided Referring and Grounding for
CT Report Generation", IEEE TMI 2025. Code: github.com/zhi-xuan-chen/Reg2RG @ `7d94b3490d563e0162eb93fda40b4356155419d1`
(HEAD, 2025-06-28), cloned to `_work/third_party/reg2rg` and imported verbatim (never modified).

```
bash run.sh prepare                      # CPU, ~16.3 GB download, ~24 GB disk, idempotent
bash run.sh infer 0 --dry-run --limit 3  # preprocessing only
for g in 0 1 2 3; do bash run.sh infer $g --shard $g/4 & done; wait; bash run.sh merge
```

## What the official inference consumes

`src/test_radgenome.py` + `configs/test_radgenome/jhcpu7.sh` read RadGenome-ChestCT, not CT-RATE:
`dataset/valid_preprocessed/<pid>/<pid><study>/<vol>.nii.gz` (volumes) and `dataset/valid_region_mask/seg_<vol>/<region>.nii.gz`
(10 region masks: abdomen, bone, breast, esophagus, heart, lung, mediastinum, pleura, thyroid, "trachea and bronchie").
The RadGenome validation set is exactly our 1,564 eval volumes (all `_1` reconstructions). It is also the set the
authors evaluated: their predictions for the same 1,564 volumes ship with the repo
(`results/Reg2RG_radgenome/radgenome_combined_reports.csv`, with the prompts they used).

We rebuild the RadGenome volumes from the local CT-RATE NIfTIs (`radgenome_preproc.py`) and download RadGenome's masks.
Everything after that is the official code.

## Provenance (official source -> our code -> deviation)

| step | official source | ours | deviation |
|---|---|---|---|
| read volume | RadGenome `processed_code/preprocess_ctrate_valid.py:82` `LoadImaged` (nibabel, float32) | `radgenome_preproc.py` same transform | none |
| channel | `:83` `AddChanneld` | `EnsureChannelFirstd(channel_dim="no_channel")` | AddChanneld was removed in MONAI 1.3 (the authors' pin); same operation |
| orientation | `:84` `Orientationd(axcodes="LPS")` | same, then `torch.flip(dims=x,y)` | the original CT-RATE release had a different affine, so this transform flipped x/y there; today's files are LPS-coded (all 1,564), so the flip is applied explicitly (verified, below) |
| crop | `:86` `CropForegroundd(select_fn=x>0)` on the raw stored values | `select_fn = HU > RescaleIntercept` | identical voxel set (raw = HU - intercept, slope 1 for all 1,564); with HU data `x>0` would crop to tissue >0 HU |
| rescale | `:108` `slope*img + intercept` | not applied | sanctioned: files are already HU (-1024/-8192 intercepts) |
| spacing | `:96-99` XYSpacing/ZSpacing from the metadata CSV | `common.ctrate.metadata_row` | none |
| resample | `:46-68,101-118` transpose, `F.interpolate(trilinear, align_corners=False)` to `int(n*spacing/target)` at 1x1x3 mm | same | **z-grid**: 500/1,564 volumes (32%, mostly Philips/PNMS) are on a different z grid in RadGenome (ratio 0.5x or 2x slices; older CT-RATE ZSpacing). x/y match for all 1,564. The masks define RadGenome's grid, so the mask grid wins (`grid_override` in raw.jsonl). Bit-identical with the published files |
| save | `:128-129` float32 NIfTI, `affine=eye(4)` | same, temp file per volume read by the official dataset code | none |
| sample/regions | Reg2RG `src/Dataset/radgenome_dataset_test.py:118-163` `prepare_samples` | official, `data_folder` = local CT-RATE tree (same 3-level layout) | none |
| region crops, HU window, masks | `:168-230` `mask_nii_img_to_tensor`: masked image (outside = -1024), CropForeground(x>-1000), Resize(256,256,64), clip [-1000,200], (x+400)/600, 3 channels; whole image + masks via CropForegroundd/Resized | official, called as is | none |
| prompt | `:232-285` `text_add_region_tokens` + `text_add_image_tokens`, instruction text at `:274` | official | none (no chat template in Reg2RG) |
| tokenise | `:36-73,288-291` AutoTokenizer (fast) of Llama-2-7b-chat-hf + 366 special tokens, max_seq 2048 | official | none |
| collate | `src/test_radgenome.py:31-84` `DataCollator` | official (main process) | none |
| model | `src/Model/Reg2RG.py:16-87`, `test_radgenome.py:138-151` (Llama fp16 + LoRA r8; vision ViT-3D/perceiver fp32), `torch.load` + `load_state_dict(strict=True)` | official | base-LLM weights not loaded: checkpoint is self-contained (see below) |
| decoding | `Reg2RG.py:118-128` `lang_model.generate(inputs_embeds, max_new_tokens=500, top_k=30)` + the model dir's `generation_config.json` (do_sample=true, temperature 0.6, top_p 0.9), `batch_decode(skip_special_tokens=True)` | official call, untouched config | official seeds once (`setup_seed(20)`, `test_radgenome.py:86-95`); we re-apply `setup_seed(20)` before every volume so outputs do not depend on shard/resume order |
| post-processing | `evaluation/rm_region_text.py:18-23` (`The region N is <area>: ` removed, whitespace collapsed) | `infer.official_whole_report` (same two regexes) -> `generated_report`; untouched decode -> `raw` | none |

Rendered prompt (10 regions, 544 tokens incl. BOS; identical to the prompt the authors logged for the same volume):

```
The global information is provided as the context: <image><image0>…<image31></image>. The region 0 is <region><region0>…<region32></region>. The region 1 is <region><region33>…<region65></region>. … The region 9 is <region><region297>…<region329></region>. Given the provided global and regional information from this CT scan, please generate a comprehensive medical report for each region. First, identify the anatomical area corresponding to each region, then provide detailed information about these anatomical structures and any abnormalities that are essential. You can refer to the global information as the context and take it as a supplement when generating each region report.
```

Regions with an empty mask are dropped by the official code (authors' prompts: 10 regions 1,368x, 9 regions 176x, 4-8 regions 20x).
`<imageK>` / `<regionK>` ids 32004.. / 32036.. index the 32 image latents and 33 per-region embeddings (32 latents + 1 mask embedding)
inserted by `MyEmbedding` via a one-hot matmul.

## Verification (sandbox, no GPU)

- `verify_preproc.py --full --official`: our volume == RadGenome's published `valid_preprocessed` file, **bit-identical**,
  for the first 3 eval volumes (valid_1000/1001/1002_a_1) and 4 more (incl. a -8192 intercept volume and a z-grid override).
  The unmodified RadGenome `process_file()` run on a reconstruction of the original release (raw = HU - intercept,
  RAS-coded affine) gives the same array (except the z-override volume, where current metadata gives another grid).
- Leading z-slices bit-identical for a stratified sample of 24 volumes (z-grid same/0.5x/2x x intercept x manufacturer).
- Grid survey over all 1,564: x/y grid equal for all; z differs for 500 (handled by the mask grid).
- Official dataset items (every tensor + prompt) identical whether fed RadGenome's file or ours (5 volumes with masks).
- CPU build of the official model with the config-only Llama: 710 state_dict entries == 710 checkpoint tensors
  (names + shapes, read from the checkpoint's zip index by HTTP range), so `strict=True` loads. Peak RSS 26.9 GB, 40 s.
- Official `Reg2RG.generate` executed end to end on a real item with a 1-layer Llama (random weights, fp32 on CPU):
  shapes / one-hot / decode path OK.
- Main loop with a stub model: writer, raw.jsonl, failure records, resume, 5-consecutive-failure abort.

## Weights and data (`run.sh prepare`)

| what | HF id (revision) | size | gated? | jawbra |
|---|---|---|---|---|
| Reg2RG checkpoint `pytorch_model.bin` (710 bf16 tensors: full Llama-2-7B + LoRA + ViT-3D + perceiver + mask encoder) | `Trusure/Reg2RG` (6987b93) | 13.72 GB | no | ok |
| `RadFM_vit3d.pth`, `RadFM_perceiver_fc.pth` (loaded by `MyEmbedding.__init__`, then overwritten by the checkpoint) | same | 0.27 + 0.17 GB | no | ok |
| Llama-2-7b-chat-hf `config.json`, `generation_config.json`, tokenizer files | `meta-llama/Llama-2-7b-chat-hf` (f5db02db) | 2.4 MB | **manual** | **403** -> mirror fallback |
| RadGenome `validation_region_report.csv` (used only for the official sample list / GT text) | `RadGenome/RadGenome-ChestCT` (9f7043e, dataset) | 9.6 MB | no (card has a terms prompt, API says ungated) | ok |
| RadGenome `valid_region_mask.tar.gz` -> masks of the 1,564 eval volumes | same | 2.17 GB tar, ~8 GB extracted (estimate) | no | ok |

`RadBertClassifier.pth` (0.5 GB, CE-metric classifier) is evaluation-only and not downloaded.

Base LLM: the checkpoint is self-contained (strict load of every Llama weight), so the 13.5 GB base weights are never
needed. Only config/tokenizer/generation_config are read. jawbra gets 403 on the official repo, so `prepare` takes them
from ungated mirrors (`bienpr/Llama-2-7b-chat-hf` first, 4 fallbacks) and requires each file to be byte-identical to the
official one: git blob sha1 for the JSON files and sha256 for `tokenizer.model`, as published by the official repo's
tree API (readable without access). If a weights file is ever placed in `_work/data/reg2rg/Llama-2-7b-chat-hf`,
the untouched `from_pretrained` path is used instead. Note `rms_norm_eps` = 1e-5 in the official config (older mirror
copies have 1e-6) and the official `generation_config.json` (sampling) exists upstream since at least 2023-08-13
(mirrors created then carry the identical blob), so the authors' 2024-25 copy almost certainly had it.

Data needed per volume: the local CT-RATE NIfTI + 10 mask files; the RadGenome preprocessed volumes are not downloaded
(~75 GB for the 1,564; `verify_preproc.py` fetches single files for checks).

## Compute

- VRAM ~16-18 GB peak (Llama fp16 13.5 GB + fp32 vision/adapter ~0.45 GB + ~1.2 GB one-hot embedding transient + KV cache
  for ~1,050 tokens). One job per GPU; fits a 24 GB card.
- Speed (estimate): the authors' outputs average 397 tokens (median 393, 28/1,564 hit the 500 cap); HF transformers 4.28
  eager fp16 decoding of a 7B model runs at roughly 25-40 ms/token at batch 1 on an H100, so ~10-20 s per volume, i.e.
  ~5-8 h for 1,564 volumes on one GPU, ~1.5-2 h with 4 shards. CPU preprocessing (4-12 s/volume) overlaps in 4 workers.
- Host RAM: ~28 GB peak per job at start (fp32 Llama construction measured at 26.9 GB RSS, then fp16 model + the
  13.7 GB checkpoint), then small. Loader workers: < ~10 GB each on the largest inputs (local 1024x1024x365; RadGenome
  grid up to 374x374x585, where the official code holds 10 float32 masks at full grid); `--num-workers` lowers it.

## Risks / open questions

- Decoding is stochastic (official). Scores will move by run-to-run noise; `--greedy` exists as an ablation only.
  A greedy run and the authors' own outputs (`results/Reg2RG_radgenome/radgenome_combined_reports.csv`, same 1,564
  volumes) bracket that noise.
- The z-grid of 500 volumes follows RadGenome (physically 2x compressed or stretched in z). This is what the model
  was trained and evaluated on; using the corrected spacing would misalign the masks.
- Model tokenizer quirk (official): the decoding tokenizer names region tokens with `i*32+j` (overlapping), the dataset
  tokenizer with `i*33+j`. Harmless: the LM head has 32,000 outputs, so special tokens are never generated.
- DataLoader workers need /dev/shm + Unix sockets; a 60 s probe falls back to in-process loading (slower, same output).
- `prepare` reads ~16 GB from huggingface.co; HF API rate limits (1000 calls / 5 min, shared with other agents) only
  matter for the few metadata calls.
