# Astra on CT-RATE: inputs, preprocessing, prompt, decoding, weights

**Model.** Astra (Wang et al., arXiv 2605.31437v3): Merlin 3D ResNet-152 encoder -> 6-layer Perceiver
(32 latents) -> Linear -> LayerNorm -> Qwen2.5-VL-7B language model (vision tower removed). It was trained
with SFT (LoRA r=32) on style-harmonised reports from 5 cohorts, then GRPO, and released as one merged
checkpoint.

**Pinned sources.**
- Code: `github.com/zh-Wang-Med/Astra` @ `42061d5fe7b7c92a465f123a13f218c194691175`, cloned to
  `_work/third_party/astra`.
- Reference script: `infer_one_ct.py`, the official inference demo. All preprocessing, model, prompt and
  decoding code is **imported** from it, not copied.
- Cross-checked against `sft/` (training and test), `r1_v/` (GRPO), `infer_one_ct_offload.py` (the
  authors' Code Ocean variant) and the paper (Methods 4.2 and 4.5.2, Table 7).

**Eval set = Astra's own CT-RATE test set.** Paper Table 7 lists CT-Rate as train 24,128 / test 1,564
("official dataset splits"), which is our 1,564-volume eval set. So there is no train/test overlap.

## 1. Input source (decision: `--source radgenome`, default)

The Astra authors do not feed raw CT-RATE files. Their CT-RATE input is the **RadGenome-ChestCT
`valid_preprocessed`** version of each volume:

- The authors' Code Ocean demo input is
  `/data/dataset/valid_preprocessed/valid_787/valid_787d/valid_787_d_1.nii.gz`
  (`infer_one_ct_offload.py:66-68`). That is RadGenome's folder layout.
- Their pretraining code reads `../dataset/radgenome_chestct/dataset/valid_preprocessed/` and builds the
  same paths (`pretrain/scripts/data_inference_nii.py:672,692-693`).
- The SFT default annotation file is `radgenome_data.json` (`sft/config/config.py:8`). The paper uses
  RadGenome's region-level reports for CT-Rate (Methods 4.2.1). The chest prompt's region list,
  including the typo "bronchie", is RadGenome's region set.

RadGenome's own script `processed_code/preprocess_ctrate_valid.py:80-129` does the following to the
original CT-RATE release:

1. MONAI `Orientationd("LPS")`.
2. `CropForegroundd` (default `x > 0` on raw values).
3. Metadata slope/intercept to HU.
4. Trilinear resize (align_corners=False) to about 1x1x3 mm.
5. Save as float32 with an identity affine.

We checked this against our files. **RadGenome file == trilinear-resize(RAS-ordered CT-RATE HU array)**:
max|d| <= 0.0064 HU on 5 volumes (`selfcheck.py` step 5). So the anatomy and HU values are identical.
Only the voxel grid differs.

`run.sh prepare` downloads exactly these files: 1,564 files, 74.9 GB, dataset rev `9f7043ea`,
sha256-verified. They are fed **unchanged** into the official pipeline.

`--source ctrate` (alternative) feeds `/workspace/data/ct_rate/validation/...` directly. The official
`Orientationd("RAS")` flips our LPS-stored arrays into the same RAS order as RadGenome (same centre of
mass). The final 224x224x160 model inputs agree with the RadGenome route at **corr 0.995-0.999, mean|d|
0.008-0.019** (5 volumes, values in [0,1]). The remaining difference is the intermediate 1x1x3 mm
resampling.

RadGenome inherited z-spacing quirks from the original-release metadata. For example, `valid_1_a_1` has
62 slices where 125 would be expected at 3 mm. Astra trained and tested on these exact files, and the
default route reproduces them.

**HU.** Neither route applies the `validation_metadata.csv` RescaleIntercept:

- RadGenome volumes are already HU, because their script applied slope/intercept to the raw release.
- Our CT-RATE copy is HU, and `infer_one_ct.py` never rescales.

So the sanctioned HU deviation is not needed here.

## 2. Provenance (official file:line at 42061d5 -> runner -> deviation)

| # | step | official source | runner | deviation |
|---|---|---|---|---|
| 1 | input file | RadGenome `valid_preprocessed/<id>.nii.gz` (see section 1) | `--source radgenome` (manifest path from `prepare`) | none (`--source ctrate` is the alternative) |
| 2 | read | `LoadImaged` (`infer_one_ct.py:56`); MONAI 1.3.0 tries `NibabelReader` first, and the official env has no ITK; float32 | `off.load_ct` | none |
| 3 | channel | `EnsureChannelFirstd` (`:57`) | same | none |
| 4 | orientation | `Orientationd(axcodes="RAS")` (`:58`); no-op on RadGenome's identity affine; flips x,y on CT-RATE (LPS) | same | none |
| 5 | crop | `CropForegroundd(select_fn = x > -1000)` (`:47-48, 59-63`), margin 0, `allow_smaller=True` (MONAI 1.3.0 default). Offload variant's `allow_smaller=False` (`infer_one_ct_offload.py:110`) is bit-identical | same | none |
| 6 | resize | `Resized(spatial_size=(224,224,160))`, MONAI default mode `area` (`:64`); paper Methods 4.5.2 | same | none |
| 7 | intensity | `ScaleIntensityRanged(a_min=-1000, a_max=200, b_min=0, b_max=1, clip=True)` (`:65-72`) | same | none |
| 8 | tensor | `ToTensord`, float32, `unsqueeze(0)`, giving `[1,1,224,224,160]` (`:73, 104-122`) | same, then `MetaTensor.as_tensor()` | same values; identical generated ids (selfcheck 6) |
| 9 | training check | SFT `sft/dataset/data_helper.py:222-235,418-419` and RL `r1_v/.../open_r1/data_helper.py:119-132,197-198` use the same `ImageTransforms_merlin_chest` | executed verbatim in `selfcheck.py` | **bit-identical** to `load_ct` (3+2 volumes x both sources) |
| 10 | encoder | `Merlin(ImageEmbedding=True)` (`:293`); `I3ResNet.forward` permutes to (B,1,D,H,W) and concats 3 channels (`Merlin-main/merlin/models/i3res.py:60-61`), equal to RL `my_model.py:69-71`; output `[1,2048,10,7,7]` = 490 tokens | official class | none |
| 11 | connector | `PerceiverResampler(2048, dim_head 256, heads 8, 32 latents, depth 6)`, then `.squeeze(1)`, then `llama_proj` 2048->3584, then `LayerNorm` (`:338-351, 409-425`), equal to RL `trainer/utils.py:136` | official | none |
| 12 | prompt | `CHEST_PROMPT` + hand-built Qwen chat string (`:251-257, 389-407`), equal to `sft/models/Astra.py:108,241-242` and RL `my_model.py:54,103-104`; tokenised left-padded, `add_special_tokens=False`; 32 `<\|image_pad\|>` embeddings replaced by the visual tokens (`:439-460`) | official `generate_report` | none |
| 12b | embedding write | `input_embeddings[0, positions] = image_embeddings[0]` (`:460`). This is an advanced-index put of the fp32 LayerNorm output (LayerNorm runs in fp32 under CUDA autocast) into the bf16 prompt embeddings; **torch 2.5.1 raises "Index put requires the source and destination dtypes match"**, so the demo as written fails in bf16 | `encode_img` output cast to the LLM embedding dtype first (`infer.install_embedding_cast`) | **cast added**, as in the authors' `infer_one_ct_offload.py:707-712`. Values are identical to the training code's slice assignment (`sft/models/Astra.py:264`, `r1_v/.../trainer/my_model.py:126`), which casts implicitly (checked bit-exact) |
| 13 | decoding | `generate(inputs_embeds, attention_mask, min_new_tokens=2, max_new_tokens=600, do_sample=False)` (`:462-468`, defaults `:520-521` = `sft/scripts/test.sh:28-29`) plus Qwen `generation_config.json` | official | none |
| 14 | precision | LLM bf16 (`:300-307, 516-519`); Merlin / Perceiver / proj / LN fp32 params; `torch.autocast(cuda, bf16)` (`:560-568`); attention SDPA (demo requests nothing; flash-attn is used only in training) | same | none |
| 15 | output | `batch_decode(skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()` (`:469-474`) | `generated_report` = that string. `raw` = decode with special tokens, plus `n_new_tokens` and `stop` (eos / max_new_tokens) | none |
| 16 | model build | `AstraInference(..., use_lora=True)` by default (`:278-336`); flag `--no-lora` "for a checkpoint saved without LoRA" (`:522-526`) | `use_lora=False` | **= `--no-lora`**, required (section 4) |
| 17 | load | `load_astra_checkpoint`: `torch.load` then `load_state_dict(strict=False)` (`:353-387`); `.eval()`; `.to(device)` (`:556-558`) | official method, plus gates (section 4) | gates only reject; no change to the weights |
| 18 | batching | one volume per `main()` | model loaded once; batch 1; next 2 volumes preprocessed in threads (same function; bit-identical, dry-run) | none |

## 3. Prompt and decoding

Rendered prompt (120 tokens; `<|image_pad|>` id 151655 x 32 at positions 15-46):

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
<|vision_start|><|image_pad|>...x32...<|vision_end|>Generate a comprehensive and detailed diagnosis report for this chest CT image. Structure the report by describing the following regions in this exact order: abdomen, bone, breast, esophagus, heart, lung, mediastinum, pleura, thyroid, trachea and bronchie. For any region without abnormalities, state 'normal.'.<|im_end|>
<|im_start|>assistant
```

**Effective decoding:**

- Greedy (`do_sample=False`, `num_beams=1`).
- `repetition_penalty=1.05`, applied over generated tokens only, because generation starts from
  `inputs_embeds`.
- `min_new_tokens=2`, `max_new_tokens=600`.
- `eos=[151645 <|im_end|>, 151643 <|endoftext|>]`, `pad=151643`.
- `temperature=1e-6` comes from `generation_config.json` and is ignored because sampling is off.

The logits processors actually built by `generate()` in transformers 4.50.0 were checked: `RepetitionPenalty(1.05)`,
`MinLength`, `MinNewTokensLength`.

`generation_config.json` has `repetition_penalty=1.05` and the same eos/pad in **every** Qwen revision.
Only the sampling knobs changed, in March 2025. `tokenizer.json` is byte-identical across revisions too, so
the authors' local Qwen copy cannot have decoded differently.

The SFT test path (`sft/models/Astra.py:417-422`) passed no `do_sample`, so it sampled with
`top_k=1` or `temperature=1e-6`. That is effectively the same greedy decoding.

The offload variant uses `max_new_tokens=300` (a T4 budget), the slow tokenizer (ids identical, checked)
and `eos=<|im_end|>` only. We follow the main demo.

**Output style.** Training targets were lower-cased (`sft/dataset/data_helper.py:395`) RadGenome region
reports. Expect lower-case "region: finding." text in the order of the prompt. We apply no
post-processing beyond the official `strip()`.

## 4. Weights and the LoRA trap

| artifact | HF id @ rev | size | gated | jawbra access | role |
|---|---|---|---|---|---|
| Astra | `zzzwzh/Astra_CTRG` @ `a28dd29e` / `converted_weights.pth` (sha256 `99ca8264...`) | 16.09 GB | no | yes (2026-10-10) | all trained weights |
| Qwen base | `Qwen/Qwen2.5-VL-7B-Instruct` @ `cc594898` (5 shards + configs) | 16.6 GB | no | yes | config, tokenizer, processor and `generation_config` via the official `from_pretrained`; its LLM weights are fully overwritten |
| Merlin | `stanfordmimi/Merlin` @ `66dd0758` / `i3_resnet_..._epoch_99.pt` (sha256 `e274ec09...`) | 1.08 GB | no | yes | loaded strictly by `Merlin()` at construction, then fully overwritten. The local copy in `report_generation/checkpoints/merlin` is sha256-identical and is reused through a symlink at the path the official code reads |
| RadGenome-ChestCT | `RadGenome/RadGenome-ChestCT` (dataset) @ `9f7043ea`, 1,564 files | 74.9 GB | no (API `gated=False`) | yes | input volumes |

`prepare` downloads about 108 GB into `$HF_HOME`. Every file is checked for size and sha256 (Qwen,
Astra, RadGenome) and recorded in `_work/hf_small/astra/PREPARED.json`. Reruns skip verified files
without any network call.

**Why `use_lora=False`.** `converted_weights.pth` comes from `r1_v/src/safe2pth.py`, which renames the
GRPO model's `language_model.perceiver.*` / `language_model.visual_encoder.*` keys and saves
`converted_weights.pth`. Its LLM part is the LoRA-merged `language_model.model.*` / `lm_head` in the
pre-4.52 transformers layout (no `base_model.model`, no `lora_A/B`).

Key check (`selfcheck.py` step 3, remote key dump via HTTP range reads):

- `use_lora=False`: 1,342 / 1,342 tensors match the official model by name and shape (plus the
  `embed_tokens` alias).
- The demo's default `use_lora=True`: 339 LLM tensors are *unexpected* and 731 keys are missing.
  `load_state_dict(strict=False)` would then **silently keep base Qwen2.5-VL** and print only counts.

The authors' own offload script builds without LoRA and demands an exact match
(`infer_one_ct_offload.py:446-467`).

`infer.py` therefore adds three gates around the official loader:

1. Before loading: `torch.load(weights_only=True, mmap=True)` key/shape check. It also refuses any
   non-tensor object in the pickle before the official `weights_only=False` load.
2. After loading: 11 parameters across LLM, Perceiver, proj, LN and Merlin must equal the checkpoint, and
   the alias must be shared.
3. Generation config: `repetition_penalty`, eos, pad and bos of the loaded model must equal the snapshot's
   `generation_config.json`.

The official loader is expected to print `Missing keys: 1; unexpected keys: 0` (the `embed_tokens` alias).

## 5. Resources (estimates; no GPU in the build sandbox)

**VRAM.** Weights on GPU:

- LLM bf16: 7.62 B params = 15.2 GB.
- Perceiver fp32: 1.21 GB.
- Merlin fp32: 0.47 GB.
- proj: 0.03 GB.

That is about 16.9 GB. Activations (Merlin at `[1,3,160,224,224]` in bf16), KV cache (<50 MB for 720
tokens) and the CUDA context add about 2-3 GB. **Peak is about 19-20 GB**: it needs a 24 GB GPU or
larger and is comfortable on 40/80 GB.

**Time per volume.** About 6-12 s on an A100/H100:

- HF `generate` at batch 1 runs at roughly 25-35 tok/s, and reports are estimated at 150-350 tokens.
- Merlin forward takes about 0.2 s.
- Preprocessing runs in parallel threads: 0.7 s per RadGenome volume, 2-8 s for raw CT-RATE (measured
  on CPU).

That gives 1,564 volumes in about 2.5-5 GPU-hours, or about 40-80 min with `--shard i/4` on 4 GPUs.
Model load takes about 2-4 min per job and peaks at about 35 GB of CPU RAM.

## 6. Verification done (CPU sandbox)

- `setup_env.sh` built the env. Every installed package that the official env pins has the official
  version, and `import infer_one_ct` plus the bundled `merlin` succeed.
- `infer.py --dry-run --limit 3` (both sources): `[1,1,224,224,160]` float32 in [0,1]. The prefetched
  tensor is bit-identical to a direct official `load_ct` call.
- `selfcheck.py`:
  - prompt and tokenisation;
  - effective decoding config;
  - checkpoint keys;
  - `load_ct` == SFT and RL training transforms == offload variant (bit-identical);
  - RadGenome relation;
  - official `encode_img` / `generate_report` end-to-end with a real-size random Merlin and Perceiver
    plus a tiny random Qwen2.5-VL LM;
  - `infer.run()` loop on CPU: failure is logged and skipped, exit 3; resume works; abort after 5
    consecutive failures, exit 1.
  - `--fake-weights`: `infer.load_model()` plus `run()` exactly as on the GPU, on CPU in bf16, with a fake
    snapshot (real config, 1 decoder layer) and a `converted_weights.pth` in the released key layout.
    This covers the official constructor including Merlin's offline checkpoint lookup, the official loader
    (`Missing keys: 1; unexpected keys: 0`), the three gates and generation. **This test exposed the
    `index_put` dtype bug in row 12b**, which would otherwise have failed every volume.
- `prepare.py --check-only`: access to all 4 repos; RadGenome covers 1,564/1,564 volumes.
  The Merlin placement step and a 2-volume RadGenome download/verify/resume ran for real.

## 7. Risks / open points

- The source default (RadGenome) is a judgement call. It reproduces the authors' exact CT-RATE inputs.
  `--source ctrate` with `prepare --no-radgenome` is the cheaper alternative, at input corr >= 0.995.
- Not run on a GPU. The first job should be `bash run.sh infer 0 --limit 3`. Check two things:
  - the log shows `Missing keys: 1; unexpected keys: 0`;
  - reports are lower-case region-structured English.
- References in our eval are CT-RATE findings, not RadGenome region reports. Lexical metrics will be
  penalised by the style difference; this is the official output.
- The Merlin file is a symlink into `/workspace/checkpoints/merlin`.
  If that file moves, rerun `prepare`, which then downloads it.
- The shared `jawbra` token is rate-limited (1000 API calls / 5 min). `prepare` makes about 15 API calls
  plus 1,564 file resolves, and waits 5 min on HTTP 429.

## Commands

```
bash baselines/astra/setup_env.sh                 # once, idempotent
bash baselines/astra/run.sh prepare               # CPU, ~108 GB, resumable (--no-radgenome, --check-only)
bash baselines/astra/run.sh selfcheck             # optional, CPU, ~3 min
bash baselines/astra/run.sh infer 0 --limit 3     # smoke test
bash baselines/astra/run.sh infer 0               # all 1,564; or infer <g> --shard i/4 on 4 GPUs
bash baselines/astra/run.sh merge                 # -> runs/external_baselines/ctrate/astra/reports.csv
```
