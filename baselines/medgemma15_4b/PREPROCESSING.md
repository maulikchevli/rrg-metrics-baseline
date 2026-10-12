# MedGemma 1.5 4B (`google/medgemma-1.5-4b-it`) on CT-RATE

Zero-shot, as recommended by the authors: the official Hugging Face CT notebook, run
unchanged on the 1,564 CT-RATE validation volumes. Only two things differ from the notebook:
the input format (NIfTI instead of DICOM; the HU rescale is skipped, as sanctioned) and the
prompt wording (a report request instead of the notebook's liver yes/no question).

## Pinned sources

| what | pin |
|---|---|
| official code | github.com/google-health/medgemma @ `a60a66024f6153496dfa9490dba12d4f1fbd092e` (HEAD of `main`, 2026-04-07), cloned to `_work/third_party/medgemma15_4b` |
| CT recipe | `notebooks/high_dimensional_ct_hugging_face.ipynb` (sha256 `75f527af...`). The model card points here for CT pre-processing (README L145-149). |
| weights | `google/medgemma-1.5-4b-it` @ `91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b` |
| paper | MedGemma 1.5 Technical Report, arXiv:2604.05081 (v2): Sec. 2.3.1, Sec. 3.2.1, App. A, Table 13 |

The recipe is a notebook, not a module. `official_ct.py` therefore pulls the needed
statements out of the hash-pinned notebook with `ast` and `exec`s them unchanged. It does
not re-implement them, and it fails if the notebook hash or any expected source line
changes. The line numbers below are lines of the `.ipynb` JSON file.

## Provenance (official source -> our code -> deviation)

| step | official (pinned clone) | ours | deviation |
|---|---|---|---|
| read volume | cell 10 L259-266: DICOM instances via `pydicom.dcmread`, `pydicom.pixels.apply_rescale(pixel_array, ds)` -> HU | `infer.load_volume_lps`: nibabel, stored int16 values as-is | **sanctioned**: no rescale (NIfTI already HU; scl_slope/inter NaN). `check_official.py` shows that `apply_rescale` on the equivalent DICOM gives identical HU |
| in-plane orientation | DICOM `pixel_array`: rows anterior->posterior, columns patient right->left (radiological view) | volume reoriented to LPS (a no-op: all 1,564 are stored LPS with axis-aligned affines); slice = `data[:, :, k].T` | none. NIfTI voxel (0,0,k) equals the metadata `ImagePositionPatient`. Contact sheet: anterior up, liver on the image left, as in the notebook's own GIF |
| slice order | cell 9 L234: `sorted(..., key=InstanceNumber)`. The notebook's rendered example (cell 12 GIF output) runs heart -> lower abdomen, i.e. superior -> inferior | `SliceRef.InstanceNumber = N - k` (1 = most superior), then the official sort | **assumption**: CT-RATE NIfTIs carry no InstanceNumber. We use the usual cranio-caudal numbering, which matches the notebook example |
| slice selection | cell 9 L237-239: `MAX_SLICE = 85`; `idx = int(round(i/85*(N-1)))` for i = 1..85 (Python banker's rounding; never picks the top slice, always the bottom one) | official statement exec'd | none. N = 122-708 for all volumes, so always 85 slices. Paper Sec. 2.3.1: "capped ... to a maximum of 85", "sampled slices equidistantly" |
| resampling / crop | none in the notebook (native slices) | none | none (see risk 3 for the paper's conflicting CT-RATE note) |
| windowing -> RGB | cell 12 L305-320: R [-1024, 1024], G [-135, 215], B [0, 80] HU; `clip` -> float32 -> `(x-min)/(max-min)*255`; L324-328 `np.round(...).astype(uint8)` | official code exec'd | none. The paper (Sec. 2.3.1) gives the same three windows. See risk 5 for the serving container |
| image encoding | cell 14 L375-385 `_encode`: PIL JPEG (default quality 75), base64 `data:image/jpeg` URI | official code exec'd | none (JPEG is part of the recipe) |
| prompt layout | cell 14 L401-413: one user turn = `[instruction]` + per slice `[image, "SLICE n"]` + `[query_text]` | official code exec'd with our `INSTRUCTION` / `QUERY_TEXT` | **wording** (see Prompt) |
| processor | cell 17 L480-486: `AutoProcessor.from_pretrained(model_id, use_fast=True, dtype=bf16, device_map="auto", offload_buffers=True)` -> `Gemma3ImageProcessorFast`: resize to 896x896 (bilinear), x/255, mean = std = 0.5 | official code exec'd | none. The extra kwargs do not change `pixel_values` (checked) |
| chat template | cell 19 L508-514: `apply_chat_template(add_generation_prompt=True, continue_final_message=False, return_tensors="pt", tokenize=True, return_dict=True)`; model's `chat_template.jinja` | official code exec'd | none |
| model | cell 17 L480-487: `AutoModelForImageTextToText`, `dtype=torch.bfloat16`, `device_map="auto"`, `offload_buffers=True` | official code exec'd (model_id = local snapshot of the pinned revision) | none (default attention = sdpa) |
| decoding | cell 19 L518-522: `torch.inference_mode()`, `inputs.to(model.device, dtype=bfloat16)`, `generate(do_sample=False, max_new_tokens=2000)`; generation_config eos = [1 `<eos>`, 106 `<end_of_turn>`] | official code exec'd | none. Greedy matches the paper's temperature 0.0 for MedGemma 1.5 evaluations. transformers 5.2 replaces the hub default `cache_implementation="hybrid"` with the dynamic sliding-window cache, so there is no auto `torch.compile` |
| post-processing | cell 19 L525-533: `post_process_image_text_to_text(skip_special_tokens=True)`, drop the echoed prompt | official code exec'd | none |
| thinking trace | `cxr_anatomy_localization_with_hugging_face.ipynb` cell 15 L312-315 (MedGemma 1.5: "the model may think even without being prompted to"): keep the text after `<unused95>` | official code exec'd | an unterminated trace (`<unused94>` without `<unused95>`) is all reasoning, so `generated_report` is `""` and the volume is flagged `thinking_unterminated` in raw.jsonl (contract: reasoning stripped) |

## Prompt

The notebook's prompt is a liver teaching question ("You are an instructor teaching medical
students ... from the center of the abdomen ... is this image a good teaching example of
liver pathology? ... 'Final Answer: yes' or 'Final Answer: no'"). No official
report-generation prompt exists for the instruction-tuned model:
- the MedGemma 1 report-generation prompt (`<IMAGE>` + `"<INDICATION> findings:"`) is for the pretrained model and CXR;
- the 1.5 paper's only CT-RATE prompt is a per-condition yes/no question.

We keep the notebook layout and change only the wording, re-using official sentences:

- `INSTRUCTION` = "You are an expert radiologist for chest CT." (paper Table 13, CT-RATE prompt)
  + "You are analyzing a contiguous block of CT slices from the chest. Please review the
  slices provided below carefully." (notebook cell 14, "from the center of the abdomen" -> "from the chest")
- `QUERY_TEXT` = "\n\nBased on the visual evidence in the slices provided above, " (notebook
  cell 14) + "write a radiology report for this chest CT, including findings and impression." (ours)

Rendered input (`run.sh dry-run --limit 1`; middle slices elided; each image expands to
256 soft tokens; 22,496 tokens in total, 21,760 of them image tokens):

```
<bos><start_of_turn>user
You are an expert radiologist for chest CT. You are analyzing a contiguous block of CT slices from the chest. Please review the slices provided below carefully.

<start_of_image>[256 x <image_soft_token>]<end_of_image>

SLICE 1

<start_of_image>[256 x <image_soft_token>]<end_of_image>

SLICE 2
[... 81 more slices ...]
<start_of_image>[256 x <image_soft_token>]<end_of_image>

SLICE 85Based on the visual evidence in the slices provided above, write a radiology report for this chest CT, including findings and impression.<end_of_turn>
<start_of_turn>model
```

`SLICE 85Based ...` (no separator) is what the official template produces: it `trim`s every
text item, so the notebook's leading `\n\n` disappears. The notebook's own prompt renders the
same way. To use the paper's CT-RATE layout instead (images first, then the persona
and question), set `INSTRUCTION = ""` and put the persona sentence in `QUERY_TEXT`.

## Weights (`bash run.sh prepare`)

| repo | revision | files | size | gated |
|---|---|---|---|---|
| `google/medgemma-1.5-4b-it` | `91850547d9f0` | 2 safetensors shards (4.96 + 3.64 GB) + config/tokenizer/processor files | 8.64 GB | yes ("Acknowledge license", HAI-DEF terms, approved immediately) |

- Downloads to `$HF_HOME/hub` (default `/workspace/data/hf_cache`).
- `prepare` is idempotent and resumable. It verifies every file against `hf_manifest.json`
  (size plus LFS sha256 or git blob sha1; the result is stamped so re-runs skip hashing),
  checks that the 1,564 volumes exist, and runs a 1-volume preprocessing smoke test on the
  downloaded files.
- Without access it stops with: "account '<user>' has no access to the gated repo ... click
  'Acknowledge license' ...".
- jawbra has access since 2026-10-10.
- `_work/hf_small/medgemma15_4b` holds the official small files (config, tokenizer,
  processor, chat template, generation config, index, README). They are byte-identical to
  the official repo and to the original mirror copies.

## Environment (`setup_env.sh`)

`_work/envs/medgemma15_4b`: python 3.12.13 (uv-managed), torch 2.8.0+cu128,
torchvision 0.23.0+cu128, transformers 5.2.0, huggingface-hub 1.5.0, tokenizers 0.22.2,
safetensors 0.7.0, numpy 1.26.4, pillow 12.1.1 (libjpeg-turbo 3.1.3), pydicom 3.0.1,
jinja2 3.1.6, accelerate 1.12.0, nibabel 5.3.2.

- The transformers/hub/tokenizers/safetensors/numpy/pillow/pydicom/jinja2 pins are the
  official serving container's hash-locked pins (`python/serving/requirements.txt`).
- Full freeze: `requirements.lock.txt`.

## Verification (CPU, no weights)

- `run.sh dry-run --limit 3` (first 3 eval volumes):

  | volume | NIfTI | 85 slices k (sup->inf) | RGB uint8 mean R/G/B | pixel_values (85,3,896,896) fp32 | prep |
  |---|---|---|---|---|---|
  | valid_1000_a_1 | 1024x1024x194, 0.39/1.5 mm, HU [-1024, 2042] | 191,188,186 ... 2,0 | 56.96/40.68/37.75 | min -1, max 1, mean -0.642, std 0.519 | 5.0 s |
  | valid_1001_a_1 | 512x512x213, 0.68/1.5 mm, HU [-1024, 1668] | 210,207,205 ... 2,0 | 63.58/44.89/43.30 | min -1, max 1, mean -0.601, std 0.549 | 1.5 s |
  | valid_1002_a_1 | 1024x1024x256, 0.33/1.5 mm, HU [-1024, 3071] | 252,249,246 ... 3,0 | 61.50/49.41/47.02 | min -1, max 1, mean -0.584, std 0.551 | 5.5 s |

  Each volume gives `input_ids` (1, 22496), 21,760 image tokens; the dry run peaked at 5 GB RSS.
  The largest volume (valid_83_a_1, 1024x1024x365) takes 8.8 s, the longest (valid_390_a_1,
  708 slices) 3.8 s.
- `run.sh check` (4 volumes covering 512/768/1024 matrices and RescaleIntercept -1024/-8192):
  each NIfTI is written back out as a DICOM series and run through the notebook's cells
  9 -> 10 -> 12 -> 14 -> 19. The selected slices, HU arrays, uint8 RGB slices, JPEG data URIs,
  messages, `input_ids`, `attention_mask`, `token_type_ids` and `pixel_values` are all
  **exactly equal** to the runner's.
- Full `infer.py` loop on CPU with a tiny random Gemma3 (same tokenizer, 896 px / 256 tokens
  per image, official generation config):
  - official model loading and generate/post-processing run;
  - rows and raw.jsonl are written;
  - a missing volume is logged and skipped (exit 1), and a resume skips done volumes;
  - 5 consecutive failures abort with exit 2.

## Estimates (one H100 NVL, 94 GB)

- **VRAM**: about 18-25 GB peak expected. That is 8.6 GB of bf16 weights plus SigLIP
  activations for 85 images at 896 px plus a 22.5k-token prefill with sdpa. The notebook
  targets a 24 GB L4. If sdpa falls back to the math kernel for the 22.5k x 22.5k
  bidirectional-image mask, the worst case is about 40 GB. `peak_vram_gib` is logged per volume.
- **Time**: about 10-30 s per volume.
  - About 2-3 s prefill: ~4.6e14 FLOPs vision + ~2e14 LM.
  - About 20-25 ms per new token (HF eager generate, batch 1) x a typical 300-600 tokens.
  - CPU preprocessing (1.5-9 s) overlaps with generation (prefetch thread).
  - Worst case: 2,000 tokens, about 50-60 s.
  - All 1,564 volumes: about 5-12 GPU-hours, or about 1.3-3 h with `--shard i/4` on 4 GPUs.

## Risks and open questions

1. **Slice order** is an assumption (InstanceNumber = cranio-caudal). It matches the
   notebook's example. If MedGemma was trained on inferior->superior stacks, the order is
   reversed; the paper does not say.
2. **1024x1024 slices** (767 of 1,564 volumes): the paper's training inclusion criterion is
   at most 512x512 per slice. The notebook feeds native slices and the processor resizes
   to 896, so we do the same.
3. **The paper contradicts itself on CT-RATE**. Sec. 3.2.1 says it evaluated on volumes
   "resampled to 480x480x240, as provided by" the CT-RATE authors; App. A says "without
   resampling". We follow the notebook (native volumes, no resampling).
4. **Prompt wording** is ours (see Prompt). Expect verbose markdown reports, possibly with
   disclaimers, as in the model card's CXR examples. They are not stripped.
5. **The serving container** (Model Garden path) defaults to a different green window:
   `generic_dicom_handler.py` L246-250 `TraditionalWindow(175, 80)` = [135, 215] HU, the
   "MedGemma 1.0" window. Its docstring and the notebook's markdown also say "135 HU (fat)".
   The notebook code and the paper both use [-135, 215], which we follow. On our volumes the
   container's window changes G for 30-42% of pixels; R and B are identical. The container
   also uses JPEG quality 95 (cv2) and zero-pads to square; neither applies to the HF path.
6. **CT-RATE status**: the paper calls CT-RATE validation "not seen during any model
   development stages". It reports 18-condition classification on the same 1,564 volumes
   (macro F1 27.0). The model card lists CT-RATE among its datasets.
7. **"Contiguous block"** in the instruction is inherited from the notebook, although the
   85 slices are sampled across the whole scan, as in the notebook.
