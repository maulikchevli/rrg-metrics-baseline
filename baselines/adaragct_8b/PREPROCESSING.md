# AdaRAG-CT (8B): provenance, preprocessing, deviations

Liang et al., arXiv 2603.15822 (cite arXiv only). Runner for the in-house cohort (stem `adaragct_8b`) and a CT-RATE
fidelity run with our re-extracted features (stem `adaragct_8b_ours`). The paper's CT-RATE row stays the authors'
released predictions (`runs/external_baselines/ctrate/adaragct_8b`).

## Pins

| what | source | pin |
|---|---|---|
| code | github.com/renjie-liang/Adaptive-RAG-for-3DCT-Report-Generation -> `_work/third_party/adaragct` | `df78b3697d1d` |
| weights, embeddings, retrieval DB, released predictions | huggingface.co/LiangRenjie/AdaRAG-CT -> `_work/hf_adaragct` (repo layout; cwd of every official call) | `b6a67a1f5810`; 43 files / 23.5 GB, size + LFS sha256 / git-blob sha1 in `assets_manifest.json` |
| ViSD-Boost organ encoder (official) | github.com/alibaba-damo-academy/ViSD-Boost GitHub-LFS `checkpoint.pth`, `checkpoint_vqvae.pth` -> `_work/hf_adaragct/visdboost_official` | `42d18a9c3d38` (sha256 in manifest) |
| fVLM data scripts (reference) | github.com/alibaba-damo-academy/fVLM -> `_work/third_party/adaragct_fvlm` | `723a1f978a37` |
| CT-CLIP CTViT | `/workspace/code/CT-CLIP` + `clip_visual_encoder.pth` (== CT-CLIP_v2.pt visual_transformer, checked) | `a2a155c6` |
| retriever text model | microsoft/BiomedVLP-CXR-BERT-specialized, copied from another account's HF cache into `_work/hf_adaragct/hf_home` | snapshot `5157bdba` |
| env | `_work/envs/adaragct_8b`, python 3.11, torch 2.8.0+cu128, transformers 4.57.1 (the version in the authors' `config.json`), peft 0.17.1, monai 1.3.2 (fVLM's), vector-quantize-pytorch 1.1.2 | `requirements.lock.txt` |

Skipped from the bundle: `training_state.pt` (4.5 GB optimizer state; the inference config comes from
`configs/adaragct_8b.yaml`, whose inference fields match the base run's logged config: `system_prompt: detailed`,
`whole_ct_key: ct_clip_max`), the 70B track, oracle/VQA/train-context files.

## Generation (infer.py) = official code, unchanged

`inference_rag.load_model` (fp16 PEFT on the merged base), `load_validation_data`, `load_text_encoder`,
`load_sentence_db`, prompt as `main()` builds it, `rag_token_generate(mode="normal_rag", retrieval_stage="two",
max_new_tokens=600, max_retrievals=8, cooldown_tokens=5, top_k=3, rag_logit_bias=0, repetition_penalty=1.2)`.
These equal `main()`'s defaults and every record of the released `infer_step_2000.jsonl` (2,987 records: all
`cooldown_tokens` 5, `rag_logit_bias` 0, `global_context_words` 0, retrieval logs carry `probe_text` = normal_rag,
retrieval counts 0-8). Two-stage vs text2text is checked by `calibrate.py` (`retrieval_stage_check`: are the released
context sentences inside the two-stage candidate pool?) and written to `selection.json`.
Deviations: `nltk.download` no-op (called per sample and at import of `train_rag`; normal_rag never uses punkt);
per-token prints captured; `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` (torch 2.8 default `weights_only=True` would refuse
the authors' pickles; all files hash-pinned). Retrieval corpus = the released CT-RATE train sentences (English), as
shipped; in-house reports are therefore English and scored with the language-agnostic in-house pipeline.

## Features (not released by the authors; re-implemented, calibrated)

| step | official source | ours |
|---|---|---|
| orientation | CT-RATE files are L,P,S; fVLM/CT-CLIP never reorient | `volumes.Volume`: in-house via `inhouse_rerun/orient.load` (zfix table), then reorder to L,P,S by the affine (no-op on CT-RATE). Never RAS canonical. |
| HU | fVLM `fix_data.py:41-44` / CT-CLIP apply metadata slope/intercept to the *raw* release | calibration axis `asis` / `meta_guard` (CT-RATE metadata; in-house: intercept -1024). Unconditional rescale excluded: the released embeddings of the 426 intercept -8192 val volumes are not collapsed (a constant input would give one vector). |
| organ masks | fVLM: TotalSegmentator `total`, `resize.py` 4-organ merge | CT-RATE: TS (calibration only) or VISTA; in-house: VISTA re-run on orientation-corrected scans (`vista_zfix`, `inhouse_rerun/vista_labels.py`), labels 28-32 / 115+108 / 11 / 6. Old /workspace/data labels never used. Labels on another grid are resampled through world coordinates (refused if <95% coverage). Axis `raw` / `cc1pct`. |
| organ chain | fVLM `resize.py` (1x1x3 mm), `preprocess.py` (HU [-1150,350], bbox crop, pad 112x256x352); ViSD `eval.py` windows | `visd.py`, same MONAI 1.3.2 transforms in memory; `center_crop` from the pinned eval.py; `VISDBOOST.forward_test_win` unchanged. Axes: window `own` (eval.py) / `multi`; weights `best_e2e` / `official`. |
| whole CT | CT-CLIP `data_inference_nii.py` (== CT-CHAT encode_script) | `ctvit.py`, axis `ctclip` / `clipafter` (CT-CLIP training order) / `monai` (run_ct_chat), x HU. |

**CT-CLIP finding (2026-11-22, CPU):** the author's own CT-CLIP token grids (HF dataset LiangRenjie/ORCA-3DCT,
`ct_rate/uncompressed/ct_clip`) max/mean-pool exactly to the released `ct_clip_max/avg` (cos 1.0), but none of our
variants (3 paths x 2 HU, x/y/z flips, in-plane transpose, bf16, CT-CLIP_v2 weights) reproduces their tokens:
<6% identical tokens, `ct_clip_avg` cos 0.66-0.76 (= the released recon-pair level 0.76). Our env reproduces
`ct_chat_fix` tokens exactly (cos 1.00000), so the code is right and the authors' CT-CLIP input differs in a way we
cannot identify. `ct_clip_max` (the model's input) agrees at cos ~0.985, but random pairs of released vectors already
score 0.989, so this token is nearly constant; the whole-CT variant is ranked, not gated.

## Calibration and automatic gate (calibrate.py)

100 CT-RATE eval volumes (in the authors' NPZ, with TS + VISTA masks) x all variants (organ 3x2x2x2 + z-flip control;
whole-CT 6 + control). Thresholds come from the released val embeddings: random-pair p90 cosine per organ (lung 0.83,
heart 0.95, esophagus 0.96, aorta 0.975) and recon-pair cosines (median 0.994-0.997). The in-house recipe = the
best VISTA variant by mean per-organ median cosine; the in-house branch aborts unless every organ has median cosine >=
its random-pair p90 AND top-1 same-study identification >= 50% among the 2,987 released vectors (chance 0.07%).
Reported too: TS-vs-VISTA mask effect, z-flip control, HU evidence, img2img recipe overlap@20.

## Missing organs, coverage, scoring

Missing organ -> zero vector (the authors' convention: 18 zero organ rows in their released val NPZ) and an empty
Stage-1 list for that organ (no injection); a volume whose organ path fails entirely keeps zero organs + CT-CLIP and
still gets a report. `build_index.py` writes `coverage.json/.tsv` and fails if >5% of volumes lack every organ or >1%
lack features (bug signal). Volumes without features get no row (never an empty report); `merge_check.py` requires
>=99% of the cohort. So the in-house scorers see the full cohort like the other arms; coverage.tsv allows a
sensitivity analysis without the zero-organ volumes.

## Launcher semantics: done checks, resume, failures (review 2026-11-22)

The launcher judges a job by its done check after the process exits. The feature, index and generation jobs tolerate a
few unreadable volumes, so their done checks read completion markers (`markers.py`) instead of "every volume has an
output": a job removes its marker when it starts and writes it only when it exits 0 under its own tolerance.
- feature shard `<feat>/.ok_feat_<i>of<n>.json`: recipe digest of `selection.json` (+ sha256 of `zfix.tsv` in-house).
  On resume, NPZs made with another recipe or (in-house) another per-volume `flip_z` decision are recomputed.
- index `<index>/.index_ok.json`: recipe digest + stamp of the feature NPZs (a rewritten NPZ invalidates the index). A
  failed build (coverage limits) leaves `coverage.json` for diagnosis but no marker.
- generation shard `<out>/.adaragct_ok/gen_<i>of<n>.json`: stamp of the index marker. Every report row records the
  digest of its embeddings (`emb_sha` in `parts/*.raw.jsonl`). If the index later changes for a volume that already has
  a report, generation stops with an error instead of keeping the old row (move `parts/` aside or use a new stem).
- A CUDA OOM or other device error never zero-fills a volume's organs. The volume is retried in place up to 3 times,
  60 s apart (other jobs share the GPU), and then fails without an NPZ or report. Only per-volume mask problems
  zero-fill. The in-house extractor first checks that the orientation table and a fresh vista_zfix label index exist,
  and fails before touching any volume if not.
- `calibrate.py` ignores interrupted saves (`*.npz.tmp.npz`) and unreadable files left by a stopped calibration shard.
- In-house smoke (`smoke_inhouse.py`, launcher job `adaragct.smoke_inhouse`, gates every in-house feature shard): the shared
  smoke set (`inhouse_rerun/pick.py`: flip_z=1 L,P,I with a '-' name, flip_z=0 L,P,S, one odd header code) through
  `extract_features.py --mode prod --volumes-file`, `build_index.py --volumes-file` and `infer.py --volumes-file` into
  smoke dirs. Passes iff every volume has a feature NPZ of the selected recipe and current flip_z and a >= 20-word English
  report without `[RAG]` / `<|...|>` / organ / task tokens; verdict `smoke_inhouse.json`, pinned to the selection digest
  and the sha256 of `zfix.tsv`. A volume list never writes the production shard markers.

## Data governance (in-house)

In-house feature NPZs and the in-house index (`visd_embeds.npz`, `ct_clip_embeds.npz`, `img2img_top20.json`: computed
from in-house voxels) live under the restricted derived tree, `<derived>/adaragct_8b/{inhouse,smoke_inhouse}/{feat,index}`
(`<derived>` = `/workspace/data/inhouse/derived_inhouse_rerun`, 0770). Every in-house job exports
`TMPDIR/TEMP/TMP=<derived>/adaragct_8b/tmp` (umask 007) after sourcing `env.sh`; model and HF caches stay in `_work`.
Text stays in `runs/external_baselines/inhouse_rerun/adaragct/`: `build_index.py --stats-dir` writes
`coverage.json/.tsv` there, plus the smoke's reports and verdict. CT-RATE features and indexes stay in `runs/` too.
`status.py` / `markers.py` treat an unreadable derived path as "not done" (exit 1, one line, no traceback).

## Resources (estimates, H100 NVL)

download 25.7 GB; calibration 4 x ~30 min; features 8 (CT) / 12 (in-house) shards x ~1.5 h, <=20 GB GPU each;
generation ~26 GB GPU and ~10 GB RAM per process, ~15-25 s/volume -> 8 x ~65 min (CT-RATE), 12 x ~80 min (in-house);
smoke 48 volumes ~20 min; in-house smoke (3 volumes: extraction + index + generation, 26 GB GPU) ~15-20 min.
