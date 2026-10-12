# Anatomical grounding and transparent baselines for CT report generation — code release

Anonymous code release accompanying the submission *"No More Half Measures: Anatomical Grounding and
Transparent Baselines for CT Report Generation"*. It contains

1. the **evaluation framework**: location (side / lobe / segment) and size scoring, CT-FineBench judging,
   label metrics, wrong-patient control, per-system chance null and bootstrap CIs;
2. the **text route**: segmentation toolbox → structured worksheet → template, prompted writer, trained (LoRA) writer;
3. the **image route**: frozen CoLiPRI tokens → global Perceiver / anatomy-pool / lesion-pool connector → Qwen3.5-2B;
4. our **inference wrappers for the published baselines** (no third-party code);
5. the **CT-RATE reports** of all our systems (`outputs/ctrate/`).

The in-house cohort is private: no in-house images, reports, labels or generated reports are included. The code that
processes it is included so the in-house pipeline can be inspected.

## Layout (paper section → code)

| Paper | Code |
|---|---|
| **Shared components** | |
| CoLiPRI tokens (2 mm, 192³ crop/pad, 24³ = 13,824 tokens) | `colipri_preprocess/`, `image_route/scripts/{prepare_ctrate_cache,prepare_train_cache,extract_colipri_embeddings}.py` |
| Segmentation toolbox: VISTA3D organs + lobes, TotalSegmentator effusions, LUNA16 nodule detector | `scripts/run_vista_seg_parallel.sh`, `scripts/run_vista_split.sh`, `scripts/run_effusion_fast.sh`, `scripts/run_nodule_fast.sh` → `shared/segmentation_toolbox/run_*.py`; mask set assembly `text_route/vista_worksheets/00_build_masks.py`; in-house chain `shared/segmentation_inhouse/run_inhouse_seg_chain.sh` |
| Splits | `shared/splits/` (CT-RATE volume names: test 1,564; image route 22,955 / 1,172; text route dev 1,212 + the shuffled training order that defines the training-size subsets) |
| **Text route** | |
| Linear probes on the pooled CoLiPRI embedding (5-fold patient-grouped cross-fitting) | `text_route/probes/linear_probe_ctrate.py`, `build_ext_probe.py`; in-house `linear_probe_inhouse.py` |
| Worksheet (mask geometry: nodule diameters with side/lobe, effusion thickness/volume, aortic calibre; probe block) | `text_route/report_writer/record.py` + `shared/segmentation_toolbox/{geometry_driver.py,geometry/}`; `text_route/pipeline/rebuild_records.py` (every mask and the CT reoriented to the CT grid before geometry); per-class probe thresholds `text_route/vista_worksheets/value_dump/build_fixed_records.py` |
| Template | `text_route/pipeline/build_raw_loc.py --no-lobes` |
| Prompted writer (Qwen3.5-2B in context, 3 retrieved exemplars, T = 0.2) | `text_route/report_writer/writer.py --mode informed --exemplars 3` (`retrieval.py`), served with vLLM by `scripts/serve_qwen.sh` |
| Trained writer (LoRA r16/α32, all linear layers, 3 epochs, greedy) | pairs `text_route/vista_worksheets/value_dump/prep_lora_clf_sft.py`; training `text_route/report_writer/train/train_lora.py`; generation `text_route/report_writer/eval_lora_gate.py` |
| End-to-end text route (CT-RATE + in-house, incl. training-size sweep) | `text_route/pipeline/run_symbolic_ofix.sh`, `text_route/pipeline/orchestrate_ofix.py` |
| German (in-house) writer | `text_route/inhouse/{german.py,gen_german.py,build_sft_pairs_de.py}` |
| Extraction ceiling (probe labels rendered as one sentence each) | `text_route/vista_worksheets/value_dump/{build_and_score.py,build_fixed.py}` |
| **Image route** | |
| Model, data, training, inference | `vlm_rrg/models/vlm_3d/{model,perceiver,medarc_pool,train,infer}.py`, `vlm_rrg/data/ct_rate.py` |
| Global (Perceiver, 1,728 latents) | `image_route/configs/perceiver_qwen3vl_2b_anatomical_split{,_eval}.yaml`; `image_route/scripts/run_perceiver_qwen3vl_2b_fast_ddp4_anatomical_split.sh`, `eval_perceiver_anatomical_split_fullval.sh` |
| Anatomy pool | `image_route/configs/anatomical_medarc_selectmerge_qwen3_5_2b{,_eval}.yaml` (+ `anatomical_labels_v2.yaml`); `run_anatomical_medarc_selectmerge_ddp4.sh`, `eval_anatomical_medarc_selectmerge_fullval.sh` |
| Lesion pool | `image_route/configs/anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion{,_eval}.yaml` (+ `anatomical_labels_v3.yaml`); `run_anatomical_medarc_selectmerge_v3_lesion_ddp4.sh`, `eval_anatomical_medarc_selectmerge_v3_lesion_fullval.sh` |
| Mask → token-slot labels and weights | `image_route/scripts/{extract_anatomical_token_labels,extend_anatomical_weights_v3}.py`, `medregion_preprocess/anatomical_pool.py` |
| Training-size sweep | `image_route/scripts/run_v3_lesion_scaleN_sequential_ddp4.sh`, `eval_v3_lesion_scaleN_*.sh` |
| In-house: zero-shot and 12 further epochs | `image_route/inhouse/` (`orchestrate_imaging.py`, `make_configs.py`; `extract_ofix.py` converts the cached LPS geometry to RAS; `check_align.py` refuses to train if tokens and masks are misaligned) |
| **Metrics** | |
| BLEU-4, ROUGE-L | `evaluation/scoring/ci_lexical.py` → `vlm_rrg/eval/report_metrics.py` |
| Macro-F1 over 18 RadBERT labels (sentence windows for long reports), CRG | `vlm_rrg/eval/radbert_ct.py`, `evaluation/scoring/{ci_rescore,rescore_chunked,ci_crg}.py`, `evaluation/scores/score_chunk_arms.py` |
| 87 RATE labels (in-house) | `evaluation/inhouse_rate/run_german_f1.sh`, `evaluation/scoring/ci_inhouse_rate87.py` (the RATE framework itself is not included) |
| CT-FineBench (Qwen3-30B-A3B judge, T = 0) | `evaluation/scoring/ctfb/ctfinebench_eval.py` (protocol re-implementation with the paper's prompts), `evaluation/ctfinebench_judge/`, `evaluation/scoring/ci_ctfb.py`; in-house gold answers and scoring `evaluation/inhouse_ctfinebench/ctfb_de.py`, `evaluation/scoring/ci_inhouse_ctfb.py` |
| Location: rule-based extractor (English + German), micro-F1 over (finding, location) pairs | `evaluation/scores/loc/loc_extract.py`, `evaluation/scores/loc/score_loc.py` |
| Sizes: precision, recall, MAE; in-house one-to-one matching within max(1 mm, 10%) | `shared/segmentation_toolbox/extract.py`, `vlm_rrg/eval/measurement_metrics.py`, `evaluation/scoring/{ci_mp_total,ci_inhouse_measurement}.py`, `evaluation/story_checks/E2_report_measurement/`; CT-RATE reference sizes `shared/segmentation_toolbox/merged_size_reference.csv` |
| Linked size F1 (same finding class, within 2 mm) | `evaluation/story_checks/B1_linked_sizes/` |
| Repeated sentences count once towards precision | `evaluation/scores/score_collapsed.py` |
| Wrong-patient control | `evaluation/story_checks/A2_label_floors/` |
| Per-system null (100 derangements; CT-FineBench: one) | `evaluation/story_checks/A3_system_floors/`, `evaluation/story_checks/C3_ctfb_null/` |
| Bootstrap CIs (1,000 study-level resamples) | `evaluation/scoring/ci_bootstrap.py` |
| Injected errors (Table 1) | `evaluation/story_checks/B2_injected/` |
| Distinct reports / collapse | `evaluation/story_checks/A1_collapse/` |
| Appendix: template without probe block, paired differences | `evaluation/story_checks/C1_template_noclf/`, `evaluation/story_checks/A6_paired/` |
| Tables and figures | `evaluation/paper_tables/`, `evaluation/main_figure/` |
| **Published systems** | `baselines/` — one folder per system with `PREPROCESSING.md` (each preprocessing step with its official source); CT-CHAT and Merlin `baselines/ct_chat_merlin/`; fixes found when checking reproductions against reported numbers `baselines/rerun_fix/` |

The system registry used by every scorer is `evaluation/scoring/ci_arms.py` (CT-RATE) and
`evaluation/story_checks/common.py` (both cohorts); `evaluation/paper_tables/config.py` maps registry keys to paper names.

### Internal names

| Paper | Registry key (CT-RATE / in-house) | Released reports |
|---|---|---|
| Template | `sym_raw_ofix` / `symbolic_raw_fixed_ofix` | `outputs/ctrate/template.csv` |
| Prompted writer | `sym_prompt_2b_ofix` / `symbolic_prompt_fixed_s_ofix` | `outputs/ctrate/prompted_writer.csv` |
| Trained writer | `sym_lora2b_clf_n22914_ofix` / `symbolic_ctrate_noft_full_ofix` (zero-shot), `symbolic_lora_fixed_ofix` (in-house LoRA) | `outputs/ctrate/trained_writer.csv`, `trained_writer_n{736,2884,6000,12000}.csv` |
| Global (Perceiver) | `perceiver` / `inhouse_global_{noft,ft}` | `outputs/ctrate/global_perceiver.csv` |
| Anatomy pool | `medarc_anatomical` / `inhouse_anat_{noft,ft}` | `outputs/ctrate/anatomy_pool.csv` |
| Lesion pool | `medarc_lesion_v3` / `inhouse_lesion_{noft,ft}` | `outputs/ctrate/lesion_pool.csv`, `lesion_pool_n{736,2884,6000,12000}.csv` |

`symbolic` / `sym` = text route; `medarc` = mask-based connector (select-and-merge pooling); `_ofix` = the final
worksheets, built with every mask reoriented to the CT grid. Each `outputs/ctrate/*.csv` has the columns
`VolumeName,generated_report`, one row per CT-RATE test study.

## Paths

All absolute paths in the code point to four fixed roots:

| Root | Contents |
|---|---|
| `/workspace/code` | this repository; generated files go to `/workspace/code/runs/` |
| `/workspace/data` | `ct_rate/` (CT-RATE volumes, `reports/`, label CSVs, cached masks), `ct_rate_embeddings/` (CoLiPRI tokens), `hf_cache/`, `cache/` |
| `/workspace/checkpoints` | trained adapters / connectors, and the CT-RATE RadBERT classifier (`RadBertClassifier.pth`) |
| `/workspace/third_party` | upstream repositories that some wrappers import (CT-CHAT, CT-CLIP, Merlin, RATE, the baselines' official code) |

Either mount these roots (e.g. in a container), or rewrite them once:

```bash
grep -rlZ /workspace/code . | xargs -0 sed -i "s|/workspace/code|$PWD|g"
grep -rlZ /workspace/data . | xargs -0 sed -i "s|/workspace/data|/path/to/data|g"
```

## Setup

```bash
pip install -r requirements.txt
pip install -e .        # optional; or run with PYTHONPATH=/workspace/code
```

Model weights are downloaded from the Hugging Face Hub on first use (CoLiPRI, Qwen3.5-2B, Qwen3-VL-2B-Instruct,
Qwen3-30B-A3B for the CT-FineBench judge, VISTA3D, TotalSegmentator, the MONAI LUNA16 detector). CT-RATE must be
downloaded under its own licence (CC BY-NC-SA 4.0).

## Order of a CT-RATE reproduction

1. **Preprocess and extract tokens** — `image_route/scripts/preprocess_ctrate.sh`, `image_route/scripts/run_extract_{train,val}_embeddings.sh`.
2. **Segment** — the four `scripts/run_*.sh` runners, then `text_route/vista_worksheets/00_masks.sh`.
3. **Probes** — `text_route/probes/run_findings_ctrate.sh`.
4. **Text route** — `bash text_route/pipeline/run_symbolic_ofix.sh` (worksheets, template, prompted writer, LoRA training-size sweep).
5. **Image route** — `image_route/scripts/extract_anatomical_token_labels.py` / `extend_anatomical_weights_v3.py`, then the three `run_*_ddp4.sh` launchers and their `eval_*_fullval.sh` scripts (4 GPUs).
6. **Score** — register report files in `evaluation/scoring/ci_arms.py` and run `ci_normalize → ci_lexical → ci_rescore → ci_mp_total → ci_crg → ci_ctfb → ci_bootstrap` from `evaluation/scoring/`; location with `evaluation/scores/loc/score_loc.py`; the controls and nulls with the `evaluation/story_checks/*/run_*.py` scripts; tables with `evaluation/paper_tables/build.sh`.

To score the released reports only, steps 1–5 can be skipped.

## Not included

- In-house data and anything derived from it (images, reports, labels, worksheets, generated reports).
- Third-party code and weights (published systems, RATE, VISTA3D, TotalSegmentator). `baselines/*/PREPROCESSING.md` documents what each wrapper takes from the official code.
- The NV-Reason-CT generation script, which runs inside a separate benchmarking framework; `baselines/rerun_fix/nvreason_gen_fixed.py` shows the orientation fix applied to it.
- Reports of the published systems (pending licence checks); Reg2RG and AdaRAG-CT reports are those released by their authors.
