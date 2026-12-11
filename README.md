# No More Half Measures: CT Report Generation Needs Location, Size, and Better Baselines

Code release accompanying the MIDL 2027 submission *"No More Half Measures: CT Report Generation Needs Location, Size,
and Better Baselines"*. It contains

1. the **evaluation framework**: location (side / lobe / segment) and size scoring, CT-FineBench and RadMatch judging,
   label metrics, wrong-patient control, per-system chance null and patient-level bootstrap CIs;
2. the **text route**: segmentation toolbox → structured worksheet → template, prompted writer, trained (LoRA) writer,
   with finding probes fitted on the CT-RATE development split only;
3. the **image route**: frozen CoLiPRI tokens → global Perceiver / anatomy-pool / lesion-pool connector → Qwen3.5-2B;
4. our **inference wrappers for the published baselines** (no third-party code);
5. the **CT-RATE reports** of all our systems (`outputs/ctrate/`).

The in-house cohort is private: no in-house images, reports, labels or generated reports are included. The code that
processes it is included so the in-house pipeline can be inspected.

## Repository map

| Folder | Contents |
|---|---|
| `evaluation/` | every score in the paper: `scoring/` (label metrics, CT-FineBench, bootstrap), `scores/loc/` (location), `story_checks/` (wrong-patient control, per-system null, linked sizes, injected errors, paired differences), `radmatch/` (RadMatch judge), `patient_level/` (patient-level CIs and paired tests), `paper_tables/`, `main_figure/` |
| `text_route/` | the modular baseline: `report_writer/` (worksheet, template, prompted and trained writer), `pipeline/` (end-to-end runs), `dev_split_probes/` (finding probes fitted on the CT-RATE development split; `inhouse_finetune/` for the in-house writer), `probes/`, `vista_worksheets/`, `inhouse/` (German writer) |
| `image_route/` | the end-to-end route: `configs/`, `scripts/` (training and evaluation launchers), `inhouse/` (in-house token extraction and runs) |
| `vlm_rrg/` | image-route model code (`models/vlm_3d/`), data loading and metric implementations (`eval/`) |
| `shared/` | segmentation toolbox, in-house segmentation chain, data splits |
| `baselines/` | one folder per published system (wrappers, no third-party code); `inhouse_rerun/` re-runs every in-house row on orientation-corrected scans and scores them |
| `outputs/ctrate/` | the CT-RATE reports of all our systems |
| `scripts/` | segmentation runners and the vLLM server |

## Order of a CT-RATE reproduction

Note: To score the released reports only, steps 1–5 can be skipped.

1. **Preprocess and extract tokens** — `image_route/scripts/preprocess_ctrate.sh`, `image_route/scripts/run_extract_{train,val}_embeddings.sh`.
2. **Segment** — the four `scripts/run_*.sh` runners, then `text_route/vista_worksheets/00_masks.sh`.
3. **Probes** — `text_route/dev_split_probes/fit_probe.py`: the 18 probes are fitted, and their thresholds chosen, on the CT-RATE development split (`text_route/dev_split_probes/dev_ids.csv`, 1,212 scans from 998 patients, 5-fold patient-grouped out-of-fold predictions); nothing is fitted on a test cohort. `bash text_route/dev_split_probes/run_all.sh start` runs embedding extraction, probe fitting, worksheets, the three text-route systems and their scoring.
4. **Text route** — `bash text_route/pipeline/run_symbolic_ofix.sh` (worksheets, template, prompted writer, LoRA writer); `text_route/dev_split_probes/` re-renders all three with the development-split probes.
5. **Image route** — `image_route/scripts/extract_anatomical_token_labels.py` / `extend_anatomical_weights_v3.py`, then the three `run_*_ddp4.sh` launchers and their `eval_*_fullval.sh` scripts (4 GPUs).
6. **Score** — register report files in `evaluation/scoring/ci_arms.py` and run `ci_normalize → ci_lexical → ci_rescore → ci_mp_total → ci_crg → ci_ctfb → ci_bootstrap` from `evaluation/scoring/`; location with `evaluation/scores/loc/score_loc.py`; the controls and nulls with the `evaluation/story_checks/*/run_*.py` scripts; RadMatch with `evaluation/radmatch/run_radmatch.sh`; patient-level CIs and paired tests with `evaluation/patient_level/` (`rebootstrap.py`, `paired_vs_tw_devprobe.py`, `significance.py`); tables with `evaluation/paper_tables/build.sh` and `text_route/dev_split_probes/make_rows.py`.


## In-house pipeline (code only)

- **Scan orientation.** About 83% of the in-house NIfTIs carry an L,P,I header although their slices run inferior to superior. `baselines/inhouse_rerun/orient.py` corrects the z direction per scan from one table (`make_zfix.py`, `orientation_check.py`), and every in-house runner loads scans through it.
- **In-house rows of the paper.** `baselines/inhouse_rerun/` is one resumable launcher (`run.sh start | status | stop`) that re-runs all in-house rows on corrected scans (`zfix/`: published systems, segmentation, text and image route without in-house fine-tuning; `zfix2/`: the fine-tuned rows) and the baselines that had no in-house run (MedGemma 1.5, ClinFusion-8B, Reg2RG, AdaRAG-CT; `arms/`), then scores them (`scoring/`). AdaRAG-CT feature extraction and generation: `baselines/adaragct_8b/`. FORA: `baselines/fora/score_inhouse.sh`.
- **Text route.** `text_route/dev_split_probes/` applies the CT-RATE development-split probes to the in-house cohort; `text_route/dev_split_probes/inhouse_finetune/` builds the worksheets of the writer fine-tuned in-house, whose 87-label probe is fitted on the in-house training split.
- **Statistics.** `evaluation/patient_level/run_inhouse_reports.sh` and `evaluation/story_checks/A6_paired/run_a6_inhouse.py` (patient-level CIs and paired differences).

## Not included

- In-house data and anything derived from it (images, reports, labels, worksheets, generated reports).
- Third-party code and weights (published systems, RATE, VISTA3D, TotalSegmentator). `baselines/*/PREPROCESSING.md` documents what each wrapper takes from the official code.
- The NV-Reason-CT generation script, which runs inside a separate benchmarking framework; `baselines/rerun_fix/nvreason_gen_fixed.py` shows the orientation fix applied to it.
- Reports of the published systems. Reg2RG and AdaRAG-CT reports are those released by their authors.

## Layout (paper section → code)

| Paper | Code |
|---|---|
| **Shared components** | |
| CoLiPRI tokens (2 mm, 192³ crop/pad, 24³ = 13,824 tokens) | `colipri_preprocess/`, `image_route/scripts/{prepare_ctrate_cache,prepare_train_cache,extract_colipri_embeddings}.py` |
| Segmentation toolbox: VISTA3D organs + lobes, TotalSegmentator effusions, LUNA16 nodule detector | `scripts/run_vista_seg_parallel.sh`, `scripts/run_vista_split.sh`, `scripts/run_effusion_fast.sh`, `scripts/run_nodule_fast.sh` → `shared/segmentation_toolbox/run_*.py`; mask set assembly `text_route/vista_worksheets/00_build_masks.py`; in-house chain `shared/segmentation_inhouse/run_inhouse_seg_chain.sh` |
| Splits | `shared/splits/` (CT-RATE volume names: test 1,564; image route 22,955 / 1,172; text route dev 1,212 + the shuffled training order that defines the training-size subsets) |
| **Text route** | |
| Linear probes on the pooled CoLiPRI embedding, fitted on the CT-RATE development split (L2 logistic regression, C = 1, balanced class weights; thresholds on 5-fold patient-grouped out-of-fold predictions) | `text_route/dev_split_probes/{extract_dev,fit_probe,build_records}.py` (recipe from `text_route/probes/probe_eval.py`); the earlier cross-fitted probes `text_route/probes/linear_probe_ctrate.py` are not used in the paper |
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
| Bootstrap CIs (B = 1,000 patient-level resamples: each drawn patient brings all of their studies) | `evaluation/story_checks/common.py` (`boot_weights`), `evaluation/patient_level/rebootstrap.py` (re-bootstraps the outputs of `evaluation/scoring/ci_bootstrap.py`) |
| RadMatch (Gemma-4-31B-it judge, T = 0; CT-RATE only) | `evaluation/radmatch/` (`run_radmatch.sh`, `radmatch_ctrate.py`, `score_radmatch.py`, `radmatch_f1.py`, `radmatch_breakdown.py`) |
| Paired differences and significance tests (patient level, same draws for both systems) | `evaluation/patient_level/{paired_vs_tw_devprobe,paired_extra_devprobe,significance}.py` |
| Injected errors (Table 1) | `evaluation/story_checks/B2_injected/` |
| Distinct reports / collapse | `evaluation/story_checks/A1_collapse/` |
| Appendix: template without probe block, paired differences | `evaluation/story_checks/C1_template_noclf/`, `evaluation/story_checks/A6_paired/` |
| Tables and figures | `evaluation/paper_tables/`, `evaluation/main_figure/` |
| **Published systems** | `baselines/` — one folder per system with `PREPROCESSING.md` (each preprocessing step with its official source); CT-CHAT and Merlin `baselines/ct_chat_merlin/`; fixes found when checking reproductions against reported numbers `baselines/rerun_fix/`; FORA with its measurement modules on and off `baselines/fora/` |

The system registry used by every scorer is `evaluation/scoring/ci_arms.py` (CT-RATE) and
`evaluation/story_checks/common.py` (both cohorts); `evaluation/paper_tables/config.py` maps registry keys to paper names.

### Internal names

| Paper | Registry key (CT-RATE / in-house) | Released reports |
|---|---|---|
| Template | `sym_raw_devprobe` / `symbolic_raw_devprobe` | `outputs/ctrate/template.csv` |
| Prompted writer | `sym_prompt_2b_devprobe` / `symbolic_prompt_devprobe` | `outputs/ctrate/prompted_writer.csv` |
| Trained writer | `sym_lora2b_clf_n22914_devprobe` / `symbolic_ctrate_noft_devprobe` (no in-house fine-tuning), `symbolic_lora_trainprobe` (fine-tuned in-house) | `outputs/ctrate/trained_writer.csv`; `trained_writer_n{736,2884,6000,12000}.csv` (training-size sweep, earlier cross-fitted probes, not in the paper) |
| Global (Perceiver) | `perceiver` / `global_{noft,ft}_zfix` | `outputs/ctrate/global_perceiver.csv` |
| Anatomy pool | `medarc_anatomical` / `anat_{noft,ft}_zfix` | `outputs/ctrate/anatomy_pool.csv` |
| Lesion pool | `medarc_lesion_v3` / `lesion_{noft,ft}_zfix` | `outputs/ctrate/lesion_pool.csv`, `lesion_pool_n{736,2884,6000,12000}.csv` |

`symbolic` / `sym` = text route; `medarc` = mask-based connector (select-and-merge pooling); `_ofix` = worksheets built
with every mask reoriented to the CT grid; `_devprobe` = text route with the development-split probes; `_zfix` = in-house
re-run on orientation-corrected scans (registry `baselines/inhouse_rerun/registry.py`). Each `outputs/ctrate/*.csv` has the columns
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
