# MedARC — provenance

Zhu et al., *MedARC: Training-Free Adaptive Redundancy Compression of Visual Tokens for 3D Medical
Vision-Language Models*, arXiv 2607.26554. Host model: Qwen3-VL-4B-Instruct, LoRA-fine-tuned by the authors on
CT-RATE; MedARC compresses its visual tokens (visual attention + text similarity + 3DINO saliency).

## Code and weights

| component | source | notes |
|---|---|---|
| official code | `AbsterZhu/MedARC` @ `f410800` -> `_work/third_party/medarc` | evaluator used unmodified |
| 3DINO code | `AICONSlab/3DINO` @ `85bd443` | linked as `MedARC/3DINO/dinov2` (their documented layout) |
| 3DINO weights | `AICONSlab/3DINO-ViT` @ `8a00a2b` (gated) | linked as `MedARC/3DINO/3dino_vit_weights.pth` |
| CT-RATE checkpoints | authors' Google Drive `output/` | `ct_stage_2/` (full model, MODEL_BASE), `ct_stage_3/checkpoint-4600/` (LoRA + non-LoRA weights, MODEL_PATH); DeepSpeed optimizer states and MR-RATE not downloaded |

## Pipeline

Official evaluator `Qwen-VL-Series-Finetune/src/eval/eval_med_MedARC_V3.py` (`--mode infer`) with the arguments of
`scripts_med/eval_stage_3_volume_dins_common.sh` (reports): bf16, SDPA, greedy (temperature 0, 1 beam),
1,024 new tokens, 128 frames, video pixels 100,352-147,456 (384x384), tau 0.9, attention temperature 2.0,
contextual ratio 0.05, text weight 0.3 / temperature 0.07, 3DINO weight 0.3 / temperature 0.2, online 3DINO
(teacher input 192). Volume handling is theirs (`sft_dataset_med.load`): NIfTI third axis as frames, per-volume
1-99 percentile scaling to uint8, uniform sampling of 128 frames, bicubic resize; i.e. the paper's 128x384x384.
Note (not a deviation, behaviour of the released code): the loader passes `VideoMetadata(fps=None)` and the
released `processor_config.json` sets `do_sample_frames: true, fps: 2`, so transformers 5.3.0 (their pin) assumes
24 fps and re-samples the 128 frames to int(128 / 24 * 2) = 10 (`video_grid_thw` [5, 24, 24], 720 visual tokens;
checked on CPU with their processor). The model therefore sees 10 evenly spaced slices, exactly as their own
eval scripts do. We keep it.

## Deviations

- **Prompt.** Their CT-RATE manifest (`validation_reports_cleaned_med_readable.json`) is not public and the paper
  does not give the instruction. We use the only report prompt in the repo, the manifest example in
  `dataset/README.md`: `"<video>\nDescribe the findings."` (system message: "You are a helpful assistant.").
  If the authors share the manifest, re-run with `--prompt`.
- **Environment.** Their pins (`requirements.txt`) are used except: nibabel 5.3.2 instead of 5.1.0 (5.1.0 fails on
  NumPy 2.1.2, which they also pin; NIfTI reading is unchanged), and no `av`/`decord` (video decoders; CT is read
  with nibabel) or training-only packages (deepspeed, liger-kernel, bitsandbytes, wandb, gradio). `trl` 0.25.0
  and `datasets` 3.5.1 are installed (pinned) because `src/params.py` imports `trl` on the inference path.
  monai 1.3.0 is installed but not imported on the inference path.
- **Volumes.** `/workspace/data/ct_rate/validation` (one reconstruction per study, the 1,564-study set); the paper
  does not say which CT-RATE release its `valid_fixed/` paths refer to.

## Run

```
bash launch_then_resume_ker.sh       # pauses Ker-VLJEPA, smoke test, 8 jobs on 4 GPUs, merge, resumes Ker-VLJEPA
                                     # (unless ker_vljepa_3b/PAUSED exists)
bash run.sh infer 0 --shard 0/8      # one job by hand; resumable via predictions_volume_dins_v3.jsonl
bash run.sh merge
```
