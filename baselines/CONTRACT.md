# External baselines: runner contract

Every arm lives in `baselines/<arm>/` and produces CT-RATE validation reports in
the same format as the baselines already in the CI tables (CT-CHAT, Merlin, RadAgent,
NV-Reason-CT): `VolumeName,generated_report`, one row per volume of the 1,564-study eval
set (`ctrate_val_1564.txt`, lowest reconstruction per patient/study).

## Rule zero: preprocess the way the original work does

Preprocessing, prompt and decoding follow the official code / model card of each work.
Import their functions from the pinned clone instead of re-implementing them wherever
possible, and document every step in `<arm>/PREPROCESSING.md` (official source at the
pinned commit -> our code -> deviation, if any).

The one sanctioned, shared deviation: the CT-RATE NIfTIs on disk are already in HU, so
the `RescaleSlope/RescaleIntercept` from `validation_metadata.csv` is never re-applied,
even where an official script written for the original raw release does so (it would
shift every volume by -1024 or -8192 HU). See the HU note in `common/ctrate.py`.

## Files per arm

| file | role |
|---|---|
| `setup_env.sh` | idempotent env build into `_work/envs/<arm>` (uv, exact pins); clones the official repo into `_work/third_party/<arm>` at a pinned commit |
| `infer.py` | the runner (CLI below) |
| `run.sh` | `bash run.sh prepare` (CPU: download weights/data, verify) and `bash run.sh infer <gpu> [infer.py args]` |
| `PREPROCESSING.md` | provenance table, weights (HF IDs, sizes, gated?), VRAM and s/volume estimate, risks |

## `infer.py` CLI

`common.ctrate.add_common_args` gives every runner the same flags:

```
--shard i/n     round-robin shard of the 1,564 volumes
--limit N       first N volumes of the shard (smoke tests)
--volumes a,b   explicit VolumeNames
--out-dir DIR   default runs/external_baselines/ctrate/<arm>
--dry-run       preprocessing only (no weights, no generation), prints tensor stats
```

Flow: `resolve_volumes(args)` -> `ReportWriter(out_dir, arm, tag=part_tag(...))` ->
`writer.todo(vols)` -> load model once -> per volume: load NIfTI, official preprocessing,
official prompt, official decoding -> `writer.write(v, report, raw=..., seconds=...)`.
Per-volume exceptions are logged and skipped (a resume retries them); five consecutive
failures abort the job. `generated_report` holds the report text only (special tokens,
reasoning traces and prompt echoes stripped); the untouched model output goes to `raw`.

## Outputs

`runs/external_baselines/ctrate/<arm>/parts/<tag>.csv` (+ `<tag>.raw.jsonl`), merged into
`runs/external_baselines/ctrate/<arm>/reports.csv` by
`python common/ctrate.py --merge runs/external_baselines/ctrate/<arm>`.

## Environment hygiene

The root filesystem is nearly full. Every cache and temp dir (`TMPDIR`, `UV_CACHE_DIR`,
`PIP_CACHE_DIR`, `XDG_CACHE_HOME`, `TRITON_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`, ...) points
under `_work/`. Model weights go to the user's `HF_HOME` (on /workspace).
