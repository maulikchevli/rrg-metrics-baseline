# FORA on CT-RATE and the in-house cohort

FORA (Er et al., "Reliable and grounded reporting of any computed tomography scan with FORA", arXiv 2611.32823,
github.com/forithmus/FORA). It has three parts:
- a 3-D DINO ViT-L encoder;
- an organ-routed multiple-instance classifier over 1,028 findings, routed with CADS organ masks;
- a Gemma-4-31B-it LoRA writer that receives the plan, the evidence foci and zoomed evidence images.

```bash
bash baselines/fora/run.sh start        # all: CT-RATE then in-house; detaches
bash baselines/fora/run.sh status
bash baselines/fora/run.sh stop          # `start` resumes
```

### Measurements on and off in one pass (`run_fast.sh`, 2026-11-30)

The first launch (`run.sh`) used `--measurements off`, which `inference/README.md` lists for the paper's CT-RATE report
rows. FORA's default, and its full system, is `--measurements on`: CADS anatomy measurements plus seven lesion
calipers, given to the writer. Our paper is about measurements, so both settings are produced.

`run_fast.sh` / `run_fora_fast.py` compute CADS, the encoder, the classifier, the plan and the evidence extent once per
study. Each setting then runs exactly the official `infer.py` sequence: on first, then off.
- Writer inputs that differ by setting (`loc/`, `ftok/`, `study_meas.json`, `measurement_text.json`) are kept apart.
- Each setting gets its own writer call.

| setting | arm | CT-RATE | in-house (reports only) |
|---|---|---|---|
| off (paper CT-RATE rows) | `fora` | `runs/external_baselines/ctrate/fora` | `runs/external_baselines/inhouse/fora` |
| on (FORA default) | `fora_meas` | `runs/external_baselines/ctrate/fora_meas` | `runs/external_baselines/inhouse/fora_meas` |

Reports already written by `run.sh` (off) are kept; those studies only get the measurements-on run.

Scheduling (the model code and its inputs unchanged):
- **Workers:** 3 per GPU behind a per-GPU memory ledger (`gpu_budget.py`). The writer is alone on its card, and
  waiting writers have priority.
- **CADS:** 2 parallel `predict_images.py` processes per worker. Every series is checked for all 9 parts and no
  `*_ERROR.log`, with one retry.
- **Ban check:** decoding uses a vectorised phrase-ban check (`fast_bans.py`). Its scores are bit-identical to
  transformers' own loop over the 702 banned sequences (`test_fast_bans.py`); that loop took most of the ~140 ms per
  generated token.
- **Launch check** (once, on 3 GPUs, about 25 minutes): `check_fast.py` re-runs the smoke studies through this path.
  - Measurements off must match the `run.sh` smoke results: probabilities, plan and CADS aorta voxels.
  - Measurements on must carry CADS measurements to the writer.
  - The ban check must be bit-identical on CUDA.

```bash
bash baselines/fora/run.sh stop          # stop the measurements-off launch (finished reports are kept)
bash baselines/fora/run_fast.sh start    # check, then both settings for CT-RATE and in-house
bash baselines/fora/run_fast.sh status
```

## Pinned sources

| what | where | version |
|---|---|---|
| FORA code | `_work/third_party/fora` | `7d5b7c1` |
| DINOv3 (encoder blocks, on PYTHONPATH) | `_work/third_party/fora_dinov3` | `6876159` (the commit FORA names) |
| CADS (organ masks, tasks 551-559) | `_work/third_party/fora_cads` | `120d678`, "reference" weights (FORA's command passes no `-license`) |
| FORA weights + Gemma-4-31B-it + dinov2-large | `/workspace/checkpoints/fora/weights` | HF `Forithmus/FORA` @ `42772df`; 41 files sha256-checked against `inference/weights.json` |
| CADS weights | `/workspace/checkpoints/cads` | downloaded by the launcher on first start |
| env `fora` | `_work/envs/fora` | the paper's versions: torch 2.12.0+cu130, transformers 5.8.0, peft 0.19.1, numpy 2.4.6 (`requirements.lock.txt`) |
| env `fora_cads` | `_work/envs/fora_cads` | torch 2.5.1+cu124, nnunetv2 2.5.2, numpy 1.26 (TPTBox pins numpy < 2) |

## What runs

`run_fora.py` calls FORA's official CT inference stages (`inference/ct/ct_inputs.py`, `ct_pipeline.py`) in the same
order as `inference/ct/infer.py`. Only the scheduling differs:
- **CADS:** runs once per chunk of 12 studies, with FORA's own arguments `-task all -np 4 -ns 4`.
- **Writer:** loaded once per chunk instead of once per study.

Decoding uses the paper's CT-RATE report-row settings: `--opener chest --measurements off --ban ctrate`, with nucleus
sampling T = 0.8, top-p 0.9 and a per-study seed derived from `study_id`. The in-house cohort uses the same recipe,
like every other in-house baseline row.

## Input decisions (2026-11-29)

- **Bag:**
  - CT-RATE: all reconstructions of a study form one bag (3,039 volumes in 1,564 studies), as in the paper.
  - The `study_id` is `valid_<patient>_<study>`, so the sampling seed is the paper's.
  - The report is stored under the study's eval VolumeName, the lowest reconstruction (`ctrate_val_1564.txt`).
- **Windows:**
  - Neither CT-RATE's NIfTIs nor its metadata (ours or the official HF copy) carry DICOM windows.
  - FORA's views are the full window plus every native DICOM window, plus a 10 mm lung MIP when there is a lung window.
  - Every series is given `[[-160, 240], [-1350, 150]]` (WC/WW 40/400 and -600/1500). That is the header pair in FORA's
    own test fixture (`data-preprocessing/tests/test_geometry.py`) and its README example.
  - Result: 4 views per series (full, soft tissue, lung, lung MIP).
- **The 73 `ctrate_alt` studies:** the paper decoded 73 CT-RATE studies with the `ctrate_alt` ban list but does not
  name them. Every study here uses `ctrate`.
- **In-house orientation:**
  - The header z is corrected by `inhouse_rerun/orient.py` + `zfix.tsv` inside FORA's own NIfTI reader.
  - CADS reads the corrected raw NIfTI that `prepare_input` writes, so CADS and FORA both see upright scans.
- **Study type:**
  - CT-RATE: `[0]` (CT Chest - Non-Contrast).
  - In-house: the protocol is unknown, so the runner picks `[4]` (CT Chest - IV Contrast) when the median HU inside the
    CADS aorta (task 551, label 7) is above 100, otherwise `[0]`.
  - The aorta value is recorded per study, for CT-RATE too, which serves as a check.
- **Orientation check on every study:** from the CADS masks in world RAS coordinates, the right lobes must lie right of
  the left lobes, the upper lobes above the lower lobes, and the liver right of the spleen where visible. The result is
  recorded per study, and the smoke gate requires it to pass.
- **OOM fallback:**
  - The writer reads every body token of the study, and the paper's reference GPU is a 141 GB H200.
  - After an out-of-memory error a study is retried with FORA's `--token-cap` 131,072, then 65,536 (set by
    `FORA_OOM_CAPS`). This changes that study's output and is recorded per study.
  - The smoke includes the largest CT-RATE bag (6 reconstructions) as a memory stress case.

## Outputs

- **CT-RATE:** `runs/external_baselines/ctrate/fora/`. It holds `parts/gpu*.csv` and `.raw.jsonl` (timings, peak
  memory, orientation checks, aorta HU, token counts), `parts/*.failed.jsonl`, `reports.csv`, and `results/<study>.json`
  (all 1,028 probabilities, plan, evidence foci, prompt).
- **In-house:**
  - `runs/external_baselines/inhouse/fora/` holds the report text only: `reports.csv` and `rate_arm.csv`.
  - Work dirs, CADS masks, per-study result JSON and temp files stay group-only under `$IM_DERIVED/fora`.
- **Launcher state and logs:** `runs/external_baselines/fora_launch/`.

## Not done yet

- Scoring with the paper scorers.
- Adding the row to the tables, as concurrent work.
