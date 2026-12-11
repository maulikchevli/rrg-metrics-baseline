# In-house missing baselines: one fire-and-forget launcher

Runs the four external baselines that the paper reports on CT-RATE but not on the in-house test cohort
(2,953 chest CTs, German reference reports), the CT-RATE calibration and re-run rows that go with them, and their
scoring. All of it is one resumable job DAG on the 4 H100 NVL GPUs (about 94 GB each).

```bash
# from another account, in a normal shell on the GPU host (the development sandbox has no GPU and no access to the in-house NIfTIs)
cd /workspace/code
bash baselines/inhouse_rerun/run.sh dry        # DAG in start order, done state, simulated wall time, preflight
bash baselines/inhouse_rerun/run.sh start      # preflight, then detaches (setsid nohup) and returns
bash baselines/inhouse_rerun/run.sh status     # any time; works even if the orchestrator died
bash baselines/inhouse_rerun/run.sh stop       # kills exactly this launcher's process groups; `start` resumes
```

`start`, `dry` and `preflight` take `only <group|job-glob>...` and `skip <group|job-glob>...`.
- Groups: `orientation`, `medgemma`, `clinfusion`, `vista_zfix`, `reg2rg`, `adaragct`, `scoring`.
- A glob matches job names, for example `'reg2rg.gen_inhouse.*'` or `'scoring.ih_medgemma15_4b.*'`.
- `only` pulls in the transitive dependencies of what it selects. `skip` also drops everything downstream of what it skips.
- `status --all` also runs the progress command of every job that is not running.

RadAgent is **not** part of this launcher (user decision). It would need about 12-13 days on all 4 GPUs, plus an
in-house scenario loader and an orientation fix for its CT-CHAT tool.

## What runs

| row (registry stem) | data | what | output dir (`runs/external_baselines/...`) | merge job |
|---|---|---|---|---|
| `medgemma15_4b` | in-house | MedGemma 1.5 4B, official recipe unchanged | `inhouse/medgemma15_4b` | `medgemma.merge` |
| `clinfusion_8b_pvseed` | in-house | ClinFusion-8B, seed per volume, 4,096 tokens | `inhouse/clinfusion_8b_pvseed` | `clinfusion.merge_inhouse` |
| `reg2rg_vistamask` | in-house | Reg2RG, region masks from the VISTA re-run | `inhouse/reg2rg_vistamask` | `reg2rg.merge_inhouse` |
| `adaragct_8b` | in-house | AdaRAG-CT 8B, re-implemented CT features | `inhouse/adaragct_8b` | `adaragct.merge_inhouse` |
| `clinfusion_8b_pvseed@ct` | CT-RATE val 1,564 | ClinFusion re-run with the same fixed recipe (paper row) | `ctrate/clinfusion_8b_pvseed` | `clinfusion.merge_ct` |
| `reg2rg_pvseed@ct` | CT-RATE | our Reg2RG runner, RadGenome masks (reproduction check) | `ctrate/reg2rg_pvseed` | `reg2rg.merge_ct_radgenome` |
| `reg2rg_pvseed_vistamask@ct` | CT-RATE | our runner, VISTA-mapped masks (effect of the mask swap) | `ctrate/reg2rg_pvseed_vistamask` | `reg2rg.merge_ct_vista` |
| `adaragct_8b_ours@ct` | CT-RATE | AdaRAG with our features (fidelity check) | `ctrate/adaragct_8b_ours` | `adaragct.merge_ct` |

The DAG has 188 jobs: orientation 1, medgemma 15, clinfusion 29, vista_zfix 10, reg2rg 33, adaragct 54, scoring 46. Of
these, 119 are GPU jobs, 10 are exclusive (they need all GPUs), and 2 need the network (counts from `run.sh dry`,
2026-11-22). Each component's module docstring describes its jobs in detail: `arms/<module>.py`. The single source of
truth for stems, output dirs and merge jobs is `registry.py`.

Every in-house smoke (MedGemma, ClinFusion, Reg2RG, AdaRAG) runs the same 3 volumes, `pick.smoke_volumes()`: a
flip_z=1 L,P,I scan (preferring a name that starts with `-`), a flip_z=0 L,P,S scan and one odd header code. The visual
sheets and the ClinFusion dry run add one volume per further (header code, flip_z) combination (`pick.py --extra`).

## Order

The scheduler always starts the job with the longest remaining critical path first, with one exception: smoke,
dry-run, plan, check and calibration gates go to the front, so a broken environment fails in the first hour.

```
hour 0-1   gates      orientation.check (CPU, NOT a gate: header codes, VISTA organ order and DICOM pixels vs zfix.tsv),
                      medgemma.smoke (3 volumes) + visual sheets, clinfusion.dryrun_inhouse -> clinfusion.smoke (3 volumes),
                      clinfusion.smoke_ct, reg2rg.smoke, vista_zfix.plan -> 8 x seg -> sanity (VISTA re-run on
                      orientation-corrected scans; the orientation gate),
                      reg2rg.smoke_inhouse (the 3 smoke volumes, own prep) after vista_zfix + reg2rg.smoke,
                      adaragct.download (25.6 GB) -> adaragct.smoke + 4 x calib -> calib_select -> gate,
                      adaragct.smoke_inhouse (3 smoke volumes: features, index, generation) after calib_select +
                      vista_zfix.sanity -> gates every adaragct.feat_inhouse shard,
                      reg2rg.prep_ct_vista -> dice_ct, scoring.check_ih / check_ct / strata_stored (CPU)
hour 1-20  generation everything packed by GPU memory:
                      medgemma.gen x12 | clinfusion.gen_inhouse x16, gen_ct x8 | reg2rg.gen_ct_radgenome x6 -> gate_ct (soft:
                      verdict only) | gen_inhouse x12 (after prep_inhouse + smoke_inhouse), gen_ct_vista x6 (after dice_ct) |
                      adaragct.feat_* -> index_* -> gen_* x20
           merges     each arm's merge job, then its CPU scoring stages (stage, loc, CT-RATE cpu/paper);
                      medgemma.merge and clinfusion.merge_inhouse also wait for vista_zfix.sanity (orientation gate),
                      generation does not
hour 20-24 exclusive  scoring.canary_ih (judge canary: 200 stored reports through the same RATE script, ~10 min; if it
                      fails, every RATE-87 stays blocked), then 4 x German RATE-87 (sglang dp=4) and 5 x CT-FineBench
                      judges, one at a time, only once no GPU job of this launcher runs or waits; then labels / paper
                      metrics; scoring.summary writes RESULTS.md and RESULTS_rows.tex
```

## Expected wall time

`run.sh dry` simulates the schedule with the live rules (memory packing, 120 s stagger, exclusive phase, CPU caps) and
the per-job estimates in `orchestrate.py` (`EST_HOURS`). From a fresh tree (2026-11-22: 188 jobs, 119 GPU jobs, 269
GPU process-hours) it gives **about 24.4 h**:
- gates: about 1 h (orientation.check done at 0.2 h, vista_zfix at 1.0 h);
- generation: about 19.5 h (simulated finish: ClinFusion 13.9 h, MedGemma 16.3 h, Reg2RG 18.6 h, AdaRAG 20.4 h);
- exclusive scoring: about 4 h (canary at 20.4 h, then RATE-87 and the judges; summary at 24.4 h).

AdaRAG is the critical path: its in-house smoke (`adaragct.smoke_inhouse`, 26 GB) is ready at 1.4 h but only fits at
4.6 h, when the first long shards end, which moves `feat_inhouse` from 2.6 h to 6.3 h. Treat 24 h as optimistic: plan for
**1-1.5 days**. The estimates come from CT-RATE runs. Several things are unmeasured in-house: the speed of in-house
volumes, the share of ClinFusion outputs that loop to 4,096 tokens (16.5% on CT-RATE), and the slowdown when 3-4
processes share a GPU. GPU memory used by other people delays starts; the free-memory scheduler waits for room. A
restart only re-runs unfinished work.

## How it schedules

Everything here is in `orchestrate.py`, described in its docstring.

- **GPU jobs.** A job starts on the GPU with the most *effective* free memory that is still at least the job's `gpu_gb`.
  Effective free memory = total − foreign use − Σ over this launcher's jobs on that GPU of max(`gpu_gb`, measured use,
  measured peak) − 1 GiB margin.
  - Measured use comes from `nvidia-smi --query-compute-apps`, mapped to each job's process group.
  - The mapping is judged once for the whole launch: after any compute app has mapped to one of our jobs, it is trusted
    on every GPU. Foreign use then stays exact even for a job that holds no memory at that moment, for example one
    still loading or one running its final CPU check.
  - Only if nothing ever maps although a GPU job has run for more than 5 min (another PID namespace), or the
    compute-app query fails, is each job counted at its reservation.
  - After a start, that GPU gets no other start for 120 s, because models allocate their memory about 60 s after launch.
  - Budgets per process: MedGemma 22, ClinFusion 30, VISTA 28, Reg2RG 20, AdaRAG features 20, AdaRAG generation 26
    (GiB = nvidia-smi MiB / 1024).
- **Exclusive jobs** (the judge canary and RATE need ≥ 60 GiB free on every GPU, the CTFB judges ≥ util × total =
  46.8 GiB at `SCORING_JUDGE_UTIL=0.5`). One starts only when:
  - no GPU job of this launcher runs;
  - no GPU job is ready, retrying or in its done check (generation goes first);
  - every GPU has that much memory free plus 2 GiB, measured as the smaller of total − used and nvidia-smi's
    `memory.free`. The stages run their own checks, which must then pass immediately: `judged.sh` wants
    `memory.free ≥ 0.5 × total + 2048 MiB` and `score.sh` wants `memory.free ≥ 61440 MiB`. Without the margin, a stage
    could start and then wait up to 6 h inside.

  Only one exclusive job runs at a time, and while it runs no GPU job starts. The scoring scripts take
  `runs/external_baselines/judge.lock` themselves. The launcher never wraps them in another flock, which would deadlock.
- **CPU limits.** At most 4 `cpu_heavy` jobs, 12 CPU jobs and 2 network jobs run at once. CPU jobs get
  `CUDA_VISIBLE_DEVICES=""`.
- **Done checks and retries.**
  - A job's `done` check is evaluated only when the job becomes ready, never at startup, so scoring stamps are compared
    with merges that ran in this launch.
  - Success means the done check passes after the job exits; a job without a done check needs exit code 0.
  - A failed job is retried `retries` times, 120 s apart. After that, everything downstream is **blocked** and the
    other branches carry on.
  - `scoring.summary` runs once its dependencies are terminal, even if some of them failed ("after" deps,
    `AFTER_DEP_JOBS`; `orientation.check` and the soft `reg2rg.gate_ct` are among them, so the final RESULTS.md
    carries their verdicts).
  - Gates: a hard gate fails its job and blocks what depends on it (`vista_zfix.sanity` for the MedGemma / ClinFusion
    in-house merges, Reg2RG `prep_inhouse` / `smoke_inhouse` and the AdaRAG in-house branch; the smokes; `reg2rg.dice_ct` for
    `gen_ct_vista`; `adaragct.gate`; `scoring.canary_ih` for every RATE-87). A soft gate (`reg2rg.gate_ct`) writes its
    verdict and exits 0; `orientation.check` is information only.
- **Processes.** Every job is `bash -c <cmd>` run from the repo root, in its own session and process group.
  - The pgid is recorded in `state.json`.
  - `stop` sends SIGTERM to exactly those groups, then SIGKILL after 45 s. sglang and vLLM run inside the scoring job's
    group, and the EXIT traps of `judged.sh` / `run_german_f1.sh` shut them down.
  - Leftover processes of a job that has finished get SIGTERM, then SIGKILL after 30 s. This also happens when the
    orchestrator exits (finished, stopped or crashed), so a stuck server cannot keep GPU memory afterwards. Before the
    SIGKILL, `IM_LAUNCH` is verified in a member's environment.
  - No `pkill` patterns are used anywhere.
- **Environment of every job:**
  - `PYTHONUTF8=1`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUNBUFFERED=1`; `LANG=C.UTF-8` if unset;
    `OMP/MKL_NUM_THREADS=16` unless already set; `PYTHONPATH` removed.
  - HF offline variables, except for network jobs.
  - `safe.directory='*'` **appended** to any existing `GIT_CONFIG_*` entries, plus `GIT_OPTIONAL_LOCKS=0`.
  - `CUDA_DEVICE_ORDER=PCI_BUS_ID`, with `CUDA_VISIBLE_DEVICES=GPU=<index>` for GPU jobs and the full GPU list for
    exclusive jobs.
  - `TMPDIR=<derived>/tmp` (mode 0770, inside the restricted tree). Every in-house job that sources an arm's `env.sh`
    (which points TMPDIR at `_work/tmp/<arm>`) exports `TMPDIR/TEMP/TMP=<derived>/<arm>/tmp` after it, with umask 007.
    The scoring stages handle text only and use `<work>/scoring/tmp`; done and progress checks use `<work>/tmp`.
  - `IM_JOB`, `IM_LAUNCH`, `IM_ATTEMPT`, `IM_LOG`.
  - Every other variable of the shell that ran `start` is inherited, so knobs such as `CLINFUSION_ALLOW_MISSING=2` or
    `SCORING_RATE_SHIM=0` can be set as `VAR=value bash run.sh start`.
- **Liveness.**
  - The orchestrator holds `orchestrator.lock` (flock) and rewrites `heartbeat.json` every 20 s, including a GPU
    snapshot.
  - `status` reads only `state.json`, the heartbeat and the logs, and never uses `ps`.
  - When the orchestrator has ended, `status` prints why. The possible reasons are: `all finished: done=… failed=…
    blocked=…`, `stopped (signal 15 …)`, `CRASHED: …`, `FAILED: stopped after 20 consecutive scheduler errors`, or
    `DIED without cleanup` (written by `stop` after a kill or host crash).
  - If the orchestrator is not alive but jobs are still recorded as running, `status` checks each one's process group
    through `/proc`. It marks each job as `ORPHAN still running` (run `stop`) or `NO PROCESS (state is stale)`.
  - `start` refuses if the orchestrator is alive. It also refuses if job groups of an earlier launch are still alive,
    for example after the orchestrator was killed; run `stop` first, which kills those groups once their `IM_LAUNCH`
    is verified.
  - Run `stop` from the host shell that ran `start`. `stop` warns when its PID namespace differs.

Files are under `runs/external_baselines/inhouse_rerun/`:
- `state.json` (and `state.prev.json`), `heartbeat.json`, `orchestrator.pgid`;
- `logs/orchestrator.log` and `logs/<job>.log` (each attempt is appended with a header that holds the full command);
- each component's work dirs: `orientation/`, `vista_zfix/`, `reg2rg/`, `adaragct/`, `clinfusion/`, `smoke/`,
  `scoring/`, `paper_metrics/`;
- `RESULTS.md`, `RESULTS_rows.tex`, `strata_stored.{md,json}`.

### Data locations

| what | where |
|---|---|
| generated reports (text) | `runs/external_baselines/{inhouse,ctrate}/<stem>/` (`parts/`, `reports.csv`, in-house also `rate_arm.csv`, `merge_check.json`, `missing.tsv`) |
| launcher state, logs, gate records, smoke reports, coverage stats (text) | `runs/external_baselines/inhouse_rerun/` |
| orientation table and check (text) | `runs/external_baselines/inhouse_rerun/orientation/` (`zfix.tsv`, `vista_content_table.tsv`, `summary.{json,txt,tsv}`, `axcodes.json`) |
| scores (text) | `evaluation/scores/*_missing_<s>`, `runs/external_baselines/ci/ctfb_missing_<s>`, `rate_de/{arms,rate_out,results}/<new stem>` |
| VISTA re-run labels | `/workspace/data/vista_multilabels/inhouse_test_zfix` (+ `inhouse_test_zfix_stage` while segmenting) |
| every other in-house image-derived file | `<derived>` = `/workspace/data/inhouse/derived_inhouse_rerun` (mode 0770), see below |

Derived in-house **image** data (volumes, slices, masks, PNGs showing CT pixels, features / embeddings / retrieval
indexes computed from in-house voxels, temp files holding image data) lives only under `<derived>`, which the launcher
creates with mode 0770, or in the VISTA label dirs above. That covers:
- the orientation check's coronal sheet (`<derived>/orientation/coronal_sheet.png`) and its temp / matplotlib dir
  (`<derived>/tmp/orientation`);
- MedGemma contact sheets and temp files (`<derived>/medgemma15_4b/{visual_check,tmp}`);
- ClinFusion dry-run PNGs and temp files (`<derived>/clinfusion_8b/tmp`);
- Reg2RG grid images (about 100 GB, `<derived>/reg2rg_grid`), region masks + prep markers
  (`<derived>/reg2rg/inhouse_region_mask_vistazfix`), the smoke's inputs (`<derived>/reg2rg/smoke_inhouse`) and temp files
  (`<derived>/reg2rg/tmp`; in-house DataLoader sockets reach it through the `/tmp/r2r-ih-<uid>` symlink);
- AdaRAG in-house features and index (`<derived>/adaragct_8b/{inhouse,smoke_inhouse}/{feat,index}`) and temp files
  (`<derived>/adaragct_8b/tmp`);
- every other job's temp files (`<derived>/tmp`).

Text outputs (reports, logs, JSON stats, CSV) stay in `runs/`. The CT-RATE jobs (public data) keep their `env.sh` temp
dirs under `_work/tmp`. Done and progress checks never create anything in `<derived>`; where it is unreadable (the
the development sandbox) they exit 1 quietly.

## Preflight (what `start` checks first)

`start` refuses on any FAIL:
- the DAG: unique names, every dependency resolves, no cycles, and every `only`/`skip` token matches something;
- the orientation table `orientation/zfix.tsv` exists and covers all 2,953 manifest volumes. Preflight also prints
  (info) the rule that built it (the `source` column counts: `vista_content`, `majority_<code>`, `rule_none`, ...), its
  full sha256, and the orientation check's verdict if `orientation/summary.json` exists;
- every in-house NIfTI is readable from this shell;
- all interpreters run: the launcher's python3, the four arm venvs, the VISTA venv, the lexpert venv (orientation
  check), the repo `.venv`, the vLLM judge env, the RATE venv and the evaluation `.venv` that runs `score_arm_f1.py`;
- the commands the jobs need are on `PATH`: always `bash setsid nohup sha256sum timeout awk sed`; with scoring also
  `flock curl cmp diff`, plus `ss pgrep` (WARN only);
- weights are present, or a download job is selected: MedGemma snapshot `91850547`, ClinFusion model links, the paths
  in the Reg2RG manifest, the VISTA bundle, the AdaRAG bundle (else `adaragct.download`), and the Qwen3-30B-A3B-FP8
  snapshot (`config.json` + safetensors);
- the scoring inputs that are first read about 20 h in exist: the RATE GT, question map and modality YAML, the `run_german_f1.sh` / `rate_src/cli.py` / `score_arm_f1.py` / `results_table.py`, the RATE config, `judged.sh`,
  `score_ctfb.py`, the `score_inhouse_arms.py` / `score_csv_arms.py` / `loc/score_loc.py`, the CT-FineBench chance
  control, and `records_test_v2`;
- these are writable: `runs/`, `rate_de/{arms,rate_out,results,rate_work}`, `/workspace/data` (RATE's
  sglang storage and caches), `/dev/shm`, `/workspace/data/vista_multilabels`, and the derived dir (created if missing);
- free disk: ≥ 30 GiB on `/workspace/code/runs`, ≥ 100 GiB for derived data when Reg2RG is selected, ≥ 0.5 GiB on `/`;
- nvidia-smi sees GPUs 0-3 (GPUs other people are using only produce a WARN);
- no other orchestrator and no orphaned job groups.

In the development sandbox `dry` reports FAIL for the NIfTI read check, `/workspace/data` and the RATE dirs (`rate_de/...`, the `.cache`, `/dev/shm`; all read-only or hidden there) and a WARN for nvidia-smi. Those lines are expected there and must
be `ok` on the host.

Side effects of RATE outside the new stems: like every earlier in-house RATE run, the `run_german_f1.sh` appends
to `rate_de/results/sglang_serve.log` and rewrites `rate_de/results/f1_table.md`. That table is built from another account's own
arm list only, so its content does not change. The score dirs, `rate_out/rate_<stem>` and `results/<stem>.json` are
new per stem.

## Reading the results

- **`runs/external_baselines/inhouse_rerun/RESULTS.md`** is written by `scoring.summary` and refreshed at the end of
  every scoring stage, so it exists early. Its sections:
  - `## Status`: per arm and stage, the judge canary and the orientation check's verdict, and a "Gates / blocked by"
    column; a missing cell says which gate blocked it and why (`missing (blocked by <gate>: <reason, margins>)`). The
    launcher's `state.json` decides what blocked what; without it the gate records are read in pipeline order;
  - `## Gates and checks`: every gate record with its state (passed / failed / soft / --), reason and margins: the
    orientation check, VISTA sanity, judge canary, Reg2RG reproduction gate (soft: a failure only flags the in-house
    Reg2RG row with ‡), Reg2RG Dice and in-house prep, the AdaRAG smokes and in-house gate, each arm's merge check
    (n_missing and the missing volumes) and staging record (padded volumes);
  - `## Checks of the scoring path`: stored rows re-scored, which must give 0 differing values;
  - `## In-house cohort`: t3 columns with coverage, chance level and gain, linked sizes, template collapse,
    CT-FineBench by attribute, measurement, and the localization cross-check;
  - `## flip_z-stratified diagnostic (in-house)`: Side F1, Lobe F1 and RATE-87 macro-F1 on the flip_z=1 vs flip_z=0
    studies with bootstrap CIs and the gap, for the new rows and the stored rows. The stored rows are also in
    `strata_stored.md` (job `scoring.strata_stored`, or `python3 scoring/strata.py --stored-only`). Strata differ in
    population (scanner, protocol, period), so read the contrast between the corrected new rows and the stored rows that
    reoriented by the header, not a gap alone. Stored rows (2026-11-22, 2,447 vs 504 studies): no header-oriented row has
    a Side or Lobe gap clearly below zero; the CIs on the small stratum are about ±3 points;
  - `## CT-RATE`: t2 columns with paired differences and same-scorer CPU metrics, plus the appendix values of the new
    paper row (ClinFusion seed per volume: chance and gain, sizes in full, collapse, CT-FineBench by attribute, size
    breakdown). Figure 1 and the CT appendix tables need these new ClinFusion values.
- **`RESULTS_rows.tex`** next to RESULTS.md: paste-ready t3 / t2 rows in the docs tables' cell layout (no Bin column,
  no bold; missing rows as comments with the reason) plus the `common.py` / `config.py` registration lines as comments.
  The docs copies write `\gain` where the gain's CI includes 0 while `naacl/tables` uses `\gainnc`; the file follows
  the docs layout and names those cells in a comment under each row.
- Per-row numbers: `paper_metrics/{ih_,ct_}<stem>/results.json`. Score dirs:
  - `evaluation/scores/{inhouse_missing_<s>, loc_inhouse_missing_<s>, ci_ctrate_missing_<s>, loc_ctrate_missing_<s>}`;
  - `runs/external_baselines/ci/ctfb_missing_<s>`.
- Gates and diagnostics worth reading after the run (under `runs/external_baselines/inhouse_rerun/` unless noted):
  - `orientation/summary.json` (+ `summary.txt`, `summary.tsv`): the orientation check (job `orientation.check`, NOT a
    gate). Header code counts over all 2,953 NIfTIs, the VISTA organ order vs the header per code (sample and whole
    cohort), the DICOM pixel match of a few volumes with `dicom_agrees_with_zfix` per volume (header_matches_pixels ==
    (flip_z == 0)), recorded DICOM read problems, and one verdict: `zfix.tsv CONFIRMED by DICOM pixels ...`,
    `... CONTRADICTED ...` (stop and review before generation goes far; see "The orientation table changed" below) or
    `INCONCLUSIVE ...`. `status` prints the verdict line; the coronal sheet is `<derived>/orientation/coronal_sheet.png`;
  - `vista_zfix/sanity.json`: the orientation gate (`passed`, `reasons`, per-criterion value / threshold / margin, pass
    rates by source and by (header code, flip_z)); the job log ends with a one-line verdict;
  - `scoring/canary/result.json`: judge canary (≥ 180 of 200 stored reports compared, per-label agreement ≥ 0.97);
  - `reg2rg/gate_ct_radgenome.json`: reproduction gate (≥ 1,550 reports, ≥ 1,200 distinct, ≥ 99% prompts equal to the
    authors'; top-level `passed` + `reasons`). It is soft: a failure flags the in-house Reg2RG row, `status` prints
    `reg2rg.gate_ct: FLAGGED (soft gate, generation not blocked)`, and no generation or scoring job waits on it (only
    `scoring.summary`, as an after dep, so the final RESULTS.md carries the flag);
  - `reg2rg/dice_ctrate_vista.json`: Dice of VISTA-mapped vs SAT masks, a paper number (hard gate of `gen_ct_vista`);
  - `reg2rg/prep_inhouse_summary.json`: in-house prep (volumes done / failed, grid anatomy and label-vs-image checks);
  - `reg2rg/smoke_inhouse/` (`volumes.txt` + reports) and `reg2rg/stats_*.json`;
  - `adaragct/calib/calibration_report.json`: chosen recipe, TS vs VISTA, z-flip control, gate reasons;
  - `adaragct/smoke_inhouse/smoke_inhouse.json`: in-house smoke verdict (`passed`, `reasons`, per volume);
  - `adaragct/inhouse/index/coverage.json`;
  - `merge_check.json` + `missing.tsv` in each MedGemma / ClinFusion output dir: coverage (n_expected, n_present,
    n_missing, the missing volumes with their recorded error, n_empty), plus ClinFusion's hit-cap count, rows sharing
    text, HU warnings and flip count, and MedGemma's loop share;
  - `scoring/{ih,ct}_<stem>/staged.json`: n_generated, n_padded_missing, n_empty and the padded volumes.
- Real-data orientation sanity, not a gate (nobody waits on it):
  - `<derived>/orientation/coronal_sheet.png` (raw k runs up in every panel);
  - `<derived>/medgemma15_4b/visual_check/*/CHECK.txt` plus the contact sheets;
  - `<derived>/clinfusion_8b/tmp/dryrun/*_slice*.png`.
- A failed `adaragct.gate` is the designed automatic abort of the in-house AdaRAG branch, not a crash. `status` prints
  its `ABORTED ...` line. The CT-RATE AdaRAG branch does not depend on it.
- RESULTS.md alone does not fill the paper tables. The new rows still need to be registered in
  `evaluation/story_checks/common.py` (`INHOUSE_SYSTEMS`, `FIXED_INHOUSE`) and the paper config names. Then A2/A3/B1 must be
  re-run for the full registry, never for a subset. The hand-edited tables live in `naacl/tables` and
  `docs/paper_draft/outline_draft/tables`.

## Re-running one arm

- **Resume or finish one arm:** `bash run.sh start only clinfusion 'scoring.ih_clinfusion_8b_pvseed.*'`
  ('scoring.ct_clinfusion_8b_pvseed.*' adds the CT-RATE row). Finished jobs are skipped by their done checks, and the
  runners resume per volume. With `only medgemma` / `only clinfusion` the in-house merge pulls in vista_zfix (plan,
  8 x seg, sanity; ~1 h of GPU) as a dependency; `only 'scoring.ih_*'` pulls in `scoring.canary_ih`.
- **Leave an arm out:** `bash run.sh start skip adaragct`. This also drops its scoring.
- **Redo an arm from scratch with a changed recipe or inputs:** never reuse a stem. RATE silently reuses
  `rate_out/rate_<stem>`, and the stage job refuses an existing `rate_de/arms/<stem>.csv` by design.
  1. Add a new stem to `registry.py` and point the arm module at it.
  2. Move the old output dir aside.
- **The orientation table changed after generation started** (e.g. the orientation check said `CONTRADICTED` and you
  ran `make_zfix.py --rule none`): `status` warns, and the in-house runners refuse stale rows. `orientation.check`
  re-runs on the next start (its done check wants a summary newer than the table).
  - MedGemma shards exit 3, and Reg2RG and AdaRAG generation stop: move their output dirs away, or use new stems.
  - ClinFusion: with its jobs stopped, run
    `python3 baselines/inhouse_rerun/arms/clinfusion.py purge-zfix-mismatch --out runs/external_baselines/inhouse/clinfusion_8b_pvseed --zfix runs/external_baselines/inhouse_rerun/orientation/zfix.tsv`.
  - The VISTA plan, features, indexes and dry runs recompute on their own.

  Settle the table **before** `start` if you can.
- **A volume fails deterministically:** the MedGemma and ClinFusion shard jobs re-run their runner once when volumes
  failed. A volume that failed in 2 completed runs is recorded in `<out>/parts/<i>of<n>.failed.tsv` (VolumeName, error,
  attempts; CUDA OOM never counts), and the shard finishes when those are <= max(1, 1%) of the shard (rules:
  `shard_failures.py`). Infrastructure failures (model load, CUDA, 5 consecutive failures, a stale out dir) still fail
  the shard. The merges accept up to max(1, 0.5%) of the cohort missing (in-house 14 of 2,953, CT-RATE 7 of 1,564),
  list them in `<out>/missing.tsv` and `merge_check.json`, and never pad; the scoring stage pads (next bullet).
  `MEDGEMMA_ALLOW_MISSING=<n>` / `CLINFUSION_ALLOW_MISSING=<n>` set an explicit count instead; for a shard they raise
  its cap to n recorded failures (the way past a shard with more recorded failures than its allowance; a volume never
  attempted still keeps its shard not done, so a stopped shard is never skipped on resume). Delete a `failed.tsv` to
  give its volumes a fresh start (records survive restarts). Reg2RG and AdaRAG tolerate about 1% per shard.
  - The per-shard allowances can add up to more than a merge accepts (MedGemma 12 shards x 2 = 24 > 14, ClinFusion
    in-house 16 > 14, CT-RATE 8 > 7): then every shard finishes but the merge fails and lists the missing volumes; set
    the env count after looking at them.
- **Missing volumes at scoring:** a cohort volume an arm has no report for is staged with an empty report (padding,
  `scoring/tools.py`), so every column scores all 2,953 / 1,564 volumes. The arm needs >= 99% of the cohort as its own
  rows (`SCORING_MIN_COVERAGE`), and RATE must answer every staged study (`SCORING_RATE_MIN_FRAC`, default 1.0).
  `staged.json` lists the padded volumes.
- **One job by hand:** its command is at the top of `logs/<job>.log` (lines starting with `===== |`). Run it from the repo
  root with `CUDA_VISIBLE_DEVICES=<gpu>`, and only while the launcher is stopped.

## Known deviations from the paper's CT-RATE rows (for the paper text)

- **Orientation correction (all in-house rows).** About 83% of in-house NIfTIs have L,P,I headers but store slices
  inferior→superior. The VISTA organ positions show this; the DICOM pixel match of `orientation_check.py` (job
  `orientation.check`, verdict in `orientation/summary.json`, `status` and RESULTS.md) is the confirmation.
  - Every in-house runner loads through `orient.py`, which takes the per-volume decision from `orientation/zfix.tsv`:
    2,449 of 2,953 volumes have `flip_z=1`.
  - It then applies the same affine-based reorientation as that model's CT-RATE path, so model inputs have the
    CT-RATE anatomical layout.
  - `nib.as_closest_canonical` is never used. In-plane headers are trusted, and odd codes (PRS, ALI, RAS, ...) go
    through the affine.
  - The old in-house VISTA labels are not used for flipped volumes.
- **MedGemma 1.5 4B:** official recipe unchanged: notebook preprocessing, 85 slices, greedy decoding,
  `max_new_tokens` 2,000. Only the input path changes (manifest + orientation fix).
- **ClinFusion-8B:**
  - The official recipe (official_fallback prompt, Qwen3-VL sampling, `max_new_tokens` 4,096) with a per-volume seed:
    42 + crc32(VolumeName), `CLINFUSION_SEED_PER_VOLUME=1`.
  - The paper's CT-RATE row used a constant seed of 42, which gave 247 shared reports. CT-RATE val is therefore re-run
    with the fixed recipe (`clinfusion_8b_pvseed@ct`), so the in-house and CT-RATE rows share one recipe.
  - `clinfusion.smoke_ct` checks code/env drift against the paper row (it runs `infer.py` itself).
  - The CT-RATE re-run shards run `clinfusion_8b/infer_ct.py` = the original infer.py plus the per-shard failure record
    (no model-side change).
  - Up to max(1, 0.5%) of a cohort may be missing after volumes failed twice (recorded, listed in `missing.tsv`);
    scoring counts them as empty reports.
- **Reg2RG:**
  - In-house region masks come from a VISTA re-run on the orientation-corrected scans (`vista_zfix`), mapped to Reg2RG's
    10 RadGenome regions. The breast region is empty and dropped, as the official code does.
  - Seed per volume: 20 + crc32(VolumeName). The first CT-RATE run re-seeded identically and gave 553 distinct reports
    vs the authors' 1,492.
  - The CT-RATE calibration rows state reproduction quality (RadGenome masks) and the mask-swap effect (VISTA masks,
    plus Dice).
  - The CT-RATE reproduction gate (`reg2rg.gate_ct`) is soft: its verdict (`reg2rg/gate_ct_radgenome.json`: passed,
    reasons) flags the in-house row in RESULTS.md (‡); in-house generation does not wait for it.
  - The in-house row is not like-for-like with the paper's CT-RATE row, which uses the authors' released reports and
    SAT masks.
- **AdaRAG-CT (8B):**
  - The authors' code and weights are used (8B track only). The CT feature extraction was never released, so it is
    re-implemented.
  - Variants are calibrated against the authors' released CT-RATE val embeddings, and the variant is selected
    automatically.
  - In-house, the VISTA re-run labels serve as organ masks. An automatic gate aborts the in-house branch unless every
    organ's median cosine reaches its random-pair p90 and same-study top-1 identification is ≥ 0.5.
  - `adaragct_8b_ours@ct` is the end-to-end fidelity check on CT-RATE. The paper's CT-RATE row stays the authors'
    released reports.
- **Scoring:**
  - German RATE-87 runs through the imaging_ofix batch-8192 shim. The older in-house rows used 1,024, NV-Reason-CT used
    8,192, and RESULTS.md records which one ran. `SCORING_RATE_SHIM=0` selects the script with 1,024.
  - The CTFB judges are Qwen3-30B-A3B-FP8 at utilization 0.5 (`SCORING_JUDGE_UTIL`; the judges' `gpu_gb` follows it).
  - New rows go into new score dirs only.
  - Missing studies: a cohort volume an arm has no report for is staged with an empty report (RATE reads it as "nan",
    `scoring/tools.py` docstring), so every column scores 2,953 / 1,564 volumes; the arm needs >= 99% of the cohort
    (`SCORING_MIN_COVERAGE`) and RATE must answer every staged study (`SCORING_RATE_MIN_FRAC`, default 1.0, as every
    stored run did).
  - A judge canary (`scoring.canary_ih`) must reproduce the stored RATE answers (200 reports of anat_noft_imgfix,
    agreement >= 0.97) before any RATE-87 stage; `SCORING_SKIP_CANARY=1` skips only the in-stage check.
- **RadAgent:** skipped (user decision).

## Tests (CPU, sandbox)

From the repo root; the arm venvs are the launcher's (never run their setup from another account):

```bash
T=baselines/inhouse_rerun/tests; E=baselines/_work/envs
python3 $T/test_launcher.py                                     # scheduler + real DAG: ~2 min (83 checks)
python3 $T/test_medgemma_jobs.py                                # MedGemma jobs, failure record, coverage gate
CUDA_VISIBLE_DEVICES= $E/medgemma15_4b/bin/python $T/test_medgemma_e2e_cpu.py   # tiny Gemma3 end to end: ~6 min
CUDA_VISIBLE_DEVICES= $E/medgemma15_4b/bin/python $T/test_medgemma_orient.py
CUDA_VISIBLE_DEVICES= $E/clinfusion_8b/bin/python $T/test_clinfusion.py         # 9 scenarios
python3 $T/test_arms_reg2rg_vista.py --run-checks               # Reg2RG / VISTA DAG + governance
CUDA_VISIBLE_DEVICES= $E/reg2rg/bin/python $T/test_reg2rg_inhouse_orientation.py # ~4 min
CUDA_VISIBLE_DEVICES= $E/reg2rg/bin/python $T/test_reg2rg_runner_mock.py
$E/reg2rg/bin/python $T/test_reg2rg_prep_pool.py
CUDA_VISIBLE_DEVICES= /workspace/code/evaluation/.venv_vista/bin/python $T/test_vista_zfix_shim.py  # ~3 min
CUDA_VISIBLE_DEVICES= HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  $E/adaragct_8b/bin/python $T/test_adaragct.py                 # ~3 min (15 tests)
CUDA_VISIBLE_DEVICES= /workspace/.venvs/lexpert/bin/python $T/test_orientation_check.py   # synthetic DICOM: ~10 s
bash $T/test_scoring.sh                                         # scoring: ~10 min (101 checks)
```

The root FS that holds the sandbox's `$TMPDIR` is nearly full: run the larger ones with `TMPDIR` on the data disk (e.g.
`baselines/_work/tmp/...`).

`test_launcher.py` uses a fake `nvidia-smi` (synthetic memory, compute apps mapped to real pids) and trivial fake jobs
loaded through `IM_ARMS_DIR`. It covers:
- memory accounting, including the launch-wide mapping rule. In the case of a job that holds nothing while a foreign
  process holds 35,000 MiB, the old per-GPU rule would have over-packed by 35,000 MiB. A job's measured peak counts.
  So does the namespace fallback;
- placement: a GPU busy with foreign memory is avoided, the emptiest GPU goes first, and never more than fits;
- the stagger;
- exclusive jobs: they wait for GPU jobs and for room on every GPU (`gpu_gb` + 2 GiB), and block GPU starts while they
  run;
- the `cpu_heavy` cap, retries, blocking, after-deps and the job environment;
- single instance;
- stop + resume, and crash recovery: orchestrator SIGKILLed → status DEAD with the jobs flagged as live orphans → start
  refuses orphans → stop kills them → resume;
- a SIGTERM-ignoring leftover of the last job is SIGKILLed when the orchestrator exits, and the end reason reaches
  status;
- `only`/`skip` and DAG errors;
- the preflight's zfix rule line and `status`' orientation verdict / soft Reg2RG gate line;
- the real `arms/*.py` DAG (unit + simulation): the canary is exclusive without deps, precedes every RATE-87 and is the
  first exclusive job, after all GPU work; `orientation.check` runs early, gates nothing and is an after dep of
  `scoring.summary` only.

The component tests are listed in each `arms/<module>.py` and in `tests/`.
Test hooks (env): `IM_WORK`, `IM_ARMS_DIR`, `IM_DERIVED`, `IM_GPUS`, `IM_POLL_S`, `IM_HEARTBEAT_S`, `IM_STAGGER_S`,
`IM_RETRY_DELAY_S`, `IM_MAX_CPU_HEAVY`, `IM_MAX_CPU`, `IM_MAX_NET`, `IM_GPU_MARGIN_GB`, `IM_STOP_GRACE_S`,
`IM_LEFTOVER_GRACE_S`, `IM_AFTER_DEPS`.

## Not verified

Nothing here has run on a GPU or on the real in-house NIfTIs; the sandbox has neither. Still unknown until the first
real launch:
- real peak memory per process (budgets come from CT-RATE logs);
- throughput with 3-4 processes per GPU;
- the outcome of the AdaRAG calibration gate and of the orientation check's DICOM match (tested on synthetic DICOM
  series only; the cohort parquet and the DICOM dirs are unreadable from the sandbox);
- the in-house smokes on the real smoke volumes (a picked volume without a usable VISTA label or that fails prep fails
  its arm's smoke and blocks that arm's in-house generation, by design);
- the recorded-failure path on real failures (tested with fake models and a broken synthetic file), and a real RATE run
  on padded (empty) rows and the canary's RATE run;
- the real nvidia-smi compute-app → process-group mapping on the host. If it does not work, the launcher falls back to
  reservations, which is conservative.

`status` shows each GPU job's measured peak (`peak`), so the `gpu_gb` budgets can be checked in the first hour.
