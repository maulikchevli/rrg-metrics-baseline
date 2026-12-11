#!/usr/bin/env bash
# Patient-level CIs for the in-house cells that need the in-house report texts (references in the targets_test.csv,
# generated reports in rate_de/arms). The the development sandbox may not read them, so this is for the user's own shell.
# CPU only, about 1-2 h with 64 cores. Writes only: the in-house entries of the story-check JSONs (their study-level
# versions are in combine_out/ci/_backup_studylevel_20261202/), combine_out/paper/data/{spread,size_breakdown}.json
# (in-house entries), runs/external_baselines/inhouse_rerun/paper_metrics_patient/ih_<stem>/ (replacing the partial
# results rebootstrap.py wrote), and evaluation/patient_level/{paired_vs_trained_writer,significance}.json.
#
#   bash evaluation/patient_level/run_inhouse_reports.sh            run everything, then rebuild the staged tables
#   bash evaluation/patient_level/run_inhouse_reports.sh --dry      print the commands only
set -euo pipefail
R=/workspace/code
PY=$R/.venv/bin/python
SCK=$R/evaluation/story_checks
SC=$R/evaluation/scores
PMP=$R/runs/external_baselines/inhouse_rerun/paper_metrics_patient
ARMS=/workspace/code/shared/segmentation_inhouse/rate_de/arms
LOG=$R/evaluation/patient_level/logs; mkdir -p "$LOG"
export PYTHONPATH=$R PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
DRY=${1:-}
run() {   # run LOG CMD...: LOG "-" = no log file
  local log=$1; shift
  echo "+ $*${log:+ > $log}" | sed 's/ > -$//'
  [ "$DRY" = --dry ] && return 0
  if [ "$log" = - ]; then "$@"; else "$@" > "$log" 2>&1; fi
}

# 1. story checks, in-house cohort (rows still read from them: MedARC (4B) and the report of another patient)
cd "$SCK/A3_system_floors"
run "$LOG/a3_loc_inhouse.log" "$PY" a3_loc.py --datasets inhouse
run "$LOG/a3_meas_inhouse.log" "$PY" a3_meas.py --datasets inhouse
cd "$SCK/B1_linked_sizes";  run "$LOG/b1_inhouse.log" "$PY" run_b1.py --datasets inhouse
cd "$SCK/A1_collapse";      run "$LOG/a1_inhouse.log" "$PY" run_a1.py --datasets inhouse
cd "$R/combine_out/paper"
run "$LOG/spread_inhouse.log" "$PY" spread.py --datasets inhouse
run "$LOG/size_breakdown_inhouse.log" "$PY" size_breakdown.py --datasets inhouse
cd "$SCK/A6_paired";        run "$LOG/a6_inhouse.log" "$PY" run_a6_inhouse.py   # deck only; app_paired uses paired_zfix

# 2. paper_metrics ih for every in-house row of the paper (zfix re-runs, new baselines, FORA, NV encoder arms)
for d in $R/runs/external_baselines/inhouse_rerun/paper_metrics/ih_*; do
  s=${d##*/ih_}
  run "$LOG/paper_metrics_ih_$s.log" "$PY" -u $R/baselines/inhouse_rerun/scoring/paper_metrics.py ih \
      --stem "$s" --arm-csv "$ARMS/$s.csv" --labels "$SC/inhouse_missing_$s/per_scan/inhouse_${s}_rate87.json" \
      --out "$PMP/ih_$s"
done

# 3. paired tests with in-house linked sizes (forest plots; FORA on/off and mask pool vs FORA)
cd "$R"
run "$LOG/paired_vs_tw.log" "$PY" evaluation/patient_level/paired_vs_tw.py --inhouse-sizes
run "$LOG/significance.log" "$PY" evaluation/patient_level/significance.py --inhouse-sizes

# 4. point check against the study-level backup (every non-CI value must be identical), then rebuild the staged tables
BK=$R/combine_out/ci/_backup_studylevel_20261202
for f in A3_system_floors/a3_loc.json A3_system_floors/a3_meas.json B1_linked_sizes/b1_linked_sizes.json A1_collapse/a1_collapse.json; do
  run - python3 $R/evaluation/patient_level/compare_points.py "$BK/evaluation/story_checks/$f" "$SCK/$f"
done
for f in spread.json size_breakdown.json; do
  run - python3 $R/evaluation/patient_level/compare_points.py "$BK/combine_out/paper/data/$f" "$R/combine_out/paper/data/$f"
done
for d in $R/runs/external_baselines/inhouse_rerun/paper_metrics/ih_*; do
  run - python3 $R/evaluation/patient_level/compare_points.py "$d/results.json" "$PMP/${d##*/}/results.json" --quiet
done
cd "$R/combine_out/paper/patient_ci_stage" && run - python3 build_stage.py && run - python3 apply.py
