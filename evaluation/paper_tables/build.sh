#!/bin/sh
# Regenerate everything from the result files, then compile each table (and the figure) alone in the ACL template
# (acl.sty, review mode, 11pt Times) and report overfull boxes and floats too large for the page.
#   sh build.sh            (CPU; ~20 s)
set -e
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mplconfig"
cd "$(dirname "$0")"
# per-study labels for the image route's training-size rows (RadBERT on CPU, ~9 min; only when missing)
[ -s data/scale_labels.json ] || HF_HOME=/workspace/data/hf_cache HF_HUB_OFFLINE=1 PYTHONPATH=../.. python label_scale.py > data/label_scale.log 2>&1
python3 spread.py > build_spread.log
python3 size_breakdown.py > build_size_breakdown.log
python3 tables.py
python3 fig_trainsize.py
python3 make_numbers.py
python3 cases.py > build_cases.log
mkdir -p build
export TEXINPUTS=".:./acl:"
bad=0
: > build/overfull_report.txt
for t in tables/*.tex; do
  n=$(basename "$t" .tex)
  cat > "build/$n.tex" <<TEX
\documentclass[11pt]{article}
\usepackage[review]{acl}
\usepackage{times}
\usepackage{latexsym}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{microtype}
\usepackage{amsmath}
\input{preamble}
\input{numbers}
\begin{document}
\input{tables/$n}
\end{document}
TEX
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build "build/$n.tex" > /dev/null 2>&1 || { echo "$n: LaTeX ERROR" | tee -a build/overfull_report.txt; bad=1; continue; }
  w=$(grep -c "Overfull \\\\[hv]box\|Float too large" "build/$n.log" || true)
  echo "$n: $w overfull/too-large warnings" >> build/overfull_report.txt
  [ "$w" -eq 0 ] || { grep -A1 "Overfull \\\\[hv]box\|Float too large" "build/$n.log" >> build/overfull_report.txt; bad=1; }
done
cat build/overfull_report.txt
# all tables in one document, for reading
{ printf '%s\n' '\documentclass[11pt]{article}' '\usepackage[review]{acl}' '\usepackage{times}' '\usepackage{latexsym}' \
    '\usepackage[T1]{fontenc}' '\usepackage[utf8]{inputenc}' '\usepackage{microtype}' '\usepackage{amsmath}' \
    '\input{preamble}' '\input{numbers}' '\begin{document}'
  for t in tables/t*.tex tables/app_*.tex; do printf '\\input{%s}\n\\clearpage\n' "${t%.tex}"; done
  printf '%s\n' '\end{document}'; } > build/all_tables.tex
pdflatex -interaction=nonstopmode -output-directory=build build/all_tables.tex > /dev/null 2>&1 || true
pdflatex -interaction=nonstopmode -output-directory=build build/all_tables.tex > /dev/null 2>&1 || true
echo "all tables: build/all_tables.pdf ($(grep -c 'Overfull' build/all_tables.log || true) overfull)"
exit $bad
