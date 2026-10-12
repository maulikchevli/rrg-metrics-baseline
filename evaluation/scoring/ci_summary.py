"""Rollup script. Reads the three CI JSONs from BOOTSTRAP_DIR and emits:
  * BOOTSTRAP_DIR/summary.md  (markdown table, point [CI_lo, CI_hi])
  * BOOTSTRAP_DIR/summary.json (combined, for programmatic use)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci_arms import ARMS, BOOTSTRAP_DIR  # noqa: E402


def _fmt(point: float, lo: float, hi: float, *, scale: float = 100.0, decimals: int = 1) -> str:
    if any(v != v for v in (point, lo, hi)):  # NaN check
        return "--"
    return f"{point*scale:.{decimals}f} [{lo*scale:.{decimals}f}, {hi*scale:.{decimals}f}]"


def _fmt_abs(point: float, lo: float, hi: float, *, decimals: int = 2) -> str:
    """For metrics already in the natural unit (MAE in mm, recall as %)."""
    if any(v != v for v in (point, lo, hi)):
        return "--"
    return f"{point:.{decimals}f} [{lo:.{decimals}f}, {hi:.{decimals}f}]"


def main() -> None:
    lex = json.loads((BOOTSTRAP_DIR / "lexical_ci.json").read_text()) if (BOOTSTRAP_DIR / "lexical_ci.json").exists() else {}
    cls = json.loads((BOOTSTRAP_DIR / "classification_ci.json").read_text()) if (BOOTSTRAP_DIR / "classification_ci.json").exists() else {}
    meas = json.loads((BOOTSTRAP_DIR / "measurement_ci.json").read_text()) if (BOOTSTRAP_DIR / "measurement_ci.json").exists() else {}

    rows: list[dict] = []
    for arm in ARMS:
        if arm.dataset != "ct_rate":
            continue
        row = {"arm": arm.name, "display": arm.display, "group": arm.group}
        if arm.name in lex:
            L = lex[arm.name]
            for m in ("bleu_4", "rouge_l", "f1_radgraph"):
                if m in L:
                    row[m] = L[m]
        if arm.name in cls:
            C = cls[arm.name]
            for m in ("macro_f1", "micro_f1", "micro_precision", "micro_recall"):
                if m in C:
                    row[m] = C[m]
        if arm.name in meas:
            u = meas[arm.name].get("union", {})
            for m in ("recall", "MAE", "w2mm", "mP", "mR", "mF1", "emit"):
                if m in u:
                    row["meas_" + m] = u[m]
        rows.append(row)

    (BOOTSTRAP_DIR / "summary.json").write_text(json.dumps(rows, indent=2))

    # Markdown table
    md = ["# CI summary (CT-RATE val, patient-grouped bootstrap B=1000, 95% percentile)",
          "",
          "Point [CI_lo, CI_hi]. CIs resample at the study level ("
          "`valid_<id>_<a|b|...>`), collapsing per-reconstruction scans to one entry per study.",
          "",
          "## Lexical (BLEU-4, Rouge-L) + Classification (RadBERT-18)",
          "",
          "| Arm | BLEU-4 | Rouge-L | mac-F1 | mic-F1 | mic-P | mic-R |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(
            f"| {r['display']} | "
            f"{_fmt(r.get('bleu_4',{}).get('point',float('nan')), r.get('bleu_4',{}).get('ci_lo',float('nan')), r.get('bleu_4',{}).get('ci_hi',float('nan')))} | "
            f"{_fmt(r.get('rouge_l',{}).get('point',float('nan')), r.get('rouge_l',{}).get('ci_lo',float('nan')), r.get('rouge_l',{}).get('ci_hi',float('nan')))} | "
            f"{_fmt(r.get('macro_f1',{}).get('point',float('nan')), r.get('macro_f1',{}).get('ci_lo',float('nan')), r.get('macro_f1',{}).get('ci_hi',float('nan')))} | "
            f"{_fmt(r.get('micro_f1',{}).get('point',float('nan')), r.get('micro_f1',{}).get('ci_lo',float('nan')), r.get('micro_f1',{}).get('ci_hi',float('nan')))} | "
            f"{_fmt(r.get('micro_precision',{}).get('point',float('nan')), r.get('micro_precision',{}).get('ci_lo',float('nan')), r.get('micro_precision',{}).get('ci_hi',float('nan')))} | "
            f"{_fmt(r.get('micro_recall',{}).get('point',float('nan')), r.get('micro_recall',{}).get('ci_lo',float('nan')), r.get('micro_recall',{}).get('ci_hi',float('nan')))} |"
        )

    md += ["",
           "## Measurement (meas-rec / mP / mR / mF1 / MAE / w2mm)",
           "",
           "| Arm | meas-rec | mP | mR | mF1 | MAE (mm) | w2mm% |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(
            f"| {r['display']} | "
            f"{_fmt_abs(r.get('meas_recall',{}).get('point',float('nan')), r.get('meas_recall',{}).get('ci_lo',float('nan')), r.get('meas_recall',{}).get('ci_hi',float('nan')))} | "
            f"{_fmt_abs(r.get('meas_mP',{}).get('point',float('nan')), r.get('meas_mP',{}).get('ci_lo',float('nan')), r.get('meas_mP',{}).get('ci_hi',float('nan')))} | "
            f"{_fmt_abs(r.get('meas_mR',{}).get('point',float('nan')), r.get('meas_mR',{}).get('ci_lo',float('nan')), r.get('meas_mR',{}).get('ci_hi',float('nan')))} | "
            f"{_fmt_abs(r.get('meas_mF1',{}).get('point',float('nan')), r.get('meas_mF1',{}).get('ci_lo',float('nan')), r.get('meas_mF1',{}).get('ci_hi',float('nan')))} | "
            f"{_fmt_abs(r.get('meas_MAE',{}).get('point',float('nan')), r.get('meas_MAE',{}).get('ci_lo',float('nan')), r.get('meas_MAE',{}).get('ci_hi',float('nan')))} | "
            f"{_fmt_abs(r.get('meas_w2mm',{}).get('point',float('nan')), r.get('meas_w2mm',{}).get('ci_lo',float('nan')), r.get('meas_w2mm',{}).get('ci_hi',float('nan')))} |"
        )

    out = BOOTSTRAP_DIR / "summary.md"
    out.write_text("\n".join(md))
    print(f"[summary] wrote -> {out} ({len(rows)} arms)")
    print("")
    print("\n".join(md))


if __name__ == "__main__":
    main()
