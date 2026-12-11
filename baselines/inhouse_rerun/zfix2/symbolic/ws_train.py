"""In-house TRAIN worksheets (records_train_v2) on orientation-corrected inputs: phase-1 split_vista.py + worksheets.py
(the stored recipe text_route/pipeline/rebuild_records.py, imported unchanged, with the CT read through orient.load and the
masks from the corrected seg / VISTA products; see zfix/symbolic/README.md) run on the train manifest
(cohorts/inhouse_seg_manifest_train.csv, 3,038 volumes = the stored ih_records_train input) with the TRAIN environment of
zfix2/train_env.py (train orientation table, train VISTA labels / index, train effusion + nodule masks). Only the paths
differ from phase 1 (common2.phase1("train")):

    VISTA split          <derived>/zfix2_sym/mask_split/<acc>/              (phase 1: <derived>/zfix_seg/mask_split)
    worksheets           runs/symbolic_zfix/inhouse/records_train_v2[.prov|.fail]
    gate record          runs/symbolic_zfix/inhouse/worksheets_check_train.json
    split records        runs/symbolic_zfix/inhouse/split_failures_train.tsv, split_check_train.json

    <eval venv python> ws_train.py split run [--workers 32] [--volumes a,b]   per-organ split of the train VISTA labels
    <eval venv python> ws_train.py split check [--quiet] | split progress
    <eval venv python> ws_train.py ws run [--workers 64] [--volumes a,b]      records_train_v2 (+ provenance)
    <eval venv python> ws_train.py ws done [--quiet] | ws progress
    <eval venv python> ws_train.py gate [--stored-control DIR]              anatomical gate per flip_z stratum; stored
                                                                            (upside-down) train worksheets must fail it
    <eval venv python> ws_train.py gate-ok                                  done check of the gate

The stored train worksheets had no probe-pool classifier block (record.py's default --colipri-npz holds CT-RATE volumes
only; ih_records_train.log: "[colipri] 1564 volumes x 18 labels"); the train classifier block comes from the reports
(sft_train.py fixed), exactly as stored. Tolerances, done rules, stale-mask guard: phase-1 worksheets.py (max(1, 0.5%) =
15 recorded worksheet failures, never a stale-mask failure; split: max(1, 1%) recorded failures).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common2 as K  # noqa: E402

C = K.phase1("train")
import split_vista as SV  # noqa: E402  (phase-1 module, bound to the patched common)
import worksheets as WS  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="what", required=True)
    s = sp.add_parser("split")
    s.add_argument("cmd", choices=["run", "check", "progress"])
    s.add_argument("--workers", type=int, default=32)
    s.add_argument("--volumes", default="")
    s.add_argument("--quiet", action="store_true")
    w = sp.add_parser("ws")
    w.add_argument("cmd", choices=["run", "done", "progress"])
    w.add_argument("--workers", type=int, default=64)
    w.add_argument("--volumes", default="")
    w.add_argument("--quiet", action="store_true")
    g = sp.add_parser("gate")
    g.add_argument("--stored-control", default=str(K.STORED_TRAIN_V2))
    sp.add_parser("gate-ok")
    sp.add_parser("where")
    a = ap.parse_args(argv)
    if a.what == "where":                                     # the resolved paths (tests / debugging)
        from inhouse_rerun import orient, vista_labels as VL
        from inhouse_rerun.zfix.seg import paths as ZP
        print({"manifest": str(C.MANIFEST), "table": str(C.ZFIX), "orient": str(orient.TABLE), "vista_index": str(VL.INDEX),
               "records": str(C.RECORDS_V2), "prov": str(C.RECORDS_PROV), "fail": str(WS.FAIL_DIR),
               "ws_check": str(C.WS_CHECK), "split_fail": str(C.SPLIT_FAIL), "split_check": str(C.ih("split_check.json")),
               "split_dir_x": str(ZP.split_dir("x")), "lung_mask_dir_x": str(ZP.lung_mask_dir("x")),
               "manifest_zfix": str(C.MANIFEST_ZFIX), "n_cohort": len(C.cohort())})
        return 0
    if a.what == "split":
        fn = {"run": SV.cmd_run, "check": SV.cmd_check, "progress": SV.cmd_progress}[a.cmd]
    elif a.what == "ws":
        fn = {"run": WS.cmd_run, "done": WS.cmd_done, "progress": WS.cmd_progress}[a.cmd]
    elif a.what == "gate":
        fn = WS.cmd_gate
    else:
        fn = WS.cmd_gate_ok
    return fn(a)


if __name__ == "__main__":
    sys.exit(main())
