"""In-house BLEU-4 / ROUGE-L (overlap table, tab:app-overlap) for the two text-route rows whose reports the probe refit
changed: 'Prompted writer, no FT' (symbolic_prompt_devprobe) and 'Trained writer, FT' (symbolic_lora_trainprobe).
The old stems (symbolic_prompt_zfix, symbolic_lora_zfix) are scored too, to check that this reproduces the table's
current rows (6.0 and 18.4 ROUGE-L). Same definitions as combine_out/paper/spread.py: one report per study, the
reference studies, Unicode tokenizer, mean of per-report scores, patient bootstrap (B 1000, seed 20261007).

Reads the in-house report texts, so run it in the user's shell. Prints aggregates only.

    OMP_NUM_THREADS=1 PYTHONPATH=<repo> python3 evaluation/patient_level/overlap_ih_devprobe.py
    -> evaluation/patient_level/overlap_ih_devprobe.json
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired_vs_tw_devprobe as D  # noqa: E402

P = D.P
C = P.C
sys.path.insert(0, str(P.REPO / "combine_out/paper"))
import spread as SP  # noqa: E402

STEMS = {"Prompted writer, no FT": ("symbolic_prompt_devprobe", "symbolic_prompt_zfix"),
         "Trained writer, FT": ("symbolic_lora_trainprobe", "symbolic_lora_zfix")}


def main():
    ref, _ = C.reports("inhouse")
    keys = sorted(ref)
    W = C.boot_weights(keys)
    out = {}
    with Pool(32) as pool:
        for row, stems in STEMS.items():
            for stem in stems:
                t = P.ih_new_texts(stem)
                sc = np.array(pool.map(SP._pair, [("inhouse", t.get(s, ""), ref[s]) for s in keys], chunksize=16))
                b, r = SP.mean_ci(sc[:, 0], W), SP.mean_ci(sc[:, 1], W)
                out[f"{row} | {stem}"] = {"bleu": b, "rouge": r, "n_with_report": int(sum(1 for s in keys if t.get(s)))}
                print(f"{row:24s} {stem:28s} BLEU-4 {b['v']:.1f} [{b['lo']:.1f}, {b['hi']:.1f}]  "
                      f"ROUGE-L {r['v']:.1f} [{r['lo']:.1f}, {r['hi']:.1f}]  reports {out[f'{row} | {stem}']['n_with_report']}",
                      flush=True)
    (HERE / "overlap_ih_devprobe.json").write_text(json.dumps(out, indent=1))
    print(f"-> {HERE / 'overlap_ih_devprobe.json'}")


if __name__ == "__main__":
    main()
