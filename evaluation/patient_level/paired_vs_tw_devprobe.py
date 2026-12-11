"""paired_vs_tw.py with the text route refitted on DEV-split probes (text_route/dev_split_probes, 2026-12-08): the reference and the
other text-route rows become the *_devprobe arms; everything else (published systems, image route, report of another
patient, bootstrap B = 1000, seed 20261007) is unchanged. Writes a NEW file; paired_vs_trained_writer.json is untouched.

  CT-RATE   reference sym_lora2b_clf_n22914_devprobe; Template sym_raw_devprobe; Prompted writer sym_prompt_2b_devprobe
            (labels: per-scan RadBERT of the new arms, truncated; the stored reference used chunk-union labels, which
            give the same macro-F1 for the new writer to 0.1)
  in-house  'inhouse' (FT = no) reference symbolic_ctrate_noft_devprobe; Template / Prompted writer *_devprobe
            'inhouse_ft' (FT = yes) reference symbolic_lora_trainprobe once text_route/dev_split_probes/inhouse_finetune has scored it; until then
            the stored symbolic_lora_zfix (probe cross-fitted on the test cohort), flagged in _meta

    OMP_NUM_THREADS=1 PYTHONPATH=<repo> python3 paired_vs_tw_devprobe.py [--inhouse-sizes]
    -> evaluation/patient_level/paired_vs_trained_writer_devprobe.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paired_vs_tw as P  # noqa: E402

P.OUT = P.REPO / "evaluation/patient_level/paired_vs_trained_writer_devprobe.json"
P.CT_TW = ("Trained writer", "sym_lora2b_clf_n22914_devprobe", "ct_new")
P.CT_TXT = [("Template", "sym_raw_devprobe", "ct_new"), ("Prompted writer", "sym_prompt_2b_devprobe", "ct_new")]
P.IH_TW["noft"] = ("Trained writer", "symbolic_ctrate_noft_devprobe", "ih_new")
P.IH_TXT = [("Template", "symbolic_raw_devprobe", "ih_new"), ("Prompted writer", "symbolic_prompt_devprobe", "ih_new")]
FT_NEW = "symbolic_lora_trainprobe"
if (P.SC / f"inhouse_missing_{FT_NEW}/per_scan/inhouse_{FT_NEW}_rate87.json").exists() and \
        (P.SC / f"loc_inhouse_missing_{FT_NEW}/per_scan/inhouse_{FT_NEW}.json").exists():
    P.IH_TW["ft"] = ("Trained writer (FT)", FT_NEW, "ih_new")
    print(f"inhouse_ft reference: {FT_NEW}", flush=True)
else:
    print("inhouse_ft reference: stored symbolic_lora_zfix (train-split refit not scored yet)", flush=True)

if __name__ == "__main__":
    P.main()
