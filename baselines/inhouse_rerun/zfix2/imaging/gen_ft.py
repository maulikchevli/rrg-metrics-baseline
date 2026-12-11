"""FT eval of one re-trained arm on the 2,953 orientation-corrected TEST scans (jobs zfix2_img.gen_<arm>, and with --smoke
the generation half of zfix2_img.smoke_train_<arm>).

Recipe = the stored FT eval (image_route/inhouse/run_arm_ofix.sh ftev -> gen <FT dir>):
    python -m vlm_rrg.models.vlm_3d.infer --config <stem>_inhouse_eval_ofix.yaml --checkpoint out_ofix/<arm>_inhouse_ft12
        --output <partial> --n 999999 --split validation --max-new-tokens 512 --batch-size 32     (8 only if 32 fails)
It is the phase-1 no-FT generation (zfix/imaging/gen_noft.py, unchanged) with one difference: --checkpoint is the new
FT dir. gen_noft.main() runs after z2img.patch_ft() pointed the phase-1 module zimg at the FT checkpoint (D2/ckpt/
<arm>_inhouse_ft12, or the smoke checkpoint with --smoke), the FT jsonl (D2/gen/<arm>_ft12.jsonl, partial/ next to it) and
the FT record (W2/gen/<arm>_ft12.json). Everything else is phase 1's: the eval twin W/zfix_img/configs/
<cfg>_inhouse_eval_zfix.yaml (= the stored eval config with the zfix test tokens / sidecars / val CSV; --smoke: the phase-1
smoke twin, 3 smoke scans x one batch of 32), the expected-volume check, the token / sidecar status fingerprint, decoding.
Added to the record: the training record (path + sha256) and its checkpoint file list, so the generation is stale once
the arm is re-trained (z2img.py done-gen).
Exit codes as gen_noft.py (4 = infer.py failed: the job retries at batch 8); 2 = no complete training for this arm.

    <.venv python> gen_ft.py --work W --derived D --arm A --batch-size 32 [--smoke]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z2img as Z2  # noqa: E402


def main(argv=None, build_model=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--derived", required=True)
    ap.add_argument("--arm", required=True, choices=list(Z2.ARMS))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    tag = f"[zfix2_img.gen {a.arm}{' smoke' if a.smoke else ''}]"
    trec = Z2.train_rec(a.work, a.arm, a.smoke)
    if not Z2.done_train(a.work, a.derived, a.arm, a.smoke, quiet=False):
        print(f"{tag} no complete, current training record {trec}", flush=True)
        return 2
    tsha = Z2.sha256(trec)
    t = Z2.read_json(trec)
    Z = Z2.patch_ft(Z2.phase1(), a.derived, a.smoke)
    import gen_noft                                       # phase 1 (zfix/imaging), sees the patched zimg
    assert Path(gen_noft.__file__).resolve().parent == Z2.P1 and gen_noft.Z is Z
    print(f"{tag} FT checkpoint {Z.ckpt(a.arm)} (variant {t['variant']}, train={t['n_train']}, steps {t['global_step']})",
          flush=True)
    Z2.gen_rec(a.work, a.arm, a.smoke).unlink(missing_ok=True)
    args = ["--work", a.work, "--derived", a.derived, "--arm", a.arm, "--batch-size", str(a.batch_size)]
    rc = gen_noft.main(args + (["--smoke"] if a.smoke else []), build_model=build_model)
    rp = Z2.gen_rec(a.work, a.arm, a.smoke)
    g = Z2.read_json(rp)
    if g is None:
        return rc
    g.update(recipe="FT eval (run_arm_ofix.sh ftev): phase-1 eval twin + FT checkpoint", train_record=str(trec),
             train_record_sha256=tsha, train_variant=t["variant"], ckpt_files=t["files"])
    if rc == 0 and not (Z2.done_train(a.work, a.derived, a.arm, a.smoke) and Z2.sha256(trec) == tsha):
        g["ok"] = False
        g.setdefault("reasons", []).append("the FT checkpoint changed during generation")
        rc = 1
    tmp = rp.with_name(f".{rp.name}.tmp")
    tmp.write_text(json.dumps(g, indent=1, default=str))
    os.replace(tmp, rp)
    return rc


if __name__ == "__main__":
    sys.exit(main())
