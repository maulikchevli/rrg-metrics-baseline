"""CPU preparation of the zfix imaging arms (job zfix_img.prep). Run with the repo .venv python (yaml, numpy for orient.py).

Writes (W = <work>/zfix_img, D = <derived>/zfix_img):
  W/cohort.tsv            the 2,953 manifest volumes (VolumeName, accnr, flip_z from orient.py, nifti_path), manifest order
  W/gen_order.txt         generation order: the stored val_reports_csv order (image_route/inhouse/reports/inhouse_test_reports.csv)
                          restricted to the manifest (2,951 volumes; the 48 non-manifest rows dropped), then the 2
                          manifest volumes that file lacks, appended in manifest order
  D/gen/inhouse_test_reports_zfix.csv   the val_reports_csv of the twins: the stored rows for those 2,951 (German reference
                          text unchanged, so the restricted tree holds it) + the 2 extra volumes with a placeholder text
                          (CTRateDataset drops NaN Findings_EN; generation never reads the field: vision inputs only)
  W/shards/tok_<i>of<n>.csv   token-extraction shards (VolumeName; interleaved over gen_order like image_route/inhouse/prep.py)
  W/smoke/volumes.txt     inhouse_rerun/pick.smoke_volumes() (flip_z=1 L,P,I '-' name, flip_z=0 L,P,S, odd header code)
  W/smoke/smoke_reports.csv   the smoke volumes repeated to one full batch of 32 rows (memory probe at the real batch
                          size), placeholder text only
  W/configs/<cfg>_inhouse_eval_zfix[_smoke].yaml   twins of image_route/inhouse/configs/<cfg>_inhouse_eval_ofix.yaml in which ONLY
                          val_reports_csv, embeddings_dir_val and (anat / lesion) weights_dir_val change; every other key
                          is asserted equal to the stored config (decoding, pooling, LoRA, labels yaml, ...)
  W/prep.json             sha256 of the zfix table, manifest, stored configs, checkpoints' projector/adapter, every file
                          written (done check: zimg.py done-prep)

    python prep.py --work W --derived D --zfix T [--shards 2]
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zimg as Z  # noqa: E402

if str(Z.EB) not in sys.path:
    sys.path.insert(0, str(Z.EB))

csv.field_size_limit(10 ** 9)
CHANGED = {"val_reports_csv", "embeddings_dir_val", "weights_dir_val"}


def twin(arm, val_csv, tok_dir, w_dir):
    import yaml
    src = Z.stored_config(arm)
    stored = yaml.safe_load(open(src))
    cfg = dict(stored)
    cfg["val_reports_csv"] = str(val_csv)
    cfg["embeddings_dir_val"] = str(tok_dir)
    v = Z.ARMS[arm]["sidecar"]
    if v:
        assert "weights_dir_val" in stored and stored.get("anatomical_labels_config") == Z.SIDECAR_YAML[v], (arm, v)
        cfg["weights_dir_val"] = str(w_dir)
    else:
        assert "weights_dir_val" not in stored, arm
    diff = {k for k in set(cfg) | set(stored) if cfg.get(k) != stored.get(k)}
    assert diff <= CHANGED and "embeddings_dir_val" in diff and "val_reports_csv" in diff, (arm, diff)
    head = (f"# zfix_img no-FT eval twin of {src}\n# changed keys only: {', '.join(sorted(diff))}; every other key equals "
            f"the stored config.\n# *_train keys are unused by infer.py --split validation (no fine-tuning in phase 1).\n")
    return head + yaml.safe_dump(cfg, sort_keys=False), sorted(diff)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--derived", required=True)
    ap.add_argument("--zfix", required=True)
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--manifest", default=str(Z.MANIFEST))
    ap.add_argument("--test-reports", default=str(Z.TEST_REPORTS))
    ap.add_argument("--no-ckpt-check", action="store_true", help="tests only")
    a = ap.parse_args(argv)
    os.environ["INHOUSE_ZFIX_TABLE"] = a.zfix
    from inhouse_rerun import orient, pick
    assert str(orient.TABLE) == str(Path(a.zfix)), (orient.TABLE, a.zfix)
    W, D = Z.wdir(a.work), Z.ddir(a.derived)
    files = {}

    def put(p, text):
        p = Path(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, p)
        files[str(p)] = Z.sha256(p)

    # cohort (orient raises on a volume outside the table: nothing outside the 2,953 can slip in)
    with open(a.manifest, newline="", encoding="utf-8") as f:
        man = [(r["VolumeName"], r["nifti_path"]) for r in csv.DictReader(f)]
    assert len(man) == len({v for v, _ in man}), "duplicate manifest volumes"
    rows = [(v, orient.accnr_of(v), int(orient.flip_z(v)), p) for v, p in man]
    Z.write_tsv(W / "cohort.tsv", ["VolumeName", "accnr", "flip_z", "nifti_path"], rows)
    files[str(W / "cohort.tsv")] = Z.sha256(W / "cohort.tsv")
    mset = {v for v, _ in man}

    # generation order + val reports CSV (stored order; non-manifest rows dropped; manifest extras appended)
    with open(a.test_reports, newline="", encoding="utf-8") as f:
        rep = [(r["VolumeName"], r["Findings_EN"]) for r in csv.DictReader(f)]
    kept = [(v, t) for v, t in rep if v in mset]
    have = {v for v, _ in kept}
    extra = [v for v, _ in man if v not in have]
    dropped = [v for v, _ in rep if v not in mset]
    order = [v for v, _ in kept] + extra
    assert len(order) == len(set(order)) == len(man), (len(order), len(man))
    put(W / "gen_order.txt", "\n".join(order) + "\n")
    vc = Z.val_csv(a.derived)
    vc.parent.mkdir(parents=True, exist_ok=True)
    tmp = vc.with_name(f".{vc.name}.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["VolumeName", "Findings_EN"])
        w.writerows(kept)
        w.writerows([v, Z.PLACEHOLDER_REF] for v in extra)
    os.replace(tmp, vc)
    files[str(vc)] = Z.sha256(vc)

    # token shards
    for i in range(a.shards):
        put(Z.shard_csv(a.work, i, a.shards), "VolumeName\n" + "".join(f"{v}\n" for v in order[i::a.shards]))

    # smoke
    smoke = pick.smoke_volumes(a.zfix, manifest=Path(a.manifest))
    put(W / "smoke" / "volumes.txt", "\n".join(smoke) + "\n")
    sm = [smoke[k % len(smoke)] for k in range(Z.GEN_BATCH)]
    put(W / "smoke" / "smoke_reports.csv", "VolumeName,Findings_EN\n" + "".join(f"{v},smoke\n" for v in sm))

    # config twins
    changed = {}
    stored_sha = {}
    for arm, A in Z.ARMS.items():
        v = A["sidecar"]
        for smk in (False, True):
            text, diff = twin(arm, W / "smoke" / "smoke_reports.csv" if smk else vc, Z.tokens_dir(a.derived, smk),
                              Z.sidecar_dir(a.derived, v, smk) if v else None)
            put(Z.config_path(a.work, arm, smk), text)
            changed[arm] = diff
        stored_sha[str(Z.stored_config(arm))] = Z.sha256(Z.stored_config(arm))

    # checkpoints (unchanged CT-RATE checkpoints; fingerprints for the record)
    ck = {}
    for arm in Z.ARMS:
        c = Z.ckpt(arm)
        if a.no_ckpt_check:
            continue
        pj, ad = c / "projector.pt", c / "adapter"
        assert pj.is_file() and ad.is_dir(), f"checkpoint {c} lacks projector.pt / adapter/"
        ck[arm] = {"dir": str(c), "projector_sha256": Z.sha256(pj),
                   "adapter": {p.name: Z.sha256(p) for p in sorted(ad.iterdir()) if p.is_file()}}

    Z.write_json(W / "prep.json", {
        "ok": True, "time": time.strftime("%F %T"), "zfix": a.zfix, "zfix_sha256": Z.sha256(a.zfix),
        "manifest": a.manifest, "manifest_sha256": Z.sha256(a.manifest), "n_cohort": len(man),
        "n_flip_z1": sum(r[2] for r in rows), "n_gen_order": len(order), "n_from_stored_reports": len(kept),
        "extra_volumes_appended": extra, "n_stored_rows_dropped_not_in_manifest": len(dropped),
        "shards": a.shards, "smoke_volumes": smoke, "config_changed_keys": changed, "stored_configs": stored_sha,
        "checkpoints": ck, "files": files})
    print(f"[zfix_img.prep] cohort {len(man)} (flip_z=1: {sum(r[2] for r in rows)}), gen order {len(order)} "
          f"({len(kept)} in stored order + {len(extra)} appended: {extra}; {len(dropped)} non-manifest rows dropped), "
          f"{a.shards} token shards, smoke {smoke}")
    for arm in Z.ARMS:
        print(f"[zfix_img.prep] {arm}: {Z.config_path(a.work, arm)} (changed: {', '.join(changed[arm])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
