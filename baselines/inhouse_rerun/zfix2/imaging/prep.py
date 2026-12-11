"""CPU preparation of the phase-2 imaging arms (job zfix2_img.prep). Run with the repo .venv python (yaml; numpy for
orient.py), with INHOUSE_ZFIX_TABLE = the TRAIN orientation table (train_env.TRAIN_TABLE).

Cohorts (decided here, documented in README.md):
  tokens    the union of inhouse_train_reports.csv (2,936) and inhouse_dev_reports.csv (153) = 3,089 volumes, in the stored
            order (image_route/inhouse/prep.py: train rows, then dev rows). Exactly the stored emb/inhouse_ofix/train set:
            train_cohort() minus its 2 manifest-only accnrs (no report: never read by the trainer, never extracted).
  sidecars  the 3,036 of them in the train manifest. The 53 report-only volumes (52 train, 1 dev) never had a VISTA label;
            the stored builder returned "no-vista" for them, so emb/inhouse_weights_v2/train and v3/train have 3,036 files and
            the stored anat / lesion trainings ran on train=2,884 (CTRateDataset drops rows without a sidecar), global on
            2,936. Same behaviour here: no sidecar for report-only volumes.

Writes (W2 = <work>/zfix2_img):
  W2/cohort.tsv / cohort_sidecars.tsv   VolumeName, accnr, flip_z (orient.py on the train table), nifti_path (manifest;
                                        empty for report-only), split (train|dev), in_manifest
  W2/shards/tok_<i>of<n>.csv            token shards, interleaved over the stored order (as image_route/inhouse/prep.py)
  W2/smoke/volumes.txt                  pick.smoke_volumes(train table) over the sidecar cohort + the first report-only volume
  W2/configs/<cfg>_inhouse_zfix2_ft12[_bs2][_smoke].yaml
                                        twins of image_route/inhouse/configs/<cfg>_inhouse_ofix_ft12[_bs2].yaml in which ONLY
                                        embeddings_dir_train/_val, weights_dir_train/_val (anat/lesion), output_dir and
                                        run_name change (asserted); the _smoke twins also set epochs 1 (and eval_steps 1
                                        for eval_strategy steps) and a smoke output_dir
  W2/prep.json                          shas of the table, sources, stored configs, init checkpoints, files written

    python prep.py --work W --derived D --zfix T [--shards 4]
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
import z2img as Z2  # noqa: E402

if str(Z2.EB) not in sys.path:
    sys.path.insert(0, str(Z2.EB))
from inhouse_rerun.zfix2 import train_env as TE  # noqa: E402

CHANGED = {"embeddings_dir_train", "embeddings_dir_val", "weights_dir_train", "weights_dir_val", "output_dir", "run_name"}
BATCH_KEYS = {"per_device_batch_size", "per_device_eval_batch_size", "gradient_accumulation_steps"}


def vols_of(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [r["VolumeName"] for r in csv.DictReader(f)]          # VolumeName column only


def twin(arm, variant, derived, stored_dir):
    import yaml
    A = Z2.ARMS[arm]
    src = Path(stored_dir) / Z2.stored_train_config(arm, variant).name
    stored = yaml.safe_load(open(src))
    v = A["sidecar"]
    # the stored values of the keys we change: what the stored row was trained on (guards against twinning a wrong file)
    assert stored["embeddings_dir_train"] == stored["embeddings_dir_val"] == str(Z2.STORED_TRAIN_TOKENS), (src, "emb")
    assert stored["output_dir"] == str(Z2.STORED_FT_OUT / f"{arm}_inhouse_ft12"), (src, stored["output_dir"])
    assert stored["run_name"] == f"{arm}_inhouse_ft12_ofix" and stored["epochs"] == 12, src
    assert stored["init_from_ckpt"] == str(Z2.CKPT_ROOT / A["init"]), (src, stored["init_from_ckpt"])
    cfg = dict(stored)
    cfg["embeddings_dir_train"] = cfg["embeddings_dir_val"] = str(Z2.tokens_dir(derived))
    if v:
        assert stored["weights_dir_train"] == stored["weights_dir_val"] == str(Z2.STORED_TRAIN_WEIGHTS[v]), (src, "w")
        assert stored.get("anatomical_labels_config") == f"configs/vlm_3d/anatomical_labels_{v}.yaml", src
        cfg["weights_dir_train"] = cfg["weights_dir_val"] = str(Z2.sidecar_dir(derived, v))
    else:
        assert "weights_dir_train" not in stored and "weights_dir_val" not in stored, src
    cfg["output_dir"] = str(Z2.ckpt_dir(derived, arm))
    cfg["run_name"] = f"{arm}_inhouse_ft12_zfix2"
    diff = sorted(k for k in set(cfg) | set(stored) if cfg.get(k) != stored.get(k))
    assert set(diff) <= CHANGED and {"embeddings_dir_train", "output_dir", "run_name"} <= set(diff), (arm, diff)
    assert list(cfg) == list(stored), "key order kept"
    head = (f"# zfix2_img train twin of {src}\n# changed keys only: {', '.join(diff)}; every other key equals the "
            f"stored config (asserted by prep.py).\n")
    smoke = dict(cfg)
    smoke["epochs"] = 1
    if smoke.get("eval_strategy", "steps") == "steps":
        smoke["eval_steps"] = 1                                       # exercise the eval path in the smoke
    smoke["output_dir"] = str(Z2.ckpt_dir(derived, arm, smoke=True))
    smoke["run_name"] = cfg["run_name"] + "_smoke"
    shead = (f"# zfix2_img SMOKE twin (train.py --max-samples {Z2.SMOKE_SAMPLES}): the train twin of {src} with epochs 1"
             f"{', eval_steps 1' if smoke.get('eval_steps') == 1 else ''} and a smoke output_dir / run_name.\n")
    return head + yaml.safe_dump(cfg, sort_keys=False), shead + yaml.safe_dump(smoke, sort_keys=False), diff, src, stored


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--derived", required=True)
    ap.add_argument("--zfix", required=True)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--manifest", default=str(TE.MANIFEST_TRAIN))
    ap.add_argument("--train-reports", default=str(TE.TRAIN_REPORTS))
    ap.add_argument("--dev-reports", default=str(TE.DEV_REPORTS))
    ap.add_argument("--stored-configs", default=str(Z2.STORED_CONFIGS))
    ap.add_argument("--no-ckpt-check", action="store_true", help="tests only")
    a = ap.parse_args(argv)
    os.environ["INHOUSE_ZFIX_TABLE"] = a.zfix
    from inhouse_rerun import orient, pick
    assert str(orient.TABLE) == str(Path(a.zfix)), (orient.TABLE, a.zfix)
    W = Z2.wdir(a.work)
    files = {}

    def put(p, text):
        p = Path(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, p)
        files[str(p)] = Z2.sha256(p)

    def tsv(rows):
        return "VolumeName\taccnr\tflip_z\tnifti_path\tsplit\tin_manifest\n" + "".join(
            "\t".join(str(x) for x in r) + "\n" for r in rows)

    with open(a.manifest, newline="", encoding="utf-8") as f:
        man = {r["VolumeName"]: r["nifti_path"] for r in csv.DictReader(f)}
    tr, dv = vols_of(a.train_reports), vols_of(a.dev_reports)
    assert len(tr) == len(set(tr)) and len(dv) == len(set(dv)) and not set(tr) & set(dv), "duplicate / overlapping reports"
    order = list(dict.fromkeys(tr + dv))                     # image_route/inhouse/prep.py order (train, then dev)
    split = {v: "train" for v in tr} | {v: "dev" for v in dv}
    # orient raises for a volume outside the train table: nothing can slip in with the raw header
    rows = [(v, orient.accnr_of(v), int(orient.flip_z(v)), man.get(v, ""), split[v], int(v in man)) for v in order]
    put(Z2.cohort_tsv(a.work, "tokens"), tsv(rows))
    srows = [r for r in rows if r[5]]
    put(Z2.cohort_tsv(a.work, "sidecars"), tsv(srows))
    report_only = [r[0] for r in rows if not r[5]]
    manifest_only = [v for v in man if v not in split]

    for i in range(a.shards):
        put(W / "shards" / f"tok_{i}of{a.shards}.csv", "VolumeName\n" + "".join(f"{v}\n" for v in order[i::a.shards]))

    # smoke volumes: pick's rule over the sidecar cohort (flip_z=1 '-' name, flip_z=0, odd header if known) + 1 report-only
    pm = W / "smoke" / "pick_manifest.csv"
    put(pm, "VolumeName,nifti_path\n" + "".join(f"{r[0]},{r[3]}\n" for r in srows))
    smoke = pick.smoke_volumes(a.zfix, manifest=pm)
    if report_only:
        smoke.append(report_only[0])
    put(W / "smoke" / "volumes.txt", "\n".join(smoke) + "\n")

    # train config twins
    diffs, stored_sha, init = {}, {}, {}
    for arm, A in Z2.ARMS.items():
        base = None
        for variant in Z2.VARIANTS:
            text, stext, diff, src, stored = twin(arm, variant, a.derived, a.stored_configs)
            if base is None:
                base = stored
            else:   # the _bs2 twin differs from the bs8 one only in the micro-batch (same effective batch 24)
                d = {k for k in set(stored) | set(base) if stored.get(k) != base.get(k)}
                assert d <= BATCH_KEYS and (stored["per_device_batch_size"] * stored["gradient_accumulation_steps"]
                                            == base["per_device_batch_size"] * base["gradient_accumulation_steps"]), d
            put(Z2.train_config(a.work, arm, variant), text)
            put(Z2.train_config(a.work, arm, variant, smoke=True), stext)
            stored_sha[str(src)] = Z2.sha256(src)
            diffs[f"{arm}/{variant}"] = diff
        c = Z2.CKPT_ROOT / A["init"]
        if not a.no_ckpt_check:
            pj, ad = c / "projector.pt", c / "adapter"
            assert pj.is_file() and ad.is_dir(), f"init checkpoint {c} lacks projector.pt / adapter/"
            init[arm] = {"dir": str(c), "projector_sha256": Z2.sha256(pj),
                         "adapter": {p.name: Z2.sha256(p) for p in sorted(ad.iterdir()) if p.is_file()}}

    sources = {str(p): Z2.sha256(p) for p in (a.manifest, a.train_reports, a.dev_reports)}
    sources.update(stored_sha)
    j = {"ok": True, "time": time.strftime("%F %T"), "zfix": a.zfix, "zfix_sha256": Z2.sha256(a.zfix),
         "n_tokens": len(rows), "n_flip_z1": sum(r[2] for r in rows), "n_sidecars": len(srows),
         "n_sidecars_flip_z1": sum(r[2] for r in srows), "n_train_reports": len(tr), "n_dev_reports": len(dv),
         "report_only": report_only, "manifest_only_excluded": manifest_only, "shards": a.shards, "smoke_volumes": smoke,
         "config_changed_keys": diffs, "init_checkpoints": init, "sources": sources, "files": files}
    Z2_write_json(W / "prep.json", j)
    print(f"[zfix2_img.prep] tokens {len(rows)} (flip_z=1: {j['n_flip_z1']}; report-only {len(report_only)}), sidecars "
          f"{len(srows)} (flip_z=1: {j['n_sidecars_flip_z1']}), manifest-only excluded {len(manifest_only)}, "
          f"{a.shards} token shards, smoke {smoke}")
    for k, d in diffs.items():
        print(f"[zfix2_img.prep] {k}: changed {', '.join(d)}")
    return 0


def Z2_write_json(p, obj):
    import json
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, p)


if __name__ == "__main__":
    sys.exit(main())
