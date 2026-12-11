"""CPU preparation of the zfix3_nv arms (jobs zfix3_nv.prep_test, zfix3_nv.prep_train). Repo .venv python (yaml).

--side test  (INHOUSE_ZFIX_TABLE = the test table orientation/zfix.tsv): phase-1 zfix/imaging/prep.py main(), unchanged,
             on the NV layout (z3nv.patch_side): W3/test/cohort.tsv (the 2,953 manifest volumes, manifest order,
             flip_z from orient.py, nifti_path), gen_order.txt (stored inhouse_test_reports.csv order restricted to the
             manifest + the 2 manifest volumes it lacks), D3/test/gen/inhouse_test_reports_zfix.csv (val CSV), token
             shards, smoke list (pick.smoke_volumes()), and the eval twins W3/test/configs/<cfg>_inhouse_eval_zfix[_smoke].yaml
             of runs/nvreason_ct_inhouse/configs/<cfg>_inhouse_eval_nvreason_ct.yaml in which ONLY val_reports_csv,
             embeddings_dir_val and weights_dir_val change (phase-1 prep asserts it); checkpoint fingerprints of the
             three NV CT-RATE checkpoints. The stored NV no-FT rows read all 2,999 rows of inhouse_test_reports.csv (48 of
             them NPZ-converted, outside the manifest); here, as for the COLIPRI zfix rows, the cohort is the 2,953.
--side train (INHOUSE_ZFIX_TABLE = train_env.TRAIN_TABLE): the NV twin of zfix2/imaging/prep.py:
             cohort.tsv = the 3,089 volumes of inhouse_train_reports.csv + inhouse_dev_reports.csv in that order (the stored NV
             train token set: tokens_train logs scans=3089), nifti_path = the train manifest's, or for the 53
             report-only volumes image_route/inhouse/emb/inhouse_nvreason_ct/nifti_extra/train/<v> (npz_extra.py's NPZ conversions,
             the stored extraction's second --nifti-dir; read only); cohort_sidecars.tsv = the 3,036 of them in the
             train manifest (stored lesion_train log: 3036 scans; no VISTA label for report-only volumes, so the stored
             anat / lesion trainings ran on train=2884); token shards; smoke volumes (pick over the sidecar cohort + the
             first report-only volume); train twins W3/train/configs/<cfg>_inhouse_nvzfix3_ft12[_bs2][_smoke].yaml of
             runs/nvreason_ct_inhouse/configs/<cfg>_inhouse_nvreason_ct[_bs2].yaml in which ONLY embeddings_dir_train/_val,
             weights_dir_train/_val, output_dir and run_name change (asserted; the smoke twins also set epochs 1, eval_steps 1
             and a smoke output dir); init checkpoint fingerprints.
Both: every NIfTI the side needs must exist (file existence only), and the sidecar cohort's NIfTIs must share one
directory (the weight builder's --ct-dir). W3/<side>/prep.json: shas of the table, sources and every file written,
nv_side (z3nv.py done-prep).

    python prep_nv.py --side test|train --work W --derived D --zfix T [--shards 1] [--no-ckpt-check] [--no-file-check]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z3nv as N  # noqa: E402

if str(N.EB) not in sys.path:
    sys.path.insert(0, str(N.EB))

CHANGED = {"embeddings_dir_train", "embeddings_dir_val", "weights_dir_train", "weights_dir_val", "output_dir", "run_name"}
BATCH_KEYS = {"per_device_batch_size", "per_device_eval_batch_size", "gradient_accumulation_steps"}
STORED_OUT = N.BR / "out_nvreason"


def _write_json(p, obj):
    import json
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, p)


def prep_test(a):
    Z = N.patch_side(N.phase1(), "test", a.work, "tokens")
    spec = importlib.util.spec_from_file_location("prep", N.P1 / "prep.py")      # phase 1, by path (P2 has a prep too)
    P = importlib.util.module_from_spec(spec)
    sys.modules["prep_p1_zfix3"] = P
    spec.loader.exec_module(P)
    assert P.Z is Z
    args = ["--work", a.work, "--derived", a.derived, "--zfix", a.zfix, "--shards", str(a.shards)]
    if a.manifest:
        args += ["--manifest", a.manifest]
    if a.test_reports:
        args += ["--test-reports", a.test_reports]
    if a.no_ckpt_check:
        args.append("--no-ckpt-check")
    rc = P.main(args)
    if rc:
        return rc
    W = N.wdir(a.work, "test")
    j = N.read_json(W / "prep.json")
    coh = N.read_tsv(W / "cohort.tsv")
    dirs = sorted({str(Path(r["nifti_path"]).parent) for r in coh})
    missing = [] if a.no_file_check else [r["VolumeName"] for r in coh if not Path(r["nifti_path"]).is_file()]
    j.update(nv_side="test", nifti_dirs=dirs, nifti_missing=missing,
             sources={str(p): N.sha256(p) for p in [Path(j["manifest"]), Path(a.test_reports or Z.TEST_REPORTS)]
                      + [N.stored_eval_config(x) for x in N.ARMS]})
    j["ok"] = len(dirs) == 1 and len(missing) <= Z.merge_allowed()
    _write_json(W / "prep.json", j)
    print(f"[zfix3_nv.prep test] NIfTI dir {dirs}, missing {len(missing)} -> {'OK' if j['ok'] else 'FAIL'}")
    return 0 if j["ok"] else 1


def vols_of(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [r["VolumeName"] for r in csv.DictReader(f)]


def train_twin(arm, variant, derived):
    import yaml
    A = N.ARMS[arm]
    src = N.stored_train_config(arm, variant)
    stored = yaml.safe_load(open(src))
    v = A["sidecar"]
    assert stored["embeddings_dir_train"] == stored["embeddings_dir_val"] == str(N.EMB / "train"), (src, "emb")
    assert stored["output_dir"] == str(STORED_OUT / f"{arm}_inhouse_ft12"), (src, stored["output_dir"])
    assert stored["run_name"] == f"nv_{arm}_inhouse_ft12" and stored["epochs"] == 12, src
    assert stored["init_from_ckpt"] == str(N.CKPT_ROOT / A["ckpt"]), (src, stored["init_from_ckpt"])
    assert stored.get("dedup_recons") is False, src
    cfg = dict(stored)
    cfg["embeddings_dir_train"] = cfg["embeddings_dir_val"] = str(N.tokens_dir(derived, "train"))
    if v:
        sub = N.SIDECAR_SUB[v]
        assert stored["weights_dir_train"] == stored["weights_dir_val"] == str(N.EMB / sub / "train"), (src, "w")
        assert stored.get("anatomical_labels_config") == f"configs/vlm_3d/anatomical_labels_{v}.yaml", src
        assert stored.get("weights_geometry") == "nvreason_ct_imageloader3d_chest", src
        cfg["weights_dir_train"] = cfg["weights_dir_val"] = str(N.sidecar_dir(derived, "train", v))
    else:
        assert "weights_dir_train" not in stored and "weights_dir_val" not in stored, src
    cfg["output_dir"] = str(N.ckpt_dir(derived, arm))
    cfg["run_name"] = f"nv_{arm}_inhouse_ft12_zfix3"
    diff = sorted(k for k in set(cfg) | set(stored) if cfg.get(k) != stored.get(k))
    assert set(diff) <= CHANGED and {"embeddings_dir_train", "output_dir", "run_name"} <= set(diff), (arm, diff)
    assert list(cfg) == list(stored), "key order kept"
    head = (f"# zfix3_nv train twin of {src}\n# changed keys only: {', '.join(diff)}; every other key equals the stored "
            f"config (asserted by prep_nv.py).\n")
    smoke = dict(cfg)
    smoke["epochs"] = 1
    if smoke.get("eval_strategy", "steps") == "steps":
        smoke["eval_steps"] = 1
    smoke["output_dir"] = str(N.ckpt_dir(derived, arm, smoke=True))
    smoke["run_name"] = cfg["run_name"] + "_smoke"
    shead = (f"# zfix3_nv SMOKE twin (train.py --max-samples {N.SMOKE_SAMPLES}): the train twin of {src} with epochs 1"
             f"{', eval_steps 1' if smoke.get('eval_steps') == 1 else ''} and a smoke output_dir / run_name.\n")
    return head + yaml.safe_dump(cfg, sort_keys=False), shead + yaml.safe_dump(smoke, sort_keys=False), diff, src, stored


def prep_train(a):
    os.environ["INHOUSE_ZFIX_TABLE"] = a.zfix
    from inhouse_rerun import orient, pick
    from inhouse_rerun.zfix2 import train_env as TE
    assert str(orient.TABLE) == str(Path(a.zfix)), (orient.TABLE, a.zfix)
    W = N.wdir(a.work, "train")
    manifest = a.manifest or str(TE.MANIFEST_TRAIN)
    train_reports, dev_reports = a.train_reports or str(TE.TRAIN_REPORTS), a.dev_reports or str(TE.DEV_REPORTS)
    extra_dir = Path(a.nifti_extra or (N.NIFTI_EXTRA / "train"))
    files = {}

    def put(p, text):
        p = Path(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, p)
        files[str(p)] = N.sha256(p)

    def tsv(rows):
        return "VolumeName\taccnr\tflip_z\tnifti_path\tsplit\tin_manifest\n" + "".join(
            "\t".join(str(x) for x in r) + "\n" for r in rows)

    with open(manifest, newline="", encoding="utf-8") as f:
        man = {r["VolumeName"]: r["nifti_path"] for r in csv.DictReader(f)}
    tr, dv = vols_of(train_reports), vols_of(dev_reports)
    assert len(tr) == len(set(tr)) and len(dv) == len(set(dv)) and not set(tr) & set(dv), "duplicate / overlapping reports"
    order = list(dict.fromkeys(tr + dv))
    split = {v: "train" for v in tr} | {v: "dev" for v in dv}
    rows = [(v, orient.accnr_of(v), int(orient.flip_z(v)), man.get(v) or str(extra_dir / v), split[v], int(v in man))
            for v in order]
    put(N.cohort_tsv(a.work, "train", "tokens"), tsv(rows))
    srows = [r for r in rows if r[5]]
    put(N.cohort_tsv(a.work, "train", "sidecars"), tsv(srows))
    report_only = [r[0] for r in rows if not r[5]]
    for i in range(a.shards):
        put(N.shard_csv(a.work, "train", i, a.shards), "VolumeName\n" + "".join(f"{v}\n" for v in order[i::a.shards]))
    pm = W / "smoke" / "pick_manifest.csv"
    put(pm, "VolumeName,nifti_path\n" + "".join(f"{r[0]},{r[3]}\n" for r in srows))
    smoke = pick.smoke_volumes(a.zfix, manifest=pm)
    if report_only:
        smoke.append(report_only[0])
    put(W / "smoke" / "volumes.txt", "\n".join(smoke) + "\n")
    diffs, stored_sha, init = {}, {}, {}
    for arm, A in N.ARMS.items():
        base = None
        for variant in N.VARIANTS:
            text, stext, diff, src, stored = train_twin(arm, variant, a.derived)
            if base is None:
                base = stored
            else:
                d = {k for k in set(stored) | set(base) if stored.get(k) != base.get(k)}
                assert d <= BATCH_KEYS and (stored["per_device_batch_size"] * stored["gradient_accumulation_steps"]
                                            == base["per_device_batch_size"] * base["gradient_accumulation_steps"]), d
            put(N.train_config(a.work, arm, variant), text)
            put(N.train_config(a.work, arm, variant, smoke=True), stext)
            stored_sha[str(src)] = N.sha256(src)
            diffs[f"{arm}/{variant}"] = diff
        c = N.CKPT_ROOT / A["ckpt"]
        if not a.no_ckpt_check:
            pj, ad = c / "projector.pt", c / "adapter"
            assert pj.is_file() and ad.is_dir(), f"init checkpoint {c} lacks projector.pt / adapter/"
            init[arm] = {"dir": str(c), "projector_sha256": N.sha256(pj),
                         "adapter": {p.name: N.sha256(p) for p in sorted(ad.iterdir()) if p.is_file()}}
    missing = [] if a.no_file_check else [r[0] for r in rows if not Path(r[3]).is_file()]
    sdirs = sorted({str(Path(r[3]).parent) for r in srows})
    sources = {str(p): N.sha256(p) for p in (manifest, train_reports, dev_reports)}
    sources.update(stored_sha)
    ok = len(sdirs) == 1 and len(missing) <= N.allowed_missing(len(rows))
    j = {"ok": ok, "nv_side": "train", "time": time.strftime("%F %T"), "zfix": a.zfix, "zfix_sha256": N.sha256(a.zfix),
         "n_tokens": len(rows), "n_flip_z1": sum(r[2] for r in rows), "n_sidecars": len(srows),
         "n_sidecars_flip_z1": sum(r[2] for r in srows), "n_train_reports": len(tr), "n_dev_reports": len(dv),
         "report_only": report_only, "nifti_extra_dir": str(extra_dir), "nifti_missing": missing,
         "sidecar_nifti_dirs": sdirs, "shards": a.shards, "smoke_volumes": smoke, "config_changed_keys": diffs,
         "init_checkpoints": init, "sources": sources, "files": files}
    _write_json(W / "prep.json", j)
    print(f"[zfix3_nv.prep train] tokens {len(rows)} (flip_z=1: {j['n_flip_z1']}; report-only {len(report_only)} from "
          f"{extra_dir}), sidecars {len(srows)} (flip_z=1: {j['n_sidecars_flip_z1']}), NIfTIs missing {len(missing)}, "
          f"{a.shards} token shards, smoke {smoke} -> {'OK' if ok else 'FAIL'}")
    for k, d in diffs.items():
        print(f"[zfix3_nv.prep train] {k}: changed {', '.join(d)}")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True, choices=N.SIDES)
    ap.add_argument("--work", required=True)
    ap.add_argument("--derived", required=True)
    ap.add_argument("--zfix", required=True)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--manifest")
    ap.add_argument("--test-reports")
    ap.add_argument("--train-reports")
    ap.add_argument("--dev-reports")
    ap.add_argument("--nifti-extra")
    ap.add_argument("--no-ckpt-check", action="store_true", help="tests only")
    ap.add_argument("--no-file-check", action="store_true", help="tests only (in-house NIfTIs unreadable)")
    a = ap.parse_args(argv)
    return prep_test(a) if a.side == "test" else prep_train(a)


if __name__ == "__main__":
    sys.exit(main())
