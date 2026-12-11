#!/usr/bin/env python3
"""FORA batch runner for CT-RATE validation (1,564 studies) and the in-house test cohort (2,953 scans).

The model code is the official inference pipeline (inference/ct/ct_inputs.py + ct_pipeline.py @ FORA_COMMIT), called
stage by stage exactly as inference/ct/infer.py does. Only the scheduling differs, so that one GPU process can run many
studies without re-loading the 31B writer for every study:

  per chunk of --chunk studies:
    A0  ct_inputs.prepare_input (official) -> raw HU NIfTI per series in the study's work dir
    A1  CADS once for every series of the chunk (official command + config["cads"]["args"] = -task all -np 4 -ns 4);
        each series' outputs are moved into its study's work/cads_out, where ct_inputs.load_cads_parts finds them
    A2  per study: orientation check + aorta HU from the CADS masks, then ct_pipeline.extract, classify,
        plan_selection, evidence (measurements off) -> logits + plan + foci
    B   per study: ct_pipeline.report (official writer + decoding); build_generator is memoised for the chunk, so the
        Gemma-4-31B writer is loaded once per chunk (their own report-generation CLI also decodes many studies per load)

Paper settings for the CT-RATE report rows (inference/README.md): --opener chest --measurements off --ban ctrate.
(The 73 studies the paper decoded with ctrate_alt are not listed anywhere; every study uses ctrate.) The in-house
cohort uses the same CT-RATE recipe unchanged (as every other in-house baseline row).

Inputs (decisions recorded 2026-11-29):
  * CT-RATE: all reconstructions of a study form one bag (paper: "all available reconstructions"), study_id =
    valid_<patient>_<study> (= the paper's per-study sampling seed, inference/tests: stable_seed("valid_508_a")), output
    row keyed by the study's eval VolumeName (lowest reconstruction, ctrate_val_1564.txt). NIfTIs are already HU.
    study_types = [0] ("CT Chest - Non-Contrast", the README example; CT-RATE is non-contrast chest CT).
  * In-house: one series per scan (manifest nifti_path), header z corrected with inhouse_rerun/orient.py + zfix.tsv
    before CADS and FORA see it, study_id = accnr. study_types = [4] ("CT Chest - IV Contrast") when the median HU in
    the CADS aorta (task 551, label 7) is > 100, else [0] (the protocol is unknown here; the aorta value is recorded).
  * Windows: CT-RATE NIfTIs and metadata carry no DICOM windows. FORA's views are the full window + every native DICOM
    window (+ lung MIP). Every series gets [[-160, 240], [-1350, 150]] = WC/WW 40/400 and -600/1500, the header pair in
    FORA's own test fixture (data-preprocessing/tests/test_geometry.py) and README example. FORA adds the lung MIP.

Outputs: <out>/parts/<tag>.csv + .raw.jsonl (common.ctrate.ReportWriter), <out>/parts/<tag>.failed.jsonl, per-study
result JSON in --results-dir. Work dirs are deleted after each study except result.json/input.json/evidence_images.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from common import cohort as cohort_mod  # noqa: E402
from common import ctrate  # noqa: E402

WINDOWS = [[-160, 240], [-1350, 150]]
CHEST_NONCONTRAST, CHEST_CONTRAST = 0, 4
AORTA_CONTRAST_HU = 100.0
OPENER, BAN, MEASUREMENTS = "chest", "ctrate", "off"
ARM = "fora"
KEEP = {"result.json", "input.json", "evidence_images", "orientation.json"}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ------------------------------------------------------------------------------------------------ units
def ctrate_units():
    units = []
    for v in ctrate.eval_volumes():
        stem = v[:-7]
        study = stem.rsplit("_", 1)[0]
        patient = study.rsplit("_", 1)[0]
        d = ctrate.VAL_ROOT / patient / study
        series = sorted(d.glob(study + "_*.nii.gz"), key=lambda p: int(p.name[:-7].rsplit("_", 1)[1]))
        if ctrate.volume_path(v) not in series:
            raise FileNotFoundError(f"{v}: eval volume not among {d}/*.nii.gz")
        units.append(dict(volume=v, sid=study, series=[str(p) for p in series]))
    return units


def inhouse_units():
    return [dict(volume=v, sid=v[:-7], series=[str(p)], zfix=True) for v, p in cohort_mod._load("inhouse").items()]


def study_json(unit, path: Path) -> Path:
    series = []
    for s in unit["series"]:
        item = dict(path=s, format="nifti", windows=WINDOWS)
        if unit.get("zfix"):
            item["zfix_volume"] = unit["volume"]          # read by the patched NIfTI loader below
        series.append(item)
    path.write_text(json.dumps(dict(study_id=unit["sid"], study_types=[CHEST_NONCONTRAST], series=series), indent=1))
    return path


# ------------------------------------------------------------------------------------------------ patches
def install_patches():
    """(1) in-house z fix inside FORA's own NIfTI reader; (2) one writer load per chunk (memoised build_generator)."""
    import ct_inputs
    import fora.reportgen.decoding.generator as gen

    orig_load = ct_inputs._load_nifti

    def load_nifti(path, item):
        s = orig_load(path, item)
        vol = item.get("zfix_volume")
        if vol is None:
            return s
        from inhouse_rerun import orient
        return ct_inputs.LoadedSeries(s.data, orient.fix_affine(s.affine, vol), s.windows, s.source,
                                      tuple(s.warnings) + (f"zfix flip_z={int(orient.flip_z(vol))}",))

    ct_inputs._load_nifti = load_nifti
    orig_build = gen.build_generator
    cache = {}

    def build_cached(checkpoint_path, llm_path, labels, device, *args, **kw):
        key = (str(checkpoint_path), str(llm_path), str(device), tuple(labels))
        if key not in cache:
            cache.clear()
            t = time.time()
            cache[key] = orig_build(checkpoint_path, llm_path, labels, device, *args, **kw)
            log(f"writer loaded in {time.time() - t:.0f}s")
        return cache[key]

    gen.build_generator = build_cached
    return cache


# ------------------------------------------------------------------------------------------------ CADS checks
def _centroid(mask, labels, affine):
    idx = np.nonzero(np.isin(mask, labels))
    if len(idx[0]) < 500:
        return None
    ijk = np.stack([i.mean() for i in idx] + [1.0])
    return (affine @ ijk)[:3]


def cads_checks(work: Path, data: dict) -> dict:
    """Per series, from CADS task 551 on the native grid (RAS world mm): right lung lobes (15-17) right of the left ones
    (13-14), upper lobes above lower lobes, liver right of spleen; median HU in the aorta (label 7)."""
    import nibabel as nib
    out = []
    for item in data["series"]:
        raw = nib.load(item["raw"])
        aff = raw.affine
        found = list((work / "cads_out").rglob("*series%03d*part_551*.nii.gz" % item["index"]))
        if len(found) != 1:
            raise RuntimeError("Missing/ambiguous CADS task 551 output for series %d" % item["index"])
        seg = nib.load(found[0])
        if seg.shape != raw.shape or not np.allclose(seg.affine, aff, rtol=0, atol=1e-3):
            raise ValueError("CADS output geometry does not match its CT")
        m = np.asarray(seg.dataobj, dtype=np.uint8)
        r, lft = _centroid(m, [15, 16, 17], aff), _centroid(m, [13, 14], aff)
        ru, rl, lu, ll = (_centroid(m, [k], aff) for k in (15, 17, 13, 14))
        liv, spl = _centroid(m, [5], aff), _centroid(m, [1], aff)
        checks = {}
        if r is not None and lft is not None:
            checks["right_lung_right"] = bool(r[0] > lft[0])
        if ru is not None and rl is not None and lu is not None and ll is not None:
            checks["upper_above_lower"] = bool(ru[2] > rl[2] and lu[2] > ll[2])
        if liv is not None and spl is not None:
            checks["liver_right_of_spleen"] = bool(liv[0] > spl[0])
        aorta = m == 7
        hu = float(np.median(np.asarray(raw.dataobj, dtype=np.float32)[aorta])) if aorta.sum() >= 500 else None
        out.append(dict(series=item["index"], checks=checks, ok=all(checks.values()) if checks else None,
                        aorta_median_hu=None if hu is None else round(hu, 1), aorta_voxels=int(aorta.sum())))
    return dict(series=out, ok=all(s["ok"] is not False for s in out) and any(s["ok"] for s in out))


# ------------------------------------------------------------------------------------------------ worker
class Runner:
    def __init__(self, a):
        import torch
        import ct_pipeline
        self.a, self.torch, self.P = a, torch, ct_pipeline
        self.config = json.loads((Path(os.environ["FORA_REPO"]) / "inference/configs/ct.json").read_text())
        self.assets = ct_pipeline.Assets(Path(os.environ["FORA_WEIGHTS"]), self.config)
        self.writer_cache = install_patches()
        self.device = torch.device(os.environ.get("FORA_DEVICE", "cuda:0"))   # cpu only for the glue tests
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        torch.set_grad_enabled(False)
        torch.set_num_threads(8)

    def peak(self):
        cuda = self.device.type == "cuda"
        return round(self.torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None

    def reset_peak(self):
        if self.device.type == "cuda":
            self.torch.cuda.reset_peak_memory_stats()

    def free_writer(self):
        self.writer_cache.clear()
        self.P.cleanup_gpu()

    # A0 + A1 -------------------------------------------------------------------------------------
    def prepare(self, unit):
        import ct_inputs
        work = self.a.work_root / unit["sid"]
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        sj = study_json(unit, self.a.work_root / "_studies" / (unit["sid"] + ".json"))
        data = ct_inputs.prepare_input(sj.resolve(), work)
        return work, data

    def cads(self, prepared, chunk_id):
        root = self.a.work_root / "_cads" / chunk_id
        if root.exists():
            shutil.rmtree(root)
        cin, cout = root / "in", root / "out"
        cin.mkdir(parents=True)
        cout.mkdir()
        for _, work, data in prepared:
            for s in data["series"]:
                (cin / ("%s__series%03d.nii.gz" % (data["study_id"], s["index"]))).symlink_to(s["raw"])
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        cmd = [os.environ["CADS_PY"], str(Path(os.environ["CADS_REPO"]) / "cads/scripts/predict_images.py"),
               "-in", str(cin), "-out", str(cout), *self.config["cads"]["args"]]
        t = time.time()
        rc = subprocess.run(cmd, env=env).returncode
        log(f"CADS chunk {chunk_id}: {sum(len(d['series']) for _, _, d in prepared)} series, rc={rc}, "
            f"{time.time() - t:.0f}s")
        for _, work, data in prepared:
            (work / "cads_out").mkdir(exist_ok=True)
            for s in data["series"]:
                name = "%s__series%03d" % (data["study_id"], s["index"])
                if (cout / name).is_dir():
                    os.replace(cout / name, work / "cads_out" / name)
        shutil.rmtree(root, ignore_errors=True)

    # A2 -------------------------------------------------------------------------------------------
    def stage_a(self, unit, work, data):
        P, assets = self.P, self.assets
        import ct_inputs
        t = time.time()
        orient = cads_checks(work, data)
        ct_inputs.save_json(work / "orientation.json", orient)
        hus = [s["aorta_median_hu"] for s in orient["series"] if s["aorta_median_hu"] is not None]
        aorta = max(hus) if hus else None
        if unit.get("zfix"):                                   # in-house: protocol from the aorta (see module doc)
            data["study_type_ids"] = [CHEST_CONTRAST if aorta is not None and aorta > AORTA_CONTRAST_HU
                                      else CHEST_NONCONTRAST]
            ct_inputs.save_json(work / "input.json", data)
        self.reset_peak()
        P.set_numerics("classifier", assets)
        config_path, mil_config = P.mil_config(assets, work)
        case = P.extract(data, work, assets, mil_config, self.device)
        logits, labels = P.classify(case, work, assets, mil_config, self.device)
        calibration = json.loads(assets.calibration.read_text())
        assert labels == calibration["labels"], "Calibration / MIL label order mismatch"
        selection, probs = P.plan_selection(assets, labels, logits)
        targets = sorted(set(selection.confident) | set(selection.possible))
        P.no_measurements(work, data["study_id"])
        P.evidence(work, config_path, assets, targets, labels, data["study_id"], self.device, with_measurements=False)
        P.cleanup_gpu()
        region_names = json.loads(assets.region_names.read_text())
        result = dict(schema_version="fora-ct-inference/1", study_id=data["study_id"], model=self.config["model"],
                      models=self.config["models"], measurements=MEASUREMENTS, study_type_ids=data["study_type_ids"],
                      warnings=data["warnings"],
                      windows=[dict(series=v["series"], **v["window"], body_tokens=v["n_tokens"]) for v in case["views"]],
                      findings=[dict(index=i, name=n, raw_logit=float(logits[i]), probability=float(probs[i]),
                                     confident=i in set(selection.confident), possible=i in set(selection.possible))
                                for i, n in enumerate(labels)],
                      plan=dict(confident=[labels[i] for i in selection.confident],
                                possible=[labels[i] for i in selection.possible]),
                      evidence=P.evidence_foci(work, labels, region_names, case["views"]),
                      orientation=orient, aorta_median_hu=aorta)
        return dict(case=case, config_path=config_path, logits=logits, labels=labels, result=result,
                    seconds_a=round(time.time() - t, 1), peak_a_gib=self.peak())

    # B ---------------------------------------------------------------------------------------------
    def stage_b(self, work, data, st):
        P, torch = self.P, self.torch
        t = time.time()
        P.set_numerics("writer", self.assets)
        self.reset_peak()
        cap, rep = 0, None
        for cap in [0] + list(self.a.oom_token_caps):
            try:
                with torch.inference_mode():
                    rep = P.report(data, st["case"], work, st["config_path"], self.assets, st["logits"], st["labels"],
                                   self.device, cap, OPENER, BAN)
                break
            except torch.OutOfMemoryError:
                log(f"{data['study_id']}: writer OOM at token_cap={cap}")
                P.cleanup_gpu()
        if rep is None:
            raise torch.OutOfMemoryError(f"writer OOM at every cap {[0] + list(self.a.oom_token_caps)}")
        if rep["optimizer_step"] != self.config["models"]["writer_dpo_step"]:
            raise RuntimeError("Writer checkpoint step differs from the configuration")
        return rep, round(time.time() - t, 1), self.peak()

    def cleanup_work(self, work):
        for p in work.iterdir():
            if p.name in KEEP:
                continue
            shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()


def run(a):
    units = ctrate_units() if a.cohort == "ctrate" else inhouse_units()
    if a.studies:
        want = set(a.studies.split(","))
        units = [u for u in units if u["volume"] in want or u["sid"] in want]
    else:
        units = ctrate.select(units, limit=a.limit, shard=a.shard)
    tag = a.tag or ctrate.part_tag(a.shard, a.limit, a.studies)
    writer = ctrate.ReportWriter(a.out_dir, ARM, tag=tag)
    failed_path = a.out_dir / "parts" / f"{tag}.failed.jsonl"
    nfail = {}
    for p in sorted((a.out_dir / "parts").glob("*.failed.jsonl")):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            nfail[r["VolumeName"]] = nfail.get(r["VolumeName"], 0) + 1
    todo = set(writer.todo([u["volume"] for u in units]))
    todo = [u for u in units if u["volume"] in todo and nfail.get(u["volume"], 0) < a.max_failures]
    log(f"{a.cohort} {tag}: {len(units)} units, {len(units) - len(todo)} done/skipped, {len(todo)} to run")
    if not todo:
        writer.close()
        return 0
    if a.claim_dir:                                   # dynamic sharing between GPU workers: atomic mkdir claims
        a.claim_dir.mkdir(parents=True, exist_ok=True)
    a.work_root.mkdir(parents=True, exist_ok=True)
    (a.work_root / "_studies").mkdir(exist_ok=True)
    a.results_dir.mkdir(parents=True, exist_ok=True)
    R = Runner(a)
    n_fail = 0

    def fail(u, stage, e):
        nonlocal n_fail
        n_fail += 1
        log(f"FAILED {u['volume']} at {stage}: {type(e).__name__}: {e}")
        with open(failed_path, "a") as f:
            f.write(json.dumps(dict(VolumeName=u["volume"], sid=u["sid"], stage=stage, error=f"{type(e).__name__}: {e}",
                                    trace=traceback.format_exc()[-4000:], time=time.strftime("%FT%T"))) + "\n")
        R.P.cleanup_gpu()

    def chunks():
        if not a.claim_dir:
            for c0 in range(0, len(todo), a.chunk):
                yield todo[c0:c0 + a.chunk]
            return
        pending = list(todo)
        while pending:
            got = []
            while pending and len(got) < a.chunk:
                u = pending.pop(0)
                try:
                    os.mkdir(a.claim_dir / u["sid"])
                    got.append(u)
                except FileExistsError:
                    pass
            if got:
                yield got

    for ci, chunk in enumerate(chunks()):
        chunk_id = f"{tag}_{ci:05d}"
        prepared, staged = [], []
        for u in chunk:
            try:
                work, data = R.prepare(u)
                prepared.append((u, work, data))
            except Exception as e:  # noqa: BLE001
                fail(u, "prepare", e)
        if prepared:
            try:
                R.cads(prepared, chunk_id)
            except Exception as e:  # noqa: BLE001
                for u, _, _ in prepared:
                    fail(u, "cads", e)
                prepared = []
        for u, work, data in prepared:
            try:
                staged.append((u, work, data, R.stage_a(u, work, data)))
            except Exception as e:  # noqa: BLE001
                fail(u, "stage_a", e)
        for u, work, data, st in staged:
            try:
                rep, sec_b, peak_b = R.stage_b(work, data, st)
                result = dict(st["result"], report=rep, seconds_a=st["seconds_a"], seconds_b=sec_b,
                              peak_a_gib=st["peak_a_gib"], peak_b_gib=peak_b)
                (a.results_dir / (u["sid"] + ".json")).write_text(json.dumps(result, ensure_ascii=False) + "\n")
                writer.write(u["volume"], rep["text"], raw=None, study_id=u["sid"], n_series=len(data["series"]),
                             study_type_ids=data["study_type_ids"], aorta_median_hu=st["result"]["aorta_median_hu"],
                             orientation_ok=st["result"]["orientation"]["ok"],
                             orientation=[s["checks"] for s in st["result"]["orientation"]["series"]],
                             n_confident=len(st["result"]["plan"]["confident"]),
                             n_possible=len(st["result"]["plan"]["possible"]),
                             visual_tokens=rep["visual_tokens"], total_visual_tokens=rep["total_visual_tokens"],
                             token_cap=rep["token_cap"], new_tokens=rep["new_tokens"], truncated=rep["truncated"],
                             seed=rep["decoding"]["seed"], seconds_a=st["seconds_a"], seconds_b=sec_b,
                             peak_a_gib=st["peak_a_gib"], peak_b_gib=peak_b, warnings=data["warnings"])
                log(f"{u['volume']} ({u['sid']}, {len(data['series'])} series): A {st['seconds_a']}s/{st['peak_a_gib']}G "
                    f"B {sec_b}s/{peak_b}G tokens {rep['new_tokens']} visual {rep['visual_tokens']}/"
                    f"{rep['total_visual_tokens']} orient_ok={st['result']['orientation']['ok']}")
            except Exception as e:  # noqa: BLE001
                fail(u, "stage_b", e)
            finally:
                if not a.keep_work:
                    R.cleanup_work(work)
        for u, work, _ in prepared:
            if not a.keep_work and work.exists():
                R.cleanup_work(work)
        R.free_writer()
    writer.close()
    log(f"{a.cohort} {tag}: finished, {n_fail} failed this run")
    return 1 if n_fail else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cohort", choices=["ctrate", "inhouse"], required=True)
    ap.add_argument("--shard", default=None, help="i/n round-robin shard")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--studies", default=None, help="comma-separated VolumeNames or study ids (overrides shard)")
    ap.add_argument("--tag", default=None, help="part-file tag (default from shard/limit)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--work-root", type=Path, required=True)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--chunk", type=int, default=12, help="studies per CADS call / writer load")
    ap.add_argument("--oom-token-caps", type=lambda s: [int(x) for x in s.split(",") if x], default=[],
                    help="writer visual-token caps to retry with after an OOM (changes that study's output; recorded)")
    ap.add_argument("--max-failures", type=int, default=2, help="skip a study after this many recorded failures")
    ap.add_argument("--claim-dir", type=Path, default=None,
                    help="share all units between workers: each study is claimed with an atomic mkdir here")
    ap.add_argument("--keep-work", action="store_true")
    a = ap.parse_args(argv)
    sys.exit(run(a))


if __name__ == "__main__":
    main()
