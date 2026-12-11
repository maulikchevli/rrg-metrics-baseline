"""NV-Reason-CT on the in-house test cohort with the z-orientation fix -> stem nvreason_ct_zfix (replaces nvreason_ct).

lexpert's generator scripts.nvreasonct_report_gen.main (/workspace/third_party/lexpert, unchanged) runs end to end: hydra config ->
_build_extractor (NVReasonCTExtractor, nvidia/NV-Reason-CT @ 386b93e) -> _build_dataset (MRIHospitalDataset over the NPZ cache)
-> DataLoader -> MetaTensor(affine, space=LPS) -> the author's ImageLoader3D compose (Orientationd LPS, 2 mm, pad, chest
anatomy crop, normalisation) -> batched greedy model.generate -> one JSONL line per scan.
Changes, all at runtime:
  1. lexpert.datasets._LoadMRINpz.__call__ (datasets.py:451-471) builds affine = direction @ diag(spacing) | origin from the NPZ
     (:463-465); its result goes through inhouse_rerun/orient.fix_affine(affine, id): the third column is negated when
     orientation/zfix.tsv says flip_z=1 (THE orientation change; DataLoader workers fork and inherit it).
  2. scripts.nvreasonct_report_gen._build_dataset: the parquet's 3,001 scans restricted to the 2,953-volume cohort (parquet order,
     asserted equal to the cohort manifest order, so shard i/n = cohort[i::n]; NPZ paths asserted equal to experiment_inhouse/
     volume_manifest.csv, the CT-CHAT input). Smoke: --volumes restricts further.
  3. recording only (no effect on tensors or text): provenance per scan (flip_z applied, header / used axis codes) ->
     raw/shards/zfix_prov_shard<i>_of<n>.jsonl; per-volume failures (loader / preprocessing exceptions, attributed to the scan
     the in-order DataLoader was about to deliver) -> parts/<i>of<n>.failed.tsv; a volume that failed in 2 runs gets a marker
     line {"zfix_failed": ...} in the shard JSONL, so the generator's own resume skips it; run record (recipe, code / table
     sha256, package versions, GPU peak) -> parts/<tag>.runs.jsonl.
Config (generation = the paper's CT-RATE row, dataset = the stored in-house row): --config-name nvreasonct_report_ctrate_think
++max_new_tokens=2048 (rerun_fix/run_all.sh nv(): thinking on, prompt 'write a structured chest CT report', loader 6 workers,
report_batch 4, model block) with its dataset block replaced by nvreasonct_report_inhouse's (name inhouse, parquet, npz_dir,
max_samples 0); output_dir / hydra.run.dir point into the new out dir (nothing is written into the lexpert tree).
Exit: 0 = done (or the rest are tolerated recorded failures), 1 = volumes failed, not yet tolerated (the job re-runs),
2 = infrastructure error, 3 = rows made under another zfix decision (stale; move the out dir away).

  cd /workspace/third_party/lexpert && .venv/bin/python -B <this> gen --out O (--shard i/n | --volumes=a,b) [--tag T] [--strict]
  ... <this> probe --volumes=a,b --out-json J --dump-dir D [--device cuda:0] [--ref-volume valid_1001_a_1.nii.gz]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EB = HERE.parents[2]
LX = Path(os.environ.get("ZFIX_BASE_LEXPERT", "/workspace/third_party/lexpert"))
for p in (str(EB), str(LX)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402

from inhouse_rerun import orient  # noqa: E402
from inhouse_rerun import shard_failures as SF  # noqa: E402
from inhouse_rerun.zfix.base_ctchat_nvreason import rt, tools  # noqa: E402
import lexpert.datasets as D  # noqa: E402
from scripts import nvreasonct_report_gen as G  # noqa: E402  lexpert's generator, unchanged

CFG_DIR = LX / "configs" / "report"
GEN_CONFIG = "nvreasonct_report_ctrate_think"     # the paper's CT-RATE row (2026-10-12 re-run)
GEN_OVERRIDES = ["++max_new_tokens=2048"]         # rerun_fix/run_all.sh nv()
DATA_CONFIG = "nvreasonct_report_inhouse"             # the stored in-house row's dataset block
HF_REPO = "nvidia/NV-Reason-CT"
CTRATE_DIR = Path("/workspace/data/ct_rate/validation")
REF_VOLUME = "valid_1001_a_1.nii.gz"
CODE = [Path(__file__).resolve(), Path(G.__file__).resolve(), Path(D.__file__).resolve(), Path(orient.__file__).resolve(),
        LX / "scripts" / "extract.py", LX / "lexpert" / "embeddings.py", LX / "lexpert" / "nvreason_zs.py",
        CFG_DIR / f"{GEN_CONFIG}.yaml", CFG_DIR / f"{DATA_CONFIG}.yaml", HERE / "tools.py", HERE / "rt.py"]
EXPECTED_BODY = ["EnsureTyped", "Orientationd", "Spacingd", "SpatialPadd", "AnatomySpatialCropd", "Transposed", "ToTensord"]

_CALL0 = D._LoadMRINpz.__call__
_BUILD_DATASET0 = G._build_dataset
BUILD_EXTRACTOR = G._build_extractor               # tests replace this (stub extractor with the real compose)
STATE = {"volumes": None, "out": None, "tag": None, "shard": None, "rec": None, "strict": False, "failed_now": False,
         "skip_load": frozenset()}
CUR = {}
_INSTALLED = False


# ====================================================================================================================
# 1. the orientation fix
# ====================================================================================================================
def _call_zfix(self, data):
    """lexpert.datasets._LoadMRINpz.__call__ with its affine passed through orient.fix_affine (the only change).
    A recorded failure (marker line in the shard JSONL, so G.main skips its id right after loading) is not read again: it
    gets a 2x2x2 placeholder that never reaches the model (else an unreadable file would end every run)."""
    sid = str(data.get("id"))
    if sid in STATE["skip_load"]:
        out = dict(data)
        out[self.image_key] = np.full((2, 2, 2), -1000.0, dtype=np.float32)
        out["affine"] = np.eye(4, dtype=np.float32)
        out["_space"] = "LPS"
        out["zfix_flip_z"] = int(orient.flip_z(sid))
        return out
    out = _CALL0(self, data)
    out["affine"] = orient.fix_affine(out["affine"], sid).astype(np.float32)   # float32 like datasets.py; exact
    out["zfix_flip_z"] = int(orient.flip_z(sid))
    return out


# ====================================================================================================================
# 2. cohort restriction
# ====================================================================================================================
def _build_dataset_zfix(cfg, extractor):
    ds = _BUILD_DATASET0(cfg, extractor)
    if cfg.dataset.name != "inhouse":
        raise SystemExit(f"dataset {cfg.dataset.name!r}: this runner is for the in-house (inhouse) cohort")
    want = STATE["volumes"] or tools.cohort(orient.TABLE)
    wantset = set(want)
    data = [d for d in ds.data if str(d["id"]) in wantset]
    ids = [str(d["id"]) for d in data]
    missing = [v for v in want if v not in set(ids)]
    if missing:
        raise SystemExit(f"{len(missing)} cohort volumes are not in {cfg.dataset.parquet_path}: {missing[:5]}")
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate ids in the parquet")
    if STATE["volumes"] is None and ids != want:
        raise SystemExit("parquet order (restricted to the cohort) differs from the cohort manifest order: shard "
                         "membership would not be cohort[i::n] (tools.py done checks)")
    vm = tools.volume_rows()
    bad = [i for i, d in zip(ids, data) if i in vm and Path(str(d["image"])) != Path(vm[i]["npz_path"])]
    if bad:
        raise SystemExit(f"{len(bad)} NPZ paths differ from {tools.VOLUME_MANIFEST}: {bad[:3]}")
    print(f"[nvreason_zfix] dataset restricted: {len(ds.data)} parquet scans -> {len(data)} "
          f"({'cohort' if STATE['volumes'] is None else 'listed volumes'}); "
          f"{sum(orient.flip_z(i) for i in ids)} with zfix flip_z=1 ({orient.TABLE})", flush=True)
    ds.data = data
    return ds


# ====================================================================================================================
# 3. recording (no effect on tensors or text)
# ====================================================================================================================
def _raw():
    return Path(STATE["out"]) / "raw"


def _shard_ids():
    real, _ = tools.nv_records(tools.nv_shard_file(_raw(), STATE["shard"]))
    return set(real)


def _fail(sid, e):
    if sid is None or STATE["out"] is None:
        return
    root = e
    while root.__cause__ is not None and root.__cause__ is not root:      # MONAI wraps: "applying transform ..."
        root = root.__cause__
    err = f"{type(e).__name__}: {e}" if root is e else f"{type(root).__name__}: {root} (in {type(e).__name__})"
    if tools.infra_error(f"{err} {e}"):                                 # dead worker, shm, disk: not the volume's fault
        print(f"[nvreason_zfix] infrastructure error while loading {sid} (not recorded as its failure): {err}",
              file=sys.stderr, flush=True)
        STATE["failed_now"] = False
        return
    print(f"[nvreason_zfix] volume {sid} failed: {err}", file=sys.stderr, flush=True)
    STATE["failed_now"] = not SF.transient(err)
    if STATE["strict"]:
        return
    SF.record(STATE["out"], STATE["tag"], [sid], _shard_ids(), {sid: err}, SF.env_count(tools.ALLOW_ENV))


def _id_at(dataset, pos):
    try:
        if isinstance(dataset, torch.utils.data.Subset):
            return str(dataset.dataset.data[dataset.indices[pos]]["id"])
        return str(dataset.data[pos]["id"])
    except (IndexError, AttributeError, KeyError):
        return None


class _RecordingLoader(torch.utils.data.DataLoader):
    """G.main's DataLoader (same arguments); remembers the scan being processed and attributes a loader exception to the
    scan the in-order DataLoader was about to deliver."""

    def __iter__(self):
        it = super().__iter__()
        pos = 0
        while True:
            try:
                batch = next(it)
            except StopIteration:
                return
            except Exception as e:  # noqa: BLE001
                _fail(_id_at(self.dataset, pos), e)
                raise
            CUR.clear()
            CUR.update(id=str(batch["id"][0]), flip=int(batch["zfix_flip_z"][0]))
            pos += 1
            yield batch


def _recipe(cfg):
    return {"prompt": str(cfg.get("prompt")), "max_new_tokens": int(cfg.get("max_new_tokens")),
            "enable_thinking": bool(cfg.get("enable_thinking", False)), "report_batch": int(cfg.get("report_batch", 4)),
            "loader.num_workers": int(cfg.get("loader", {}).get("num_workers", 6)),
            "model.name": str(cfg.model.name), "model.hf_repo": str(cfg.model.get("hf_repo")),
            "model.feature": str(cfg.model.get("feature")), "model.anatomy_region": str(cfg.model.get("anatomy_region")),
            "model.use_amp": bool(cfg.model.get("use_amp")), "dataset.name": str(cfg.dataset.name),
            "dataset.parquet_path": str(cfg.dataset.get("parquet_path")), "dataset.npz_dir": str(cfg.dataset.get("npz_dir")),
            "output_dir": str(cfg.output_dir), "shard": int(cfg.get("shard", 0)), "num_shards": int(cfg.get("num_shards", 1))}


def _build_extractor_zfix(cfg):
    rec = _recipe(cfg)
    if STATE["rec"] is not None:
        STATE["rec"].set(recipe=rec)
    bad = {k: (rec.get(k), w) for k, w in tools.NV_RECIPE.items() if rec.get(k) != w}
    if bad and os.environ.get("ZFIX_BASE_TEST") != "1":
        raise SystemExit(f"generation recipe differs from the paper's CT-RATE row: {bad}")
    ex = BUILD_EXTRACTOR(cfg)
    gc = getattr(ex, "gpu_compose", None)
    if gc is None:
        raise SystemExit("extractor has no gpu_compose: the in-house path would preprocess in workers, unlike the stored run")
    prov_path = tools.nv_prov_file(_raw(), STATE["shard"])
    prov_path.parent.mkdir(parents=True, exist_ok=True)
    zsha = rt.sha256(orient.TABLE)

    def rec_compose(data):
        sid = CUR.get("id")
        used = np.array(data["image"].affine.detach().cpu().numpy(), dtype=np.float64)
        try:
            out = gc(data)
        except Exception as e:  # noqa: BLE001
            _fail(sid, e)
            raise
        r = {"id": sid, "zfix_flip_z": CUR.get("flip"), "axcodes_used": rt.axcodes(used),
             "axcodes_header": rt.axcodes(orient.fix_affine(used, sid)) if sid else None,     # fix is an involution
             "model_input_shape": list(out["image"].shape), "zfix_sha256": zsha,
             "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with open(prov_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        return out

    ex.gpu_compose = rec_compose
    return ex


def install():
    global _INSTALLED
    if not _INSTALLED:
        D._LoadMRINpz.__call__ = _call_zfix
        G._build_dataset = _build_dataset_zfix
        G._build_extractor = _build_extractor_zfix
        G.DataLoader = _RecordingLoader
        _INSTALLED = True


# ====================================================================================================================
def hydra_argv(out_raw, tag, shard, extra=()):
    """Generation settings from nvreasonct_report_ctrate_think (+ ++max_new_tokens=2048), dataset block from
    nvreasonct_report_inhouse, outputs into the new out dir."""
    from omegaconf import OmegaConf
    gen = OmegaConf.load(CFG_DIR / f"{GEN_CONFIG}.yaml")
    dat = OmegaConf.load(CFG_DIR / f"{DATA_CONFIG}.yaml")
    ov = ["--config-path", str(CFG_DIR), "--config-name", GEN_CONFIG, *GEN_OVERRIDES]
    for k in gen.dataset:
        if k not in dat.dataset:
            ov.append(f"~dataset.{k}")
    for k, v in dat.dataset.items():
        ov.append(f"++dataset.{k}={v}")
    i, n = tools.parse_shard(shard)
    ov += [f"++output_dir={out_raw}", f"hydra.run.dir={out_raw}/hydra/{tag}", "hydra.job.chdir=False"]
    if n > 1:
        ov += [f"++shard={i}", f"++num_shards={n}"]
    return ov + list(extra)


def run_gen(a):
    out = Path(a.out)
    shard = a.shard or "0/1"
    tag = a.tag or tools.tag_of(shard)
    vols = tools.shard_vols(orient.TABLE, None if a.volumes else shard, a.volumes)
    STATE.update(volumes=[tools.accnr_of(v) for v in a.volumes.split(",") if v.strip()] if a.volumes else None,
                 out=str(out), tag=tag, shard=shard, strict=a.strict)
    table = tools.read_zfix(orient.TABLE)
    raw = out / "raw"
    jsonl = tools.nv_shard_file(raw, shard)
    real, marks = tools.nv_records(jsonl)
    prov = tools.nv_prov(raw)
    stale = [v for v in real if prov.get(v) and not tools.prov_ok(prov, v, table)]
    if stale:
        print(f"[nvreason_zfix] ERROR: {len(stale)} rows in {jsonl} were made under another zfix decision than "
              f"{orient.TABLE}: {stale[:5]}; move {out} away (or use a new stem)", file=sys.stderr)
        return 3
    if not a.strict:                               # recorded failures (2 runs) -> marker lines the generator's resume skips
        cohort_idx = {v: k for k, v in enumerate(tools.cohort(orient.TABLE))}
        recs = SF.read(out, tag)
        new = [v for v in vols if v not in real and v not in marks and recs.get(v, (0, ""))[0] >= SF.FAIL_ATTEMPTS]
        if new:
            jsonl.parent.mkdir(parents=True, exist_ok=True)
            with open(jsonl, "a", encoding="utf-8") as f:
                for v in new:
                    f.write(json.dumps({"idx": cohort_idx[v], "id": v, "report": "", "zfix_failed": recs[v][1],
                                        "attempts": recs[v][0]}) + "\n")
            print(f"[nvreason_zfix] {len(new)} recorded failures marked as skipped in {jsonl.name}: {new}")
        STATE["skip_load"] = frozenset(set(marks) | set(new))      # forked DataLoader workers inherit it
    rec = rt.RunRecord(out, tag, "gen", CODE, orient.TABLE)
    STATE["rec"] = rec
    install()
    sys.argv = [G.__file__] + hydra_argv(raw, tag, shard, a.hydra_override or [])
    print("[nvreason_zfix] hydra argv: " + " ".join(sys.argv[1:]), flush=True)
    from hydra.core.global_hydra import GlobalHydra
    GlobalHydra.instance().clear()
    G.main()
    real, marks = tools.nv_records(jsonl)
    done = {v for v in vols if v in real}
    if a.strict:
        rc = 0 if len(done) == len(vols) else 1
        if rc:
            print(f"[nvreason_zfix] {len(vols) - len(done)} of {len(vols)} volumes without a report", file=sys.stderr)
    else:
        left, ok = SF.record(out, tag, vols, done, {}, SF.env_count(tools.ALLOW_ENV))
        if left:
            print(f"[nvreason_zfix] {len(left)} of {len(vols)} volumes without a report ({SF.failed_path(out, tag)}): "
                  f"{'tolerated' if ok else 'NOT tolerated yet'}: {left[:10]}")
        rc = 0 if ok else 1
    rec.set(n_done=len(done), n_volumes=len(vols))
    rec.write(status=f"exit {rc}")
    return rc


# ====================================================================================================================
# probe: orientation signature of the real model input (smoke)
# ====================================================================================================================
def _processor_loader():
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(HF_REPO, trust_remote_code=True).image_processor_3d


def run_probe(a):
    """For each volume: the patched worker pipeline (MRIHospitalDataset's transforms with _LoadMRINpz) and G.main's
    main-loop wrapping (MetaTensor(affine, space=LPS) -> the author's compose, built as NVReasonCTExtractor builds it);
    corrected vs header-based input (the stored row's) compared at the oriented, 2 mm, padded stage (pure geometry: the
    gate) and at the model input (after the chest anatomy crop, whose window may move when the scan is upside down);
    content cue of the model input vs the author's input for a CT-RATE volume."""
    import lexpert.embeddings as E
    from monai.data.meta_tensor import MetaTensor
    from monai.transforms import Compose
    from monai.utils.enums import SpaceKeys
    from omegaconf import OmegaConf
    install()
    gp = rt.GpuPeak().start()
    loader = _processor_loader()
    full = list(loader.get_transforms().transforms)
    names = [type(t).__name__ for t in full[1:]]
    if names != EXPECTED_BODY:
        raise SystemExit(f"author pipeline changed: {names} != {EXPECTED_BODY}")
    compose = E._nvreason_body_compose(loader, "chest")              # = NVReasonCTExtractor.gpu_compose
    geo = Compose(full[1:5])                                         # EnsureTyped, Orientationd, Spacingd, SpatialPadd
    dat = OmegaConf.load(CFG_DIR / f"{DATA_CONFIG}.yaml").dataset
    npz_dir = Path(os.environ.get("ZFIX_BASE_NV_NPZ_DIR") or str(dat.npz_dir))
    vm = tools.volume_rows()
    vols = [tools.accnr_of(v) for v in a.volumes.split(",") if v.strip()]
    items = []
    for v in vols:
        p = npz_dir / f"{v}.npz"
        if v in vm and Path(vm[v]["npz_path"]) != p:
            raise SystemExit(f"{v}: {p} differs from the volume manifest's {vm[v]['npz_path']}")
        items.append({"id": v, "image": str(p), "label": np.zeros(1, dtype=np.float32), "patient_id": "-"})
    from monai.data import Dataset
    tf = D._build_inhouse_transforms(worker_preprocess=None, loader=D._LoadMRINpz(image_key="image"))   # patched loader
    ds = Dataset(data=items, transform=tf)                           # MRIHospitalDataset's worker pipeline
    dl = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    ref = None
    if a.ref_volume:
        parts = a.ref_volume.replace(".nii.gz", "").split("_")
        rp = CTRATE_DIR / f"{parts[0]}_{parts[1]}" / f"{parts[0]}_{parts[1]}_{parts[2]}" / a.ref_volume
        ref = loader.load_image(str(rp), normalize_mode="ct", anatomy_region="chest")[0].float().numpy()   # (S, P, L)
    dev = torch.device(a.device)
    dump = Path(a.dump_dir)
    dump.mkdir(parents=True, exist_ok=True)
    res_vols = []
    for batch in dl:                                              # G.main lines 99-110, for both affines
        sid, flip = str(batch["id"][0]), int(batch["zfix_flip_z"][0])
        image = batch["image"][0]
        aff_fix = batch["affine"][0].float()
        aff_hdr = torch.from_numpy(orient.fix_affine(aff_fix.numpy(), sid).astype(np.float32))       # involution
        sk = batch.get("_space")
        space = sk[0] if isinstance(sk, list) else sk

        def run(tfm, aff):
            mt = MetaTensor(image.float().to(dev), affine=aff.to(dev), meta={"space": SpaceKeys(space)})
            o = tfm({"image": mt})
            x = o["image"]
            return (x.as_tensor() if hasattr(x, "as_tensor") else x)[0].float().cpu().numpy()

        g_fix, g_raw = run(geo, aff_fix), run(geo, aff_hdr)            # (L, P, S) after Orientationd('LPS')
        m_fix, m_raw = run(compose, aff_fix), run(compose, aff_hdr)    # (S, P, L) model input (Transposed 0,3,2,1)
        sig = rt.mirror_signature(g_fix, g_raw, flip, s_axis=2)
        msig = rt.mirror_signature(m_fix, m_raw, flip, s_axis=0)
        sig.update({f"model_{k}": v for k, v in msig.items()})
        sig.update(rt.content_signature(m_fix, ref, s_axis=0))
        sig.update(accnr=sid, zfix_flip_z=flip, axcodes_header=rt.axcodes(aff_hdr.numpy()),
                   axcodes_used=rt.axcodes(aff_fix.numpy()), model_input_shape=list(m_fix.shape),
                   model_input_layout="SPL", geometry_stage="EnsureTyped+Orientationd(LPS)+Spacingd(2mm)+SpatialPadd")
        np.savez_compressed(dump / f"{sid}_profiles.npz", s_fix=rt.s_profile(m_fix, 0), s_raw=rt.s_profile(m_raw, 0),
                            s_ref=rt.s_profile(ref, 0) if ref is not None else np.zeros(0))
        panels, titles = [m_fix, m_raw], [f"{sid} corrected (flip_z={flip})", "header-based (stored row)"]
        if ref is not None:
            panels.append(ref)
            titles.append(f"CT-RATE {a.ref_volume} (author loader)")
        rt.save_png(dump / f"{sid}_coronal.png", panels, 0, titles)
        print(f"[probe] {sid}: flip_z={flip} header {sig['axcodes_header']} -> used {sig['axcodes_used']}; geometry: "
              f"{sig['mirror_note']}; model input: {msig.get('mirror_note')}; content {sig.get('content_note')} "
              f"(r up {sig.get('content_r_upright')}, r flipped {sig.get('content_r_flipped')})", flush=True)
        res_vols.append(sig)
    res = {"arm": "nvreason_ct_zfix", "zfix_table": str(orient.TABLE), "zfix_sha256": rt.sha256(orient.TABLE),
           "reference": a.ref_volume, "volumes": res_vols, "all_mirror_ok": all(s["mirror_ok"] for s in res_vols),
           "gpu_peak": gp.stop(), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    tools.write_json(a.out_json, res)
    print(f"[probe] {len(res_vols)} volumes, geometric mirror relation {'OK' if res['all_mirror_ok'] else 'FAILED'} "
          f"-> {a.out_json}")
    return 0 if res["all_mirror_ok"] else 1


# ====================================================================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(prog="nvreason_zfix.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--out", required=True, help="text out dir (runs/external_baselines/inhouse/nvreason_ct_zfix or a smoke dir)")
    g.add_argument("--shard", help="i/n")
    g.add_argument("--volumes", help="comma list (smoke); pass as --volumes=a,b")
    g.add_argument("--tag")
    g.add_argument("--strict", action="store_true", help="smoke: every volume must succeed, no failure records")
    g.add_argument("--hydra-override", action="append", help="extra hydra override (tests only)")
    p = sub.add_parser("probe")
    p.add_argument("--volumes", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--dump-dir", required=True)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--ref-volume", default=REF_VOLUME)
    a = ap.parse_args(argv)
    if a.cmd == "probe":
        return run_probe(a)
    if bool(a.shard) == bool(a.volumes):
        ap.error("exactly one of --shard / --volumes")
    # hydra turns any exception inside G.main into sys.exit(1): a volume failure recorded in this run -> 1 (the job
    # re-runs, a second failure becomes a recorded failure), anything else (model load, CUDA, recipe / dataset check) -> 2
    rc = None
    try:
        rc = run_gen(a)
        return rc
    except SystemExit as e:
        if e.code in (0, None):
            raise
        if e.code == 3:
            rc = 3
            return rc
        if not isinstance(e.code, int):
            print(f"[nvreason_zfix] ERROR: {e.code}", file=sys.stderr)
        rc = 1 if STATE["failed_now"] else 2
        return rc
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"[nvreason_zfix] error: {type(e).__name__}: {e}", file=sys.stderr)
        rc = 1 if STATE["failed_now"] else 2
        return rc
    finally:
        if STATE["rec"] is not None:
            STATE["rec"].write(status=f"exit {rc}")


if __name__ == "__main__":
    sys.exit(main())
