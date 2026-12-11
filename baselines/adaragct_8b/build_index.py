"""Per-volume feature NPZs -> the inputs inference_rag.load_validation_data / the two-stage retrieval expect, in the
authors' formats (CPU):

  <index>/visd_embeds.npz     sample_ids (VolumeName incl. .nii.gz), lung, heart, esophagus, aorta (N x 256)
  <index>/ct_clip_embeds.npz  sample_ids, ct_clip_max, ct_clip_avg (N x 512)
  <index>/val_reports.json    [{"image": VolumeName, "raw_report": ""}]   (no reference text: never needed to generate)
  <index>/img2img_top20.json  {norm_id: {organ: [{"image_id", "image_score"} x 20]}}: Stage 1 of the retrieval =
                              cosine top-20 of our organ vector against the released CT-RATE train embeddings
                              (data/embeddings/visd_boost/train_embeds.npz, 46,407 volumes), the recipe calibrate.py checks
                              against the released img2img_top20.json. A missing (zero) organ gets an empty list, so the
                              retriever finds no candidates for that organ and injects nothing.
  <stats>/coverage.json/.tsv  per-organ presence, volumes without any organ feature, extraction failures (--stats-dir,
                              default the index dir; in-house the launcher keeps the index -- embeddings + Stage-1
                              retrieval computed from in-house voxels -- under cfg["derived"] and these text stats in runs/)

Missing organs are zero-filled (the authors' own convention: 18 zero organ rows in their released val NPZ); volumes
whose organ path failed entirely keep a zero organ block plus their CT-CLIP vector, so every volume with an image gets a
report. The job fails if more than --max-no-organ (default 5%) of the volumes lack every organ feature or more than 1%
lack features altogether (a bug signal, not a property of the data).
    python build_index.py --cohort ctrate|inhouse --features DIR --out DIR [--stats-dir DIR] [--volumes-file F]
--volumes-file restricts the cohort to a list (the in-house smoke set); the coverage limits then apply to that list.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import volumes as V  # noqa: E402
import markers  # noqa: E402

ORGANS = V.ORGANS


def img2img(query_ids, query_embs, train_npz, k=20, chunk=512):
    tid = [V.stem(str(s)) for s in train_npz["sample_ids"]]
    out = {q: {} for q in query_ids}
    for o in ORGANS:
        T = np.asarray(train_npz[o], np.float32)
        tn = np.linalg.norm(T, axis=1)
        T = T / np.maximum(tn, 1e-12)[:, None]
        T[tn < 1e-6] = 0.0                                 # authors' zero rows never match
        Q = np.asarray(query_embs[o], np.float32)
        qn = np.linalg.norm(Q, axis=1)
        Qn = Q / np.maximum(qn, 1e-12)[:, None]
        for s in range(0, len(query_ids), chunk):
            S = Qn[s:s + chunk] @ T.T
            top = np.argpartition(-S, k, axis=1)[:, :k]
            for r, qi in enumerate(range(s, min(s + chunk, len(query_ids)))):
                if qn[qi] < 1e-6:
                    out[query_ids[qi]][o] = []
                    continue
                idx = top[r][np.argsort(-S[r, top[r]], kind="stable")]
                out[query_ids[qi]][o] = [{"image_id": tid[j], "image_score": float(S[r, j])} for j in idx]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=("ctrate", "inhouse"), required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bundle", default=str(V.EB / "_work/hf_adaragct"))
    ap.add_argument("--max-no-organ", type=float, default=0.05)
    ap.add_argument("--selection", default=None, help="selection.json: every feature NPZ must carry this recipe")
    ap.add_argument("--stats-dir", default=None, help="coverage.json/.tsv (text stats; default --out)")
    V.add_volumes_file(ap)
    a = ap.parse_args()
    feat, out = Path(a.features), Path(a.out)
    stats = Path(a.stats_dir or a.out)
    out.mkdir(parents=True, exist_ok=True)
    stats.mkdir(parents=True, exist_ok=True)
    markers.clear(markers.index_marker(out))       # launcher done check; rewritten only on success (end of main)
    digest = markers.sel_digest(a.selection) if a.selection else None
    vols = V.all_volumes(a.cohort)
    if a.volumes_file:
        want = V.apply_volumes_file(argparse.Namespace(volumes_file=a.volumes_file, volumes=None)).volumes.split(",")
        unknown = sorted(set(want) - set(vols))
        if unknown:
            sys.exit(f"{len(unknown)} volume(s) of {a.volumes_file} not in the {a.cohort} cohort: {unknown[:5]}")
        vols = want
    flip_of = None
    if a.cohort == "inhouse":                          # features must match the current orientation table (zfix.tsv)
        from inhouse_rerun import orient
        flip_of = (lambda v: bool(orient.flip_z(Path(str(v)).name)))
    names, emb, wmax, wavg, cov = [], {o: [] for o in ORGANS}, [], [], []
    missing, other_recipe = [], []
    for v in vols:
        p = feat / f"{V.stem(v)}.npz"
        if not p.is_file():
            missing.append(v)
            continue
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        if digest is not None:
            got = meta.get("selection_digest") or markers.sel_digest(
                {"organ": meta.get("organ_variant", {}), "wholect": meta.get("wholect_variant", {})})
            if got != digest or (flip_of is not None and meta.get("flip_z") != flip_of(v)):
                other_recipe.append(v)
                continue
        names.append(v)
        for o in ORGANS:
            emb[o].append(np.asarray(z[o], np.float32))
        wmax.append(np.asarray(z["ct_clip_max"], np.float32))
        wavg.append(np.asarray(z["ct_clip_avg"], np.float32))
        pres = [bool(x) for x in z["present"]]
        cov.append({"VolumeName": v, **{o: int(p_) for o, p_ in zip(ORGANS, pres)}, "n_organs": sum(pres),
                    "organ_error": meta.get("organ_error", ""), "flip_z": meta.get("flip_z", ""),
                    "axcodes_native": meta.get("axcodes_native", "")})
    if other_recipe:
        sys.exit(f"{len(other_recipe)} feature NPZs were made with another recipe than {a.selection} or another "
                 f"orientation decision than {'zfix.tsv' if flip_of else '-'} "
                 f"(e.g. {other_recipe[:5]}); re-run the feature jobs (they recompute stale NPZs)")
    if not names:
        sys.exit("no features found")
    E = {o: np.stack(emb[o]) for o in ORGANS}
    np.savez(out / "visd_embeds.npz", sample_ids=np.array(names), **E)
    np.savez(out / "ct_clip_embeds.npz", sample_ids=np.array(names), ct_clip_max=np.stack(wmax), ct_clip_avg=np.stack(wavg))
    (out / "val_reports.json").write_text(json.dumps([{"image": v, "raw_report": ""} for v in names]))
    train = np.load(Path(a.bundle) / "data/embeddings/visd_boost/train_embeds.npz")
    ids = [V.stem(v) for v in names]
    tmp = out / "img2img_top20.json.tmp"
    tmp.write_text(json.dumps(img2img(ids, E, train)))
    tmp.replace(out / "img2img_top20.json")
    with open(stats / "coverage.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cov[0]), delimiter="\t")
        w.writeheader()
        w.writerows(cov)
    no_org = [c["VolumeName"] for c in cov if c["n_organs"] == 0]
    summ = {"cohort": a.cohort, "index": str(out), "volumes_file": a.volumes_file,
            "n_cohort": len(vols), "n_with_features": len(names), "n_without_features": len(missing),
            "without_features": missing[:50], "per_organ_present": {o: int(sum(c[o] for c in cov)) for o in ORGANS},
            "n_all_four": sum(c["n_organs"] == 4 for c in cov), "n_no_organ_feature": len(no_org),
            "no_organ_feature": no_org[:50], "n_organ_errors": sum(bool(c["organ_error"]) for c in cov),
            "policy": "missing organ -> zero vector (authors' convention); volume kept; zero organ -> empty Stage-1 list"}
    (stats / "coverage.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k not in ("without_features", "no_organ_feature")}))
    bad = len(no_org) > a.max_no_organ * len(vols) or len(missing) > max(2, 0.01 * len(vols))
    if bad:
        print(f"FAIL: {len(no_org)} volumes without any organ feature / {len(missing)} without features "
              f"(limits {a.max_no_organ:.0%} / 1%) -- extraction or mask bug, see {stats / 'coverage.tsv'}")
        return 1
    fstamp, _ = markers.features_stamp(feat, [V.stem(v) for v in vols])
    markers.write(markers.index_marker(out), selection=digest, n_with_features=len(names), features_stamp=fstamp,
                  cohort=a.cohort, features=str(feat))
    return 0


if __name__ == "__main__":
    sys.exit(main())
