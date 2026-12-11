"""Per-volume anatomical plausibility of the lesion masks against the VISTA label, in WORLD coordinates (RAS, +z =
superior), plus the group summary and the gate criteria of `seg_zfix.py sanity` (job zfix_seg.sanity).

Every lesion voxel is mapped through its own file's affine into the VISTA label grid (exact for the nodule mask, which
shares the label's voxel centres; nearest label voxel for the 1.5 mm effusion grid), so the numbers do not depend on
the masks' grid conventions, and a mask written with the wrong affine shows up as anatomically misplaced. The label
(vista_labels.label_path: re-segmented on corrected input for flip_z=1) sits on the NIfTI grid with the corrected
affine and passed vista_zfix.sanity.

Per volume (sanity.tsv):
  nod_in_lung       share of nodule-mask voxels inside the VISTA lungs (28-32) dilated by ~3 mm (block grid ~3 mm)
  nod_in_lung_zflip the same with the label grid's slice axis mirrored (k -> K-1-k): the misplacement control
  ple_near_lung     share of pleural-effusion voxels within ~9 mm of the lungs;  ple_near_lung_zflip  mirrored
  ple_rel_height    world-z of the pleural-effusion centroid inside the lungs' z-extent (0 = lung base, 1 = apex)
  peri_near_heart   share of pericardial-effusion voxels within ~9 mm of the heart (115);  peri_near_heart_zflip
  liver_below_lungs organ z-plausibility of the label itself (liver centroid below the lung centroid, world z)
Calibration: `seg_zfix.py calibrate` runs the same code on public CT-RATE val masks (LUNA16 luna_nodules.nii.gz, TS
effusions, VISTA labels): calibration_ctrate.json next to this file.
"""
from __future__ import annotations

import numpy as np

LUNGS = (28, 29, 30, 31, 32)
HEART = (115,)
LIVER = (1,)
BLOCK_MM = 3.0
MIN_PLE_ML = 10.0          # a pleural effusion volume below this is TS noise for the height / near-lung statistics
MIN_PERI_ML = 5.0


def _blocks(mask, s):
    """any-pooling of a boolean mask over s = (sx, sy, sz) voxel blocks (the trailing remainder forms its own block)."""
    pads = [(0, (-mask.shape[i]) % s[i]) for i in range(3)]
    m = np.pad(mask, pads) if any(p[1] for p in pads) else mask
    n = [m.shape[i] // s[i] for i in range(3)]
    return m.reshape(n[0], s[0], n[1], s[1], n[2], s[2]).any(axis=(1, 3, 5))


def _lut(L, ids):
    t = np.zeros(256, dtype=bool)
    t[list(ids)] = True
    return t[L]


def _dilate(m, it):
    from scipy.ndimage import binary_dilation
    return binary_dilation(m, iterations=it) if it else m


def lesion_points(img, label_aff_inv):
    """nonzero voxels of a lesion image -> label-grid integer indices (N, 3)."""
    a = np.asarray(img.dataobj)
    ijk = np.argwhere(a > 0)
    if not len(ijk):
        return np.zeros((0, 3), dtype=np.int64), a
    xyz = img.affine @ np.c_[ijk, np.ones(len(ijk))].T
    return np.rint(label_aff_inv @ xyz)[:3].T.astype(np.int64), a


def _share(points, region, s, shape, flip=False):
    """share of points inside a block-grid region (points outside the label grid count as outside)."""
    if not len(points):
        return None
    p = points.copy()
    if flip:
        p[:, 2] = shape[2] - 1 - p[:, 2]
    inside = np.all((p >= 0) & (p < np.asarray(shape)), axis=1)
    q = p[inside] // np.asarray(s)
    hit = np.zeros(len(p), dtype=bool)
    hit[np.where(inside)[0]] = region[q[:, 0], q[:, 1], q[:, 2]]
    return round(float(hit.mean()), 4)


def volume_metrics(label_img, nodule_img=None, pleural_img=None, pericardial_img=None):
    from nibabel.affines import voxel_sizes
    L = np.asarray(label_img.dataobj)
    A = np.asarray(label_img.affine, dtype=np.float64)
    Ai = np.linalg.inv(A)
    zooms = voxel_sizes(A)
    s = tuple(max(1, int(round(BLOCK_MM / z))) for z in zooms)
    vml = float(np.prod(zooms)) / 1000.0
    lungs = _lut(L, LUNGS)
    heart = _lut(L, HEART)
    lb, hb = _blocks(lungs, s), _blocks(heart, s)
    lung1, lung3, heart3 = _dilate(lb, 1), _dilate(lb, 3), _dilate(hb, 3)
    r = {"lung_ml": round(float(lungs.sum()) * vml, 1), "heart_ml": round(float(heart.sum()) * vml, 1)}

    # lung z-extent and organ order from the block grids (block centres), world z
    lz = None
    li = np.argwhere(lb)
    if len(li):
        c = li * np.asarray(s) + (np.asarray(s) - 1) / 2.0
        lz = (A @ np.c_[c, np.ones(len(c))].T)[2]
    liv = _blocks(_lut(L, LIVER), s)
    vi = np.argwhere(liv)
    if len(vi) and lz is not None:
        cz = (A @ np.r_[vi.mean(0) * np.asarray(s) + (np.asarray(s) - 1) / 2.0, 1.0])[2]
        r["liver_below_lungs"] = int(cz < float(lz.mean()))
    else:
        r["liver_below_lungs"] = None
    if lz is not None:
        z0, z1 = float(np.percentile(lz, 1)), float(np.percentile(lz, 99))
        r["lung_z_lo"], r["lung_z_hi"] = round(z0, 1), round(z1, 1)

    if nodule_img is not None:
        p, a = lesion_points(nodule_img, Ai)
        r["nod_vox"] = int(len(p))
        r["nod_ml"] = round(len(p) * float(np.prod(voxel_sizes(nodule_img.affine))) / 1000.0, 3)
        r["nod_in_lung"] = _share(p, lung1, s, L.shape)
        r["nod_in_lung_zflip"] = _share(p, lung1, s, L.shape, flip=True)
        r["n_nodule_labels"] = int(len(np.unique(a[a > 0]))) if len(p) else 0
    for key, img, region in (("ple", pleural_img, lung3), ("peri", pericardial_img, heart3)):
        if img is None:
            continue
        p, a = lesion_points(img, Ai)
        ml = len(p) * float(np.prod(voxel_sizes(img.affine))) / 1000.0
        r[f"{key}_vox"], r[f"{key}_ml"] = int(len(p)), round(ml, 2)
        r[f"{key}_values_ok"] = int(a.size == 0 or (int(a.max()) <= 1 and int(a.min()) >= 0))
        name = "near_lung" if key == "ple" else "near_heart"
        r[f"{key}_{name}"] = _share(p, region, s, L.shape)
        r[f"{key}_{name}_zflip"] = _share(p, region, s, L.shape, flip=True)
        if key == "ple" and len(p) and lz is not None and r.get("lung_z_hi", 0) > r.get("lung_z_lo", 0):
            ijk = np.argwhere(a > 0)
            cz = float((img.affine @ np.r_[ijk.mean(0), 1.0])[2])
            r["ple_rel_height"] = round((cz - r["lung_z_lo"]) / (r["lung_z_hi"] - r["lung_z_lo"]), 4)
    return r


# ------------------------------------------------------------------------------------------------ summary + gate
def summarize(rows):
    """rows: per-volume metric dicts of one group -> group statistics."""
    def med(v):
        v = [x for x in v if x is not None]
        return round(float(np.median(v)), 4) if v else None

    nod = [r for r in rows if (r.get("nod_vox") or 0) > 0]
    tot = sum(r["nod_vox"] for r in nod)
    pooled = (round(sum(r["nod_vox"] * r["nod_in_lung"] for r in nod) / tot, 4) if tot else None)
    pooled_f = (round(sum(r["nod_vox"] * r["nod_in_lung_zflip"] for r in nod) / tot, 4) if tot else None)
    ple = [r for r in rows if (r.get("ple_ml") or 0) >= MIN_PLE_ML]
    peri = [r for r in rows if (r.get("peri_ml") or 0) >= MIN_PERI_ML]
    return {"n": len(rows), "n_with_nodules": len(nod), "nod_in_lung_pooled": pooled, "nod_in_lung_zflip_pooled": pooled_f,
            "nod_in_lung_median": med([r["nod_in_lung"] for r in nod]),
            "nod_per_volume_median": med([r.get("n_nodule_labels") for r in rows]),
            "n_pleural_ge_min": len(ple), "ple_share_ge_min": round(len(ple) / max(1, len(rows)), 4),
            "ple_near_lung_median": med([r.get("ple_near_lung") for r in ple]),
            "ple_near_lung_zflip_median": med([r.get("ple_near_lung_zflip") for r in ple]),
            "ple_rel_height_median": med([r.get("ple_rel_height") for r in ple]),
            "n_pericardial_ge_min": len(peri),
            "peri_near_heart_median": med([r.get("peri_near_heart") for r in peri]),
            "peri_near_heart_zflip_median": med([r.get("peri_near_heart_zflip") for r in peri]),
            "liver_below_lungs": round(float(np.mean([r["liver_below_lungs"] for r in rows
                                                       if r.get("liver_below_lungs") is not None])), 4)
            if any(r.get("liver_below_lungs") is not None for r in rows) else None}


# Gate thresholds, from calibration_ctrate.json (public CT-RATE val, n=300, same LUNA16 runner + knobs, TS Dataset315
# effusions, VISTA labels; value / z-flipped control / bootstrap 95% range of the statistic on n=500 samples):
#   nod_in_lung_pooled      0.769 / 0.463 / 0.739-0.797     -> floor 0.60 (about midway), z-flip margin 0.10
#   ple_near_lung_median    0.787 / 0.636 / 0.701-0.835     -> floor 0.60, z-flip margin 0.05 (weak discriminator)
#   ple_rel_height_median   0.221 (0 = lung base, 1 = apex) / 0.161-0.304 -> ceiling 0.45 (upside down: ~0.78)
#   peri_near_heart_median  0.844 / 0.490 / 0.730-0.883     -> floor 0.65, z-flip margin 0.15
# The flip_z=1 vs flip_z=0 gaps allow for population differences between the groups (scanner / protocol / period:
# 2,449 vs 504 scans), on top of the sampling spread; the z-flip margins are within-group and do not depend on them.
CRIT = {
    "nod_in_lung_pooled":    {"floor": 0.60, "max_gap": 0.10, "zflip_margin": 0.10, "min_n": 20, "n_key": "n_with_nodules"},
    "ple_near_lung_median":  {"floor": 0.60, "max_gap": 0.15, "zflip_margin": 0.05, "min_n": 20, "n_key": "n_pleural_ge_min"},
    "ple_rel_height_median": {"ceiling": 0.45, "max_gap": 0.20, "min_n": 20, "n_key": "n_pleural_ge_min"},
    "peri_near_heart_median": {"floor": 0.65, "max_gap": 0.15, "zflip_margin": 0.15, "min_n": 20,
                               "n_key": "n_pericardial_ge_min"},
}
ZFLIP_KEY = {"nod_in_lung_pooled": "nod_in_lung_zflip_pooled", "ple_near_lung_median": "ple_near_lung_zflip_median",
             "peri_near_heart_median": "peri_near_heart_zflip_median"}


def criteria(groups, crit=None):
    """groups: {'flip_z=0': summary, 'flip_z=1': summary} -> {name: {value, threshold, op, pass, margin}} (the
    vista_zfix.sanity record format). A criterion whose group has fewer than min_n volumes is not applied (info)."""
    crit = crit or CRIT
    out, info = {}, []

    def add(name, value, thr, op):
        ok = value is not None and (value >= thr if op == ">=" else value <= thr)
        m = None if value is None else round((value - thr) if op == ">=" else (thr - value), 4)
        out[name] = {"value": value, "threshold": thr, "op": op, "pass": bool(ok), "margin": m}
    for key, c in crit.items():
        vals = {}
        for g in ("flip_z=0", "flip_z=1"):
            sm = groups.get(g, {})
            if (sm.get(c["n_key"]) or 0) < c["min_n"]:
                info.append(f"{key} {g}: {sm.get(c['n_key'], 0)} volumes (< {c['min_n']}), not applied")
                continue
            v = sm.get(key)
            vals[g] = v
            if "floor" in c:
                add(f"{key}[{g}]>={c['floor']}", v, c["floor"], ">=")
            if "ceiling" in c:
                add(f"{key}[{g}]<={c['ceiling']}", v, c["ceiling"], "<=")
            if "zflip_margin" in c:
                f = sm.get(ZFLIP_KEY[key])
                add(f"{key}[{g}]-zflip>={c['zflip_margin']}", None if v is None or f is None else round(v - f, 4),
                    c["zflip_margin"], ">=")
        if len(vals) == 2 and None not in vals.values():
            add(f"|{key}[flip_z=1]-[flip_z=0]|<={c['max_gap']}",
                round(abs(vals["flip_z=1"] - vals["flip_z=0"]), 4), c["max_gap"], "<=")
    return out, info
