"""z-direction gate on the zfix COLIPRI tokens (jobs zfix_img.gate_tokens and, with --smoke, part of zfix_img.smoke_tokens).

Why a new gate: the imgfix gate (image_route/inhouse/check_align.py) compares tokens with mask sidecars that went through
the SAME NIfTI/NPZ header, so a header z error shared by both is invisible to it (canary.log: '---' AUC 0.986). This gate
compares every scan with CT-RATE (the checkpoints' training layout) using three header-free signatures:
  input   bone (>= 400 HU) z-profile of the ENCODER INPUT vs the CT-RATE template (recorded by extract_tokens.py)
  token   token z-profile (mean over x, y; 24 x 768) vs the CT-RATE token template (adversarial/token_vs_ctrate.py)
  probe   CT-RATE organ probes (image_route/inhouse/align_probe.npz): lung z-centroid above the liver's (top-200 tokens)
          and, for the x/y half of the fix, liver x-centroid right of the spleen's (RAS token grid)
Each signature is 'upright' when the scan matches CT-RATE better as is than z-flipped (probe: lungs above liver).
Calibration (2026-11-23, sandbox): held-out CT-RATE validation input 297/300, token 295/300, probe 99.0%; stored imgfix
tokens (emb/inhouse_ofix/test) flip_z=0: token 99.0% / probe 99.0% upright, flip_z=1: 0.5% / 0.0% (the shared header error),
the same flip_z=1 tokens z-flipped in memory: 99.5% / 100%.

Full gate (passes only if all hold):
  * coverage: every cohort volume has an ok token, except recorded failures <= max(1, 0.5%) = 14 (ZIMG_ALLOW_MISSING);
  * per flip_z stratum (>= 20 scans): token and probe upright shares >= 0.95 each and |share(flip_z=1) -
    share(flip_z=0)| <= 0.04 (corrected L,P,I scans must look like the L,P,S ones). Both are calibrated on REAL in-house
    tokens (stored imgfix: 99.0% / 99.0% vs 0.5% / 0.0%). The input signature is calibrated on CT-RATE only (the
    in-house encoder inputs are unreadable in the sandbox), so in the full gate it is a gross-error backstop only
    (>= 0.80 per stratum; an upside-down stratum scores ~0-5%) and its stratum gap is recorded, not gated: a FOV
    difference between the in-house scanners must not block a correct run. (It adds no detection power over the token
    signatures, which are computed from the same encoder input.)
  * laterality (probe liver right of spleen) >= 0.95 over all scans;
  * stored-token reproduction (real data): for 40 flip_z=0 scans the new tokens equal the stored imgfix tokens (median
    cosine >= 0.99; the recipe is unchanged there), and for 40 flip_z=1 scans the new tokens match the stored ones
    z-reversed better than as stored in >= 95% (the fix changed exactly z, exactly for those scans).
--smoke: the pick.smoke_volumes() tokens; passes iff all are ok with the table's flip_z and every volume is upright by
the majority of the three signatures. Writes <work>/zfix_img/{gates/tokens.json + tokens_per_volume.tsv |
smoke/smoke_tokens.json}.

    <.venv python> gate_tokens.py --work W --derived D [--smoke] [--workers 16]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zimg as Z  # noqa: E402

TOKEN_TEMPLATE = HERE / "templates" / "ctrate_token_zprofile.npy"
MIN_SHARE, MAX_GAP, MIN_STRATUM = 0.95, 0.04, 20
MIN_SHARE_INPUT = 0.80          # input signature: CT-RATE-calibrated only -> backstop threshold, gap not gated
GATED_GAP = ("token", "probe")
REPRO_N, REPRO_MIN_COS, REPRO_FLIP_MIN = 40, 0.99, 0.95
_P = {}


def _probe():
    if not _P:
        P = dict(np.load(Z.ALIGN_PROBE))
        org = list(P["organs"])
        P["_idx"] = {o: org.index(o) for o in ("left_lung", "right_lung", "liver", "spleen")}
        _P.update(P)
    return _P


def zcorr(p, t):
    p = p - p.mean(0)
    t = t - t.mean(0)
    n = np.linalg.norm(p) * np.linalg.norm(t)
    return float((p * t).sum() / n) if n > 0 else 0.0


def load_tokens(path):
    import torch
    torch.set_num_threads(1)
    d = torch.load(path, map_location="cpu", weights_only=False)
    return (d["tokens"] if isinstance(d, dict) else d).float().numpy()


def token_signature(t, tmpl):
    """t (13824, 768) -> dict(tok_r_up, tok_r_flip, probe_dz (lung - liver z), probe_dx (liver - spleen x))"""
    P = _probe()
    prof = t.reshape(24, 24, 24, -1).mean(axis=(0, 1))
    sc = ((((t - P["pca_mean"]) @ P["pca_comp"].T) - P["mu"]) / P["sd"]) @ P["coef"].T + P["intercept"]
    idx = np.arange(Z.TOKEN_SEQ)
    X, ZZ = idx // 576, idx % 24
    i = P["_idx"]
    top = {o: np.argsort(-sc[:, j])[:200] for o, j in i.items()}
    lung_z = (ZZ[top["left_lung"]].mean() + ZZ[top["right_lung"]].mean()) / 2
    return dict(tok_r_up=zcorr(prof, tmpl), tok_r_flip=zcorr(prof[::-1], tmpl),
                probe_dz=float(lung_z - ZZ[top["liver"]].mean()),
                probe_dx=float(X[top["liver"]].mean() - X[top["spleen"]].mean()))


def _one(args):
    acc, path, tmpl_path = args
    try:
        return acc, token_signature(load_tokens(path), np.load(tmpl_path)), None
    except Exception as e:  # noqa: BLE001
        return acc, None, f"{type(e).__name__}: {e}"


def _cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _corr(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _repro(args):
    acc, new_p, old_p, flip = args
    try:
        n, o = load_tokens(new_p), load_tokens(old_p)
        if not flip:
            return acc, flip, _cos(n, o), float(np.abs(n - o).max()), None
        o4 = o.reshape(24, 24, 24, -1)
        return acc, flip, _corr(n, o4[:, :, ::-1].reshape(Z.TOKEN_SEQ, -1)), _corr(n, o), None
    except Exception as e:  # noqa: BLE001
        return acc, flip, None, None, f"{type(e).__name__}: {e}"


def upright(sig, prov):
    """per-signature upright flags (None when a signature is missing)"""
    out = {"token": sig["tok_r_up"] > sig["tok_r_flip"], "probe": sig["probe_dz"] > 0}
    try:
        out["input"] = float(prov["input_r_up"]) > float(prov["input_r_flip"])
    except (KeyError, TypeError, ValueError):
        out["input"] = None
    return out


def strata_check(rows, reasons, margins):
    """rows: [(flip_z, flags dict, dx)] -> per-stratum shares and gaps (appends to reasons / margins)"""
    res = {}
    for s in (0, 1):
        R = [f for fz, f, _ in rows if fz == s]
        sh = {}
        for k in ("input", "token", "probe"):
            v = [f[k] for f in R if f[k] is not None]
            sh[k] = (sum(v) / len(v)) if v else None
            thr = MIN_SHARE_INPUT if k == "input" else MIN_SHARE
            if len(v) >= MIN_STRATUM:
                margins[f"flip_z={s} {k} upright"] = dict(value=round(sh[k], 4), threshold=thr,
                                                          margin=round(sh[k] - thr, 4), n=len(v))
                if sh[k] < thr:
                    reasons.append(f"flip_z={s}: {k} signature upright in {sh[k]:.1%} of {len(v)} scans (< {thr:.0%})")
            elif v:
                margins[f"flip_z={s} {k} upright"] = dict(value=round(sh[k], 4), n=len(v), note="stratum too small to gate")
        res[s] = dict(n=len(R), shares=sh)
    for k in ("input", "token", "probe"):
        a, b = res[0]["shares"].get(k), res[1]["shares"].get(k)
        n0 = sum(1 for fz, f, _ in rows if fz == 0 and f[k] is not None)
        n1 = sum(1 for fz, f, _ in rows if fz == 1 and f[k] is not None)
        if a is not None and b is not None and min(n0, n1) >= MIN_STRATUM:
            gap = abs(b - a)
            if k not in GATED_GAP:
                margins[f"gap {k}"] = dict(value=round(gap, 4), note="recorded, not gated (CT-RATE-calibrated only)")
                continue
            margins[f"gap {k}"] = dict(value=round(gap, 4), threshold=MAX_GAP, margin=round(MAX_GAP - gap, 4))
            if gap > MAX_GAP:
                reasons.append(f"{k} signature: flip_z=1 vs flip_z=0 upright shares differ by {gap:.1%} (> {MAX_GAP:.0%})")
    dx = [d for _, _, d in rows]
    if dx:
        lat = float(np.mean([d > 0 for d in dx]))
        margins["laterality (liver right of spleen)"] = dict(value=round(lat, 4), threshold=MIN_SHARE,
                                                             margin=round(lat - MIN_SHARE, 4), n=len(dx))
        if len(dx) >= MIN_STRATUM and lat < MIN_SHARE:
            reasons.append(f"laterality: liver right of spleen in only {lat:.1%} of scans (x/y orientation)")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--derived", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--zfix", default=os.environ.get("INHOUSE_ZFIX_TABLE"))
    ap.add_argument("--stored-tokens", default=str(Z.STORED_TOKENS))
    a = ap.parse_args(argv)
    t0 = time.time()
    table, zsha = Z.zfix_table(a.zfix), Z.sha256(a.zfix)
    rec, tdir = Z.tok_rec_dir(a.work, a.smoke), Z.tokens_dir(a.derived, a.smoke)
    vols = Z.smoke_volumes(a.work) if a.smoke else [c[0] for c in Z.cohort(a.work)]
    accs = [Z.accnr_of(v) for v in vols]
    st, fl = Z.read_status(rec), Z.read_failed(rec)
    sys.path.insert(0, str(HERE))
    from extract_tokens import latest_prov
    prov = latest_prov(rec)
    ok, left, rf = Z.items_state(accs, tdir, rec, table, zsha, Z.TOKEN_MIN_BYTES)
    reasons, margins = [], {}
    if a.smoke:
        if left:
            reasons.append(f"smoke tokens missing / stale for {left}")
    else:
        allowed = Z.merge_allowed()
        unrec = [x for x in left if x not in rf]
        margins["coverage"] = dict(value=len(ok), expected=len(accs), missing=len(left), allowed_missing=allowed)
        if unrec:
            reasons.append(f"{len(unrec)} cohort volumes have no ok token and no recorded failure, e.g. {unrec[:3]}")
        if len(left) > allowed:
            reasons.append(f"{len(left)} cohort volumes without a token (> {allowed} allowed)")
    tmpl_path = str(Z.HERE / "templates" / "ctrate_token_zprofile.npy")
    ctx = get_context("fork")
    with ctx.Pool(max(1, min(a.workers, len(ok) or 1))) as pool:
        res = pool.map(_one, [(x, str(tdir / f"{x}.pt"), tmpl_path) for x in ok], chunksize=4)
    per, rows, bad = [], [], []
    for acc, sig, err in res:
        if sig is None:
            bad.append((acc, err))
            continue
        fz = table[acc]
        f = upright(sig, prov.get(acc, {}))
        votes = [v for v in f.values() if v is not None]
        maj = sum(votes) * 2 > len(votes)
        rows.append((fz, f, sig["probe_dx"]))
        p = prov.get(acc, {})
        per.append([acc, fz, p.get("flip_z", ""), p.get("axis3_S_sign", ""), p.get("input_r_up", ""),
                    p.get("input_r_flip", ""), f"{sig['tok_r_up']:.4f}", f"{sig['tok_r_flip']:.4f}",
                    f"{sig['probe_dz']:.2f}", f"{sig['probe_dx']:.2f}", int(f["input"]) if f["input"] is not None else "",
                    int(f["token"]), int(f["probe"]), int(maj)])
    if bad:
        reasons.append(f"{len(bad)} token files unreadable: {bad[:2]}")
    cols = ["accnr", "flip_z_table", "flip_z_applied", "axis3_S_sign", "input_r_up", "input_r_flip", "token_r_up",
            "token_r_flip", "probe_lung_minus_liver_z", "probe_liver_minus_spleen_x", "input_upright", "token_upright",
            "probe_upright", "majority_upright"]
    out = {"time": time.strftime("%F %T"), "zfix": a.zfix, "zfix_sha256": zsha, "n_volumes": len(accs), "n_ok": len(ok),
           "thresholds": dict(min_share=MIN_SHARE, min_share_input=MIN_SHARE_INPUT, max_gap=MAX_GAP,
                              gated_gap=list(GATED_GAP), min_stratum=MIN_STRATUM)}
    if a.smoke:
        vol = []
        for r in per:
            d = dict(zip(cols, r))
            vol.append(d)
            if str(d["flip_z_applied"]) != str(d["flip_z_table"]):
                reasons.append(f"{d['accnr']}: flip_z applied {d['flip_z_applied']} != table {d['flip_z_table']}")
            if not d["majority_upright"]:
                reasons.append(f"{d['accnr']} (flip_z={d['flip_z_table']}): model input not upright by the majority of "
                               f"the input / token / probe signatures ({d['input_upright']}/{d['token_upright']}/"
                               f"{d['probe_upright']})")
        out["volumes"] = vol
        dest = Z.wdir(a.work) / "smoke" / "smoke_tokens.json"
    else:
        out["strata"] = strata_check(rows, reasons, margins)
        # stored-token reproduction on real data
        sd = Path(a.stored_tokens)
        if sd.is_dir():
            f0 = sorted(x for x in ok if table[x] == 0 and (sd / f"{x}.pt").is_file())[:REPRO_N]
            f1 = sorted(x for x in ok if table[x] == 1 and (sd / f"{x}.pt").is_file())[:REPRO_N]
            with ctx.Pool(max(1, min(a.workers, 16))) as pool:
                rp = pool.map(_repro, [(x, str(tdir / f"{x}.pt"), str(sd / f"{x}.pt"), False) for x in f0]
                              + [(x, str(tdir / f"{x}.pt"), str(sd / f"{x}.pt"), True) for x in f1])
            c0 = [r[2] for r in rp if not r[1] and r[2] is not None]
            c1 = [(r[2], r[3]) for r in rp if r[1] and r[2] is not None]
            rep = {"stored_dir": str(sd), "n_flip0": len(c0), "n_flip1": len(c1)}
            if c0:
                rep.update(flip0_cos_median=round(float(np.median(c0)), 6), flip0_cos_min=round(float(np.min(c0)), 6),
                           flip0_maxabs_max=round(float(max(r[3] for r in rp if not r[1] and r[3] is not None)), 4))
                margins["flip_z=0 reproduces stored imgfix tokens (median cosine)"] = dict(
                    value=rep["flip0_cos_median"], threshold=REPRO_MIN_COS, margin=round(rep["flip0_cos_median"] - REPRO_MIN_COS, 6))
                if rep["flip0_cos_median"] < REPRO_MIN_COS:
                    reasons.append(f"flip_z=0 tokens differ from the stored imgfix tokens (median cosine "
                                   f"{rep['flip0_cos_median']:.4f} < {REPRO_MIN_COS}): recipe drift beyond orientation")
            if c1:
                sh = float(np.mean([f > u for f, u in c1]))
                rep.update(flip1_share_match_reversed=round(sh, 4),
                           flip1_corr_reversed_median=round(float(np.median([f for f, _ in c1])), 4),
                           flip1_corr_as_stored_median=round(float(np.median([u for _, u in c1])), 4))
                margins["flip_z=1 new tokens match the stored ones z-reversed"] = dict(
                    value=round(sh, 4), threshold=REPRO_FLIP_MIN, margin=round(sh - REPRO_FLIP_MIN, 4))
                if sh < REPRO_FLIP_MIN:
                    reasons.append(f"flip_z=1: new tokens match the stored imgfix tokens z-reversed in only {sh:.1%}")
            out["stored_reproduction"] = rep
        else:
            out["stored_reproduction"] = {"skipped": f"{sd} not readable"}
            reasons.append(f"stored imgfix token dir {sd} not readable (reproduction check is part of the gate)")
        Z.write_tsv(Z.wdir(a.work) / "gates" / "tokens_per_volume.tsv", cols, per)
        dest = Z.gate_json(a.work, "tokens")
    out["passed"] = not reasons
    out["reasons"] = reasons
    out["margins"] = margins
    s = rec / "status"
    out["inputs"] = {str(p): Z.sha256(p) for p in sorted(s.glob("*.tsv"))} if s.is_dir() else {}
    out["seconds"] = round(time.time() - t0, 1)
    Z.write_json(dest, out)
    print(f"[zfix_img.gate_tokens{'.smoke' if a.smoke else ''}] {'PASS' if out['passed'] else 'FAIL'}: "
          + ("; ".join(reasons) if reasons else
             ", ".join(f"{k} {v.get('value')}" for k, v in margins.items())) + f"  -> {dest}", flush=True)
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
