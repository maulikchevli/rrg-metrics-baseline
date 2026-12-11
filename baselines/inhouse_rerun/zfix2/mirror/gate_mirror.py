"""Gate on the zfix2_mirror COLIPRI tokens (jobs zfix2_mirror.gate_tokens and, with --smoke, part of
zfix2_mirror.smoke_tokens): proves the tokens are the x+y mirror of the aligned phase-1 tokens, z still corrected.

Reuses the phase-1 z gate code (zfix/imaging/gate_tokens.py: token_signature, upright, strata_check, _repro) on the
patched zimg layout, and adds what the mirror must show. Full gate (passes only if all hold):
  * coverage: every cohort volume has an ok mirror token, except recorded failures <= max(1, 0.5%) = 14
    (ZMIRROR_ALLOW_MISSING); the table / flip_z provenance rules of phase 1;
  * z still corrected (phase-1 thresholds): per flip_z stratum token and probe signatures upright >= 95%, stratum gap
    <= 4 points, input signature >= 80% (an x/y mirror leaves every z signature unchanged);
  * laterality INVERTED: the CT-RATE organ probe puts the liver LEFT of the spleen (x-centroid on the token grid) in
    >= 95% of scans (phase-1 rule on -dx; the aligned tokens: right of the spleen in 99.05%);
  * pairing with the aligned phase-1 tokens (<derived>/zfix_img/tokens/test): for 40 scans per flip_z stratum, the
    best of the 8 axis flips of the aligned token grid (24 x 24 x 24, axes x, y, z) against the mirror tokens is 'xy-'
    (x and y flipped, z not) in >= 95% of the scans of each stratum and overall. Real-data analog (phase-1 README):
    pre-imgfix vs imgfix tokens matched x+y-flipped in 30/30, median r 0.918 flipped vs 0.699 as stored;
  * the ORIGINAL bug reproduced (stored pre-imgfix tokens image_route/inhouse/emb/inhouse/test: NPZ LPS affine read as RAS, raw z):
    40 flip_z=0 scans equal them (median cosine >= 0.99: same affine there) and 40 flip_z=1 scans match them
    z-reversed better than as stored in >= 95% (phase-1 _repro rule). So "tokens vs masks" disagree exactly as in the
    original bug, minus its z error. ZMIRROR_ORIG_REPRO=record (env) keeps this check in the record (warnings) without
    gating on it, for the case that the stored emb/inhouse tokens came from a drifted environment (the pairing still gates).
--smoke: the pick.smoke_volumes() tokens; passes iff all are ok with the table's flip_z, every volume is upright by
the majority of the three z signatures (phase 1), its best flip against the aligned token is 'xy-', and (where the
stored original token exists) it reproduces the original-bug token (flip_z=0: cosine >= 0.99; flip_z=1: matches it
z-reversed better than as stored). Per-volume probe laterality is recorded, not gated (probe noise; gated over the
cohort). Writes W_m/{gates/tokens.json + tokens_per_volume.tsv | smoke/smoke_tokens.json}; "inputs" = the mirror AND
the aligned token status files (zm.py done-gate / done-smoke).

    <.venv python> gate_mirror.py --work W --derived D [--smoke] [--workers 16] [--zfix T]
                                  [--aligned-tokens DIR] [--stored-orig-tokens DIR]
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zm  # noqa: E402

Z = zm.patch_mirror(zm.phase1())
import gate_tokens as G  # noqa: E402  (phase 1, sees the patched zimg)
from extract_tokens import latest_prov  # noqa: E402

assert G.Z is Z
PAIR_N, PAIR_MIN = 40, 0.95
WANT = "xy-"
FLIPS = ["".join("xyz"[i] if f[i] else "-" for i in range(3)) for f in itertools.product([0, 1], repeat=3)]
LAT_OLD, LAT_NEW = "laterality (liver right of spleen)", "mirrored laterality (liver LEFT of spleen)"


def flip_scores(new, ali):
    """corr(new, flip(aligned)) for the 8 flips of the (24, 24, 24, 768) token grid -> {name: r}"""
    n = new.reshape(24, 24, 24, -1).astype(np.float64)
    n = n - n.mean()
    nn = np.linalg.norm(n)
    a4 = ali.reshape(24, 24, 24, -1).astype(np.float64)
    a4 = a4 - a4.mean()
    na = np.linalg.norm(a4)
    out = {}
    for name in FLIPS:
        ax = tuple(i for i, c in enumerate(name) if c != "-")
        x = np.flip(a4, ax) if ax else a4
        out[name] = float((n * x).sum() / (nn * na))
    return out


def _pair(args):
    acc, new_p, ali_p = args
    try:
        s = flip_scores(G.load_tokens(new_p), G.load_tokens(ali_p))
        return acc, s, None
    except Exception as e:  # noqa: BLE001
        return acc, None, f"{type(e).__name__}: {e}"


def _sig(args):
    acc, path, tmpl_path = args
    try:
        return acc, G.token_signature(G.load_tokens(path), np.load(tmpl_path)), None
    except Exception as e:  # noqa: BLE001
        return acc, None, f"{type(e).__name__}: {e}"


def pick(accs, table, k):
    """first k accnrs of each flip_z stratum in sorted order (phase-1 reproduction rule)"""
    return [x for s in (0, 1) for x in sorted(a for a in accs if table[a] == s)[:k]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--derived", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--zfix", default=os.environ.get("INHOUSE_ZFIX_TABLE"))
    ap.add_argument("--aligned-tokens", default=None, help="default <derived>/zfix_img/tokens/test")
    ap.add_argument("--stored-orig-tokens", default=str(zm.STORED_ORIG_TOKENS))
    a = ap.parse_args(argv)
    t0 = time.time()
    table, zsha = Z.zfix_table(a.zfix), Z.sha256(a.zfix)
    rec, tdir = Z.tok_rec_dir(a.work, a.smoke), Z.tokens_dir(a.derived, a.smoke)
    adir = Path(a.aligned_tokens) if a.aligned_tokens else zm.p1_tokens_dir(a.derived)
    arec = zm.p1_tok_rec_dir(a.work)
    vols = Z.smoke_volumes(a.work) if a.smoke else [c[0] for c in Z.cohort(a.work)]
    accs = [Z.accnr_of(v) for v in vols]
    prov = latest_prov(rec)
    ok, left, rf = Z.items_state(accs, tdir, rec, table, zsha, Z.TOKEN_MIN_BYTES)
    aok, _, _ = Z.items_state(accs, adir, arec, table, zsha, Z.TOKEN_MIN_BYTES)
    aok = set(aok)
    reasons, margins = [], {}
    if not zm.mode_ok(a.work, a.smoke):
        reasons.append(f"{zm.mode_file(a.work, a.smoke)} missing or not the mirror mode (tokens not made by p1m.py)")
    if a.smoke:
        if left:
            reasons.append(f"smoke tokens missing / stale for {left}")
    else:
        allowed = Z.merge_allowed()
        unrec = [x for x in left if x not in rf]
        margins["coverage"] = dict(value=len(ok), expected=len(accs), missing=len(left), allowed_missing=allowed)
        if unrec:
            reasons.append(f"{len(unrec)} cohort volumes have no ok mirror token and no recorded failure, e.g. {unrec[:3]}")
        if len(left) > allowed:
            reasons.append(f"{len(left)} cohort volumes without a mirror token (> {allowed} allowed)")
    tmpl = str(Z.HERE / "templates" / "ctrate_token_zprofile.npy")
    ctx = get_context("fork")
    pair_set = [x for x in ok if x in aok] if a.smoke else pick([x for x in ok if x in aok], table, PAIR_N)
    sd = Path(a.stored_orig_tokens)
    sd_ok = sd.is_dir()
    orig_set = []
    if sd_ok:
        have = [x for x in ok if (sd / f"{x}.pt").is_file()]
        orig_set = have if a.smoke else pick(have, table, PAIR_N)
    with ctx.Pool(max(1, min(a.workers, len(ok) or 1))) as pool:
        sig = pool.map(_sig, [(x, str(tdir / f"{x}.pt"), tmpl) for x in ok], chunksize=4)
        asig = pool.map(_sig, [(x, str(adir / f"{x}.pt"), tmpl) for x in pair_set]) if a.smoke else []
        pairs = pool.map(_pair, [(x, str(tdir / f"{x}.pt"), str(adir / f"{x}.pt")) for x in pair_set])
        rp = pool.map(G._repro, [(x, str(tdir / f"{x}.pt"), str(sd / f"{x}.pt"), bool(table[x])) for x in orig_set])
    adx = {acc: s["probe_dx"] for acc, s, e in asig if s is not None}
    per, rows, bad = [], [], []
    pmap = {acc: s for acc, s, e in pairs if s is not None}
    bad += [(acc, e) for acc, s, e in pairs if s is None]
    for acc, s, err in sig:
        if s is None:
            bad.append((acc, err))
            continue
        fz = table[acc]
        f = G.upright(s, prov.get(acc, {}))
        votes = [v for v in f.values() if v is not None]
        maj = sum(votes) * 2 > len(votes)
        rows.append((fz, f, -s["probe_dx"]))            # phase-1 laterality rule on -dx = liver LEFT of spleen
        p = prov.get(acc, {})
        best = max(pmap[acc], key=pmap[acc].get) if acc in pmap else ""
        per.append(dict(accnr=acc, flip_z_table=fz, flip_z_applied=p.get("flip_z", ""),
                        axis3_S_sign=p.get("axis3_S_sign", ""), input_r_up=p.get("input_r_up", ""),
                        input_r_flip=p.get("input_r_flip", ""), token_r_up=f"{s['tok_r_up']:.4f}",
                        token_r_flip=f"{s['tok_r_flip']:.4f}", probe_lung_minus_liver_z=f"{s['probe_dz']:.2f}",
                        probe_liver_minus_spleen_x=f"{s['probe_dx']:.2f}",
                        aligned_probe_liver_minus_spleen_x=(f"{adx[acc]:.2f}" if acc in adx else ""),
                        input_upright=int(f["input"]) if f["input"] is not None else "", token_upright=int(f["token"]),
                        probe_upright=int(f["probe"]), majority_upright=int(maj), best_flip_vs_aligned=best,
                        r_xy=(f"{pmap[acc]['xy-']:.4f}" if acc in pmap else ""),
                        r_none=(f"{pmap[acc]['---']:.4f}" if acc in pmap else "")))
    if bad:
        reasons.append(f"{len(bad)} token files unreadable: {bad[:2]}")
    # pairing with the aligned tokens
    pr = {"aligned_dir": str(adir), "n": len(pmap)}
    for s in (0, 1, "all"):
        xs = [x for x in pmap if s == "all" or table[x] == s]
        if not xs:
            continue
        lab = "all" if s == "all" else f"flip_z={s}"
        sh = float(np.mean([max(pmap[x], key=pmap[x].get) == WANT for x in xs]))
        pr[lab] = dict(n=len(xs), share_best_xy=round(sh, 4),
                       r_xy_median=round(float(np.median([pmap[x][WANT] for x in xs])), 4),
                       r_unflipped_median=round(float(np.median([pmap[x]["---"] for x in xs])), 4),
                       best_counts={k: sum(max(pmap[x], key=pmap[x].get) == k for x in xs) for k in FLIPS})
        if not a.smoke:
            margins[f"pairing {lab}: best flip of the aligned tokens == '{WANT}'"] = dict(
                value=round(sh, 4), threshold=PAIR_MIN, margin=round(sh - PAIR_MIN, 4), n=len(xs))
        if sh < PAIR_MIN:
            reasons.append(f"pairing ({lab}): best flip of the aligned tokens is '{WANT}' in only {sh:.1%} of {len(xs)} "
                           f"scans (counts {pr[lab]['best_counts']})")
    if not pmap:
        reasons.append("pairing: no scan has both a mirror and an aligned (phase-1) token")
    # original-bug reproduction (stored pre-imgfix tokens)
    n_before = len(reasons)
    rep = {"stored_dir": str(sd)}
    if not sd_ok:
        rep["skipped"] = f"{sd} not readable"
        reasons.append(f"stored original-bug token dir {sd} not readable (reproduction check is part of the gate)")
    else:
        c0 = [(r[0], r[2], r[3]) for r in rp if not r[1] and r[2] is not None]
        c1 = [(r[0], r[2], r[3]) for r in rp if r[1] and r[2] is not None]
        bad_rp = [(r[0], r[4]) for r in rp if r[2] is None]
        rep.update(n_flip0=len(c0), n_flip1=len(c1), unreadable=bad_rp[:3])
        if bad_rp:
            reasons.append(f"{len(bad_rp)} stored original tokens unreadable: {bad_rp[:2]}")
        if c0:
            med = float(np.median([c for _, c, _ in c0]))
            rep.update(flip0_cos_median=round(med, 6), flip0_cos_min=round(float(min(c for _, c, _ in c0)), 6),
                       flip0_maxabs_max=round(float(max(m for _, _, m in c0)), 4))
            margins["flip_z=0 reproduces the original-bug tokens emb/inhouse (median cosine)"] = dict(
                value=round(med, 6), threshold=G.REPRO_MIN_COS, margin=round(med - G.REPRO_MIN_COS, 6))
            low = [x for x, c, _ in c0 if c < G.REPRO_MIN_COS]
            if (med < G.REPRO_MIN_COS) or (a.smoke and low):
                reasons.append(f"flip_z=0: mirror tokens differ from the original-bug tokens (median cosine {med:.4f}"
                               f"{', below threshold: ' + str(low) if low else ''})")
        if c1:
            sh = float(np.mean([f > u for _, f, u in c1]))
            rep.update(flip1_share_match_reversed=round(sh, 4),
                       flip1_corr_reversed_median=round(float(np.median([f for _, f, _ in c1])), 4),
                       flip1_corr_as_stored_median=round(float(np.median([u for _, _, u in c1])), 4))
            margins["flip_z=1 mirror tokens match the original-bug tokens z-reversed"] = dict(
                value=round(sh, 4), threshold=G.REPRO_FLIP_MIN, margin=round(sh - G.REPRO_FLIP_MIN, 4))
            if sh < G.REPRO_FLIP_MIN:
                reasons.append(f"flip_z=1: mirror tokens match the original-bug tokens z-reversed in only {sh:.1%}")
        if not (c0 or c1) and not a.smoke:
            reasons.append("original-bug reproduction: no scan with a stored original token")
    warnings = []
    if os.environ.get("ZMIRROR_ORIG_REPRO") == "record":
        warnings, reasons[n_before:] = reasons[n_before:], []
        rep["gated"] = False
    out = {"time": time.strftime("%F %T"), "zfix": a.zfix, "zfix_sha256": zsha, "n_volumes": len(accs), "n_ok": len(ok),
           "token_mode": zm.TOKEN_MODE, "pairing_vs_aligned": pr, "original_bug_reproduction": rep,
           "thresholds": dict(min_share=G.MIN_SHARE, min_share_input=G.MIN_SHARE_INPUT, max_gap=G.MAX_GAP,
                              pair_min=PAIR_MIN, pair_n_per_stratum=PAIR_N, repro_min_cos=G.REPRO_MIN_COS,
                              repro_flip_min=G.REPRO_FLIP_MIN)}
    if a.smoke:
        for d in per:
            if str(d["flip_z_applied"]) != str(d["flip_z_table"]):
                reasons.append(f"{d['accnr']}: flip_z applied {d['flip_z_applied']} != table {d['flip_z_table']}")
            if not d["majority_upright"]:
                reasons.append(f"{d['accnr']} (flip_z={d['flip_z_table']}): model input not upright by the majority of "
                               f"the z signatures ({d['input_upright']}/{d['token_upright']}/{d['probe_upright']})")
            if d["best_flip_vs_aligned"] != WANT:
                reasons.append(f"{d['accnr']}: best flip vs the aligned token is '{d['best_flip_vs_aligned'] or 'n/a'}', "
                               f"not '{WANT}'")
        out["volumes"] = per
        dest = zm.smoke_json(a.work)
    else:
        out["strata"] = G.strata_check(rows, reasons, margins)
        if LAT_OLD in margins:
            margins[LAT_NEW] = margins.pop(LAT_OLD)
        reasons[:] = [r.replace("laterality: liver right of spleen", "mirrored laterality: liver LEFT of spleen")
                      .replace("(x/y orientation)", "(expected for x+y mirrored tokens)") for r in reasons]
        cols = list(per[0]) if per else ["accnr"]
        Z.write_tsv(zm.wdir(a.work) / "gates" / "tokens_per_volume.tsv", cols, [[d[c] for c in cols] for d in per])
        dest = zm.gate_json(a.work)
    out["passed"] = not reasons
    out["reasons"] = reasons
    out["warnings"] = warnings
    out["margins"] = margins
    ins = {}
    for d in (rec / "status", arec / "status"):
        ins.update({str(p): Z.sha256(p) for p in sorted(d.glob("*.tsv"))} if d.is_dir() else {})
    out["inputs"] = ins
    out["seconds"] = round(time.time() - t0, 1)
    Z.write_json(dest, out)
    print(f"[zfix2_mirror.gate_tokens{'.smoke' if a.smoke else ''}] {'PASS' if out['passed'] else 'FAIL'}: "
          + ("; ".join(reasons) if reasons else ", ".join(f"{k} {v.get('value')}" for k, v in margins.items()))
          + f"; pairing {({k: v['share_best_xy'] for k, v in pr.items() if isinstance(v, dict)})}  -> {dest}", flush=True)
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
