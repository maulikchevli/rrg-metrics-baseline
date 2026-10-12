"""Size-linked finding extractor (B1): the clause-level localization extractor (ci/scores/loc/loc_extract.py) extended
so that each size (mm / cm) in a clause is linked to its nearest finding mention, and inherits the side / lobe that the
unchanged location rules attach to that mention's finding group. Identical rules on reference and generated reports,
English and German.

    extract_sizes(text) -> Sizes(items=[(cls, side, lobe, mm, pos)], unlinked=[mm], negated=[mm])

Classes: the location classes NOD OPAC ATF EMPH BRON OTHER PLEFF PTX PLTH, plus LN (lymph node) and the great vessels
AORTA and PA. Lung-finding words in an extra-pulmonary clause (the clauses loc_extract skips) and pericardial effusion
-> 'other'. A size with no finding mention in its clause -> unlinked; a size whose nearest mention is negated
("no nodule larger than 5 mm") -> negated (neither is scored).
Size parsing: cm -> mm, German decimal comma, 'A x B (x C)' -> largest dimension, ranges 'A-B / A to B / A bis B' and
'up to / bis zu / max. N' -> upper bound, lists 'A, B and C mm' -> one size each. Within a report, identical
(class, side, lobe, size) tuples count once (Findings repeated in the Impression, generation loops).

    python size_extract.py "text ..."     # debug print
"""
from __future__ import annotations

import re
import sys
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path("/workspace/code/evaluation/scores/loc")))
import loc_extract as LE  # noqa: E402

LESION = ("NOD", "LN", "OPAC")
CLASSES = LE.SCORED + ("LN", "AORTA", "PA", "other")
_EXTRA = [  # checked before the loc finding patterns (earlier entries win overlaps)
    ("PA", r"\b(?:main\s+)?pulmonary\s+(?:arter(?:y|ies|ial)|trunk)\b|\btruncus\s+pulmonalis\b|\b\w*pulmonalarteri\w*|"
           r"\bpulmonalis(?:haupt)?stamm\w*|\barteria\s+pulmonalis\b"),
    ("AORTA", r"\b\w*aort(?!opulm|o-pulm|ikopulm)\w*"),
    ("PERI", r"\bperi[ck]ard\w*"),
]
_FIND = [(c, re.compile(p)) for c, p in _EXTRA] + LE._FINDINGS
_LUNG_CLS = set(LE.PARENCHYMA) | set(LE.PLEURAL)

_N = r"\d+(?:[.,]\d+)?"
_U = r"(?:mm|cm|millimet(?:er|re)s?|centimet(?:er|re)s?|zentimeter|millimeter)"
_SIZE = re.compile(rf"(?P<nums>{_N}(?:\s*-?\s*{_U})?(?:\s*(?:x|×|\*|-|–|to|bis)\s*{_N}(?:\s*-?\s*{_U})?)*)"
                   rf"\s*-?\s*(?P<unit>{_U})\b", re.I)
_NUM_U = re.compile(rf"({_N})\s*-?\s*({_U})?", re.I)
_LIST_TAIL = re.compile(rf"((?:{_N}\s*(?:,|\band\b|\bund\b|\bor\b|\boder\b|\bsowie\b)\s*)+)$", re.I)


def _mm(v: str, unit: str) -> float:
    x = float(v.replace(",", "."))
    return x * 10 if unit.lower().startswith(("cm", "cent", "zent")) else x


def parse_sizes(cl: str):
    """-> list of (char position, mm)"""
    out = []
    for m in _SIZE.finditer(cl):
        unit = m.group("unit")
        vals = [_mm(v, u or unit) for v, u in _NUM_U.findall(m.group("nums"))]
        if not vals:
            continue
        out.append((m.start(), max(vals)))
        tail = _LIST_TAIL.search(cl[:m.start()])
        if tail:
            for v in re.findall(_N, tail.group(1)):
                out.append((m.start(), _mm(v, unit)))
    return out


def _mentions(cl: str):
    raw = []
    for pri, (cls, rx) in enumerate(_FIND):
        for m in rx.finditer(cl):
            if cls == "PLEFF" and (LE._NOT_PLEFF.search(m.group(0)) or LE._NOT_PLEFF.search(cl[max(0, m.start() - 25):m.start()])):
                continue
            raw.append((m.start(), m.end(), pri, cls))
    raw.sort(key=lambda x: (x[0], x[2]))
    out = []
    for s, e, pri, cls in raw:
        clash = [o for o in out if s < o[1] and o[0] < e]
        if clash:
            if all(pri < o[2] for o in clash):
                out = [o for o in out if o not in clash]
            else:
                continue
        out.append((s, e, pri, cls))
    return sorted(out)


def _group_locations(cl, orig, mentions, ti):
    """loc_extract.extract's unit -> finding-group attachment, unchanged; -> per mention index (sides, lobes)."""
    toks = LE._loc_tokens(cl, orig)
    units, sides = [], []
    explicit = [ti(s) for s, e, kind, val, d in toks if kind == "LOBE" or (kind == "COMP" and d == "X")]
    for s, e, kind, val, d in toks:
        p = ti(s)
        if kind == "ZONE" and any(-2 <= q - p <= 3 for q in explicit):
            continue
        if kind == "SIDE":
            sides.append([p, val, d, False])
        elif kind == "LOBE":
            units += [LE.Unit(p, lobe=v) for v in val]
        elif kind == "ZONE":
            units.append(LE.Unit(p, lobe=val))
        elif kind == "COMP":
            units.append(LE.Unit(p, lobe=val[1], side=val[0], fixed=True))
        elif kind == "SEG":
            for v in val:
                units.append(LE.Unit(p, segnum=(v[1],), fwd=d == "F") if isinstance(v, tuple)
                             else LE.Unit(p, seg=v, fwd=d == "F"))
    lobes = [u for u in units if u.lobe and not u.seg and not u.segnum]
    for u in units:
        if not (u.seg or u.segnum) or u.lobe is not None:
            continue
        cand = [L for L in lobes if abs(L.pos - u.pos) <= 6 and (
            u.segnum[0] in LE._COMPAT_NUM.get(L.lobe, ()) if u.segnum else u.seg in LE._COMPAT.get(L.lobe, ()))]
        if u.fwd and any(L.pos > u.pos for L in cand):
            cand = [L for L in cand if L.pos > u.pos]
        if cand:
            u.bound = min(cand, key=lambda L: abs(L.pos - u.pos))
            u.lobe = u.bound.lobe
    for u in sorted(units, key=lambda x: x.bound is not None):
        if u.fixed:
            continue
        if u.bound is not None and u.bound.side:
            u.side = u.bound.side
            continue
        fwd = [sd for sd in sides if sd[2] == "F" and sd[0] <= u.pos]
        bwd = [sd for sd in sides if sd[2] == "B" and sd[0] >= u.pos]
        cand = []
        if fwd:
            f = max(fwd, key=lambda sd: sd[0]); cand.append((u.pos - f[0], 1, f))
        if bwd:
            b = min(bwd, key=lambda sd: sd[0]); cand.append((b[0] - u.pos, 0, b))
        if not cand and sides:
            cand = [(abs(sd[0] - u.pos), 0, sd) for sd in sides]
        if cand:
            _, _, sd = min(cand, key=lambda c: (c[0], c[1]))
            u.side = sd[1]; sd[3] = True
        elif u.lobe == "ML":
            u.side = "R"
    units += [LE.Unit(sd[0], side=sd[1], fixed=True) for sd in sides if not sd[3]]
    loc = {i: (set(), set()) for i in range(len(mentions))}
    if not units:
        return loc
    loc_pos = sorted({u.pos for u in units} | {sd[0] for sd in sides})
    groups, cur = [], [0]
    for i in range(1, len(mentions)):
        if any(mentions[cur[-1]][1] < p < mentions[i][0] for p in loc_pos):
            groups.append(cur); cur = [i]
        else:
            cur.append(i)
    groups.append(cur)
    span = [(mentions[g[0]][0], mentions[g[-1]][1]) for g in groups]
    for u in units:
        def dist(k):
            a, b = span[k]
            return (0 if a <= u.pos <= b else min(abs(u.pos - a), abs(u.pos - b)), 0 if b <= u.pos else 1)
        g = groups[min(range(len(groups)), key=dist)]
        for s in {"R": ("R",), "L": ("L",), "B": ("R", "L")}.get(u.side or "", ()):
            lobe = None
            if u.lobe == "ALL":
                lobe = "ALL"
            elif u.lobe:
                lobe = LE._LOBE_CODE.get((s, u.lobe))
            seg = LE.seg_code(s, u.lobe, u.seg) if u.seg else (LE.num_seg_code(s, u.segnum[0]) if u.segnum else None)
            if seg:
                lobe = LE.seg_lobe(seg)
            for i in g:
                loc[i][0].add(s)
                if lobe:
                    loc[i][1].add(lobe)
    return loc


@dataclass
class Sizes:
    items: list = field(default_factory=list)      # (cls, side, lobe, mm, char position in text)
    unlinked: list = field(default_factory=list)
    negated: list = field(default_factory=list)


def extract_sizes(text: str, debug: bool = False) -> Sizes:
    out = Sizes()
    seen = set()
    offset = 0
    for sent, orig in LE._clauses(text):
        cl = orig.lower()
        sizes = parse_sizes(cl)
        if not sizes:
            continue
        organ = bool(LE._ORGAN.search(cl) and not LE._LUNG_CTX.search(cl))
        ment = _mentions(cl)
        tstarts = [m.start() for m in LE._TOK.finditer(cl)]
        ti = lambda c: max(0, bisect_right(tstarts, c) - 1)  # noqa: E731
        negs = LE._neg_spans(cl)
        mentions = [(ti(s), ti(max(s, e - 1)), cls, any(a <= s < b for a, b in negs)) for s, e, _, cls in ment]
        mentions = [m for m in mentions if m[2] != "OTHER" or not any(
            o[2] != "OTHER" and -3 <= m[0] - o[1] <= 3 for o in mentions)]
        if not mentions:
            out.unlinked += [mm for _, mm in sizes]
            continue
        loc = _group_locations(cl, orig, mentions, ti) if not organ else {i: (set(), set()) for i in range(len(mentions))}
        for pos, mm in sizes:
            t = ti(pos)

            def d(i):
                a, b = mentions[i][0], mentions[i][1]
                return (0 if a <= t <= b else min(abs(t - a), abs(t - b)), 0 if b <= t else 1)
            i = min(range(len(mentions)), key=d)
            _, _, cls, neg = mentions[i]
            if neg:
                out.negated.append(mm)
                continue
            if cls == "PERI" or (organ and cls in _LUNG_CLS):
                cls = "other"
            sides, lobes = loc[i]
            side = next(iter(sides)) if len(sides) == 1 and cls not in ("AORTA", "PA", "other") else None
            lobe = (next(iter(lobes)) if len(lobes) == 1 and next(iter(lobes)) != "ALL" else None) \
                if cls in LE.PARENCHYMA else None
            key = (cls, side, lobe, round(mm, 2))
            if key in seen:
                continue
            seen.add(key)
            out.items.append((cls, side, lobe, round(mm, 2), offset + pos))
        if debug:
            print(f"  [{cl.strip()[:110]}] mentions={[(c, 'NEG' if n else '+') for _, _, c, n in mentions]} sizes={sizes}")
    return out


if __name__ == "__main__":
    r = extract_sizes(" ".join(sys.argv[1:]), debug=True)
    for it in r.items:
        print("  ", it[:4])
    print("unlinked:", r.unlinked, "negated:", r.negated)
