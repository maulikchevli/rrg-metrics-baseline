"""CPU preparation of the zfix2_mirror control (job zfix2_mirror.prep). Repo .venv python (yaml). Reads only phase-1 TEXT
files (W/zfix_img: prep.json, cohort.tsv, gen_order.txt, smoke/volumes.txt, configs/*_inhouse_eval_zfix[_smoke].yaml) and the
orientation table; never the val CSV (German reference text), tokens or sidecars.

Writes (W_m = <work>/zfix2_mirror):
  W_m/cohort.tsv, gen_order.txt, smoke/volumes.txt   byte copies of phase 1's (same 2,953 cohort, generation order and
                                                     pick.smoke_volumes() scans)
  W_m/shards/tok_<i>of<n>.csv   token shards interleaved over the generation order (as zfix/imaging/prep.py)
  W_m/configs/<cfg>_inhouse_eval_zfix_mirror.yaml   for global and lesion: the phase-1 twin with ONE key changed,
                                embeddings_dir_val -> D_m/tokens/test. val_reports_csv (phase-1
                                val CSV), weights_dir_val (phase-1 v3 sidecars, i.e. the aligned masks), checkpoint
                                (init_from_ckpt), decoding, pooling: all phase 1's; asserted
  W_m/prep.json                 ok, table sha256, sources (phase-1 files above + phase-1 prep.json) and written files with
                                their sha256 (done check: zm.py done-prep)
Refuses when phase-1 prep.json is missing / not ok / made with another table than INHOUSE_ZFIX_TABLE.

    <.venv python> prep.py --work W --derived D --zfix T [--shards 4]
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zm  # noqa: E402

CHANGED = {"embeddings_dir_val"}


def twin(work, derived, arm, smoke):
    import yaml
    src = zm.p1_config_path(work, arm, smoke)
    p1 = yaml.safe_load(open(src))
    cfg = dict(p1)
    cfg["embeddings_dir_val"] = str(zm.tokens_dir(derived, smoke))
    diff = {k for k in set(cfg) | set(p1) if cfg.get(k) != p1.get(k)}
    assert diff == CHANGED, (arm, diff)
    v = zm.ARMS[arm]["sidecar"]
    if v:
        assert cfg["weights_dir_val"] == str(zm.p1_sidecar_dir(derived, v, smoke)), (arm, cfg["weights_dir_val"])
    else:
        assert "weights_dir_val" not in cfg, arm
    assert Path(cfg["init_from_ckpt"]).name == zm.ARMS[arm]["ckpt"], (arm, cfg["init_from_ckpt"])
    head = (f"# zfix2_mirror twin of the phase-1 eval twin {src}\n# changed key only: embeddings_dir_val (COLIPRI tokens "
            f"extracted with the NPZ LPS affine read as RAS + the z fix: x/y mirrored against the aligned masks).\n")
    return head + yaml.safe_dump(cfg, sort_keys=False), src


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--derived", required=True)
    ap.add_argument("--zfix", required=True)
    ap.add_argument("--shards", type=int, default=zm.N_SHARDS)
    a = ap.parse_args(argv)
    P1W = zm.p1_wdir(a.work)
    p1 = zm.read_json(P1W / "prep.json")
    if not p1 or not p1.get("ok"):
        print(f"[zfix2_mirror.prep] phase-1 {P1W / 'prep.json'} missing or not ok (zfix_img.prep first)", flush=True)
        return 2
    zsha = zm.sha256(a.zfix)
    if p1.get("zfix_sha256") != zsha:
        print(f"[zfix2_mirror.prep] phase-1 prep used another orientation table ({p1.get('zfix')}) than {a.zfix}",
              flush=True)
        return 2
    W = zm.wdir(a.work)
    files, sources = {}, {str(P1W / "prep.json"): zm.sha256(P1W / "prep.json")}

    def put(p, text):
        p = Path(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, p)
        files[str(p)] = zm.sha256(p)

    def copy(rel):
        src, dst = P1W / rel, W / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.tmp")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
        sources[str(src)] = zm.sha256(src)
        files[str(dst)] = zm.sha256(dst)
        assert files[str(dst)] == sources[str(src)]

    for rel in ("cohort.tsv", "gen_order.txt", "smoke/volumes.txt"):
        copy(rel)
    order = (W / "gen_order.txt").read_text().split()
    coh = zm.read_tsv(W / "cohort.tsv")
    table = {}
    with open(a.zfix, encoding="utf-8") as f:
        next(f)
        for ln in f:
            c = ln.rstrip("\n").split("\t")
            table[c[0]] = int(c[1].strip() == "1")
    assert len(order) == len(set(order)) == len(coh) == p1["n_cohort"], (len(order), len(coh))
    assert {r["VolumeName"] for r in coh} == set(order)
    assert all(int(r["flip_z"]) == table[r["accnr"]] for r in coh), "cohort.tsv flip_z != table"
    for i in range(a.shards):
        put(W / "shards" / f"tok_{i}of{a.shards}.csv", "VolumeName\n" + "".join(f"{v}\n" for v in order[i::a.shards]))
    for arm in zm.ARMS:                     # no smoke twins: there is no mirror smoke generation (phase-1 recipe)
        text, src = twin(a.work, a.derived, arm, False)
        sources[str(src)] = zm.sha256(src)
        put(zm.config_path(a.work, arm), text)
    zm.write_json(W / "prep.json", {
        "ok": True, "time": time.strftime("%F %T"), "zfix": a.zfix, "zfix_sha256": zsha, "n_cohort": len(coh),
        "n_flip_z1": sum(int(r["flip_z"]) for r in coh), "shards": a.shards,
        "smoke_volumes": (W / "smoke/volumes.txt").read_text().split(), "token_mode": zm.TOKEN_MODE,
        "arms": zm.ARMS, "sources": sources, "files": files})
    print(f"[zfix2_mirror.prep] cohort {len(coh)} (flip_z=1: {sum(int(r['flip_z']) for r in coh)}), {a.shards} token "
          f"shards over the phase-1 generation order, smoke {(W / 'smoke/volumes.txt').read_text().split()}, twins: "
          + ", ".join(str(zm.config_path(a.work, x).name) for x in zm.ARMS), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
