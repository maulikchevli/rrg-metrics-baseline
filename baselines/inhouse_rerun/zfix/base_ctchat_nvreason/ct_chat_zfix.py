"""CT-CHAT on the in-house test cohort with the z-orientation fix -> stem ct_chat_zfix (replaces the stored row ct_chat).

the runner /workspace/code/evaluation/inference/run_ct_chat_inhouse.py is imported UNCHANGED and driven
through its own main() (encode / generate, the stored run's run_inhouse_eval.sh stages 3-4). The single change of the input:
  MRIVolumeDataset.__getitem__ builds affine = direction @ diag(spacing) | origin from the NPZ (run_ct_chat_inhouse.py:111-113)
  -> here that affine goes through inhouse_rerun/orient.fix_affine(affine, accnr), i.e. its third column is negated when
  runs/external_baselines/inhouse_rerun/orientation/zfix.tsv says flip_z=1 (DataLoader workers fork, so they inherit it).
Everything after it is the stored recipe: LPS MetaTensor -> Orientation('SLP') -> Spacing(1.5, 0.75, 0.75) -> [-1000, 1000]
-> [-1, 1] -> crop/pad 240x480x480 -> CTViT (clip_visual_encoder.pth) -> CT-CHAT (llama_3.1_8b LoRA on
Meta-Llama-3.1-8B-Instruct), batch 4, greedy (temperature 0), max_new_tokens 512, prompt and decoding of the runner.

Recording only (no effect on tensors or text):
  * encode: one provenance line per embedding written -> <zfix-out>/parts/<zfix-tag>.jsonl (accnr, zfix_flip_z, header /
    used axis codes); per-volume errors of the runner's own try/except ("Error on ...") are captured, and an unreadable NPZ
    (a DataLoader exception, which would otherwise end the whole shard) is recorded for its volume and skipped;
  * generate: empty rows of an earlier run (the runner writes '' on an unreadable embedding or a batch error and its resume
    would skip them forever) are dropped before the run so they are generated again;
  * both: failure records (inhouse_rerun/shard_failures.py) for volumes still without output after a completed run, and a
    run record (recipe, code / table sha256, package versions, GPU peak) -> <zfix-out>/parts/<zfix-tag>.runs.jsonl.
Exit: 0 = every volume has its output or the rest are tolerated recorded failures; 1 = volumes failed, not yet tolerated
(the job re-runs once); 2 = infrastructure error; 3 = outputs made under another zfix decision (stale; move the dir away).

  cd /workspace/code/evaluation && .venv/bin/python -B <this> encode|generate <run_ct_chat_inhouse.py args>
        --zfix-out <text out dir> --zfix-tag <part tag> [--zfix-strict]
  ... <this> probe --manifest-csv M --out-json J --dump-dir D [--device cuda:0] [--ref-volume valid_1001_a_1.nii.gz]
        orientation signature of the real model input of each volume (corrected vs header-based, content cue vs the CT-RATE
        path of the same model) -> J (scalars) and D (coronal PNGs + S profiles; image-derived, derived tree only)
"""
from __future__ import annotations

import argparse
import builtins
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EB = HERE.parents[2]
EVAL = Path(os.environ.get("ZFIX_BASE_CTCHAT_EVAL", "/workspace/code/evaluation"))
for p in (str(EB), str(EVAL)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402

from inhouse_rerun import orient  # noqa: E402
from inhouse_rerun import shard_failures as SF  # noqa: E402
from inhouse_rerun.zfix.base_ctchat_nvreason import rt, tools  # noqa: E402
from inference import run_ct_chat_inhouse as C  # noqa: E402  the runner, unchanged

CTRATE_DIR = "/workspace/data/ct_rate/validation"
REF_VOLUME = "valid_1001_a_1.nii.gz"
CODE = [Path(__file__).resolve(), Path(C.__file__).resolve(), Path(orient.__file__).resolve(), HERE / "tools.py",
        HERE / "rt.py"]

_GETITEM0 = C.MRIVolumeDataset.__getitem__
_TQDM0 = C.tqdm
_INSTALLED = False


def _getitem_zfix(self, idx):
    """run_ct_chat_inhouse.MRIVolumeDataset.__getitem__ with the affine passed through orient.fix_affine (the only change)."""
    item = _GETITEM0(self, idx)
    acc = item["accnr"]
    hdr = item["affine"].numpy()
    fixed = orient.fix_affine(hdr, acc).astype(np.float32)    # float32 like the runner's; negating a column is exact
    item["affine"] = torch.from_numpy(fixed)
    item["zfix_flip_z"] = int(orient.flip_z(acc))
    item["axcodes_header"] = rt.axcodes(hdr)
    item["axcodes_used"] = rt.axcodes(fixed)
    return item


def install():
    """Apply the orientation fix to the runner module (idempotent)."""
    global _INSTALLED
    if not _INSTALLED:
        C.MRIVolumeDataset.__getitem__ = _getitem_zfix
        _INSTALLED = True


# ====================================================================================================================
# recording hooks (no effect on tensors or text)
# ====================================================================================================================
FAILS: dict = {}


def _install_print_capture():
    """run_ct_chat_inhouse prints its per-volume errors; a module-level `print` shadows the builtin for that module only."""
    p0 = builtins.print

    def _print(*a, **k):
        s = " ".join(str(x) for x in a)
        m = re.match(r"\s*(?:Error on|Skipping unreadable embedding) (\S+?)(?:\.npz)?: (.*)", s)
        if m:
            FAILS[m.group(1)] = m.group(2)
        m = re.match(r"\s*Batch error at (\S+): (.*)", s)
        if m:
            FAILS["__batch__"] = m.group(2)
        return p0(*a, **k)

    C.print = _print


CURRENT: dict = {}


def _install_encode_recorder(prov_path, emb_dir):
    """Wrap the runner's tqdm in encode_volumes:
      * after the loop body of an item ran, a written <emb>/<accnr>.npz gets one provenance line (accnr, the flip applied in
        the worker, axis codes);
      * a DataLoader exception (unreadable NPZ: the runner's try/except covers preprocessing + encoding only, so one bad
        file would end the whole shard) is attributed to the volume the in-order loader was about to deliver, recorded as
        that volume's failure, and the loop goes on with the next volume (the loader iterator stays valid)."""
    t0 = _TQDM0
    prov_path.parent.mkdir(parents=True, exist_ok=True)
    zsha = rt.sha256(orient.TABLE)

    def finish(item):
        if (emb_dir / f"{item['accnr']}.npz").is_file():
            rec = {"accnr": item["accnr"], "zfix_flip_z": int(item["zfix_flip_z"]),
                   "axcodes_header": item["axcodes_header"], "axcodes_used": item["axcodes_used"],
                   "zfix_sha256": zsha, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
            with open(prov_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    def resilient(loader):
        items = getattr(getattr(loader, "dataset", None), "items", None)
        it = iter(loader)
        pos = 0
        while True:
            try:
                item = next(it)
            except StopIteration:
                return
            except Exception as e:  # noqa: BLE001
                if tools.infra_error(e):            # dead worker, shm, disk: not the volume's fault -> exit 2 (job retry)
                    raise
                acc = items[pos][0] if items is not None and pos < len(items) else f"<position {pos}>"
                FAILS[acc] = f"loader: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
                print(f"[ct_chat_zfix] {acc}: {FAILS[acc]} (recorded, continuing)", file=sys.stderr, flush=True)
                pos += 1
                continue
            pos += 1
            yield item

    def tq(iterable, *a, **k):
        if hasattr(iterable, "__len__"):
            k.setdefault("total", len(iterable))
        prev = None
        for item in t0(resilient(iterable), *a, **k):
            if prev is not None:
                finish(prev)
            prev = item
            CURRENT["accnr"] = item["accnr"]
            yield item
        if prev is not None:
            finish(prev)

    C.tqdm = tq


def _manifest_accnrs(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [str(r["accnr"]) for r in csv.DictReader(f)]


def _arg(argv, name, default=None):
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


def _stale_check(vols, out, table):
    """Embeddings / rows of these volumes made under another zfix decision -> exit 3 (never silently reused)."""
    prov = tools.ctchat_prov(out)
    bad = [v for v in vols if prov.get(v) and not tools.prov_ok(prov, v, table)]
    if bad:
        print(f"[ct_chat_zfix] ERROR: {len(bad)} volumes were encoded under another zfix decision than {orient.TABLE}: "
              f"{bad[:5]}; move {out} and the embedding dir away (or use a new stem)", file=sys.stderr)
        sys.exit(3)
    return prov


def run_encode(argv, out, tag, strict):
    manifest, emb = Path(_arg(argv, "--manifest-csv")), Path(_arg(argv, "--output-dir"))
    vols = _manifest_accnrs(manifest)
    table = tools.read_zfix(orient.TABLE)
    prov = _stale_check(vols, out, table)
    emb.mkdir(parents=True, exist_ok=True)
    # an embedding without a provenance line (killed between the save and the record) is encoded again
    for v in vols:
        p = emb / f"{v}.npz"
        if p.is_file() and not prov.get(v):
            print(f"[ct_chat_zfix] {v}: embedding without provenance record, encoding it again")
            p.unlink()
    rec = rt.RunRecord(out, tag, "encode", CODE, orient.TABLE)
    rec.set(recipe={"encoder_ckpt": _arg(argv, "--encoder-ckpt"), "num_workers": _arg(argv, "--num-workers"),
                    "manifest": str(manifest), "n_volumes": len(vols), "embeddings": str(emb)})
    _install_encode_recorder(Path(out) / "parts" / f"{tag}.jsonl", emb)
    sys.argv = [C.__file__] + argv
    C.main()
    prov = tools.ctchat_prov(out)
    done = {v for v in vols if (emb / f"{v}.npz").is_file() and tools.prov_ok(prov, v, table)}
    return finish(out, tag, vols, done, {v: FAILS.get(v, "no embedding written (NPZ missing or encode error, see log)")
                                         for v in vols if v not in done}, rec, strict)


def run_generate(argv, out, tag, strict):
    manifest, emb, csv_out = Path(_arg(argv, "--manifest-csv")), Path(_arg(argv, "--embeddings-dir")), \
        Path(_arg(argv, "--output-csv"))
    vols = _manifest_accnrs(manifest)
    table = tools.read_zfix(orient.TABLE)
    prov = _stale_check(vols, out, table)
    # rows of volumes whose embedding is not (or no longer) recorded under the current decision must not survive
    if csv_out.is_file():
        with open(csv_out, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        keep = [r for r in rows if (r.get("generated_report") or "").strip() and tools.prov_ok(prov, str(r["accnr"]),
                                                                                                table)]
        if len(keep) != len(rows):
            print(f"[ct_chat_zfix] {len(rows) - len(keep)} empty / unprovenanced rows dropped from {csv_out} "
                  f"(generated again)")
            tools.write_csv(csv_out, ["accnr", "generated_report"], [[r["accnr"], r["generated_report"]] for r in keep])
    C.tqdm = _TQDM0                                 # the runner's own tqdm (the encode recorder is encode-only)
    rec = rt.RunRecord(out, tag, "generate", CODE, orient.TABLE)
    rec.set(recipe={"batch_size": int(_arg(argv, "--batch-size", 4)),
                    "max_new_tokens": int(_arg(argv, "--max-new-tokens", 512)),
                    "temperature": float(_arg(argv, "--temperature", 0.0)),
                    "model_path": _arg(argv, "--model-path"), "model_base": _arg(argv, "--model-base"),
                    "prompt": "<image>\nGenerate radiology report for the CT.<report_generation> (run_ct_chat_inhouse.py)",
                    "manifest": str(manifest), "n_volumes": len(vols), "embeddings": str(emb)})
    sys.argv = [C.__file__] + argv
    C.main()
    rows = {}
    if csv_out.is_file():
        with open(csv_out, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.setdefault(str(r["accnr"]), r.get("generated_report") or "")
    done = {v for v in vols if (rows.get(v) or "").strip()}
    fails = {}
    for v in vols:
        if v in done:
            continue
        if not (emb / f"{v}.npz").is_file():
            fails[v] = "no embedding (encode failed: see parts/encode_*.failed.tsv)"
        else:
            fails[v] = FAILS.get(v) or ("empty report / batch error: " + FAILS.get("__batch__", "see log"))
    return finish(out, tag, vols, done, fails, rec, strict)


def finish(out, tag, vols, done, fails, rec, strict):
    if strict:                                     # smoke: every volume must have its output, no failure record
        rc = 0 if not fails else 1
        if fails:
            print(f"[ct_chat_zfix] {len(fails)} of {len(vols)} volumes without output: {fails}", file=sys.stderr)
    else:
        left, ok = SF.record(out, tag, vols, done, fails, SF.env_count(tools.ALLOW_ENV))
        if left:
            print(f"[ct_chat_zfix] {len(left)} of {len(vols)} volumes without output ({SF.failed_path(out, tag)}): "
                  f"{'tolerated' if ok else 'NOT tolerated yet'} (each must fail in {SF.FAIL_ATTEMPTS} runs; at most "
                  f"{SF.shard_tolerance(len(vols))}): {left[:10]}")
        rc = 0 if ok else 1
    rec.set(n_done=len(done), n_volumes=len(vols))
    rec.write(status=f"exit {rc}")
    return rc


# ====================================================================================================================
# probe: orientation signature of the real model input
# ====================================================================================================================
def ctrate_reference(device, volume=REF_VOLUME):
    """The model input CT-CHAT gets for a public CT-RATE volume on its CT-RATE path (run_ct_chat.CTVolumeDataset +
    _gpu_preprocess, slope 1 / intercept 0 as in the HU-fixed CT-RATE re-run rerun_fix/ct_chat_hu.py)."""
    from inference import run_ct_chat as CT
    it = CT.CTVolumeDataset(CTRATE_DIR, [volume])[0]
    return CT._gpu_preprocess(it["image"], 1.0, 0.0, it["xy_spacing"], it["z_spacing"], device=device)[0].float().cpu()


def run_probe(a):
    install()
    ds = C.MRIVolumeDataset(a.manifest_csv)
    gp = rt.GpuPeak().start()
    ref = ctrate_reference(a.device, a.ref_volume).numpy() if a.ref_volume else None
    dump = Path(a.dump_dir)
    dump.mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(len(ds)):
        it = ds[i]                                                     # patched loader: corrected affine
        acc = it["accnr"]
        hdr_aff = torch.from_numpy(orient.fix_affine(it["affine"].numpy(), acc).astype(np.float32))   # involution
        x_fix = C._gpu_preprocess_inhouse(it["image"], it["affine"], device=a.device)[0].float().cpu().numpy()
        x_raw = C._gpu_preprocess_inhouse(it["image"], hdr_aff, device=a.device)[0].float().cpu().numpy()
        sig = rt.orientation_signature(x_fix, x_raw, it["zfix_flip_z"], s_axis=0, ref=ref)    # (D=S, H=L, W=P)
        sig.update(accnr=acc, zfix_flip_z=it["zfix_flip_z"], axcodes_header=it["axcodes_header"],
                   axcodes_used=it["axcodes_used"], model_input_shape=list(x_fix.shape), model_input_layout="SLP")
        np.savez_compressed(dump / f"{acc}_profiles.npz", s_fix=rt.s_profile(x_fix, 0), s_raw=rt.s_profile(x_raw, 0),
                            s_ref=rt.s_profile(ref, 0) if ref is not None else np.zeros(0))
        panels, titles = [x_fix, x_raw], [f"{acc} corrected (flip_z={it['zfix_flip_z']})", "header-based (stored row)"]
        if ref is not None:
            panels.append(ref)
            titles.append(f"CT-RATE {a.ref_volume} (CT-RATE path)")
        rt.save_png(dump / f"{acc}_coronal.png", panels, 0, titles)
        print(f"[probe] {acc}: flip_z={it['zfix_flip_z']} header {it['axcodes_header']} -> used {it['axcodes_used']}; "
              f"{sig['mirror_note']}; content {sig.get('content_note')} (r up {sig.get('content_r_upright')}, "
              f"r flipped {sig.get('content_r_flipped')})", flush=True)
        out.append(sig)
    res = {"arm": "ct_chat_zfix", "runner": str(C.__file__), "zfix_table": str(orient.TABLE),
           "zfix_sha256": rt.sha256(orient.TABLE), "reference": a.ref_volume, "volumes": out,
           "all_mirror_ok": all(s["mirror_ok"] for s in out), "gpu_peak": gp.stop(),
           "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    tools.write_json(a.out_json, res)
    print(f"[probe] {len(out)} volumes, mirror relation {'OK' if res['all_mirror_ok'] else 'FAILED'} -> {a.out_json}")
    return 0 if res["all_mirror_ok"] else 1


# ====================================================================================================================
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "probe":
        ap = argparse.ArgumentParser(prog="ct_chat_zfix.py probe")
        ap.add_argument("--manifest-csv", required=True)
        ap.add_argument("--out-json", required=True)
        ap.add_argument("--dump-dir", required=True)
        ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
        ap.add_argument("--ref-volume", default=REF_VOLUME, help="CT-RATE volume for the content cue ('' = none)")
        return run_probe(ap.parse_args(argv[1:]))
    if not argv or argv[0] not in ("encode", "generate"):
        print(__doc__)
        return 2
    out, tag = _arg(argv, "--zfix-out"), _arg(argv, "--zfix-tag")
    strict = "--zfix-strict" in argv
    if not out or not tag:
        raise SystemExit("--zfix-out and --zfix-tag are required")
    rest, skip = [], False
    for i, x in enumerate(argv):                    # drop this wrapper's own options before run_ct_chat_inhouse parses argv
        if skip:
            skip = False
            continue
        if x in ("--zfix-out", "--zfix-tag"):
            skip = True
            continue
        if x.startswith(("--zfix-out=", "--zfix-tag=")) or x == "--zfix-strict":
            continue
        rest.append(x)
    install()
    _install_print_capture()
    try:
        return (run_encode if rest[0] == "encode" else run_generate)(rest, Path(out), tag, strict)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001  infrastructure: model load, CUDA, ...
        import traceback
        traceback.print_exc()
        print(f"[ct_chat_zfix] infrastructure error: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
