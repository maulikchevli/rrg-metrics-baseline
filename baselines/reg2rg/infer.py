#!/usr/bin/env python
"""Reg2RG (Chen, Bie, Jin, Chen; IEEE TMI 2025) on the CT-RATE validation eval set (1,564 volumes).

Official code: github.com/zhi-xuan-chen/Reg2RG @ 7d94b34 (cloned into _work/third_party/reg2rg).
Official inputs: RadGenome-ChestCT `valid_preprocessed` volumes + `valid_region_mask` masks.
We rebuild the volumes from the local CT-RATE NIfTIs (radgenome_preproc.py; bit-identical to
RadGenome's files) and use RadGenome's masks. Everything after that is the official code, imported:

  RadGenomeDataset_Test.prepare_samples  (src/Dataset/radgenome_dataset_test.py:118-163)  sample/region list
  RadGenomeDataset_Test.__getitem__      (:247-300)  region crops, HU window, prompt, tokenisation
  test_radgenome.DataCollator            (src/test_radgenome.py:31-84)
  Reg2RG.__init__ / load_state_dict(strict=True) / .generate  (src/Model/Reg2RG.py, test_radgenome.py:138-163)
  rm_region_text regexes                 (evaluation/rm_region_text.py:18-23) -> generated_report

Usage: see run.sh (`bash run.sh infer <gpu> [--shard i/n] [--limit N] ...`), or --dry-run.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import glob
import io
import json
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
WORK = BASE / "_work"
CLONE = WORK / "third_party" / "reg2rg"
DATA_DIR = WORK / "data" / "reg2rg"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CLONE / "src"))

from common import ctrate  # noqa: E402

ARM = "reg2rg"
MAX_CONSECUTIVE_FAILURES = 5
OFFICIAL_DECODING = {"max_new_tokens": 500, "top_k": 30}            # src/Model/Reg2RG.py:123-124
_REGION_PREFIX = re.compile(r"The region \d+ is [^:]+: ")          # evaluation/rm_region_text.py:18


class _InputError(RuntimeError):
    """Preprocessing / official-dataset error reported by a loader worker."""


def official_whole_report(pred):
    """evaluation/rm_region_text.py:18-23 (whole-report evaluation input)."""
    pred = _REGION_PREFIX.sub("", pred)
    pred = re.sub(r"\s+", " ", pred).strip()
    return pred


def load_manifest(path):
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"[reg2rg] {p} not found: run `bash {HERE}/run.sh prepare` first.")
    return json.loads(p.read_text())


def stats(t):
    import torch
    t = t.detach().float() if isinstance(t, torch.Tensor) else torch.as_tensor(t).float()
    return {"shape": list(t.shape), "min": round(float(t.min()), 4), "max": round(float(t.max()), 4),
            "mean": round(float(t.mean()), 4)}


# --------------------------------------------------------------------------------------------
# Inputs: local CT-RATE -> RadGenome preprocessing -> official Reg2RG dataset item
# --------------------------------------------------------------------------------------------
def build_official_dataset(llama_dir, mask_dir, region_csv, cache_dir):
    """The official test Dataset, over the local CT-RATE validation tree (same 3-level layout as
    RadGenome's valid_preprocessed, so the official prepare_samples() builds the sample list)."""
    from Dataset.radgenome_dataset_test import RadGenomeDataset_Test
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()) as out:
        ds = RadGenomeDataset_Test(
            text_tokenizer=str(llama_dir), data_folder=str(ctrate.VAL_ROOT), mask_folder=str(mask_dir),
            csv_file=str(region_csv), cache_dir=str(cache_dir), inferenced_id=[])
    ctrate.log(f"official RadGenomeDataset_Test: {out.getvalue().strip().splitlines()[-1]} "
               f"(data_folder={ctrate.VAL_ROOT}, mask_folder={mask_dir})")
    return ds


class Reg2RGInputs:
    """torch Dataset: one eval volume -> official RadGenomeDataset_Test item (+ diagnostics).

    Never raises: errors (incl. the official sys.exit() on 'No mask') come back as records so the
    main loop can log/skip them (a resume retries them)."""

    def __init__(self, official_ds, volumes, tmpdir, dry_run=False):
        self.ods = official_ds
        by_acc = {s["accnum"]: s for s in official_ds.samples}
        self.items = [(v, by_acc.get(v)) for v in volumes]
        self.tmpdir = Path(tmpdir)
        self.dry_run = dry_run

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import nibabel as nib
        from radgenome_preproc import preprocess, save_like_radgenome
        v, sample = self.items[i]
        stem = v[:-7]
        rec = {"volume": v, "info": {}}
        tmp = None
        t0 = time.time()
        try:
            regions = [k for k in (sample or {}) if k not in ("image", "accnum")]
            grid = nib.load(sample[regions[0]][0]).shape if regions else None
            if sample is None and not self.dry_run:
                raise RuntimeError("no official sample: volume not in RadGenome validation_region_report.csv")
            if not regions and not self.dry_run:
                raise RuntimeError(f"no RadGenome region masks for {stem} under {self.ods.mask_folder}")
            arr, info = preprocess(ctrate.volume_path(v), ctrate.metadata_row(v), grid_xyz=grid)
            rec["info"].update(info)
            rec["info"]["radgenome_volume_stats"] = {
                "shape": list(arr.shape), "dtype": str(arr.dtype), "min": float(arr.min()),
                "max": float(arr.max()), "mean": float(arr.mean())}
            rec["info"]["prep_rg_s"] = round(time.time() - t0, 2)
            if sample is None or not regions:
                rec["error"] = ("no official sample (not in RadGenome CSV)" if sample is None else
                                f"no RadGenome region masks under {self.ods.mask_folder}/seg_{stem}") + \
                               " -> official Reg2RG step skipped (run `run.sh prepare`)"
                return rec
            tmp = self.tmpdir / f"{stem}.pid{os.getpid()}.nii"
            save_like_radgenome(arr, tmp)
            del arr
            s = dict(sample)
            s["image"] = str(tmp)                      # RadGenome valid_preprocessed file, rebuilt locally
            self.ods.data = [s]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                item = self.ods[0]                     # official RadGenomeDataset_Test.__getitem__
            rec["info"]["official_stdout"] = out.getvalue().strip()
            rec["item"] = item
            rec["info"]["prep_s"] = round(time.time() - t0, 2)
            return rec
        except BaseException as e:  # noqa: BLE001  (official code calls sys.exit() on 'No mask')
            if isinstance(e, KeyboardInterrupt):
                raise
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc(limit=8)
            return rec
        finally:
            if tmp is not None:
                try:
                    tmp.unlink()
                except FileNotFoundError:
                    pass


def workers_ok(num_workers, timeout=60):
    """DataLoader workers need /dev/shm + Unix sockets to pass tensors. Probe once; fall back to
    in-process loading (same results, slower) instead of hanging/crashing an unattended job."""
    if num_workers <= 0:
        return 0
    import torch

    class _Probe(torch.utils.data.Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, i):
            return torch.ones(256, 256)
    try:
        dl = torch.utils.data.DataLoader(_Probe(), batch_size=1, num_workers=1, timeout=timeout,
                                         collate_fn=lambda b: b[0])
        if sum(float(x.sum()) for x in dl) != 2 * 256 * 256:
            raise RuntimeError("probe returned wrong data")
        return num_workers
    except Exception as e:  # noqa: BLE001
        ctrate.log(f"WARNING: DataLoader worker probe failed ({type(e).__name__}: {str(e)[:200]}); "
                   f"falling back to --num-workers 0")
        return 0


def make_loader(dataset, num_workers):
    import torch
    kw = dict(batch_size=1, shuffle=False, sampler=None, drop_last=False, collate_fn=lambda b: b[0],
              num_workers=num_workers, pin_memory=False)
    if num_workers > 0:   # official: num_workers=4, prefetch_factor=2 (src/test_radgenome.py:124-134)
        kw.update(prefetch_factor=2, timeout=3600, persistent_workers=False)
    return torch.utils.data.DataLoader(dataset, **kw)


# --------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------
def build_model(llama_dir, vit3d, perceiver, ckpt_path, device="cuda"):
    """Official Reg2RG(...) + torch.load + load_state_dict(strict=True) + .cuda() (test_radgenome.py:138-149).

    The released pytorch_model.bin is self-contained (710 tensors incl. every Llama-2 weight,
    strict=True), so the base-LLM *weights* are never used: when llama_dir holds only the official
    config/tokenizer/generation_config files, LlamaForCausalLM.from_pretrained is replaced by
    "construct from config.json + load generation_config.json" (fp32, as from_pretrained's default
    dtype); the official code then .half()s it and the checkpoint overwrites every parameter/buffer.
    If llama_dir contains weight files, the untouched from_pretrained is used.
    """
    import torch
    import Model.Reg2RG as R
    from transformers import GenerationConfig, LlamaConfig
    from transformers.modeling_utils import no_init_weights

    orig = R.LlamaForCausalLM
    has_weights = bool(glob.glob(os.path.join(llama_dir, "*.safetensors")) or
                       glob.glob(os.path.join(llama_dir, "pytorch_model*.bin")))
    if not has_weights:
        class _LlamaFromConfig(orig):
            @classmethod
            def from_pretrained(cls, path, *args, **kwargs):
                cfg = LlamaConfig.from_pretrained(path)
                with no_init_weights(_enable=True):
                    m = orig(cfg)
                m.generation_config = GenerationConfig.from_pretrained(path)
                m.eval()
                return m
        R.LlamaForCausalLM = _LlamaFromConfig
    t0 = time.time()
    try:
        model = R.Reg2RG(text_tokenizer_path=str(llama_dir), lang_model_path=str(llama_dir),
                         pretrained_visual_encoder=str(vit3d) if vit3d else None,
                         pretrained_adapter=str(perceiver) if perceiver else None)
    finally:
        R.LlamaForCausalLM = orig
    ctrate.log(f"Reg2RG constructed ({'from_pretrained' if has_weights else 'Llama from config.json'}) "
               f"in {time.time() - t0:.0f}s")
    if ckpt_path is None:
        return model
    t0 = time.time()
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    res = model.load_state_dict(ckpt, strict=True)
    del ckpt
    gc.collect()
    ctrate.log(f"checkpoint loaded (strict=True: {res}) in {time.time() - t0:.0f}s")
    model = model.to(device)
    model.eval()
    return model


# --------------------------------------------------------------------------------------------
_AUTHORS = {}


def authors_logged_prompt(volume):
    """The prompt the authors logged for this volume in their own run on the same 1,564 volumes
    (results/Reg2RG_radgenome/radgenome_combined_reports.csv in the clone). Equality checks that
    our masks/regions -> prompt match theirs."""
    import csv
    if not _AUTHORS:
        p = CLONE / "results" / "Reg2RG_radgenome" / "radgenome_combined_reports.csv"
        if p.exists():
            with open(p, newline="", encoding="utf-8") as f:
                _AUTHORS.update({r["AccNum"]: r["Question"] for r in csv.DictReader(f)})
        _AUTHORS.setdefault("__loaded__", "")
    return _AUTHORS.get(volume)


def describe_item(rec, ods, show_prompt):
    """Dry-run: stats of what the official collator would hand to model.generate()."""
    import test_radgenome as official_test
    item = rec["item"]
    batch = official_test.DataCollator()([item])
    lang_x = batch["lang_x"]
    one = lambda d: json.dumps(d, separators=(",", ":"))  # noqa: E731
    print(f"== {rec['volume']}  (prep {rec['info'].get('prep_s')}s)")
    print("  radgenome_volume (X,Y,Z HU):", one(rec["info"]["radgenome_volume_stats"]),
          "| official grid:", rec["info"].get("official_shape_xyz"), "| grid_override:", rec["info"].get("grid_override"))
    print("  region2area:", one(batch["region2area"][0]))
    print("  lang_x:", one({"shape": list(lang_x.shape), "dtype": str(lang_x.dtype), "max_id": int(lang_x.max())}))
    for k, t in batch["vision_x"].items():
        print(f"  vision_x[{k}]:", one(dict(stats(t), dtype=str(t.dtype))))
    for k, t in batch["mask_x"].items():
        print(f"  mask_x[{k}]:", one(dict(shape=list(t.shape), dtype=str(t.dtype), sum=round(float(t.sum()), 2))))
    if rec["info"].get("official_stdout"):
        print("  official stdout:", rec["info"]["official_stdout"])
    if show_prompt:
        q = batch["question"][0]
        print("---- rendered prompt (official text_add_region_tokens + text_add_image_tokens; no chat template) ----")
        print(q)
        ids = lang_x[0].tolist()
        print(f"---- {len(ids)} token ids; first 8: {ids[:8]}; ids of <image>,</image>,<image0>,<region>,<region0>,"
              f"<region33>: {ods.text_tokenizer.convert_tokens_to_ids(['<image>', '</image>', '<image0>', '<region>', '<region0>', '<region33>'])}")
        logged = authors_logged_prompt(rec["volume"])
        if logged is not None:
            print(f"---- identical to the prompt the authors logged for {rec['volume']} "
                  f"(results/Reg2RG_radgenome/radgenome_combined_reports.csv): {q == logged}")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ctrate.add_common_args(ap)
    ap.add_argument("--manifest", default=str(DATA_DIR / "manifest.json"), help="written by run.sh prepare")
    ap.add_argument("--llama-dir", default=None, help="override manifest: official Llama-2-7b-chat-hf config/tokenizer dir")
    ap.add_argument("--mask-dir", default=None, help="override manifest: RadGenome valid_region_mask dir")
    ap.add_argument("--region-csv", default=None, help="override manifest: RadGenome validation_region_report.csv")
    ap.add_argument("--num-workers", type=int, default=4, help="DataLoader workers (official: 4)")
    ap.add_argument("--seed", type=int, default=20, help="official setup_seed(20); re-applied before every volume")
    ap.add_argument("--greedy", action="store_true",
                    help="ABLATION ONLY: greedy decoding. Default = official: generation_config.json of "
                         "Llama-2-7b-chat-hf (do_sample, T=0.6, top_p=0.9) + top_k=30, max_new_tokens=500")
    args = ap.parse_args()

    vols = ctrate.resolve_volumes(args)
    man = load_manifest(args.manifest) if Path(args.manifest).exists() or not args.dry_run else {}
    llama_dir = args.llama_dir or man.get("llama_dir")
    mask_dir = args.mask_dir or man.get("mask_dir")
    region_csv = args.region_csv or man.get("region_csv")
    if not (llama_dir and mask_dir and region_csv):
        raise SystemExit("[reg2rg] need llama_dir / mask_dir / region_csv (run.sh prepare, or pass the overrides)")
    tmproot = Path(os.environ.get("TMPDIR", str(WORK / "tmp" / ARM)))
    for d in tmproot.glob("reg2rg_vols_*"):          # leftovers of killed jobs (~100 MB per volume)
        try:
            os.kill(int(d.name.rsplit("_", 1)[1]), 0)
        except ProcessLookupError:
            shutil.rmtree(d, ignore_errors=True)
        except (ValueError, PermissionError):
            pass
    tmpdir = tmproot / f"reg2rg_vols_{os.getpid()}"
    tmpdir.mkdir(parents=True, exist_ok=True)
    cache_dir = WORK / "tmp" / ARM / "monai_cache"

    import torch
    import test_radgenome as official_test   # official module; runs setup_seed(20) at import

    ods = build_official_dataset(llama_dir, mask_dir, region_csv, cache_dir)

    if args.dry_run:
        ctrate.log(f"DRY RUN on {len(vols)} volume(s): local CT-RATE -> RadGenome preprocessing -> official "
                   f"Reg2RG dataset item -> official DataCollator (no weights, no generation)")
        ds = Reg2RGInputs(ods, vols, tmpdir, dry_run=True)
        workers = workers_ok(min(args.num_workers, len(vols)))
        shown = False
        for rec in make_loader(ds, workers):
            if "item" in rec:
                shown = describe_item(rec, ods, show_prompt=not shown) or shown
            else:
                print(f"== {rec['volume']}  (prep {rec['info'].get('prep_rg_s')}s)")
                print("  radgenome_volume (X,Y,Z HU):", json.dumps(rec["info"].get("radgenome_volume_stats")),
                      "| official grid:", rec["info"].get("official_shape_xyz"))
                print("  NOTE:", rec.get("error"), ("\n" + rec["traceback"]) if rec.get("traceback") else "")
        try:
            tmpdir.rmdir()
        except OSError:
            pass
        return 0

    out_dir = args.out_dir or str(ctrate.results_dir(ARM))
    writer = ctrate.ReportWriter(out_dir, ARM, tag=ctrate.part_tag(args.shard, args.limit, args.volumes))
    todo = writer.todo(vols)
    ctrate.log(f"{len(vols)} volumes selected, {len(vols) - len(todo)} already done, {len(todo)} to run -> {writer.csv_path}")
    if not todo:
        return 0
    if not torch.cuda.is_available():
        raise SystemExit("[reg2rg] CUDA not available (run via `run.sh infer <gpu>`)")

    # DataLoader workers fork here, before the 13.7 GB checkpoint is in host RAM.
    loader_it = iter(make_loader(Reg2RGInputs(ods, todo, tmpdir), workers_ok(args.num_workers)))
    model = build_model(llama_dir, man["vit3d"], man["perceiver"], man["ckpt"])
    gen_cfg = model.lang_model.base_model.model.generation_config
    if args.greedy:
        gen_cfg.do_sample = False
    decoding = dict(OFFICIAL_DECODING, do_sample=gen_cfg.do_sample, temperature=gen_cfg.temperature,
                    top_p=gen_cfg.top_p, seed=args.seed, greedy_ablation=bool(args.greedy))
    ctrate.log(f"decoding: {decoding}")
    ctrate.log(f"GPU memory after load: {torch.cuda.memory_allocated() / 2**30:.1f} GiB")

    n_ok = n_fail = consecutive = n_prompt_diff = 0
    t_job = time.time()
    for k, rec in enumerate(loader_it, 1):
        v = rec["volume"]
        try:
            if "error" in rec:
                raise _InputError(rec["error"] + ("\n" + rec["traceback"] if rec.get("traceback") else ""))
            batch = official_test.DataCollator()([rec["item"]])
            lang_x = batch["lang_x"].cuda()
            vision_x = {a: t.cuda() for a, t in batch["vision_x"].items()}
            mask_x = {a: t.cuda() for a, t in batch["mask_x"].items()}
            region2area = batch["region2area"]
            official_test.setup_seed(args.seed)
            t0 = time.time()
            pred = model.generate(lang_x, vision_x, mask_x, region2area)[0]
            gen_s = time.time() - t0
            report = official_whole_report(pred)
            logged = authors_logged_prompt(v)
            same_prompt = None if logged is None else (batch["question"][0] == logged)
            n_prompt_diff += same_prompt is False
            writer.write(v, report, raw=pred, seconds=round(gen_s, 2), prep_seconds=rec["info"].get("prep_s"),
                         region2area=region2area[0], n_prompt_tokens=int(lang_x.shape[1]),
                         prompt_matches_authors=same_prompt, grid_override=rec["info"].get("grid_override"),
                         decoding=decoding)
            n_ok += 1
            consecutive = 0
            del batch, lang_x, vision_x, mask_x
            el = time.time() - t_job
            ctrate.log(f"[{k}/{len(todo)}] {v}: {len(report.split())} words, gen {gen_s:.1f}s, "
                       f"prep {rec['info'].get('prep_s')}s, regions {len(region2area[0])}, "
                       f"avg {el / k:.1f}s/vol, ETA {(len(todo) - k) * el / k / 3600:.2f}h")
        except Exception as e:  # noqa: BLE001
            n_fail += 1
            consecutive += 1
            ctrate.log(f"[{k}/{len(todo)}] FAILED {v}: {type(e).__name__}: {str(e)[:2000]}")
            if not isinstance(e, _InputError):
                traceback.print_exc()
            if isinstance(e, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
            if consecutive >= MAX_CONSECUTIVE_FAILURES:
                ctrate.log(f"ABORT: {consecutive} consecutive failures")
                writer.close()
                return 2
    writer.close()
    try:
        tmpdir.rmdir()
    except OSError:
        pass
    ctrate.log(f"done: {n_ok} ok, {n_fail} failed in {(time.time() - t_job) / 3600:.2f}h -> {writer.csv_path}; "
               f"prompts differing from the authors' logged prompt: {n_prompt_diff}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
