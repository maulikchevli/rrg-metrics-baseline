#!/usr/bin/env python
"""No-weights / no-GPU checks of the Astra runner (`bash run.sh selfcheck`). CPU only.

  1. prompt: official AstraInference._prompt_for("chest") rendered + tokenized exactly as in
     generate_report (fast tokenizer; also compared with the slow tokenizer of the offload variant)
  2. decoding: effective GenerationConfig = Qwen generation_config.json + the official generate() kwargs
  3. checkpoint: key/shape skeleton of the official model vs the released checkpoint
     (prepared file if available, else the key dump read remotely by range requests)
  4. preprocessing: official load_ct == SFT/RL training transforms (ImageTransforms_merlin_chest,
     extracted verbatim from sft/ and r1_v/ data_helper.py) == offload variant (allow_smaller=False)
  5. input source: RadGenome volume == trilinear-resize(RAS flip of the CT-RATE volume) (if available)
  6. end-to-end: official encode_img + generate_report with real-size random Merlin + Perceiver and
     a tiny random Qwen2.5-VL LM (transformers 4.50.0 generate path, logits processors, decoding)
  7. infer.run() loop (writer, prefetch, failures, abort, resume) with that tiny model
  8. (--fake-weights) infer.load_model() + run() with fake 1-layer bf16 weights in the released layout
"""
from __future__ import annotations

import argparse
import ast
import copy
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import astra_lib as L  # noqa: E402
from common.ctrate import volume_path, log  # noqa: E402

KEYS_JSON = L.HF_SMALL / "astra_ctrg" / "converted_weights.keys.json"


def check_prompt(off):
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(str(L.QWEN_SMALL), trust_remote_code=True)   # as infer_one_ct.py:295
    tok = proc.tokenizer
    prompt = off.AstraInference._prompt_for(off.AstraInference, L.REGION)
    tok.padding_side = "left"
    enc = tok([prompt], return_tensors="pt", padding="longest", truncation=False, add_special_tokens=False)
    ids = enc.input_ids[0]
    pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
    n_img = int((ids == pad_id).sum())
    shown = prompt.replace("<|image_pad|>" * 32, "<|image_pad|>x32")
    print("---- rendered prompt (32 x <|image_pad|> collapsed) ----\n" + shown + "\n----")
    print(f"tokens: {len(ids)} | <|image_pad|> id {pad_id} x {n_img} at positions {int((ids == pad_id).nonzero()[0])}"
          f"..{int((ids == pad_id).nonzero()[-1])} | attention_mask all ones: {bool(enc.attention_mask.all())}")
    print("first ids:", ids[:12].tolist(), "| last ids:", ids[-8:].tolist())
    assert n_img == 32
    assert tok.decode(ids, skip_special_tokens=False) == prompt
    slow = AutoProcessor.from_pretrained(str(L.QWEN_SMALL), trust_remote_code=True, use_fast=False).tokenizer
    slow.padding_side = "left"
    ids_slow = slow([prompt], return_tensors="pt", padding="longest", truncation=False,
                    add_special_tokens=False).input_ids[0]
    print("slow tokenizer (offload variant) gives identical ids:", bool((ids_slow == ids).all()) and len(ids_slow) == len(ids))
    print(f"tokenizer: eos {tok.eos_token!r}={tok.eos_token_id} pad {tok.pad_token!r}={tok.pad_token_id}")
    return proc


def check_decoding():
    from transformers import GenerationConfig
    gc = GenerationConfig.from_pretrained(str(L.QWEN_SMALL))
    print("generation_config.json:", json.dumps({k: v for k, v in gc.to_diff_dict().items()}, sort_keys=True))
    eff = copy.deepcopy(gc)
    eff.update(min_new_tokens=L.MIN_NEW_TOKENS, max_new_tokens=L.MAX_NEW_TOKENS, do_sample=False)  # infer_one_ct.py:462-468
    keep = ["do_sample", "num_beams", "repetition_penalty", "min_new_tokens", "max_new_tokens", "eos_token_id",
            "pad_token_id", "bos_token_id", "temperature", "top_p", "top_k", "no_repeat_ngram_size", "length_penalty"]
    print("effective (official kwargs merged):", json.dumps({k: getattr(eff, k) for k in keep}))
    print("  -> greedy; temperature/top_p/top_k are ignored when do_sample=False")


def check_checkpoint(man):
    exp = L.skeleton_state_shapes(L.QWEN_SMALL, use_lora=False)
    if man and man.get("astra", {}).get("complete"):
        src = man["astra"]["file"]["path"]
        act = {k: tuple(v.shape) for k, v in L.checkpoint_state(src).items()}
    else:
        src = f"{KEYS_JSON} (remote key dump of {L.ASTRA['repo']}/{L.ASTRA['file']} @ {L.ASTRA['rev'][:10]})"
        act = {k: tuple(v["shape"]) for k, v in json.loads(KEYS_JSON.read_text()).items()}
    r = L.compare_state(exp, act)
    print(f"checkpoint {src}: {len(act)} tensors; official model (use_lora=False): {len(exp)} keys "
          f"(incl. alias {sorted(L.ALIAS_KEYS)}) -> missing {len(r['missing'])}, unexpected {len(r['unexpected'])}, "
          f"shape mismatches {len(r['mismatched'])}")
    groups = {}
    for k in act:
        g = k.split(".")[0]
        groups[g] = groups.get(g, 0) + 1
    print("  checkpoint tensors per top-level module:", groups)
    assert not any(r.values())
    if os.environ.get("ASTRA_SELFCHECK_LORA", "1") == "1":
        exp_l = L.skeleton_state_shapes(L.QWEN_SMALL, use_lora=True)
        rl = L.compare_state(exp_l, act)
        print(f"  with the demo's default use_lora=True instead: missing {len(rl['missing'])}, unexpected "
              f"{len(rl['unexpected'])} (e.g. {rl['unexpected'][:1]}) -> load_state_dict(strict=False) would "
              f"silently keep the base Qwen weights; hence use_lora=False (= the demo's --no-lora)")


def official_transform_from_source(path, name="ImageTransforms_merlin_chest"):
    """Build `name` by executing its verbatim definition (and `threshold`) from an official file."""
    tree = ast.parse(Path(path).read_text())
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "threshold"]
    body += [n for n in tree.body if isinstance(n, ast.Assign)
             and any(getattr(t, "id", None) == name for t in n.targets)]
    assert len(body) == 2, f"{name}/threshold not found in {path}"
    ns = {}
    exec("from monai.transforms import *", ns)     # the files import these names from monai.transforms
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), ns)
    return ns[name]


def check_preprocessing(off, vols, rg_root):
    import torch
    spec = importlib.util.spec_from_file_location("infer_one_ct_offload", L.REPO_DIR / "infer_one_ct_offload.py")
    off2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(off2)
    train_tfs = {
        "sft/dataset/data_helper.py": official_transform_from_source(L.REPO_DIR / "sft/dataset/data_helper.py"),
        "r1_v/.../open_r1/data_helper.py": official_transform_from_source(
            L.REPO_DIR / "r1_v/src/r1-v/open_r1/data_helper.py"),
    }
    for v in vols:
        paths = [("ctrate", volume_path(v))]
        if rg_root and (Path(rg_root) / L.radgenome_relpath(v)).is_file():
            paths.append(("radgenome", Path(rg_root) / L.radgenome_relpath(v)))
        for src, p in paths:
            ref = off.load_ct(Path(p), "chest")[0]                          # [1,224,224,160]
            res = {}
            for name, tf in train_tfs.items():                              # usage: torch.Tensor(tf(datalist)[0]['image'])
                out = torch.Tensor(tf([{"image": str(p)}])[0]["image"])
                res[name] = bool(torch.equal(out, ref.as_tensor() if hasattr(ref, "as_tensor") else ref))
            out2 = torch.as_tensor(off2.build_preprocess("chest")({"image": str(p)})["image"], dtype=torch.float32)
            res["infer_one_ct_offload.py (allow_smaller=False)"] = bool(torch.equal(out2, ref))
            print(f"{v} [{src}] official load_ct == {res}")
            assert all(res.values())


def check_radgenome_relation(vols, rg_root):
    import numpy as np
    import nibabel as nib
    import torch
    import torch.nn.functional as F
    for v in vols:
        p = Path(rg_root) / L.radgenome_relpath(v) if rg_root else None
        if not p or not p.is_file():
            print(f"{v}: no RadGenome file available, skipped")
            continue
        a = np.asanyarray(nib.load(str(volume_path(v))).dataobj).astype(np.float32)
        b = np.asanyarray(nib.load(str(p)).dataobj)
        ras = np.ascontiguousarray(a[::-1, ::-1, :])        # LPS-stored CT-RATE array -> RAS order
        r = F.interpolate(torch.from_numpy(ras)[None, None], size=b.shape, mode="trilinear",
                          align_corners=False)[0, 0].numpy()   # RadGenome resize_array()
        print(f"{v}: RadGenome {b.shape} vs trilinear-resize(RAS(CT-RATE {a.shape})): max|d| "
              f"{np.abs(r - b).max():.4g} HU, mean|d| {np.abs(r - b).mean():.3g} HU")


def check_end_to_end(off, proc, vol_path):
    """Official encode_img / _prompt_for / generate_report on a real preprocessed volume with random
    real-size Merlin + Perceiver and a tiny random Qwen2.5-VL language model (CPU, fp32)."""
    import torch
    from torch import nn
    from transformers import GenerationConfig, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    sys.path.insert(0, str(L.REPO_DIR / "Merlin-main"))
    from merlin.models.build import MerlinArchitecture
    import infer as runner

    class MerlinShell(nn.Module):                     # = merlin.models.load.Merlin without the weight download
        def __init__(self):
            super().__init__()
            self.model = MerlinArchitecture(ImageEmbedding=True)

        def forward(self, *x):
            return self.model(*x)

    torch.manual_seed(0)
    h = 64
    cfg = Qwen2_5_VLConfig(vocab_size=152064, hidden_size=h, intermediate_size=128, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                           rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]}, tie_word_embeddings=False,
                           vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2,
                                          "out_hidden_size": h, "fullatt_block_indexes": [0]},
                           bos_token_id=151643, eos_token_id=151645, image_token_id=151655, video_token_id=151656,
                           vision_start_token_id=151652, vision_end_token_id=151653)
    lm = Qwen2_5_VLForConditionalGeneration(cfg).eval()
    lm.generation_config = GenerationConfig.from_pretrained(str(L.QWEN_SMALL))   # what from_pretrained would load
    del lm.visual
    m = off.AstraInference.__new__(off.AstraInference)
    nn.Module.__init__(m)
    m.visual_encoder = MerlinShell()
    m.qwen_processor = proc
    m.tokenizer = proc.tokenizer
    m.language_model = lm
    m.embed_tokens = lm.get_input_embeddings()
    m.perceiver = off.PerceiverResampler(dim=2048, dim_head=256, heads=8, num_latents=32)
    m.llama_proj = nn.Linear(2048, h)
    m.layer_norm = nn.LayerNorm(h)
    m.eval()

    feat = {}
    def hook(mod, inp, out):                          # must return None (a value would replace the output)
        feat["merlin"] = tuple(out.shape)

    m.visual_encoder.register_forward_hook(hook)
    procs = {}
    orig_glp = lm._get_logits_processor

    def glp(*a, **k):
        out = orig_glp(*a, **k)
        procs["list"] = [f"{type(p).__name__}" + (f"(penalty={p.penalty})" if hasattr(p, "penalty") else "")
                         for p in out]
        return out

    lm._get_logits_processor = glp
    cap = runner.install_generate_capture(m)
    img_meta = off.load_ct(Path(vol_path), "chest")          # MetaTensor, exactly as the official main()
    img_plain = img_meta.as_tensor() if hasattr(img_meta, "as_tensor") else img_meta
    outs = []
    for name, img in (("MetaTensor", img_meta), ("plain tensor", img_plain)):
        t = time.time()
        rep = m.generate_report(img, region="chest", min_new_tokens=L.MIN_NEW_TOKENS, max_new_tokens=8)
        ids = cap.pop("ids")
        outs.append(ids)
        print(f"  {name}: merlin features {feat.get('merlin')} -> {feat['merlin'][2] * feat['merlin'][3] * feat['merlin'][4]}"
              f" tokens of dim {feat['merlin'][1]}; generated {tuple(ids.shape)} ids in {time.time() - t:.0f}s "
              f"(random weights): {rep[:60]!r}")
    print("  logits processors used by the official generate():", procs.get("list"))
    print("  MetaTensor input and plain-tensor input give identical ids:", bool(torch.equal(outs[0], outs[1])))
    assert torch.equal(outs[0], outs[1])
    del lm.generate, lm._get_logits_processor           # drop the test wrappers again
    return m


def check_runner_loop(off, m, vols):
    """infer.run() itself (writer, prefetch, capture, stop reason, failures, abort, resume) on CPU
    with the tiny model from check 6 standing in for the 7B model."""
    import csv
    import shutil
    import infer as runner
    from common.ctrate import ReportWriter, merge_parts
    out = L.WORK / "tmp" / L.ARM / "selfcheck_run"
    shutil.rmtree(out, ignore_errors=True)
    args = argparse.Namespace(source="ctrate", radgenome_root=None, min_new_tokens=L.MIN_NEW_TOKENS,
                              max_new_tokens=8, dtype="float32", prefetch=2, cpu_threads=16)
    orig = runner.load_model
    runner.load_model = lambda man, device, dtype: (m, off)
    try:
        bogus = "valid_999999_z_1.nii.gz"
        w = ReportWriter(out, L.ARM, tag="selfcheck")
        rc = runner.run(args, w.todo([vols[0], bogus, vols[1]]), None, w, device="cpu")
        w.close()
        rows = list(csv.DictReader(open(w.csv_path)))
        raws = [json.loads(x) for x in open(w.raw_path)]
        errs = [json.loads(x) for x in open(w.parts / "selfcheck.errors.jsonl")]
        print(f"  run() rc={rc}; csv rows {[r['VolumeName'] for r in rows]}; errors {[e['VolumeName'] for e in errs]}")
        print("  raw record keys:", sorted(raws[0]), "| stop:", raws[0]["stop"], "| n_new_tokens:", raws[0]["n_new_tokens"])
        assert rc == 3 and len(rows) == 2 and len(errs) == 1 and errs[0]["VolumeName"] == bogus
        w = ReportWriter(out, L.ARM, tag="selfcheck")
        left = w.todo([vols[0], bogus, vols[1]])
        print("  resume todo:", left)
        assert left == [bogus]
        rc = runner.run(args, w.todo([f"valid_99999{i}_z_1.nii.gz" for i in range(7)]), None, w, device="cpu")
        w.close()
        n_err = sum(1 for _ in open(w.parts / "selfcheck.errors.jsonl"))
        print(f"  7 unreadable volumes -> rc={rc} after {n_err - 1} attempts (abort at 5 consecutive failures)")
        assert rc == 1 and n_err == 1 + 5
        print("  merge:", merge_parts(out))
    finally:
        runner.load_model = orig


def check_fake_weights_load(vol):
    """infer.load_model() + infer.run() exactly as on the GPU, on CPU with fake weights: a Qwen2.5-VL
    snapshot with the real config except 1 decoder layer (hidden 3584, as AstraInference requires) and a
    converted_weights.pth with the released key layout. Exercises the official constructor (processor,
    from_pretrained, Merlin() incl. its offline checkpoint lookup), the three gates, the official
    loader, the embedding cast and generation in bf16. Needs the Merlin file in place (run.sh prepare,
    or prepare.prep_merlin); writes ~3.5 GB under _work/tmp/astra/fake_weights (deleted afterwards)."""
    import collections
    import shutil
    import torch
    from transformers import AutoConfig, Qwen2_5_VLForConditionalGeneration
    import infer as runner
    from common.ctrate import ReportWriter
    off = L.import_official()
    W = L.WORK / "tmp" / L.ARM / "fake_weights"
    shutil.rmtree(W, ignore_errors=True)
    qdir = W / "qwen"
    qdir.mkdir(parents=True)
    try:
        cfg = json.loads((L.QWEN_SMALL / "config.json").read_text())
        cfg["num_hidden_layers"] = 1
        cfg["vision_config"].update(depth=1, fullatt_block_indexes=[0])
        (qdir / "config.json").write_text(json.dumps(cfg))
        torch.manual_seed(0)
        lm = Qwen2_5_VLForConditionalGeneration(AutoConfig.from_pretrained(str(qdir))).to(torch.bfloat16)
        lm.save_pretrained(str(qdir), safe_serialization=True)
        for f in ("generation_config.json", "preprocessor_config.json", "chat_template.json", "tokenizer.json",
                  "tokenizer_config.json", "vocab.json", "merges.txt"):
            shutil.copy(L.QWEN_SMALL / f, qdir / f)            # as in the real snapshot
        sd = collections.OrderedDict(("language_model." + k, v) for k, v in lm.state_dict().items()
                                     if not k.startswith("visual."))
        del lm
        sys.path.insert(0, str(L.REPO_DIR / "Merlin-main"))
        from merlin.models.build import MerlinArchitecture
        parts = {"visual_encoder.model.": MerlinArchitecture(ImageEmbedding=True),
                 "perceiver.": off.PerceiverResampler(dim=2048, dim_head=256, heads=8, num_latents=32),
                 "llama_proj.": torch.nn.Linear(2048, 3584), "layer_norm.": torch.nn.LayerNorm(3584)}
        for pre, mod in parts.items():
            for k, v in mod.state_dict().items():
                sd[pre + k] = v.to(torch.bfloat16) if v.is_floating_point() else v
        ck = W / "converted_weights.pth"
        torch.save(sd, ck)
        del sd
        man = {"qwen": {"dir": str(qdir), "files": {}, "complete": True},
               "astra": {"file": {"path": str(ck)}, "complete": True},
               "merlin": {"official_path": str(L.MERLIN_OFFICIAL_DIR / L.MERLIN["file"]), "complete": True}}
        orig_load = torch.load

        def cpu_load(*a, **k):         # Merlin's file holds cuda:0 storages; this box has no GPU
            k.setdefault("map_location", "cpu")
            return orig_load(*a, **k)

        torch.load = cpu_load
        try:
            model, off2 = runner.load_model(man, torch.device("cpu"), torch.bfloat16)
        finally:
            torch.load = orig_load
        print(f"  load_model OK: LLM {model.language_model.dtype}, Perceiver {model.perceiver.latents.dtype}, "
              f"Merlin {next(model.visual_encoder.parameters()).dtype}, "
              f"repetition_penalty {model.language_model.generation_config.repetition_penalty}")
        orig = runner.load_model
        runner.load_model = lambda man_, device, dtype: (model, off2)
        try:
            args = argparse.Namespace(source="ctrate", radgenome_root=None, min_new_tokens=L.MIN_NEW_TOKENS,
                                      max_new_tokens=4, dtype="bfloat16", prefetch=1, cpu_threads=16)
            w = ReportWriter(W / "run", L.ARM, tag="fake")
            rc = runner.run(args, w.todo([vol]), man, w, device="cpu")
            w.close()
        finally:
            runner.load_model = orig
        rec = json.loads(open(w.raw_path).readline())
        print(f"  run() rc={rc}: {rec['n_new_tokens']} tokens, stop={rec['stop']} (random weights)")
        assert rc == 0
    finally:
        shutil.rmtree(W, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--volumes", default="valid_1000_a_1.nii.gz,valid_787_d_1.nii.gz")
    ap.add_argument("--radgenome-root", default=None, help="mirror with dataset/valid_preprocessed/ (else manifest)")
    ap.add_argument("--skip-e2e", action="store_true")
    ap.add_argument("--fake-weights", action="store_true",
                    help="also run infer.load_model + run() with fake 1-layer weights (~3.5 GB temp, ~1 min)")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(min(32, os.cpu_count() or 1))
    off = L.import_official()
    man = L.load_manifest()
    vols = [v.strip() for v in args.volumes.split(",") if v.strip()]
    rg_root = args.radgenome_root
    if not rg_root and man and man.get("radgenome", {}).get("files"):
        rec = man["radgenome"]["files"].get(vols[0])
        rel = L.radgenome_relpath(vols[0])
        if rec and rec["path"].endswith(rel):   # .../snapshots/<rev>/<rel> -> snapshot root
            rg_root = rec["path"][: -len(rel)]
    print(f"env: {L.env_report()}")
    log("1) prompt");                     proc = check_prompt(off)
    log("2) decoding");                   check_decoding()
    log("3) checkpoint keys");            check_checkpoint(man)
    log("4) preprocessing equality");     check_preprocessing(off, vols, rg_root)
    log("5) RadGenome relation");         check_radgenome_relation(vols, rg_root)
    if not args.skip_e2e:
        log("6) end-to-end official generate path (tiny random LM, CPU)")
        m = check_end_to_end(off, proc, volume_path(vols[0]))
        log("7) runner loop (infer.run on CPU with the tiny model)")
        check_runner_loop(off, m, vols)
    if args.fake_weights:
        log("8) infer.load_model + run() with fake weights (CPU, bf16)")
        check_fake_weights_load(vols[0])
    log("selfcheck OK")


if __name__ == "__main__":
    main()
