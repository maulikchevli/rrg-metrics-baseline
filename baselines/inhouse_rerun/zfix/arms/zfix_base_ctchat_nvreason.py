"""zfix re-run of two stored in-house baselines (phase 1: test cohort, 2,953 volumes), job group "zfix_base":

  ct_chat_zfix      CT-CHAT       replaces stored ct_chat       the run_ct_chat_inhouse.py (evaluation .venv), stored recipe
  nvreason_ct_zfix  NV-Reason-CT  replaces stored nvreason_ct   lexpert scripts.nvreasonct_report_gen (lexpert .venv), the
                                                                paper's CT-RATE recipe (thinking on, 2,048 tokens, Findings +
                                                                Impression extraction; user decision 2026-11-23)

The single orientation change (both): the affine each runner builds from the NPZ direction goes through
inhouse_rerun/orient.fix_affine(affine, accnr) (third column negated where orientation/zfix.tsv says flip_z=1), so the
runners' own header-based reorientation (MONAI Orientation 'SLP' / the author's Orientationd 'LPS') gives the CT-RATE layout.
Details, recipes, memory / time evidence and the tests: zfix/base_ctchat_nvreason/README.md and the runners' docstrings
(zfix/base_ctchat_nvreason/ct_chat_zfix.py, nvreason_zfix.py, tools.py).

Jobs (deps)
  zfix_base.ctchat.smoke        GPU 22  pick.smoke_volumes() (flip_z=1 L,P,I '-' name, flip_z=0 L,P,S, odd header): probe
                                        (orientation signature of the real CT-CLIP input per volume: flip_z, header / used axis
                                        codes, corrected vs header-based input = identical / S mirror, content cue vs the CT-RATE
                                        path), encode + generate (strict) -> <work>/zfix_base/smoke/ct_chat_zfix, then
                                        tools.py smoke-check (3 English reports, provenance flip_z == table, mirror relation,
                                        GPU peaks recorded). Image-derived files -> <derived>/zfix_base_ctchat_nvreason/ct_chat_zfix/smoke.
                                        Done = smoke.ok stamped with the zfix table's sha256 and the current pick.
  zfix_base.ctchat.encode.s<i>  GPU 14  (smoke) CTViT embeddings of cohort[i::n] -> <derived>/zfix_base_ctchat_nvreason/ct_chat_zfix/
                                        embeddings + provenance parts/encode_<i>of<n>.jsonl; re-run once when volumes failed
  zfix_base.ctchat.gen.s<i>     GPU 22  (encode.s<i>) CT-CHAT reports, batch 4, greedy, 512 tokens -> parts/<i>of<n>.csv
  zfix_base.ctchat.merge        CPU     (gen.*, vista_zfix.sanity) coverage (>= 99.5%) + zfix + recipe checks ->
                                        runs/external_baselines/inhouse/ct_chat_zfix/{reports.csv, rate_arm.csv, merge_check.json,
                                        missing.tsv}
  zfix_base.nvreason.smoke      GPU 22  as the CT-CHAT smoke (probe gate on the oriented 2 mm stage before the anatomy crop;
                                        the model input's mirror relation is recorded too), generation of the 3 volumes with
                                        the shard recipe, Findings+Impression extraction, smoke-check (also the recipe)
  zfix_base.nvreason.gen.s<i>   GPU 22  (smoke) ++shard=i ++num_shards=n -> raw/shards/nvreasonct_shard<i>_of<n>.jsonl; up to
                                        3 runs while volumes fail (a volume failing twice becomes a recorded failure)
  zfix_base.nvreason.merge      CPU     (gen.*, vista_zfix.sanity) scripts.nvreasonct_report_merge, then the extraction of
                                        rerun_fix/run_all.sh merge_nv + coverage / zfix / recipe checks -> inhouse/nvreason_ct_zfix/..
Shard done = every volume of cohort[i::n] has its output made under the table's current flip_z decision, or is a tolerated
recorded failure (inhouse_rerun/shard_failures.py: 2 failed runs, <= max(1, 1%) of the shard; ZFIX_BASE_ALLOW_MISSING=<n>
raises the cap); progress prints <done>/<total>. Merges accept <= max(1, 0.5%) of 2,953 missing (14).

Memory (gpu_gb, GiB) - no measured peak of these runners exists in any log (the stored runs logged none); budgets from the
launch reservations the same code ran under plus the weights + KV arithmetic, and every smoke records the real peak
(torch max_memory_reserved + nvidia-smi per-process samples) in its run records / smoke.json for the first hour:
  CT-CHAT generate 22: Llama-3.1-8B bf16/fp16 weights 16.1 GB + projector / non-LoRA weights (1.1 GB file) after the LoRA
    merge; KV for batch 4 x (256 image tokens + ~40 prompt + 512 new) x 128 KiB/token = 0.4 GB; run_inhouse_eval.sh budgets
    'CT-CHAT ~20 GB' (1 CT-CHAT + 1 Merlin per GPU ran 2026-05-24), rerun_fix/run_all.sh reserved 32 GB for encode+generate.
  CT-CHAT encode 14: CTViT 120 MB weights; 240x480x480 input (221 MB fp32) and attention over 24 frames x 576 tokens; MONAI
    resampling of an in-house volume on the GPU (< 1 GB); the estimator's 12 GB plus margin.
  NV-Reason-CT 22: 10.6 GB bf16 checkpoint; KV of 8 full-attention layers x 4 KV heads x 256 dims = 32 KiB/token x 4 x
    (13,824 image + ~40 + 2,048) tokens = 2.1 GB; prefill activations for 4 x 13.9k tokens 2-4 GB; rerun_fix/run_all.sh ran
    this recipe (thinking on, 2,048 tokens) with 22 GB per shard, 2 shards per GPU, 2026-10-12.
Time (measured): CT-CHAT encode 0.69 s/volume/process (2026-05-24, 4 processes: 2,999 embeddings in 8.6 min), generate 5.3
  s/batch of 4 alone and 9.5-10 s/batch shared (2026-10-12 CT-RATE, 1,564 reports in 53 min); NV-Reason-CT thinking on 5.51
  s/scan alone, 8.2-9.2 s/scan with 2 per GPU (2026-10-08 / 10-12 CT-RATE logs). Shards: CT-CHAT 2 x 1,477 volumes (encode
  ~0.3 h alone / ~0.6 h shared, generate ~0.55 h alone / ~1.0 h shared), NV 6 x 492 scans (~0.75 h alone, 1.1-1.6 h shared).
  About 2.3 (CT-CHAT) + 5-7.5 (NV) GPU process-hours; ~1.5-2 h wall on 4 shared GPUs after the smokes.
Suggested orchestrate.EST_HOURS lines: EST_HOURS (below).

Data governance: every job exports TMPDIR/TEMP/TMP = <derived>/zfix_base_ctchat_nvreason/tmp with umask 007; embeddings, probe PNGs and
S profiles go under <derived>/zfix_base_ctchat_nvreason/; text (reports, provenance, failure / run records, logs) under runs/.
Nothing is written into the trees: hydra.run.dir and output_dir point into the new out dir, python runs with -B.

cfg extras (optional): zfix_base_ct_shards (2), zfix_base_nv_shards (6), zfix_base_gpu_gb (dict: ct_smoke, ct_encode,
ct_gen, nv), zfix_job / zfix_deps (jobs that (re)build cfg["zfix"]; the smokes wait for them).
"""
from __future__ import annotations

import shlex
import sys
from pathlib import Path

# baselines/ = the first parent holding inhouse_rerun/jobspec.py (works from zfix/arms/, a symlink or a copy in arms/)
_EB = str(next(p for p in Path(__file__).resolve().parents if (p / "inhouse_rerun" / "jobspec.py").is_file()))
if _EB not in sys.path:
    sys.path.insert(0, _EB)
from inhouse_rerun import registry  # noqa: E402
from inhouse_rerun.jobspec import Job  # noqa: E402

GROUP = "zfix_base"
COMPONENT = "zfix_base_ctchat_nvreason"                              # <derived>/<COMPONENT>/...
STEM_CT, STEM_NV = "ct_chat_zfix", "nvreason_ct_zfix"
MERGE_CT, MERGE_NV = "zfix_base.ctchat.merge", "zfix_base.nvreason.merge"
EVAL = "/workspace/code/evaluation"
LX = "/workspace/third_party/lexpert"
CK = "/workspace/data"
CT_MODEL = f"{CK}/models/CT-CHAT/llama_3.1_8b"
CT_BASE = f"{CK}/Meta-Llama-3.1-8B-Instruct"
CT_ENCODER = f"{CK}/clip_visual_encoder.pth"
NV_HF_HOME = "/workspace/.cache/huggingface"             # holds models--nvidia--NV-Reason-CT @ 386b93e (refs/main)
ORIENT_GATE = "vista_zfix.sanity"
CT_SHARDS, NV_SHARDS = 2, 6
GPU_GB = {"ct_smoke": 22.0, "ct_encode": 14.0, "ct_gen": 22.0, "nv": 22.0}
EST_HOURS = [(r"^zfix_base\.ctchat\.smoke$", 0.25), (r"^zfix_base\.ctchat\.encode\.", 0.5),
             (r"^zfix_base\.ctchat\.gen\.", 1.0), (r"^zfix_base\.nvreason\.smoke$", 0.3),
             (r"^zfix_base\.nvreason\.gen\.", 1.3), (r"^zfix_base\.", 0.02)]


def out_dir(stem):
    """Text out dir of a stem, computed like registry.out_dir without needing an entry in registry.ARMS."""
    return registry.RUNS / "inhouse" / stem


def jobs(cfg):
    q = lambda p: shlex.quote(str(p))  # noqa: E731
    base = Path(cfg["eb"]) / "inhouse_rerun" / "zfix" / "base_ctchat_nvreason"
    tools, w_ct, w_nv = base / "tools.py", base / "ct_chat_zfix.py", base / "nvreason_zfix.py"
    zfix = cfg["zfix"]
    work, derived = Path(cfg["work"]), Path(cfg["derived"])
    o_ct, o_nv = out_dir(STEM_CT), out_dir(STEM_NV)
    d_ct, d_nv = derived / COMPONENT / STEM_CT, derived / COMPONENT / STEM_NV
    emb = d_ct / "embeddings"
    s_ct, s_nv = work / "zfix_base" / "smoke" / STEM_CT, work / "zfix_base" / "smoke" / STEM_NV
    tmp = derived / COMPONENT / "tmp"
    n_ct = int(cfg.get("zfix_base_ct_shards", CT_SHARDS))
    n_nv = int(cfg.get("zfix_base_nv_shards", NV_SHARDS))
    gb = {**GPU_GB, **(cfg.get("zfix_base_gpu_gb") or {})}
    zdeps = list(cfg.get("zfix_deps") or ([cfg["zfix_job"]] if cfg.get("zfix_job") else []))
    t3 = f"python3 {q(tools)}"                                     # stdlib CLI (done / progress / merge)
    common = [
        "set -euo pipefail",
        "unset PYTHONPATH PYTHONHOME",
        "export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false",
        "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1",
        f"export INHOUSE_ZFIX_TABLE={q(zfix)}",
        'test -s "$INHOUSE_ZFIX_TABLE" || { echo "ERROR: orientation table $INHOUSE_ZFIX_TABLE missing" >&2; exit 2; }',
        "umask 007                                       # in-house image-derived files: group-only",
        f"export TMPDIR={q(tmp)}; export TEMP=\"$TMPDIR\" TMP=\"$TMPDIR\"   # restricted tree, not _work/tmp",
        'mkdir -p "$TMPDIR"; export MPLCONFIGDIR="$TMPDIR/mpl"',
        "export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8",
    ]
    env_ct = "\n".join(common + [
        f"cd {q(EVAL)}", f"PY={q(EVAL + '/.venv/bin/python')}",
        '[ -x "$PY" ] || { echo "ERROR: missing $PY" >&2; exit 2; }'])
    env_nv = "\n".join(common + [
        f"cd {q(LX)}", f"PY={q(LX + '/.venv/bin/python')}",
        '[ -x "$PY" ] || { echo "ERROR: missing $PY" >&2; exit 2; }',
        "unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE   # would override HF_HOME",
        f"export HF_HOME={q(NV_HF_HOME)}"])

    def fresh(*dirs):
        out = []
        for d in dirs:
            out += [f"rm -rf -- {q(str(d) + '.prev')}", f"if [ -e {q(d)} ]; then mv -- {q(d)} {q(str(d) + '.prev')}; fi",
                    f"mkdir -p {q(d)}"]
        return out

    def rerun(cmd, runs=2, what="volumes failed"):
        """cmd || rc; exit 1 (volumes failed, not yet tolerated) -> run again right away, up to `runs` runs."""
        return [f"for _run in $(seq 1 {runs}); do",
                f"  rc=0; {cmd} || rc=$?",
                '  [ "$rc" = 1 ] || break',
                f'  echo "[zfix_base] {what} (run $_run): running again"',
                "done",
                'echo "[zfix_base] runner exit $rc"',
                '[ "$rc" = 0 ] || exit "$rc"']

    J = []
    # ------------------------------------------------------------------------------------------------ CT-CHAT
    ct_gen_args = (f"--model-path {q(CT_MODEL)} --model-base {q(CT_BASE)} --device cuda:0 --batch-size 4 "
                   f"--max-new-tokens 512 --temperature 0.0")
    J.append(Job(
        name="zfix_base.ctchat.smoke", group=GROUP, deps=zdeps, gpu_gb=gb["ct_smoke"], retries=1,
        cmd="\n".join([env_ct, *fresh(s_ct, d_ct / "smoke"),
                       f'V=$({t3} smoke-volumes --zfix "$INHOUSE_ZFIX_TABLE")',
                       'echo "[zfix_base] CT-CHAT smoke volumes: $V"',
                       f'{t3} manifest --zfix "$INHOUSE_ZFIX_TABLE" --volumes="$V" --out {q(s_ct / "manifest.csv")}',
                       f'"$PY" -B {q(w_ct)} probe --manifest-csv {q(s_ct / "manifest.csv")} '
                       f'--out-json {q(s_ct / "orientation.json")} --dump-dir {q(d_ct / "smoke" / "probe")} '
                       f'--device cuda:0 || echo "[zfix_base] probe exit $? (smoke-check decides)"',
                       f'"$PY" -B {q(w_ct)} encode --manifest-csv {q(s_ct / "manifest.csv")} --encoder-ckpt {q(CT_ENCODER)} '
                       f'--output-dir {q(d_ct / "smoke" / "embeddings")} --device cuda:0 --num-workers 2 '
                       f'--zfix-out {q(s_ct)} --zfix-tag encode_smoke --zfix-strict || echo "[zfix_base] encode exit $?"',
                       f'"$PY" -B {q(w_ct)} generate --embeddings-dir {q(d_ct / "smoke" / "embeddings")} '
                       f'--manifest-csv {q(s_ct / "manifest.csv")} {ct_gen_args} --output-csv {q(s_ct / "parts" / "smoke.csv")} '
                       f'--zfix-out {q(s_ct)} --zfix-tag smoke --zfix-strict || echo "[zfix_base] generate exit $?"',
                       f'{t3} smoke-check --arm ctchat --dir {q(s_ct)} --zfix "$INHOUSE_ZFIX_TABLE" --volumes="$V"']),
        done=f"{t3} smoke-done --dir {q(s_ct)} --zfix {q(zfix)}",
        note="CT-CHAT in-house smoke (3 pick.smoke_volumes): orientation signature + encode + generate; gates its shards"))
    for i in range(n_ct):
        sh, tag = f"{i}/{n_ct}", f"{i}of{n_ct}"
        man = o_ct / "manifests" / f"{tag}.csv"
        mk = f'{t3} manifest --zfix "$INHOUSE_ZFIX_TABLE" --shard {sh} --out {q(man)}'
        enc = (f'"$PY" -B {q(w_ct)} encode --manifest-csv {q(man)} --encoder-ckpt {q(CT_ENCODER)} --output-dir {q(emb)} '
               f'--device cuda:0 --num-workers 8 --zfix-out {q(o_ct)} --zfix-tag encode_{tag}')
        J.append(Job(
            name=f"zfix_base.ctchat.encode.s{i}", group=GROUP, deps=["zfix_base.ctchat.smoke"], gpu_gb=gb["ct_encode"],
            retries=2,
            cmd="\n".join([env_ct, f"mkdir -p {q(emb)}", mk, *rerun(enc),
                           f'{t3} done --arm ctchat-encode --out {q(o_ct)} --emb {q(emb)} --zfix "$INHOUSE_ZFIX_TABLE" '
                           f'--shard {sh}']),
            done=f"{t3} done --arm ctchat-encode --out {q(o_ct)} --emb {q(emb)} --zfix {q(zfix)} --shard {sh} --quiet",
            progress=f"{t3} progress --arm ctchat-encode --out {q(o_ct)} --emb {q(emb)} --zfix {q(zfix)} --shard {sh}",
            note=f"CT-CHAT CTViT embeddings, shard {sh} (~{-(-2953 // n_ct)} volumes; exit 3 = stale embeddings)"))
        gen = (f'"$PY" -B {q(w_ct)} generate --embeddings-dir {q(emb)} --manifest-csv {q(man)} {ct_gen_args} '
               f'--output-csv {q(o_ct / "parts" / (tag + ".csv"))} --zfix-out {q(o_ct)} --zfix-tag {tag}')
        J.append(Job(
            name=f"zfix_base.ctchat.gen.s{i}", group=GROUP, deps=[f"zfix_base.ctchat.encode.s{i}"], gpu_gb=gb["ct_gen"],
            retries=2,
            cmd="\n".join([env_ct, mk, *rerun(gen),
                           f'{t3} done --arm ctchat-gen --out {q(o_ct)} --zfix "$INHOUSE_ZFIX_TABLE" --shard {sh}']),
            done=f"{t3} done --arm ctchat-gen --out {q(o_ct)} --zfix {q(zfix)} --shard {sh} --quiet",
            progress=f"{t3} progress --arm ctchat-gen --out {q(o_ct)} --zfix {q(zfix)} --shard {sh}",
            note=f"CT-CHAT reports, shard {sh} (batch 4, greedy, 512 tokens)"))
    J.append(Job(
        name=MERGE_CT, group=GROUP, deps=["zfix_base.ctchat.gen.*", ORIENT_GATE], retries=1,
        cmd="\n".join(["set -euo pipefail", f"{t3} merge --arm ctchat --out {q(o_ct)} --zfix {q(zfix)}"]),
        done=f"{t3} merged --arm ctchat --out {q(o_ct)} --zfix {q(zfix)} --quiet",
        note=f"{o_ct}/reports.csv + rate_arm.csv (>= 99.5% coverage, zfix + recipe checks); waits for the orientation gate"))
    # ------------------------------------------------------------------------------------------------ NV-Reason-CT
    J.append(Job(
        name="zfix_base.nvreason.smoke", group=GROUP, deps=zdeps, gpu_gb=gb["nv"], retries=1,
        cmd="\n".join([env_nv, *fresh(s_nv, d_nv / "smoke"),
                       f'V=$({t3} smoke-volumes --zfix "$INHOUSE_ZFIX_TABLE")',
                       'echo "[zfix_base] NV-Reason-CT smoke volumes: $V"',
                       f'"$PY" -B {q(w_nv)} probe --volumes="$V" --out-json {q(s_nv / "orientation.json")} '
                       f'--dump-dir {q(d_nv / "smoke" / "probe")} --device cuda:0 '
                       f'|| echo "[zfix_base] probe exit $? (smoke-check decides)"',
                       f'"$PY" -B {q(w_nv)} gen --out {q(s_nv)} --volumes="$V" --tag smoke --strict '
                       f'|| echo "[zfix_base] gen exit $?"',
                       f'{t3} nv-extract --raw {q(s_nv / "raw" / "nvreasonct_reports.jsonl")} '
                       f'--out {q(s_nv / "reports.csv")} --volumes="$V"',
                       f'{t3} smoke-check --arm nvreason --dir {q(s_nv)} --zfix "$INHOUSE_ZFIX_TABLE" --volumes="$V"']),
        done=f"{t3} smoke-done --dir {q(s_nv)} --zfix {q(zfix)}",
        note="NV-Reason-CT in-house smoke (3 pick.smoke_volumes): orientation signature + generation; gates its shards"))
    for i in range(n_nv):
        sh = f"{i}/{n_nv}"
        gen = f'"$PY" -B {q(w_nv)} gen --out {q(o_nv)} --shard {sh}'
        J.append(Job(
            name=f"zfix_base.nvreason.gen.s{i}", group=GROUP, deps=["zfix_base.nvreason.smoke"], gpu_gb=gb["nv"],
            retries=2,
            cmd="\n".join([env_nv, *rerun(gen, runs=3),
                           f'{t3} done --arm nvreason --out {q(o_nv)} --zfix "$INHOUSE_ZFIX_TABLE" --shard {sh}']),
            done=f"{t3} done --arm nvreason --out {q(o_nv)} --zfix {q(zfix)} --shard {sh} --quiet",
            progress=f"{t3} progress --arm nvreason --out {q(o_nv)} --zfix {q(zfix)} --shard {sh}",
            note=f"NV-Reason-CT reports, shard {sh} (~{-(-2953 // n_nv)} scans; thinking on, 2,048 tokens)"))
    J.append(Job(
        name=MERGE_NV, group=GROUP, deps=["zfix_base.nvreason.gen.*", ORIENT_GATE], retries=1,
        cmd="\n".join(["set -euo pipefail", "export PYTHONDONTWRITEBYTECODE=1",
                       f"(cd {q(LX)} && {q(LX + '/.venv/bin/python')} -B -m scripts.nvreasonct_report_merge "
                       f"--output_dir {q(o_nv / 'raw')})",
                       f"{t3} merge --arm nvreason --out {q(o_nv)} --zfix {q(zfix)}"]),
        done=f"{t3} merged --arm nvreason --out {q(o_nv)} --zfix {q(zfix)} --quiet",
        note=f"{o_nv}/reports.csv + rate_arm.csv (Findings+Impression as the CT-RATE row; >= 99.5%, zfix + recipe "
             f"checks); waits for the orientation gate"))
    return J
