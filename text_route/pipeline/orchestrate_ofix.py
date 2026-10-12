"""Overnight orchestrator: re-run every VISTA symbolic arm on orientation-fixed worksheets and score everything
(CI metrics, CTFB, German RATE-87 + CTFB, measurement, localization), keeping all 4 GPUs busy.

A job runs when its dependencies are done; GPU jobs get GPUs from a pool of 4 (critical path first; scoring jobs take
1 GPU while generation work remains, up to 4 afterwards). Every job has a done-check, so relaunching resumes.
GPU jobs wait until the in-house-baseline chain and its scoring have exited. State: runs/symbolic_ofix/orchestrator_state.json.
"""
import json
import os
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(CODE))
ROOT = f"{REPO}/runs/symbolic_ofix"
CT, IH, REP, CK, LOG = f"{ROOT}/ctrate", f"{ROOT}/inhouse", f"{ROOT}/reports", f"{ROOT}/ckpt", f"{ROOT}/logs"
MS = "/workspace/code/shared/segmentation_inhouse"
ARMDIR = f"/workspace/code/evaluation/inhouse_rate/arms"
GPUS = [0, 1, 2, 3]
DRY = os.environ.get("DRY") == "1"
os.makedirs(LOG, exist_ok=True)


def nrec(d):
    try:
        return sum(f.endswith(".json") for f in os.listdir(d))
    except FileNotFoundError:
        return 0


def has(p):
    return os.path.exists(p) and os.path.getsize(p) > 0


def json_has(p, key):
    try:
        return key in json.load(open(p))
    except Exception:  # noqa: BLE001
        return False


def loc_has(ds, arm):
    try:
        return arm in json.load(open(f"{REPO}/evaluation/scores/loc/bootstrap/loc_ci.json")).get(ds, {})
    except Exception:  # noqa: BLE001
        return False


JOBS = {}


def job(name, cmd, done, deps=(), gpus=0, maxg=None, prio=50, lock=None, gen=False, retries=1, final=False):
    JOBS[name] = dict(name=name, cmd=cmd, done=done, deps=list(deps), gpus=gpus, maxg=maxg or gpus, prio=prio, lock=lock,
                      gen=gen, retries=retries, final=final, state="pending", tries=0, alloc=[], start=None, end=None)


# ------------------------------------------------------------------ CPU: worksheets
MT = "/workspace/data/ct_rate/masks_symbolic_vista/manifest_train.csv"
RWC = "/workspace/code/text_route/report_writer/data/cohorts"
job("ct_records_train", f"OMP_NUM_THREADS=2 $PY -u $CODE/rebuild_records.py --manifest {MT} --out $CT/records_train_ml --workers 224",
    lambda: nrec(f"{CT}/records_train_ml") >= 24000)
job("ih_records_test", f"OMP_NUM_THREADS=2 $PY -u $CODE/rebuild_records.py --manifest {RWC}/inhouse_seg_manifest.csv --out $IH/records_test_v2 --workers 96",
    lambda: nrec(f"{IH}/records_test_v2") >= 2900)
job("ih_records_train", f"OMP_NUM_THREADS=2 $PY -u $CODE/rebuild_records.py --manifest {RWC}/inhouse_seg_manifest_train.csv --out $IH/records_train_v2 --workers 96",
    lambda: nrec(f"{IH}/records_train_v2") >= 2980, deps=["ih_records_test"])
job("ct_val_fixed", "$PY $VD_OLD/build_fixed_records.py $CT/records_val $CT/records_val_fixed",
    lambda: nrec(f"{CT}/records_val_fixed") >= 1564)
job("ct_sft", "$PY $CODE/prep_sft_ofix.py $CT/records_train_ml $CT", lambda: has(f"{CT}/sweep_n22914/train.jsonl"),
    deps=["ct_records_train"])
job("ih_test_fixed", "$PY $CODE/ih_prep_ofix.py fixed $IH/records_test_v2 $IH/records_test_fixed",
    lambda: nrec(f"{IH}/records_test_fixed") >= 2900, deps=["ih_records_test"])
job("ih_train_fixed", "$PY $SYM/value_dump/populate_records_from_questions.py "
    "--questions /workspace/code/evaluation/inhouse_rate/rate_out/rate_symbolic_train_befund/questions.csv --records $IH/records_train_v2 --out $IH/records_train_fixed",
    lambda: nrec(f"{IH}/records_train_fixed") >= 2900, deps=["ih_records_train"])
job("ih_sft", "$PY $SYM/build_sft_pairs_de.py --records $IH/records_train_fixed --targets $SYM/data/targets_train.csv "
    "--dev-ids $SYM/data/dev_ids.csv --out-dir $IH/sft_de_fixed", lambda: has(f"{IH}/sft_de_fixed/train_de.jsonl"),
    deps=["ih_train_fixed"])

# ------------------------------------------------------------------ arms
IH_ARMS = {}   # arm -> display (for in-house scoring)


def ih_export(arm, src, writer):
    return (f"export_arm inhouse {arm} {src} writer='{writer}' worksheets=$IH/records_test_fixed && "
            f"cp $REP/inhouse/{arm}.csv $ARMDIR/{arm}.csv")


job("ih_raw", "$PY $CODE/ih_prep_ofix.py raw $IH/records_test_fixed $REP/inhouse/symbolic_raw_fixed_ofix $ARMDIR/symbolic_raw_fixed_ofix.csv && "
    + ih_export("symbolic_raw_fixed_ofix", "$REP/inhouse/symbolic_raw_fixed_ofix", "raw-fixed template (worksheet sentences re-rendered)"),
    lambda: has(f"{REP}/inhouse/symbolic_raw_fixed_ofix.csv") and has(f"{ARMDIR}/symbolic_raw_fixed_ofix.csv"),
    deps=["ih_test_fixed"])
IH_ARMS["symbolic_raw_fixed_ofix"] = ("raw-fixed (template) [ofix]", "ih_raw")

job("ct_prompt", "trap 'pkill -f \"served-model-name [q]wen2b_ofix\"' EXIT; "
    "MODEL=Qwen/Qwen3.5-2B SERVED=qwen2b_ofix GPU=$GPU0 PORT=$PORT0 setsid nohup bash $RG/scripts/serve_qwen.sh > $LOG/serve_prompt.log 2>&1 & "
    "for i in $(seq 1 90); do curl -sf localhost:$PORT0/v1/models >/dev/null 2>&1 && break; sleep 10; done; "
    "cd $RW && $PY writer.py --backend vllm --base-url http://localhost:$PORT0/v1 --model qwen2b_ofix --mode informed "
    "--records $CT/records_val_fixed --out $REP/ctrate/sym_prompt_2b_ofix --exemplars 3 --workers 32 --skip-existing && "
    "export_arm ctrate sym_prompt_2b_ofix $REP/ctrate/sym_prompt_2b_ofix writer='prompt Qwen3.5-2B informed' worksheets=$CT/records_val_fixed",
    lambda: has(f"{REP}/ctrate/sym_prompt_2b_ofix.csv"), deps=["ct_val_fixed"], gpus=1, prio=30, gen=True)

LORAS = [("lora2b_clf_n22914_ofix", "sweep_n22914", 0), ("lora2b_clf_n12000_ofix", "sweep_n12000", 1),
         ("lora2b_clf_n6000_ofix", "sweep_n6000", 3), ("lora2b_clf_n2884_ofix", "sweep_n2884", 4),
         ("lora2b_clf_ofix", "sft_clf_small", 6)]
# ("lora2b_clf_scoped_ofix", "sft_clf_scoped_small", 6) dropped 2026-10-11 (user): only the best LoRA approach (+clf,
# non-scoped) and its sample-scaling sweep are re-run; the deck's scoped rows stay pre-fix (no dagger).
CT_ARMS = ["sym_raw_ofix", "sym_prompt_2b_ofix"]
for tag, sft, pr in LORAS:
    arm = f"sym_{tag}"
    CT_ARMS.append(arm)
    job(f"ct_{tag}", f"[ -f $CK/{tag}/adapter_config.json ] || ( cd $RW && CUDA_VISIBLE_DEVICES=$GPU0 $PY train/train_lora.py "
        f"--model $MODEL2B --train $CT/{sft}/train.jsonl --dev $CT/{sft}/dev.jsonl --out $CK/{tag} --bs 4 --grad-accum 4 --max-len 3072 ) && "
        f"chmod -R a+r $CK/{tag}; cd $RW && CUDA_VISIBLE_DEVICES=$GPU0 $PY eval_lora_gate.py --base $MODEL2B --adapter $CK/{tag} "
        f"--records $CT/records_val_fixed --all-records --batch-size 16 --skip-existing --out $REP/ctrate/{arm} && "
        f"export_arm ctrate {arm} $REP/ctrate/{arm} writer='LoRA Qwen3.5-2B-Base ({sft})' worksheets=$CT/records_val_fixed adapter=$CK/{tag}",
        (lambda a=arm: has(f"{REP}/ctrate/{a}.csv")), deps=["ct_sft", "ct_val_fixed"], gpus=1, prio=pr, gen=True)

for ck, pr in (("", 5), ("_ck", 5)):
    arm = f"symbolic_prompt_fixed_s{ck}_ofix"
    job(f"ih_prompt{ck}", f"CUDA_VISIBLE_DEVICES=$GPU0 $PY $SYM/gen_german.py --base $MODEL2B --adapter none --records $IH/records_test_fixed "
        f"--out $REP/inhouse/{arm} --skip-existing --batch-size 16 --max-new 1024 --sample --no-repeat-ngram 3 "
        f"{'--checklist' if ck else ''} && " + ih_export(arm, f"$REP/inhouse/{arm}", f"prompt 2B sampled{' + checklist' if ck else ''}"),
        (lambda a=arm: has(f"{ARMDIR}/{a}.csv")), deps=["ih_test_fixed"], gpus=1, prio=pr, gen=True)
    IH_ARMS[arm] = (f"prompt-fixed (2B, sampled{', +checklist' if ck else ''}) [ofix]", f"ih_prompt{ck}")

# prompt + checklist: generated, but dropped from the deck (user, 2026-10-11) -> not scored
IH_ARMS.pop("symbolic_prompt_fixed_s_ck_ofix", None)

job("ih_lora","[ -s $CK/lora2b_inhouse_de_fixed_ofix/adapter_model.safetensors ] || ( cd $RW && CUDA_VISIBLE_DEVICES=$GPU0 $PY train/train_lora.py "
    "--model $MODEL2B --train $IH/sft_de_fixed/train_de.jsonl --dev $IH/sft_de_fixed/dev_de.jsonl --out $CK/lora2b_inhouse_de_fixed_ofix "
    "--r 16 --alpha 32 --epochs 3 --bs 1 --grad-accum 16 ) && chmod -R a+r $CK/lora2b_inhouse_de_fixed_ofix; "
    "CUDA_VISIBLE_DEVICES=$GPU0 $PY $SYM/gen_german.py --base $MODEL2B --adapter $CK/lora2b_inhouse_de_fixed_ofix --records $IH/records_test_fixed "
    "--out $REP/inhouse/symbolic_lora_fixed_ofix --skip-existing --batch-size 8 --max-new 768 --sample --no-repeat-ngram 3 && "
    + ih_export("symbolic_lora_fixed_ofix", "$REP/inhouse/symbolic_lora_fixed_ofix", "German LoRA 2B (fixed SFT)"),
    lambda: has(f"{ARMDIR}/symbolic_lora_fixed_ofix.csv"), deps=["ih_sft", "ih_test_fixed"], gpus=1, prio=2, gen=True)
IH_ARMS["symbolic_lora_fixed_ofix"] = ("lora-fixed (2B FT) [ofix]", "ih_lora")

job("ih_ctrate", "cd $RW && CUDA_VISIBLE_DEVICES=$GPU0 $PY eval_lora_gate.py --base $MODEL2B --adapter $CK/lora2b_clf_n22914_ofix "
    "--records $IH/records_test_fixed --all-records --batch-size 16 --skip-existing --out $REP/inhouse/symbolic_ctrate_noft_full_ofix && "
    + ih_export("symbolic_ctrate_noft_full_ofix", "$REP/inhouse/symbolic_ctrate_noft_full_ofix", "CT-RATE LoRA n22914 transfer (EN out)"),
    lambda: has(f"{ARMDIR}/symbolic_ctrate_noft_full_ofix.csv"), deps=["ct_lora2b_clf_n22914_ofix", "ih_test_fixed"],
    gpus=1, prio=1, gen=True)
IH_ARMS["symbolic_ctrate_noft_full_ofix"] = ("lora (CT-RATE transfer, EN out) [ofix]", "ih_ctrate")

# ------------------------------------------------------------------ scoring
GEN_OF = {"sym_raw_ofix": None, "sym_prompt_2b_ofix": "ct_prompt", **{f"sym_{t}": f"ct_{t}" for t, _, _ in LORAS}}
for arm in CT_ARMS:
    deps = [GEN_OF[arm]] if GEN_OF[arm] else []
    csvp = f"$REP/ctrate/{arm}.csv"
    job(f"ci_{arm}", f"OMP_NUM_THREADS=16 $RPY -u $REPO/evaluation/scores/score_csv_arms.py $ROOT/ci/{arm} {arm}={csvp}",
        (lambda a=arm: json_has(f"{ROOT}/ci/{a}/bootstrap/crg_ci.json", a)), deps=deps, prio=60)
    job(f"loc_{arm}", f"$RPY $REPO/evaluation/scores/loc/score_loc.py --datasets ctrate --only-extra --extra ctrate:{arm}={csvp} --workers 4",
        (lambda a=arm: loc_has("ctrate", a)), deps=deps, prio=60, lock="loc")
    job(f"ctfb_{arm}", f"source $CODE/ofix_lib.sh; trap stop_judges EXIT; start_judges $GPUS_CSV $PORT0 qwen && "
        f"$RPY -u $REPO/evaluation/ctfinebench_judge/score_ctfb.py $ROOT/ctfb/{arm} $JUDGE_URLS {arm}={csvp}",
        (lambda a=arm: json_has(f"{ROOT}/ctfb/{a}/bootstrap/ctfb_ci.json", a)), deps=deps, gpus=1, maxg=4, prio=40)
for arm, (disp, gen) in IH_ARMS.items():
    job(f"rate_{arm}", f"ARMS={arm} GPUS=$GPUS_CSV DP=$NGPU PORT=$PORT0 bash /workspace/code/evaluation/inhouse_rate/run_german_f1.sh",
        (lambda a=arm: has(f"/workspace/code/evaluation/inhouse_rate/rate_out/rate_{a}/final_results.json")), deps=[gen], gpus=1, maxg=4, prio=35, lock="rate")
    job(f"inhouse_{arm}", f"source $CODE/ofix_lib.sh; trap stop_judges EXIT; start_judges $GPUS_CSV $PORT0 - && "
        f"CTFB_JUDGES=$JUDGE_URLS $RPY -u $REPO/evaluation/scores/score_inhouse_arms.py $ROOT/ci_inhouse/{arm} "
        f"meas,rate87,ctfb {arm}='{disp}'",
        (lambda a=arm: has(f"{ROOT}/ci_inhouse/{a}/bootstrap/inhouse_ctfb_ci.json")), deps=[f"rate_{arm}"], gpus=1, maxg=4, prio=45)
    job(f"loc_{arm}", f"$RPY $REPO/evaluation/scores/loc/score_loc.py --datasets inhouse --only-extra --extra inhouse:{arm}=$REP/inhouse/{arm}.csv --workers 4",
        (lambda a=arm: loc_has("inhouse", a)), deps=[gen], prio=60, lock="loc")
job("summary", "[ -f $CODE/summarize_ofix.py ] && $PY $CODE/summarize_ofix.py $ROOT || echo 'no summarize_ofix.py'",
    lambda: has(f"{ROOT}/SUMMARY.md"), deps=[j for j in JOBS], prio=99, retries=0, final=True)


# ------------------------------------------------------------------ scheduler
def busy_external():
    pats = ["run_inhouse_baselines.sh --foreground", "inhouse_ctfb_after_chain.sh --foreground", "run_symbolic_ofix.sh --foreground"]
    return any(subprocess.run(["pgrep", "-f", p], capture_output=True).returncode == 0 for p in pats)


def gpu_used_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return {int(a): int(b) for a, b in (l.split(",") for l in out.strip().splitlines())}
    except Exception:  # noqa: BLE001
        return {}


def log(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def save():
    st = {n: {**{k: j[k] for k in ("state", "tries", "alloc", "start", "end", "deps", "gpus", "prio")},
              "pgid": j.get("pgid")} for n, j in JOBS.items()}
    json.dump(st, open(f"{ROOT}/orchestrator_state.json", "w"), indent=1)


def launch(j, alloc, port0):
    env = dict(os.environ, GPUS_CSV=",".join(map(str, alloc)), GPU0=str(alloc[0]) if alloc else "", NGPU=str(len(alloc)),
               PORT0=str(port0))
    script = f"source {CODE}/ofix_lib.sh; set -o pipefail; say 'job {j['name']} gpus={alloc}'; {j['cmd']}"
    if DRY:
        log(f"DRY {j['name']} gpus={alloc}: {j['cmd'][:150]}")
        return None
    f = open(f"{LOG}/{j['name']}.log", "a")
    return subprocess.Popen(["bash", "-c", script], env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)


def main():
    for j in JOBS.values():
        if j["done"]():
            j["state"] = "done"
    log(f"{len(JOBS)} jobs, {sum(j['state'] == 'done' for j in JOBS.values())} already done")
    procs, free, locks, port_next = {}, set(GPUS), set(), 8200
    gate_logged = False
    while True:
        for n, p in list(procs.items()):                 # reap
            if DRY or p.poll() is not None:
                j = JOBS[n]
                ok = DRY or j["done"]()          # outputs complete = done, whatever the exit code
                if ok and not DRY and p.returncode != 0:
                    log(f"note   {n}: rc={p.returncode} but its outputs are complete")
                free |= set(j["alloc"]); locks.discard(j["lock"]); j["end"] = time.strftime("%F %T")
                if ok:
                    j["state"] = "done"; log(f"done   {n}")
                elif j["tries"] <= j["retries"]:
                    j["state"] = "pending"; log(f"retry  {n} (rc={p.returncode}, done-check {j['done']()})")
                else:
                    j["state"] = "failed"; log(f"FAILED {n} (rc={p.returncode}) -> see {LOG}/{n}.log")
                del procs[n]
        for j in JOBS.values():                          # skip jobs whose dependency failed
            if j["state"] == "pending" and not j["final"] and any(JOBS[d]["state"] in ("failed", "skipped") for d in j["deps"]):
                j["state"] = "skipped"; log(f"skip   {j['name']} (dependency failed)")
        if all(j["state"] in ("done", "failed", "skipped") for j in JOBS.values()):
            save(); log("ALL FINISHED: " + ", ".join(f"{s}={sum(j['state'] == s for j in JOBS.values())}" for s in ("done", "failed", "skipped")))
            return
        term = ("done", "failed", "skipped")
        ready = sorted((j for j in JOBS.values() if j["state"] == "pending" and all(JOBS[d]["state"] in (term if j["final"] else ("done",)) for d in j["deps"])
                        and (j["lock"] is None or j["lock"] not in locks)), key=lambda j: j["prio"])
        gpu_gate = not busy_external() if not DRY else True
        if not gpu_gate and not gate_logged:
            log("GPU jobs wait: in-house-baseline chain / its scoring / stage-1 script still running"); gate_logged = True
        used = gpu_used_mb() if gpu_gate and not DRY else {}
        gen_ready = any(j["gen"] for j in ready)        # scoring takes spare GPUs unless generation work is waiting
        for j in ready:
            if j["lock"] and j["lock"] in locks:
                continue
            alloc = []
            if j["gpus"]:
                if not gpu_gate:
                    continue
                avail = sorted(g for g in free if used.get(g, 0) < 3000 or DRY)
                want = j["gpus"] if (j["gen"] or gen_ready) else j["maxg"]
                if len(avail) < j["gpus"]:
                    continue
                alloc = avail[:max(j["gpus"], min(want, len(avail)))]
                free -= set(alloc)
            j["state"], j["alloc"], j["start"] = "running", alloc, time.strftime("%F %T")
            j["tries"] += 1
            if j["lock"]:
                locks.add(j["lock"])
            procs[j["name"]] = launch(j, alloc, port_next)
            j["pgid"] = getattr(procs[j["name"]], "pid", None)   # own session: `stop` kills the whole job tree
            port_next = 8200 if port_next > 8900 else port_next + 10
            log(f"start  {j['name']} gpus={alloc}")
        save()
        time.sleep(1 if DRY else 30)


if __name__ == "__main__":
    main()
