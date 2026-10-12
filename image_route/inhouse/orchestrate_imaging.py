"""In-house imaging-arm orientation-fix re-run as a GPU-aware job DAG: fixed tokens -> no-FT / FT generation -> scoring.

Scope (user, 2026-10-11): in-house only (CT-RATE imaging + in-house symbolic arms are unaffected); no-FT arms re-generate
only, the three FT arms retrain (4 epochs); hybrid dropped; deck metrics only: RATE-87, German CTFB (+per attribute),
measurement vs the fixed worksheets (INHOUSE_RECORDS_DIR), CRG, localization -- no English metrics.

Placement: 'light' jobs (token extraction, generation, fine-tuning) share a GPU when nvidia-smi shows enough free memory
(at most 3 of ours per GPU, at most FT_PER_GPU=2 fine-tunes per GPU); 'excl' jobs (RATE sglang, CTFB vLLM judges) need a GPU with
<3 GB in use and none of our jobs, like the symbolic orchestrator's jobs. While the symbolic re-run (runs/symbolic_ofix)
still has running/pending GPU jobs, SYM_GPUS (default "1 2", agreed with that session) are left to it; its scheduler only
starts jobs on GPUs with <3 GB in use, so it works around ours. Afterwards all GPUS are ours. Our RATE/loc jobs also wait while a symbolic job of the same family runs (shared rate_de / loc_ci.json state).
Order (user, 2026-10-11): no-FT first -- test tokens -> no-FT reports, then train tokens -> fine-tunes. Every job has a done-check, so a
restart resumes. State: state.json; per-job logs: logs/<job>.log; orchestrator log: logs/orchestrator.log.

    bash run_imaging_ofix.sh start|status|stop        (env: GPUS="0 1 2 3" SYM_GPUS="1 2"; EPOCHS via make_configs.py)
"""
import json
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SYM_STATE = f"{REPO}/runs/symbolic_ofix/orchestrator_state.json"   # read-only: runs/symbolic_ofix is the symbolic run's
SYM_LOG = f"{REPO}/runs/symbolic_ofix/logs/orchestrator.log"
MS = "/workspace/code/shared/segmentation_inhouse"
BR = f"/workspace/code/image_route/inhouse"
ARMDIR = f"/workspace/code/evaluation/inhouse_rate/arms"
EMB_NEW, EMB_OLD, W3, OUT = f"{BR}/emb/inhouse_ofix", f"{BR}/emb/inhouse", f"{BR}/emb/inhouse_weights_v3", f"{BR}/out_ofix"
LOG, OK = f"{HERE}/logs", f"{HERE}/ok"
LOC_CI = f"{HERE}/loc/bootstrap/loc_ci.json"                       # own file: no write races with the symbolic run
GPUS = [int(g) for g in os.environ.get("GPUS", "0 1 2 3").split()]
SYM_GPUS = [int(g) for g in os.environ.get("SYM_GPUS", "1 2").split()]   # agreed with the symbolic session 2026-10-11
DRY = os.environ.get("DRY") == "1"                                   # wiring test: nothing runs, every job "succeeds"
NSHARD = 4
FT_PER_GPU = int(os.environ.get("FT_PER_GPU", "2"))   # fine-tunes sharing a GPU (memory-checked at launch)
os.makedirs(LOG, exist_ok=True)
os.makedirs(OK, exist_ok=True)

ENV = f"source {HERE}/img_lib.sh; set -o pipefail; "              # HF offline, caches, judge helpers (own copy)
GEN = ENV + f"source {HERE}/ofix_env.sh; "                          # + inhouse_image code copy on PYTHONPATH
PY = f"{REPO}/.venv/bin/python"


def has(p):
    return os.path.exists(p) and os.path.getsize(p) > 0


def ok(n):
    return os.path.exists(f"{OK}/{n}")


def loc_has(arm):
    try:
        return arm in json.load(open(LOC_CI)).get("inhouse", {})
    except Exception:  # noqa: BLE001
        return False


JOBS = {}


def job(name, cmd, done, deps=(), kind="cpu", need_gb=0, maxg=1, prio=50, lock=None, family=None, spread=None, retries=1):
    JOBS[name] = dict(name=name, cmd=cmd, done=done, deps=list(deps), kind=kind, need=need_gb * 1024, maxg=maxg, prio=prio,
                      lock=lock, family=family, spread=spread, retries=retries, state="pending", tries=0, alloc=[],
                      start=None, end=None)


# ------------------------------------------------------------------ tokens
job("prep", GEN + f"$PY {HERE}/prep.py {HERE}/shards {NSHARD} && touch {OK}/prep", lambda: ok("prep"), retries=0)
job("canary", GEN + f"CUDA_VISIBLE_DEVICES=$GPU0 $PY {HERE}/extract_ofix.py --accnrs {HERE}/shards/test_0.csv "
    f"--accnr-col VolumeName --out-dir {EMB_NEW}/test --gpu 0 --limit 40 && "
    f"$PY {HERE}/check_align.py --tok-dir {EMB_NEW}/test --weights-dir {W3}/test --n 40 && touch {OK}/canary",
    lambda: ok("canary"), deps=["prep"], kind="light", need_gb=12, prio=0, retries=0)
for s, pr in (("test", 1), ("train", 3)):          # no-FT first (user): test tokens -> no-FT reports, then train -> FT
    for i in range(NSHARD):
        job(f"ext_{s}{i}", GEN + f"CUDA_VISIBLE_DEVICES=$GPU0 $PY {HERE}/extract_ofix.py --accnrs {HERE}/shards/{s}_{i}.csv "
            f"--accnr-col VolumeName --out-dir {EMB_NEW}/{s} --gpu 0 && touch {OK}/ext_{s}{i}",
            (lambda n=f"ext_{s}{i}": ok(n)), deps=["canary"] if s == "test" else ["gate_test"], kind="light", need_gb=12,
            prio=pr)
    job(f"gate_{s}", GEN + f"$PY {HERE}/check_align.py --tok-dir {EMB_NEW}/{s} --weights-dir {W3}/{s} "
        f"--n {40 if s == 'train' else 120} --require-like {EMB_OLD}/{s} && touch {OK}/gate_{s}",
        (lambda s=s: ok(f"gate_{s}")), deps=[f"ext_{s}{i}" for i in range(NSHARD)], prio=pr, retries=0)

# ------------------------------------------------------------------ generation
ARMS = {"lesion": "Lesion v3 (MedARC)", "anat": "Anatomical (MedARC)", "global": "Global (Perceiver)"}   # hybrid: dropped from the deck
FT_ARMS = ["global", "lesion", "anat"]                 # longest first (old 12-epoch runtimes 9.8 / 8.4 / 5.6 h)
RA = GEN + f"bash {HERE}/run_arm_ofix.sh $GPU0"
for a in FT_ARMS:
    job(f"ft_{a}", f"{RA} {a} ft", (lambda a=a: os.path.exists(f"{OUT}/{a}_inhouse_ft/.ft_done")), deps=["gate_train"],
        kind="light", need_gb=45, prio=4, spread="ft")
    job(f"ftev_{a}", f"{RA} {a} ftev", (lambda a=a: has(f"{OUT}/{a}_ft.jsonl")), deps=[f"ft_{a}"], kind="light",
        need_gb=30, prio=4)
# 2026-10-11 16:10 (user): the 4-epoch FT arms looped (29-40% of reports repeat sentences; RATE-87 mac-F1 7-9 vs 13 before),
# so they are retrained with the original 12-epoch recipe (still micro-batch 8 x 3) into <arm>_inhouse_ft12 -> <arm>_ft12_imgfix.
RA12 = GEN + f"FT_TAG=ft12 bash {HERE}/run_arm_ofix.sh $GPU0"
for a in FT_ARMS:
    job(f"ft12_{a}", f"{RA12} {a} ft", (lambda a=a: os.path.exists(f"{OUT}/{a}_inhouse_ft12/.ft_done")), deps=["gate_train"],
        kind="light", need_gb=70, prio=4, spread="ft")
    job(f"ftev12_{a}", f"{RA12} {a} ftev", (lambda a=a: has(f"{OUT}/{a}_ft12.jsonl")), deps=[f"ft12_{a}"], kind="light",
        need_gb=30, prio=4)
for a in ARMS:
    job(f"noft_{a}", f"{RA} {a} noft", (lambda a=a: has(f"{OUT}/{a}_noft.jsonl")), deps=["gate_test"], kind="light",
        need_gb=30, prio=2)

# ------------------------------------------------------------------ scoring (same commands as the symbolic in-house arms)
OUTS = [(f"{a}_noft", f"noft_{a}", f"{ARMS[a]} no-FT [imgfix]") for a in ARMS] + \
       [(f"{a}_ft", f"ftev_{a}", f"{ARMS[a]} FT [imgfix]") for a in FT_ARMS] + \
       [(f"{a}_ft12", f"ftev12_{a}", f"{ARMS[a]} FT 12ep [imgfix]") for a in FT_ARMS]
INHOUSE_RECORDS = f"{REPO}/runs/symbolic_ofix/inhouse/records_test_v2"   # fixed worksheets = measurement GT of every table arm
INHOUSE_OUT = ("inhouse_measurement", "inhouse_rate87", "inhouse_ctfb", "inhouse_ctfb_perattr", "inhouse_crg")
for x, gen, disp in OUTS:
    arm = f"{x}_imgfix"        # new names: *_ofix CSV/RATE paths belong to the symbolic run; RATE reuses old dirs
    job(f"csv_{x}", ENV + f"$RPY {HERE}/to_csv.py {OUT}/{x}.jsonl {ARMDIR}/{arm}.csv", (lambda a=arm: has(f"{ARMDIR}/{a}.csv")),
        deps=[gen], prio=6)
    job(f"loc_{x}", ENV + f"$RPY $REPO/evaluation/scores/loc/score_loc.py --datasets inhouse --only-extra "
        f"--extra inhouse:{arm}={ARMDIR}/{arm}.csv --workers 8 --out {HERE}/loc", (lambda a=arm: loc_has(a)),
        deps=[f"csv_{x}"], prio=6, lock="loc")
    job(f"rate_{x}", ENV + f"ARMS={arm} GPUS=$GPUS_CSV DP=$NGPU PORT=$PORT0 bash /workspace/code/evaluation/inhouse_rate/run_german_f1.sh",
        (lambda a=arm: has(f"/workspace/code/evaluation/inhouse_rate/rate_out/rate_{a}/final_results.json")), deps=[f"csv_{x}"], kind="excl",
        maxg=4, prio=7, lock="rate", family="sym_done")
    job(f"inhouse_{x}", ENV + "trap stop_judges EXIT; start_judges $GPUS_CSV $PORT0 - && CTFB_JUDGES=$JUDGE_URLS "
        f"INHOUSE_RECORDS_DIR={INHOUSE_RECORDS} $RPY -u $REPO/evaluation/scores/score_inhouse_arms.py "
        f"{HERE}/ci_inhouse/{arm} meas,rate87,ctfb,crg {arm}='{disp}'",
        (lambda a=arm: all(has(f"{HERE}/ci_inhouse/{a}/bootstrap/{f}_ci.json") for f in INHOUSE_OUT)), deps=[f"rate_{x}"],
        kind="excl", maxg=4, prio=8)


# ------------------------------------------------------------------ scheduler
def log(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def gpu_mem():
    if DRY:
        return {g: (0, 95000) for g in GPUS}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return {int(a): (int(b), int(c)) for a, b, c in (l.split(",") for l in out.strip().splitlines())}
    except Exception:  # noqa: BLE001
        return {}


_SYM = {}


def sym_state():
    """symbolic orchestrator state; {} once it is gone (state not rewritten for 20 min). A read that races its rewrite
    keeps the last good state (an empty read would hand SYM_GPUS to us for one round)."""
    try:
        if time.time() - os.path.getmtime(SYM_STATE) > 1200:
            return {}
    except OSError:
        return {}
    try:
        _SYM["s"] = json.load(open(SYM_STATE))
    except Exception:  # noqa: BLE001
        pass
    return _SYM.get("s", {})


def sym_finished():
    """symbolic re-run finished: its log says ALL FINISHED, or every job in its state is terminal; manual override:
    touch ok/sym_done. Until then no RATE from us (run_german_f1.sh shares rate_de/rate_work/ and the sglang storage)."""
    if os.path.exists(f"{OK}/sym_done"):
        return True
    try:
        if "ALL FINISHED" in open(SYM_LOG).read()[-4000:]:
            return True
    except OSError:
        pass
    s = sym_state()
    return bool(s) and all(v.get("state") in ("done", "failed", "skipped") for v in s.values())


def save():
    st = {n: {k: j[k] for k in ("state", "tries", "alloc", "start", "end", "kind", "deps")} for n, j in JOBS.items()}
    sf = f"{HERE}/state{'.dry' if DRY else ''}.json"
    json.dump(st, open(sf + ".tmp", "w"), indent=1)
    os.replace(sf + ".tmp", sf)


class _Dry:
    returncode = 0

    def poll(self):
        return 0


def launch(j, alloc, port0):
    if DRY:
        j["done"] = lambda: True
        return _Dry()
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", GPUS_CSV=",".join(map(str, alloc)), GPU0=str(alloc[0]) if alloc else "", NGPU=str(len(alloc)),
               PORT0=str(port0), HERE=HERE)
    env.pop("PYTHONPATH", None)
    f = open(f"{LOG}/{j['name']}.log", "a")
    f.write(f"\n===== {time.strftime('%F %T')} try {j['tries']} gpus={alloc}\n"); f.flush()
    return subprocess.Popen(["bash", "-c", j["cmd"]], env=env, stdout=f, stderr=subprocess.STDOUT)


def main():
    for j in JOBS.values():
        if j["done"]():
            j["state"] = "done"
    log(f"{len(JOBS)} jobs, {sum(j['state'] == 'done' for j in JOBS.values())} already done; GPUs {GPUS}, "
        f"GPUs {SYM_GPUS} left to the symbolic re-run while it has GPU work")
    procs, locks, port, t_launch, last_note = {}, set(), 9300, {}, ""
    while True:
        for n, p in list(procs.items()):                                 # reap
            if p.poll() is None:
                continue
            j = JOBS[n]
            done = j["done"]()
            locks.discard(j["lock"]); j["end"] = time.strftime("%F %T")
            if done:
                j["state"] = "done"; log(f"done   {n}" + (f" (rc={p.returncode})" if p.returncode else ""))
            elif j["tries"] <= j["retries"]:
                j["state"] = "pending"; log(f"retry  {n} (rc={p.returncode})")
            else:
                j["state"] = "failed"; log(f"FAILED {n} (rc={p.returncode}) -> {LOG}/{n}.log")
            del procs[n]
        for j in JOBS.values():                                          # skip jobs whose dependency failed
            if j["state"] == "pending" and any(JOBS[d]["state"] in ("failed", "skipped") for d in j["deps"]):
                j["state"] = "skipped"; log(f"skip   {j['name']} (dependency failed)")
        if all(j["state"] in ("done", "failed", "skipped") for j in JOBS.values()):
            save(); log("ALL FINISHED: " + ", ".join(f"{s}={sum(j['state'] == s for j in JOBS.values())}"
                                                     for s in ("done", "failed", "skipped")))
            return
        sym = sym_state()
        sym_busy = any(v.get("gpus", 0) > 0 and v.get("state") in ("running", "pending") for v in sym.values())
        pool = [g for g in GPUS if not (sym_busy and g in SYM_GPUS)]
        mem = gpu_mem()
        ours = {g: [n for n in procs if g in JOBS[n]["alloc"]] for g in GPUS}
        light_left = any(j["kind"] == "light" and j["state"] in ("pending", "running") for j in JOBS.values())
        ready = sorted((j for j in JOBS.values() if j["state"] == "pending" and all(JOBS[d]["state"] == "done" for d in j["deps"])),
                       key=lambda j: j["prio"])
        note = ""
        for j in ready:
            if j["lock"] and j["lock"] in locks:
                continue
            if j["family"] == "sym_done" and not sym_finished():
                note = note or f"{j['name']} waits for the symbolic run to finish (shared rate_work/)"; continue
            alloc = []
            if j["kind"] == "light":
                cands = []
                for g in pool:
                    mine = [JOBS[n] for n in ours[g]]
                    if any(m["kind"] == "excl" for m in mine) or sum(m["kind"] == "light" for m in mine) >= 3:
                        continue
                    if j["spread"] and sum(m["spread"] == j["spread"] for m in mine) >= FT_PER_GPU:
                        continue
                    used, total = mem.get(g, (10 ** 9, 0))
                    ramp = sum(JOBS[n]["need"] for n in ours[g] if time.time() - t_launch.get(n, 0) < 300)
                    free = total - used - ramp
                    if free >= j["need"] + 4096:
                        cands.append((free, -g))
                if not cands:
                    note = note or f"{j['name']} waits for GPU memory"; continue
                alloc = [-max(cands)[1]]
            elif j["kind"] == "excl":
                avail = [g for g in pool if not ours[g] and mem.get(g, (10 ** 9, 0))[0] < 3000]
                if not avail:
                    note = note or f"{j['name']} waits for an idle GPU"; continue
                alloc = avail[:1 if light_left else j["maxg"]]
            j["state"], j["alloc"], j["start"] = "running", alloc, time.strftime("%F %T")
            j["tries"] += 1
            if j["lock"]:
                locks.add(j["lock"])
            procs[j["name"]] = launch(j, alloc, port)
            t_launch[j["name"]] = time.time()
            for g in alloc:
                ours[g].append(j["name"])
            port = 9300 if port > 9900 else port + 10
            log(f"start  {j['name']} gpus={alloc}")
        if note and note != last_note:
            log(f"note   {note}"); last_note = note
        save()
        time.sleep(0 if DRY else 20)


if __name__ == "__main__":
    main()
