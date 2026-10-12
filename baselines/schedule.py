"""Job scheduler for the external-baseline CT-RATE runs (stdlib only).

Per arm:  prepare (CPU: weights/data download)  ->  smoke (1 GPU, 2 volumes)  ->
          full shards i/n (one GPU each).
GPU jobs run one per GPU. A GPU that is busy with someone else's process (more than
--gpu-free-mb in use) is waited on, never shared. Arms whose prepare or smoke fails are
skipped without blocking the others; failed full shards are retried (resume-safe).
After every GPU job the arm's parts are merged into reports.csv.

    python3 schedule.py --gpus 0,1,2,3 --arms medgemma15_4b,clinfusion_8b --shards 4
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common.ctrate import RESULTS_ROOT, merge_parts  # noqa: E402

LOGS = RESULTS_ROOT.parent / "logs"
# Smoke test: minimum report length that counts as usable. CT-AGRG writes one sentence per
# detected finding, so a normal study legitimately gets an empty report; its prepare-time
# self-check on CT-RATE training labels guards against a broken model instead.
SMOKE_MIN_CHARS = {"ct_agrg": 0}


def ts():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def say(msg):
    print(f"[{ts()}] {msg}", flush=True)


def gpu_used_mb():
    """{gpu_index: used_MiB} or {} if nvidia-smi is unavailable."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return {l.split(",")[0].strip(): int(l.split(",")[1]) for l in out.strip().splitlines()}
    except Exception:
        return {}


def merge(arm):
    """Merge the arm's parts into reports.csv; 0 if the arm has written nothing yet."""
    d = RESULTS_ROOT / arm
    if not (d / "parts").exists():
        return 0
    return merge_parts(d)[0]


def good_reports(arm, min_rows=2, min_chars=20):
    min_chars = SMOKE_MIN_CHARS.get(arm, min_chars)
    parts = RESULTS_ROOT / arm / "parts"
    n = 0
    for p in parts.glob("*.csv") if parts.exists() else []:
        with open(p, newline="") as f:
            n += sum(1 for r in csv.DictReader(f) if len(r["generated_report"].strip()) >= min_chars)
    return n >= min_rows, n


class Job:
    def __init__(self, kind, arm, shard=None, extra=()):
        self.kind, self.arm, self.shard, self.extra = kind, arm, shard, list(extra)
        self.tries = 0

    @property
    def name(self):
        return f"{self.arm}:{self.kind}" + (f":{self.shard}" if self.shard else "")

    def cmd(self, gpu=None):
        run = ["bash", str(HERE / self.arm / "run.sh")]
        if self.kind == "prepare":
            return run + ["prepare"]
        args = ["infer", str(gpu)]
        if self.kind == "smoke":
            return run + args + ["--limit", "2"]
        return run + args + ["--shard", self.shard] + self.extra

    def logfile(self):
        d = LOGS / self.arm
        d.mkdir(parents=True, exist_ok=True)
        tag = self.kind + (f"_{self.shard.replace('/', 'of')}" if self.shard else "")
        return d / f"{tag}.log"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--arms", required=True)
    ap.add_argument("--shards", type=int, default=4, help="full-run shards per arm")
    ap.add_argument("--extra", default="", help="extra infer.py args for full jobs (e.g. '--limit 20')")
    ap.add_argument("--prep-parallel", type=int, default=3)
    ap.add_argument("--gpu-free-mb", type=int, default=4000,
                    help="a GPU counts as free only below this much used memory")
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--skip-smoke", action="store_true")
    a = ap.parse_args()

    gpus = [g for g in a.gpus.split(",") if g]
    arms = [x for x in a.arms.split(",") if x]
    for arm in arms:
        if not (HERE / arm / "run.sh").exists():
            say(f"ERROR: {arm}/run.sh missing")
            sys.exit(2)
    LOGS.mkdir(parents=True, exist_ok=True)
    summary = LOGS / "summary.tsv"
    if not summary.exists():
        summary.write_text("job\tgpu\tstart\tend\thours\texit\treports_after\n")

    state, prep_q = {}, []                     # prepare -> smoke -> full -> done | failed
    for arm in arms:
        if merge(arm) >= 1564:
            state[arm] = "done"
            say(f"SKIP {arm}: already complete (1564/1564 reports)")
        else:
            state[arm] = "prepare"
            prep_q.append(Job("prepare", arm))
    gpu_q = []                                 # smoke + full jobs whose deps are met
    running = {}                               # key -> (job, Popen, t0, logfh, gpu)
    extra = a.extra.split()

    def finish(job, rc, t0, gpu):
        hours = (time.time() - t0) / 3600
        n = "" if job.kind == "prepare" else merge(job.arm)
        with open(summary, "a") as f:
            f.write(f"{job.name}\t{gpu if gpu is not None else '-'}\t"
                    f"{time.strftime('%F %T', time.localtime(t0))}\t{ts()}\t{hours:.2f}\t{rc}\t{n}\n")
        say(f"{'DONE  ' if rc == 0 else 'FAILED'} {job.name}"
            + (f" on GPU {gpu}" if gpu is not None else "") + f" exit={rc} ({hours:.2f} h)"
            + (f" -> {n}/1564 reports" if n != "" else "") + f"  log: {job.logfile()}")
        arm = job.arm
        if job.kind == "prepare":
            if rc == 0 and a.skip_smoke:
                start_full(arm)
            elif rc == 0:
                state[arm] = "smoke"
                gpu_q.append(Job("smoke", arm))
            else:
                state[arm] = "failed"
                say(f"SKIP {arm}: prepare failed (see {job.logfile()})")
        elif job.kind == "smoke":
            ok, nrep = good_reports(arm)
            if rc == 0 and ok:
                start_full(arm)
            else:
                state[arm] = "failed"
                say(f"SKIP {arm}: smoke test failed (exit {rc}, {nrep} usable reports); "
                    f"see {job.logfile()}")
        else:
            if rc != 0 and job.tries <= a.retries:
                say(f"RETRY {job.name} (attempt {job.tries + 1})")
                gpu_q.append(job)

    def start_full(arm):
        state[arm] = "full"
        for i in range(a.shards):
            gpu_q.append(Job("full", arm, f"{i}/{a.shards}", extra))

    def launch(job, gpu=None):
        job.tries += 1
        lf = open(job.logfile(), "a")
        lf.write(f"\n===== [{ts()}] START {job.name}" + (f" on GPU {gpu}" if gpu is not None else "")
                 + f" (attempt {job.tries}) =====\n$ {' '.join(job.cmd(gpu))}\n")
        lf.flush()
        # PCI_BUS_ID makes CUDA_VISIBLE_DEVICES=<g> the same card as nvidia-smi index <g>.
        p = subprocess.Popen(job.cmd(gpu), stdout=lf, stderr=subprocess.STDOUT,
                             cwd=str(HERE / job.arm), start_new_session=True,
                             env=dict(os.environ, PYTHONUNBUFFERED="1", CUDA_DEVICE_ORDER="PCI_BUS_ID"))
        key = f"gpu{gpu}" if gpu is not None else f"cpu:{job.arm}"
        running[key] = (job, p, time.time(), lf, gpu)
        say(f"START {job.name}" + (f" on GPU {gpu}" if gpu is not None else "") + f" (pid {p.pid})")

    def write_pids():
        # one process group per job (start_new_session); stop.sh kills these groups
        (LOGS / "running.pids").write_text(
            "".join(f"{p.pid}\t{job.name}\n" for job, p, *_ in running.values()))

    say(f"scheduler: gpus={gpus} arms={arms} shards={a.shards} extra={extra or '-'}")
    (LOGS / "scheduler.pid").write_text(f"{os.getpid()}\n")
    waiting_note = {}
    while prep_q or gpu_q or running:
        # CPU prepare jobs
        n_prep = sum(1 for k in running if k.startswith("cpu:"))
        while prep_q and n_prep < a.prep_parallel:
            launch(prep_q.pop(0))
            n_prep += 1
        write_pids()
        # GPU jobs: smoke first, then full shards in arm order
        gpu_q.sort(key=lambda j: (j.kind != "smoke", arms.index(j.arm)))
        used = gpu_used_mb() if gpu_q else {}
        for g in gpus:
            if not gpu_q or f"gpu{g}" in running:
                continue
            if used and used.get(g, 0) > a.gpu_free_mb:
                if not waiting_note.get(g):
                    say(f"GPU {g} busy ({used[g]} MiB used by another process); waiting")
                    waiting_note[g] = True
                continue
            waiting_note[g] = False
            launch(gpu_q.pop(0), g)
            write_pids()
            time.sleep(5)
        time.sleep(15)
        for key in list(running):
            job, p, t0, lf, gpu = running[key]
            rc = p.poll()
            if rc is None:
                continue
            lf.write(f"===== [{ts()}] END {job.name} exit={rc} =====\n")
            lf.close()
            del running[key]
            write_pids()
            finish(job, rc, t0, gpu)

    (LOGS / "scheduler.pid").unlink(missing_ok=True)
    for arm in arms:
        n = merge(arm)
        state[arm] = state[arm] if state[arm] == "failed" else ("done" if n >= 1564 else "incomplete")
        say(f"FINAL {arm:16s} {state[arm]:10s} {n}/1564 reports")
    say(f"all jobs finished; per-job log: {summary}")


if __name__ == "__main__":
    main()
