"""Job interface between the per-arm modules (arms/<arm>.py) and the launcher (orchestrate.py, run.sh).

Each arms/<arm>.py defines  jobs(cfg: dict) -> list[Job]. The orchestrator collects every arm's jobs into one DAG, skips jobs
whose `done` check passes (resume), starts a job once its deps have finished and its resources are free, retries a failed
job `retries` times, and records state in runs/external_baselines/inhouse_rerun/state.json. A job that keeps failing marks
everything downstream of it as blocked; independent arms carry on.

cfg (built by the orchestrator, same dict for every arm):
  repo, eb (external_baselines dir), runs (runs/external_baselines), inhouse_out (runs/external_baselines/inhouse),
  ct_out (runs/external_baselines/ctrate), work (runs/external_baselines/inhouse_rerun), logs (<work>/logs),
  derived (in-house derived IMAGE data root, inside the access-restricted /workspace/data/inhouse tree),
  rate_dir (/workspace/code/shared/segmentation_inhouse/rate_de), zfix (orientation table), gpus ([0, 1, 2, 3]),
  dry (bool)

Job commands are bash strings, run with `bash -c` from cfg["repo"]. For GPU jobs the orchestrator exports
CUDA_VISIBLE_DEVICES=<gpu> and CUDA_DEVICE_ORDER=PCI_BUS_ID, plus GPU=<gpu>; commands must not pick GPUs themselves.
Every job gets PYTHONUTF8=1, HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1 (unless net=True) and
GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*' (the clones from another account).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Job:
    name: str                       # unique, dotted: "<arm>.<stage>[.s<i>]", e.g. "medgemma.gen.s3"
    cmd: str                        # bash command (see module doc for the environment it gets)
    group: str                      # arm / stage family shown by `status`, e.g. "medgemma"
    deps: list[str] = field(default_factory=list)   # job names, or prefixes ending in "*" ("vista_zfix.*")
    gpu_gb: float = 0.0             # free GPU memory (GB) a GPU must have at start; 0 = CPU job
    exclusive: bool = False         # needs ALL GPUs with no other job of this launcher on them (RATE judges)
    done: str | None = None         # bash check, exit 0 = output already complete -> skip (resume)
    progress: str | None = None     # bash command printing "<done>/<total>" for status
    retries: int = 1
    net: bool = False               # needs network (downloads): no HF offline vars
    cpu_heavy: bool = False         # at most a few cpu_heavy jobs at once (preprocessing, scoring)
    log: str | None = None          # default: <logs>/<name>.log
    note: str = ""                  # one line for status / README
