#!/usr/bin/env python3
"""Per-GPU memory ledger shared by the FORA workers on one GPU (used by run_fora_fast.py).

Each GPU has one JSON state file. Before a GPU phase a worker reserves the GiB that phase needs:
- CADS subprocess;
- stage A (one study);
- the writer (load + one chunk of reports).

It waits until the reservation fits under the GPU's cap. Reservations are released when the phase ends. Entries of dead
processes are pruned on every access, so a killed worker never blocks the GPU.

A priority request (the writer) that is waiting keeps its GiB free: smaller requests are only granted when they leave
room for it, so the writer is never starved by a stream of CADS / stage-A phases.

    python gpu_budget.py init STATE.json CAP_GIB      (launcher, before the workers start)
    python gpu_budget.py show STATE.json
"""
from __future__ import annotations

import fcntl
import itertools
import json
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class Budget:
    def __init__(self, path, poll: float = 3.0):
        self.path = Path(path)
        self.lock_path = self.path.with_suffix(".lock")
        self.poll = poll
        self._ids = itertools.count()
        self._mu = threading.Lock()

    @staticmethod
    def init(path, cap_gib: float):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(cap_gib=float(cap_gib), holds={}, wait={}), indent=1))
        os.replace(tmp, p)

    # -- locked read-modify-write ------------------------------------------------------------------------------------
    def _update(self, fn):
        with self._mu, open(self.lock_path, "a+") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                st = json.loads(self.path.read_text())
                for key in ("holds", "wait"):
                    st[key] = {k: v for k, v in st[key].items() if _alive(int(v["pid"]))}
                out = fn(st)
                tmp = self.path.with_suffix(".tmp.%d" % os.getpid())
                tmp.write_text(json.dumps(st, indent=1))
                os.replace(tmp, self.path)
                return out
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)

    def state(self) -> dict:
        return self._update(lambda st: json.loads(json.dumps(st)))

    def acquire(self, gib: float, what: str, priority: bool = False) -> str:
        hid = "%d-%d-%d" % (os.getpid(), threading.get_ident(), next(self._ids))

        def try_take(st):
            if gib > st["cap_gib"]:
                raise ValueError(f"reservation {gib} GiB > GPU cap {st['cap_gib']} GiB")
            used = sum(h["gib"] for h in st["holds"].values())
            keep = max([w["gib"] for k, w in st["wait"].items() if k != hid], default=0.0)
            if used + gib + (0.0 if priority else keep) <= st["cap_gib"]:
                st["holds"][hid] = dict(pid=os.getpid(), gib=gib, what=what, t=time.time())
                st["wait"].pop(hid, None)
                return True
            if priority:
                st["wait"].setdefault(hid, dict(pid=os.getpid(), gib=gib, what=what, t=time.time()))
            return False

        while not self._update(try_take):
            time.sleep(self.poll)
        return hid

    def release(self, hid: str):
        def drop(st):
            st["holds"].pop(hid, None)
            st["wait"].pop(hid, None)
        self._update(drop)

    @contextmanager
    def hold(self, gib: float, what: str, priority: bool = False):
        t = time.time()
        hid = self.acquire(gib, what, priority)
        try:
            yield time.time() - t
        finally:
            self.release(hid)


class NoBudget:
    """Stand-in when no ledger is given (single worker per GPU)."""

    @contextmanager
    def hold(self, gib, what, priority=False):
        yield 0.0


if __name__ == "__main__":
    cmd, path = sys.argv[1], sys.argv[2]
    if cmd == "init":
        Budget.init(path, float(sys.argv[3]))
        print(f"{path}: cap {float(sys.argv[3]):.1f} GiB")
    elif cmd == "show":           # read-only: never prune or write (pids may be invisible from another namespace)
        st = json.loads(Path(path).read_text())
        used = sum(h["gib"] for h in st["holds"].values())
        print(f"{Path(path).stem}: {used:.0f}/{st['cap_gib']:.0f} GiB reserved |",
              ", ".join(f"{h['what']} {h['gib']:.0f}" for h in st["holds"].values()) or "-",
              "| waiting: " + ", ".join(f"{w['what']} {w['gib']:.0f}" for w in st["wait"].values()) if st["wait"] else "")
    else:
        sys.exit(__doc__)
