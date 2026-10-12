"""Print the GPUs (other than argv[1]) a sharded generation may borrow, at most argv[2]-1 of them (default 4 shards):
under 3 GB in use (nvidia-smi), not allocated to a running job of ours (state.json), and one left idle when a scoring
job (excl: RATE sglang / CTFB judges) is ready to start. Prints nothing if nvidia-smi fails (-> single-GPU generation)."""
import json
import subprocess
import sys
from pathlib import Path

own, cap = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 4
try:
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=30).stdout
    used = {int(a): float(b) for a, b in (l.split(",") for l in q.strip().splitlines())}
    s = json.load(open(Path(__file__).with_name("state.json")))
except Exception:  # noqa: BLE001
    sys.exit(0)
busy = {g for v in s.values() if v["state"] == "running" for g in v.get("alloc") or []}
idle = [g for g in sorted(used) if g != own and used[g] < 3000 and g not in busy]
if any(v["state"] == "pending" and v["kind"] == "excl" and all(s[d]["state"] == "done" for d in v["deps"])
       for v in s.values()):
    idle = idle[:-1]
print(" ".join(map(str, idle[:cap - 1])))
