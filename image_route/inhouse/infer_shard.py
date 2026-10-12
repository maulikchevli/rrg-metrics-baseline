"""Run vlm_rrg.models.vlm_3d.infer on one contiguous shard of the test set (one arm's generation on several GPUs).

SHARD=k/n splits the dataset's batches (size --batch-size) into n contiguous blocks, so every batch is the same as in
the unsharded run and the shard outputs, concatenated in k order, equal the single-GPU output. Writes
<output>.expect = '<shard rows> <dataset rows>' before generating. Used by run_arm_ofix.sh gen() when gen_shard.on exists.
    SHARD=0/3 python infer_shard.py <infer.py args>      (SHARD_DRY=1: print the range + first/last volume, no model)
"""
import os
import sys
from pathlib import Path

from vlm_rrg.models.vlm_3d import infer as I

k, n = map(int, os.environ["SHARD"].split("/"))
bs = int(sys.argv[sys.argv.index("--batch-size") + 1]) if "--batch-size" in sys.argv else 1
out = Path(sys.argv[sys.argv.index("--output") + 1])
Full = I.CTRateDataset


class Shard:
    def __init__(self, *a, **kw):
        self.ds = Full(*a, **kw)
        nb = -(-len(self.ds) // bs)
        self.lo, self.hi = k * nb // n * bs, min((k + 1) * nb // n * bs, len(self.ds))
        print(f"[shard {k}/{n}] rows {self.lo}:{self.hi} of {len(self.ds)} (batch {bs}) via {I.__file__}", flush=True)
        if os.environ.get("SHARD_DRY"):
            print("first", self.ds[self.lo]["volume_name"], "last", self.ds[self.hi - 1]["volume_name"])
            sys.exit(0)
        out.parent.mkdir(parents=True, exist_ok=True)
        Path(f"{out}.expect").write_text(f"{self.hi - self.lo} {len(self.ds)}\n")

    def __len__(self):
        return self.hi - self.lo

    def __getitem__(self, i):
        return self.ds[self.lo + i]


I.CTRateDataset = Shard
if os.environ.get("SHARD_DRY"):
    I.build_inference_model = lambda cfg, ckpt: None
I.main()
