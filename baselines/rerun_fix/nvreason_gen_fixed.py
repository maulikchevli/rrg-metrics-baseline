"""NV-Reason-CT report generation on CT-RATE (probe_bench's scripts.nvreasonct_report_gen, unchanged) with the orientation bug
fixed at runtime: probe_bench.datasets._LoadCTRateNii returns an LPS affine but no `_space`, so the generator wraps the volume
as a MetaTensor without a space, MONAI assumes RAS and Orientationd("LPS") flips x and y (2026-10-12 audit). Setting
`_space="LPS"` is what probe_bench's other loaders do (datasets.py:428,470).
    cd /workspace/third_party/probe_bench && .venv/bin/python <this file> --config-name nvreasonct_report_ctrate_think ++shard=0 ...
"""
import sys

sys.path.insert(0, "/workspace/third_party/probe_bench")
import probe_bench.datasets as D  # noqa: E402

_call = D._LoadCTRateNii.__call__


def _call_lps(self, data):
    out = _call(self, data)
    out["_space"] = "LPS"
    return out


D._LoadCTRateNii.__call__ = _call_lps

if __name__ == "__main__":
    from scripts import nvreasonct_report_gen as G
    G.main()
