"""zfix phase 1, component base_astra_ker: output arms to merge into inhouse_rerun/registry.ARMS (same entry format).

Never reuse a stem (RATE silently reuses rate_out/rate_<stem>); these stems were verified unused on 2026-11-23.
`replaces` names the stored (header-oriented) in-house row each new row supersedes. Jobs: zfix/arms/zfix_base_astra_ker.py.
"""
ARMS = {
    "astra_zfix":         dict(dataset="inhouse", display="Astra", module="zfix_base_astra_ker",
                               merge_job="zfix_base.astra.merge", replaces="astra"),
    "ker_vljepa_3b_zfix": dict(dataset="inhouse", display="Ker-VLJEPA-3B", module="zfix_base_astra_ker",
                               merge_job="zfix_base.ker.merge", replaces="ker_vljepa_3b_size224"),
}
