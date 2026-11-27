"""Per-op traffic estimates for the Kunpeng graph profile.

The graph profiler records only op names and durations. Call sites that care
about bandwidth / throughput carry their static shape in the ``profile_name``
suffix (e.g. ``bf16_packed_gemm_kunpeng@M1xN1024xK1024``,
``set_kv_buffer_kunpeng@main_kv_ddr_k@R1xW1024``,
``qwen_gqa_decode@H16xKV8xD128``), and the runner puts the per-step
``seq_len_sum`` plus the KV element size in the meta record. This module turns
those into per-occurrence ``(bytes, flops)`` metrics, which are written next to
each op record in the profile jsonl.

Conventions:
- one multiply-add counts as 2 FLOPs;
- traffic is the *worst-case* bytes an op touches (no cache reuse), which is
  the right upper bound for a roofline comparison;
- unknown ops return ``(0, 0)`` and are reported as "no traffic data".
"""

import re

_GEMM = re.compile(r"@M(\d+)xN(\d+)xK(\d+)")
_PACK = re.compile(r"@M(\d+)xK(\d+)")
_KV_WRITE = re.compile(r"@R(\d+)xW(\d+)")
_ATTN = re.compile(r"@H(\d+)xKV(\d+)xD(\d+)")

_FOUR = 4


def _ints(match):
    return tuple(int(x) for x in match.groups())


def op_traffic(name: str, meta: dict):
    """Return ``(bytes, flops)`` for one occurrence of ``name``.

    ``meta`` carries ``seq_len_sum`` (decode steps only) and
    ``kv_dtype_bytes`` (KV element size).
    """
    base, _, _ = name.partition("@")
    elem = int(meta.get("kv_dtype_bytes", 2))
    seq = int(meta.get("seq_len_sum", 0) or 0)

    if base in ("qwen_gqa_decode", "qwen_gqa_rows"):
        match = _ATTN.search(name)
        if match is None or seq <= 0:
            return (0, 0)
        heads, kv_heads, dim = _ints(match)
        # K + V for every cached row of every request this step.
        read = seq * 2 * kv_heads * dim * elem
        # QK^T + PV: 2 * (2 * heads * seq * dim).
        flops = _FOUR * heads * seq * dim
        return (read, flops)

    if base == "set_kv_buffer_kunpeng":
        match = _KV_WRITE.search(name)
        if match is None:
            return (0, 0)
        rows, width = _ints(match)
        # One of K/V per call; the step issues two calls per layer.
        return (rows * width * elem, 0)

    if base.startswith("bf16_packed_gemm_kunpeng"):
        match = _GEMM.search(name)
        if match is None:
            return (0, 0)
        m, n, k = _ints(match)
        # Packed A [m, k], packed B [n, k], output [m, n], all BF16.
        traffic = (m * k + n * k + m * n) * 2
        return (traffic, 2 * m * n * k)

    if base.startswith("bf16_gemm_pack_kunpeng"):
        match = _PACK.search(name)
        if match is None:
            return (0, 0)
        m, k = _ints(match)
        # Read + write of one BF16 [m, k] tile.
        return (2 * m * k * 2, 0)

    return (0, 0)


def op_traffic_list(names, meta: dict):
    """``op_traffic`` over a whole recorded replay, aligned with ``names``."""
    return [op_traffic(name, meta) for name in names]
