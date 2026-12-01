"""Per-op traffic estimates for the Kunpeng graph profile.

The graph profiler records only op names and durations. Call sites that care
about bandwidth / throughput carry their static shape in the ``profile_name``
suffix (e.g. ``bf16_packed_gemm_kunpeng@M1xN1024xK1024``,
``set_kv_buffer_kunpeng@main_kv_ddr_k@R1xW1024``,
``qwen_gqa_decode@H16xKV8xD128``, ``qwen_prefill_shared@H16xKV8xD128``), and
the runner puts the per-step ``seq_len_sum`` (decode) or the ``extend_*`` sums
(prefill) plus the KV element size in the meta record. This module turns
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

    if base == "qwen_prefill_shared":
        match = _ATTN.search(name)
        if match is None:
            return (0, 0)
        heads, kv_heads, dim = _ints(match)
        tokens = int(meta.get("extend_tokens", 0) or 0)
        if tokens <= 0:
            return (0, 0)
        prefix = int(meta.get("extend_prefix_sum", 0) or 0)
        pair = int(meta.get("extend_cp_sum", 0) or 0)
        square = int(meta.get("extend_count_sq_sum", 0) or 0)
        # QK^T + PV over the causal chunk: query row i reads prefix + i + 1
        # keys, so 4 * H * D * (sum(c*p) + sum(c*(c+1)/2)).
        flops = _FOUR * heads * dim * (pair + (square + tokens) // 2)
        # Packed K/V are expanded to every query head, while the gather reads
        # the pool through the KV-head view; the kernel also round-trips Q and
        # the result through its staging buffers, and zeroes the padding tail.
        rows = tokens + prefix
        padded = int(meta.get("total_tokens", 0) or 0)
        act = 2  # Q / output staging is BF16, independent of the KV dtype.
        traffic = (
            2 * rows * heads * dim * elem  # packed_k + packed_v write
            + 2 * rows * kv_heads * dim * elem  # gather read from the KV pool
            + 2 * rows * heads * dim * elem  # flash attention reads packed K/V
            + 4 * tokens * heads * dim * act  # Q/result staging in + out
            + max(padded - tokens, 0) * heads * dim * act  # padding tail zeroed
        )
        return (traffic, flops)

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

    if base.startswith("s8_s8_gemm_bf16_dq_kunpeng"):
        match = _GEMM.search(name)
        if match is None:
            return (0, 0)
        m, n, k = _ints(match)
        # INT8 act [m, k] (read) + the kernel's own act pack (write + read of
        # the [m, k] int8 scratch) + INT8 weight [n, k] + BF16 output [m, n]
        # + one F32 row scale per token.
        traffic = 3 * m * k + n * k + 2 * m * n + 4 * m
        return (traffic, 2 * m * n * k)

    if base == "quant_kunpeng":
        tokens = int(meta.get("total_tokens", 0) or 0)
        hidden = int(meta.get("hidden_size", 0) or 0)
        if tokens <= 0 or hidden <= 0:
            return (0, 0)
        # BF16 in [tokens, hidden] -> INT8 out + one F32 row scale.
        return (3 * tokens * hidden + 4 * tokens, 0)

    if base in ("rmsnorm_kunpeng", "fused_add_rmsnorm_kunpeng"):
        tokens = int(meta.get("total_tokens", 0) or 0)
        hidden = int(meta.get("hidden_size", 0) or 0)
        if tokens <= 0 or hidden <= 0:
            return (0, 0)
        # BF16 acts + BF16 weight; the fused variant also reads the residual.
        reads = 2 if base.startswith("fused") else 1
        return ((reads + 1) * tokens * hidden * 2 + hidden * 2, 0)

    if base == "fused_add_rmsnorm_quant_kunpeng":
        tokens = int(meta.get("total_tokens", 0) or 0)
        hidden = int(meta.get("hidden_size", 0) or 0)
        if tokens <= 0 or hidden <= 0:
            return (0, 0)
        # Acts + residual in (BF16), BF16 acts out, INT8 copy out and its
        # per-token F32 scale.
        traffic = (
            2 * tokens * hidden * 2  # acts + residual in (BF16)
            + tokens * hidden * 2  # normalized acts out (BF16)
            + tokens * hidden  # INT8 copy out
            + 4 * tokens  # per-token F32 scale
            + hidden * 2  # BF16 weight
        )
        return (traffic, 0)

    if base == "sgl_kernel.silu_and_mul_cpu.default":
        tokens = int(meta.get("total_tokens", 0) or 0)
        width = int(meta.get("intermediate_size", 0) or 0)
        if tokens <= 0 or width <= 0:
            return (0, 0)
        # BF16 [tokens, 2 * width] in, BF16 [tokens, width] out.
        return (3 * tokens * width * 2, 0)

    if base == "silu_mul_quant_kunpeng":
        tokens = int(meta.get("total_tokens", 0) or 0)
        width = int(meta.get("intermediate_size", 0) or 0)
        if tokens <= 0 or width <= 0:
            return (0, 0)
        # BF16 gate + up in, the fused product written back over the up half
        # and read again to quantize, INT8 out + one F32 row scale.  Same
        # traffic as silu_and_mul + quant_kunpeng, in one kernel.
        return (tokens * 9 * width + 4 * tokens, 0)

    if base == "embedding_kunpeng":
        tokens = int(meta.get("total_tokens", 0) or 0)
        hidden = int(meta.get("hidden_size", 0) or 0)
        if tokens <= 0 or hidden <= 0:
            return (0, 0)
        # Token ids in (int32/int64) + one gathered BF16 row out per token.
        return (tokens * hidden * 2 + tokens * 4, 0)

    return (0, 0)


def op_traffic_list(names, meta: dict):
    """``op_traffic`` over a whole recorded replay, aligned with ``names``."""
    return [op_traffic(name, meta) for name in names]
