"""TileLang (kunpeng ``pto`` backend) SVE kernels for the row-scheduler GQA op.

Two SVE kernel families, both dispatched via ``tl_kernel=sve``:

``_prim_sve`` (production): task = (row, kv head); BFDOT QK + FMLA PV
(fp32 accumulation, element products exact), live-region 2-pass softmax
with the max folded into the QK loop and the normalize deferred to one
final vector multiply.  G-outer (per-head token walk) eliminates the
group ladder and supports ANY group.

``_prim_sve_split``: when rows*kv_heads < 32, the token axis is split
into segments so all 32 cores are busy.  Each task computes per-head
(max, sum, unnormalized acc) partials; an in-kernel atomic barrier
detects the LAST task, which executes the LSE merge.  Single launch.

GQA generality comes from the flat 2D plane view: K/V are taken as
``[cache_tokens, kv_heads * head_dim]`` (a zero-copy view).

Serving integration (``SGLANG_KUNPENG_GQA_ROWS_TILELANG=1``)
------------------------------------------------------------
The kernels replace the C++ row scheduler behind ``rowwise_gqa``. They are
compiled per concrete shape, because tilelang bakes every tensor shape (and the
scale) into the generated code. Their ``extern "C" void call(...)`` entry is
registered into ``common_ops`` by shape so the common graph can replay them:

* ``qwen_gqa_rows_tilelang`` -> ``qwen_graph_gqa_rows_tilelang_dispatch``
  (7 pointers: Q, K, V, Table, Requests, Lengths, O).
* ``qwen_gqa_rows_tilelang_split`` -> ``qwen_graph_gqa_rows_tilelang_split_dispatch``
  (9 pointers: the 7 above plus the int32 ``Counter`` the in-kernel barrier
  counts on and the fp32 ``WS`` merge workspace; both are declared as graph
  outputs by ``_shape_split`` so the graph plans and owns them, and the
  dispatch restarts the counter on every replay).

Both live in ``sgl-kernel/csrc/cpu/cpu_kunpeng/qwen/qwen_tilelang_gqa_rows.cpp``.

Deviations from the delivery (``tl_gqa_rows.py``):

* The table is declared ``[slots, capacity]`` instead of ``[rows, capacity]``:
  serving indexes it with a request slot, which the row count does not bound.
* ``score_len`` is the table capacity instead of ``max(lengths)``: replay sees
  other lengths than capture did, so the score buffer must cover the largest
  length the C++ dispatch admits (``1..capacity``).
* ``split`` therefore comes from static shapes only (``split_for``), never from
  the live lengths. ``SGLANG_KUNPENG_GQA_ROWS_TILELANG_SPLIT=0`` pins ``split=1``
  and keeps every row count on the single-launch kernel.
* ``build(case)`` (the numpy test-harness entry) is not carried over.

Supported geometry is the Qwen3.5/3.8 dense full-attention shape after TP
partition: ``heads in {2, 6}``, one KV head, ``head_dim == 256``. Anything else
keeps the reference C++ kernel.
"""

import contextlib
import ctypes
import fcntl
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache

import torch
from tqdm import tqdm

import tilelang
import tilelang.language as T

from .capabilities import NATIVE_DECODE_MAX_TOKENS, get_capabilities

_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: False,
}

NEG_INF = -1e30

# Logical cores the 920F deployment schedules. A task is (row, kv head) or
# (row, kv head, split id), so this also bounds the split fan-out.
_MAX_TASKS = 32
# Delivery rule: split the token axis only for long-enough live regions, and
# keep at least 16 tokens per segment.
_MIN_SPLIT_LIVE = 64
_MIN_SPLIT_TOKENS = 16

_bridge = None
_register_call = None
_register_split_call = None
_registered = set()

# Set while precompile_batches() runs so a shape-by-shape log line is not
# emitted for the whole sweep; the progress bar carries that information.
_precompiling = False

# Startup precompilation (SGLANG_KUNPENG_TL_OP_PRECOMPILE=1): rank 0 of each node
# compiles every row count ahead of the first request. The pool size is only an
# upper bound, since one shape per worker is submitted.
_PRECOMPILE_JOBS = 608


def enabled() -> bool:
    return os.environ.get("SGLANG_KUNPENG_GQA_ROWS_TILELANG", "0") == "1"


def _parse_fallback_batches(value):
    """Parse ``"1"`` / ``"1,3,4"`` into ``{1, 3, 4}``; empty means none."""
    batches = set()
    for item in (value or "").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            batch = int(item)
        except ValueError:
            batch = 0
        if batch < 1:
            raise ValueError(
                "SGLANG_KUNPENG_GQA_ROWS_TILELANG_FALLBACK_BATCH_SIZE must "
                f"be a comma-separated list of positive ints, got {value!r}"
            )
        batches.add(batch)
    return batches


# Row counts that always use the reference C++ kernel, even though the TileLang
# kernel is available and compiled.
_CONFIGURED_FALLBACK_BATCHES = _parse_fallback_batches(
    os.environ.get(
        "SGLANG_KUNPENG_GQA_ROWS_TILELANG_FALLBACK_BATCH_SIZE", ""
    )
)

# Row counts whose TileLang compilation failed. They are served by the
# reference C++ kernel instead of crashing the worker.
_fallback_batches: set[int] = set()

if enabled():
    print(
        "[QwenGQA] SGLANG_KUNPENG_GQA_ROWS_TILELANG=1: GQA rows use the "
        "TileLang kernel.",
        flush=True,
    )


def split_for(rows, kv_heads, score_len):
    """Segments the token axis is cut into for this static geometry.

    The delivery decides this from ``max(lengths)``; replay may run other
    lengths than capture did, so the static upper bound ``score_len`` (the table
    capacity) takes its place. ``1`` selects the single-launch kernel.
    """
    base = rows * kv_heads
    if base >= _MAX_TASKS or score_len < _MIN_SPLIT_LIVE:
        return 1
    if os.environ.get("SGLANG_KUNPENG_GQA_ROWS_TILELANG_SPLIT", "1") == "0":
        return 1
    return max(1, min(_MAX_TASKS // base, score_len // _MIN_SPLIT_TOKENS))


def _prim_sve(rows, heads, kv_heads, head_dim, cache_tokens, slots, capacity,
              scale, score_len):
    """Group-shared SVE kernel: task = (row, kv head).

    num_tasks = rows * kv_heads - ONE task serves the whole query-head
    group of its kv head, so each token's K row and V row are loaded
    ONCE and shared by all `group` query heads (group-fold K/V traffic
    cut).  BFDOT QK + FMLA PV: fp32 accumulation, element products
    exact (no bf16 rounding), live-region 2-pass softmax with the max
    folded into the QK loop and the normalize deferred to one final
    vector multiply.

    * QK + max: per token the K row loads once; Q rows reload through
      the dynamic head loop (L1-hot); T.sve.dot gives the fp32 dot
      directly (BFDOT, products exact).  Per-head running max lives in
      MBm[g].
    * Softmax: per head, exp+sum then normalize over the live
      region (fp32 probs stay in SSc[g, :]).
    * PV: g-outer / j-inner - each head's register accumulator (av,
      a single named let scoped to its own token walk - this
      eliminates the per-group accumulator ladder and supports ANY
      group) accumulates via T.sve.fma (zip widen + svmla_n_f32, the
      unnormalized e_j entering directly through the _n form); the
      softmax scale is ONE final vector multiply per head (normalize
      pass deferred away).  Trade-off: the V rows are revisited once
      per head (L2/L3-warm on serving shapes).
    * Output: fp32 -> bf16 per head.
    """
    group = heads // kv_heads
    plane = kv_heads * head_dim
    tile = 1024
    num_tasks = rows * kv_heads

    @T.prim_func
    def main(
        Q: T.Tensor((rows, heads, head_dim), 'bfloat16'),
        K: T.Tensor((cache_tokens, plane), 'bfloat16'),
        V: T.Tensor((cache_tokens, plane), 'bfloat16'),
        Table: T.Tensor((slots, capacity), 'int32'),
        Requests: T.Tensor((rows,), 'int64'),
        Lengths: T.Tensor((rows,), 'int64'),
        O: T.Tensor((rows, heads, head_dim), 'bfloat16'),
    ):
        with T.Kernel(num_tasks, is_cpu=True) as tid:
            row = tid // kv_heads
            kh = tid % kv_heads
            kcol = kh * head_dim

            SSc = T.alloc_buffer([group, score_len], dtype='float',
                                 scope='shared')
            Acc = T.alloc_buffer([group, head_dim], dtype='float',
                                 scope='shared')
            MBm = T.alloc_buffer([group], dtype='float', scope='shared')
            MBs = T.alloc_buffer([group], dtype='float', scope='shared')

            req = Requests[row].astype('int32')
            length = Lengths[row].astype('int32')

            # ---- 1) QK + fused max: one K row per token, shared by
            #      all query heads of the group; Q rows reload through
            #      the dynamic head loop (L1-hot) ----
            for g in T.serial(group):
                MBm[g] = NEG_INF
            for j in T.serial(length):
                tok = Table[req, j]
                k_vec = T.sve.load(K[tok, kcol], head_dim, dtype='bfloat16')
                for g in T.serial(group):
                    qv = T.sve.load(Q[row, kh * group + g, 0], head_dim,
                                    dtype='bfloat16')
                    dot = T.sve.dot(qv, k_vec)
                    sc = dot * scale
                    SSc[g, j] = sc
                    MBm[g] = T.max(MBm[g], sc)

            # ---- 2) softmax per head: exp + sum over the live
            #      region (unnormalized e_j stay in SSc; the
            #      softmax scale is DEFERRED to one final vector
            #      multiply at the PV output) ----
            n_live = (length + tile - 1) // tile
            for g in T.serial(group):
                MBs[g] = 0.0
                for t in T.serial(n_live):
                    zlen = T.min(length - t * tile, tile)
                    sv = T.sve.load(SSc[g, t * tile], zlen, dtype='float')
                    T.sve.sub(sv, MBm[g])
                    T.sve.exp(sv)
                    T.sve.store(sv, SSc[g, t * tile])
                    ts = T.sve.reduce_sum(sv)
                    MBs[g] = MBs[g] + ts

            # ---- 3) PV: g-outer / j-inner - each head's
            #      accumulator is scoped to its own token walk (no
            #      runtime-indexed vector array, no group ladder,
            #      ANY group works); the V rows are revisited per
            #      head (L2/L3-warm), and the deferred softmax
            #      scale is one vector multiply ----
            for g0 in T.serial(group):
                for d in T.serial(head_dim):
                    Acc[g0, d] = 0.0
            for g in T.serial(group):
                av = T.sve.load(Acc[g, 0], head_dim, 'float')
                for j in T.serial(length):
                    tok = Table[req, j]
                    v_raw = T.sve.load(V[tok, kcol], head_dim,
                                       'bfloat16')
                    T.sve.fma(v_raw, av, SSc[g, j])
                inv = 1.0 / MBs[g]
                T.sve.mul(av, inv)
                o = T.sve.convert(av, 'bfloat16')
                T.sve.store(o, O[row, kh * group + g, 0])

    return main


def _prim_sve_split(rows, heads, kv_heads, head_dim, cache_tokens, slots,
                    capacity, scale, score_len, split):
    """Split-KV kernel: task = (row, kv head, split id).

    Each task processes a segment [j_lo, j_hi) of the token axis,
    computing per-head (max, sum, unnormalized acc) partials and
    writing them to the workspace.  An in-kernel atomic barrier
    detects the LAST task, which executes the LSE (log-sum-exp) merge.

    All accumulators in the merge use SHARED BUFFERS (not local
    variables) to prevent the TVM analyzer from binding them to their
    initial constants (0.0 / NEG_INF) and then crashing on
    1.0 / S -> 1.0 / 0.0 in TryConstFold<Div>.
    """
    group = heads // kv_heads
    plane = kv_heads * head_dim
    tile = 1024
    seg_max = (score_len + split - 1) // split
    num_tasks = rows * kv_heads * split

    @T.prim_func
    def main(
        Q: T.Tensor((rows, heads, head_dim), 'bfloat16'),
        K: T.Tensor((cache_tokens, plane), 'bfloat16'),
        V: T.Tensor((cache_tokens, plane), 'bfloat16'),
        Table: T.Tensor((slots, capacity), 'int32'),
        Requests: T.Tensor((rows,), 'int64'),
        Lengths: T.Tensor((rows,), 'int64'),
        Counter: T.Tensor((1,), 'int32'),
        WS: T.Tensor((rows * kv_heads * split * heads, head_dim + 2),
                     'float'),
        O: T.Tensor((rows, heads, head_dim), 'bfloat16'),
    ):
        with T.Kernel(num_tasks, is_cpu=True) as tid:
            row = tid // (kv_heads * split)
            kh = (tid // split) % kv_heads
            sid = tid % split
            kcol = kh * head_dim

            SSc = T.alloc_buffer([group, seg_max], dtype='float',
                                 scope='shared')
            Acc = T.alloc_buffer([group, head_dim], dtype='float',
                                 scope='shared')
            MBm = T.alloc_buffer([group], dtype='float', scope='shared')
            MBs = T.alloc_buffer([group], dtype='float', scope='shared')

            req = Requests[row].astype('int32')
            length = Lengths[row].astype('int32')

            seg_len = (length + split - 1) // split
            j_lo = sid * seg_len
            j_hi = T.min(length, j_lo + seg_len)
            seg_count = j_hi - j_lo

            # ---- 1) QK + fused max over the segment ----
            for g in T.serial(group):
                MBm[g] = NEG_INF
            for j in T.serial(seg_count):
                tok = Table[req, j_lo + j]
                k_vec = T.sve.load(K[tok, kcol], head_dim,
                                   dtype='bfloat16')
                for g in T.serial(group):
                    qv = T.sve.load(Q[row, kh * group + g, 0], head_dim,
                                    dtype='bfloat16')
                    dot = T.sve.dot(qv, k_vec)
                    sc = dot * scale
                    SSc[g, j] = sc
                    MBm[g] = T.max(MBm[g], sc)

            # ---- 2) exp + sum over the segment ----
            for g in T.serial(group):
                MBs[g] = 0.0
                n_seg_tiles = (seg_count + tile - 1) // tile
                for t in T.serial(n_seg_tiles):
                    zlen = T.min(seg_count - t * tile, tile)
                    sv = T.sve.load(SSc[g, t * tile], zlen,
                                    dtype='float')
                    T.sve.sub(sv, MBm[g])
                    T.sve.exp(sv)
                    T.sve.store(sv, SSc[g, t * tile])
                    ts = T.sve.reduce_sum(sv)
                    MBs[g] = MBs[g] + ts

            # ---- 3) PV over the segment (unnormalized) ----
            for g0 in T.serial(group):
                for d in T.serial(head_dim):
                    Acc[g0, d] = 0.0
            for g in T.serial(group):
                av = T.sve.load(Acc[g, 0], head_dim, 'float')
                for j in T.serial(seg_count):
                    tok = Table[req, j_lo + j]
                    v_raw = T.sve.load(V[tok, kcol], head_dim,
                                      'bfloat16')
                    T.sve.fma(v_raw, av, SSc[g, j])

                ws_idx = (row * kv_heads * split + kh * split + sid) \
                    * heads + kh * group + g
                WS[ws_idx, 0] = MBm[g]
                WS[ws_idx, 1] = MBs[g]
                T.sve.store(av, WS[ws_idx, 2])

            # ---- 4) in-kernel barrier + merge by the LAST task ----
            is_last = T.sve.barrier(Counter[0], num_tasks)
            if is_last:
                MBuf = T.alloc_buffer([2], dtype='float',
                                      scope='shared')
                for merge_tid in T.serial(rows * kv_heads):
                    m_row = merge_tid // kv_heads
                    m_kh = merge_tid % kv_heads
                    for g in T.serial(group):
                        ws_base = (m_row * kv_heads + m_kh) * split \
                            * heads + m_kh * group + g
                        MBuf[0] = NEG_INF
                        for s in T.serial(split):
                            MBuf[0] = T.max(
                                MBuf[0],
                                WS[ws_base + s * heads, 0])
                        MBuf[1] = 0.0
                        for s in T.serial(split):
                            MBuf[1] += WS[ws_base + s * heads, 1] \
                                * T.exp(
                                    WS[ws_base + s * heads, 0]
                                    - MBuf[0])
                        avm = T.sve.load(WS[ws_base, 2], head_dim,
                                         'float')
                        T.sve.mul(avm,
                                  T.exp(WS[ws_base, 0] - MBuf[0]))
                        for s0 in T.serial(split - 1):
                            s_val = s0 + 1
                            factor_s = T.exp(
                                WS[ws_base + s_val * heads, 0]
                                - MBuf[0])
                            sv_m = T.sve.load(
                                WS[ws_base + s_val * heads, 2],
                                head_dim, 'float')
                            T.sve.mul(sv_m, factor_s)
                            T.sve.add(avm, sv_m)
                        inv_m = 1.0 / MBuf[1]
                        T.sve.mul(avm, inv_m)
                        om = T.sve.convert(avm, 'bfloat16')
                        T.sve.store(om, O[m_row, m_kh * group + g, 0])

    return main


def _disk_cache_has_entry(prim, out_idx):
    """Whether the disk cache already holds this PrimFunc's built kernel."""
    try:
        from tilelang.cache.kernel_cache import (
            KERNEL_LIB_PATH,
            PARAMS_PATH,
            WRAPPED_KERNEL_PATH,
            KernelCache,
        )
        from tilelang.env import is_cache_enabled
        from tilelang.utils.target import determine_platform

        if not is_cache_enabled():
            return False
        cache = KernelCache()
        key = cache._generate_key(
            func=prim,
            out_idx=out_idx,
            workspace_idx=None,
            execution_backend="cython",
            args=(),
            target="pto",
            target_host=None,
            platform=determine_platform("auto"),
            pass_configs=_PASS_CONFIGS,
        )
        cache_path = os.path.join(cache.cache_dir, key)
        return all(
            os.path.exists(os.path.join(cache_path, name))
            for name in (WRAPPED_KERNEL_PATH, PARAMS_PATH, KERNEL_LIB_PATH)
        )
    except Exception:
        return False


@contextlib.contextmanager
def _key_compile_lock(key):
    """Serialize one shape's build across processes sharing the cache dir."""
    try:
        from tilelang.env import TILELANG_CACHE_DIR

        lock_dir = os.path.join(TILELANG_CACHE_DIR, "locks")
        os.makedirs(lock_dir, exist_ok=True)
        path = os.path.join(
            lock_dir, "gqa_rows_%s.lock" % "_".join(str(v) for v in key)
        )
        fp = open(path, "w")
    except Exception:
        yield
        return
    try:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
        finally:
            fp.close()


@lru_cache(maxsize=None)
def _compiled(rows, slots, heads, kv_heads, head_dim, cache_tokens, capacity,
              scale, split):
    """Build (or fetch) the kernel for one exact static geometry.

    ``split == 1`` selects the single-launch group-shared kernel; anything
    larger adds the barrier + LSE merge kernel and its workspace.
    """
    key = (rows, slots, heads, kv_heads, head_dim, cache_tokens, capacity,
           scale, split)
    if split > 1:
        prim = _prim_sve_split(rows, heads, kv_heads, head_dim, cache_tokens,
                               slots, capacity, scale, capacity, split)
        out_idx = [8]
    else:
        prim = _prim_sve(rows, heads, kv_heads, head_dim, cache_tokens, slots,
                         capacity, scale, capacity)
        out_idx = [6]
    with _key_compile_lock(key):
        cache_hit = _disk_cache_has_entry(prim, out_idx)
        t0 = time.perf_counter()
        kernel = tilelang.compile(prim, out_idx=out_idx, target='pto',
                                  pass_configs=_PASS_CONFIGS)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        # Keep the ctypes handle alive next to the kernel; replay calls its
        # raw `call` entry directly, without the cython wrapper.
        lib = getattr(kernel.adapter, "lib", None)
        if lib is None:
            lib = ctypes.CDLL(kernel.adapter.lib_generator.libpath)
        if not hasattr(lib, "call"):
            raise RuntimeError("TileLang GQA rows library has no 'call' entry")
    if not cache_hit and not _precompiling:
        print(
            "[QwenGQA] rows=%d slots=%d heads=%d kv=%d cache=%d capacity=%d "
            "split=%d compiled in %.0f ms" % (
                rows, slots, heads, kv_heads, cache_tokens, capacity, split,
                elapsed_ms,
            ),
            flush=True,
        )
    return kernel, lib, cache_hit, elapsed_ms


def _shape_key(q, k, v, table, requests, lengths, scale, split):
    return (
        int(q.shape[0]),
        int(table.shape[0]),
        int(q.shape[1]),
        int(q.shape[2]),
        int(k.shape[0]),
        int(table.shape[1]),
        float(scale),
        int(split),
    )


def supported(q, k, v, table, requests, lengths, scale) -> bool:
    """Whether the delivered TileLang kernel matches this call's geometry."""
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3 or table.ndim != 2:
        return False
    rows, heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    if not (1 <= rows <= NATIVE_DECODE_MAX_TOKENS and heads in (2, 6)
            and head_dim == 256):
        return False
    if tuple(k.shape) != tuple(v.shape) or int(k.shape[1]) != 1 or int(k.shape[2]) != head_dim:
        return False
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        return False
    if table.dtype != torch.int32:
        return False
    if requests.numel() != rows or lengths.numel() != rows:
        return False
    if requests.dtype not in (torch.int32, torch.int64) or lengths.dtype not in (
        torch.int32, torch.int64
    ):
        return False
    try:
        return math.isfinite(float(scale))
    except (TypeError, ValueError):
        return False


def _check(q, k, v, table, requests, lengths):
    assert all(t.dtype == torch.bfloat16 for t in (q, k, v))
    assert table.dtype == torch.int32
    assert requests.dtype in (torch.int32, torch.int64)
    assert lengths.dtype in (torch.int32, torch.int64)
    assert q.shape[0] == requests.numel() == lengths.numel()


def prepare(q, k, v, table, requests, lengths, scale, split=None):
    """Compile this shape and publish its entry to the graph dispatcher."""
    rows, heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    kv_heads = int(k.shape[1])
    slots, capacity = int(table.shape[0]), int(table.shape[1])
    cache_tokens = int(k.shape[0])
    if split is None:
        split = split_for(rows, kv_heads, capacity)
    kernel, lib, cache_hit, elapsed_ms = _compiled(
        rows, slots, heads, kv_heads, head_dim, cache_tokens, capacity,
        float(scale), split,
    )
    key = _shape_key(q, k, v, table, requests, lengths, scale, split)
    if key not in _registered:
        if _bridge is None:
            raise RuntimeError(
                "TileLang GQA rows graph dispatch is not registered; "
                "SGLANG_KUNPENG_GQA_ROWS_TILELANG requires a rebuilt sgl-kernel"
            )
        call = ctypes.cast(lib.call, ctypes.c_void_p)
        if split > 1:
            _register_split_call(rows, slots, heads, head_dim, cache_tokens,
                                 capacity, split, float(scale), call)
        else:
            _register_call(rows, slots, heads, head_dim, cache_tokens,
                           capacity, float(scale), call)
        _registered.add(key)
    return kernel, cache_hit, elapsed_ms


def _plane(t):
    """``[cache_tokens, kv_heads * head_dim]`` view of a KV cache buffer."""
    t = t.contiguous()
    return t.view(int(t.shape[0]), int(t.shape[1]) * int(t.shape[2]))


def gqa_rows(q, k, v, table, requests, lengths, scale):
    """Eager entry: compile/register this shape and run the group-shared kernel."""
    _check(q, k, v, table, requests, lengths)
    kernel, _, _ = prepare(q, k, v, table, requests, lengths, scale, split=1)
    return kernel(
        q.contiguous(),
        _plane(k),
        _plane(v),
        table.contiguous(),
        requests.to(torch.int64).contiguous(),
        lengths.to(torch.int64).contiguous(),
    )


def gqa_rows_split(q, k, v, table, requests, lengths, scale):
    """Eager entry for the split-KV kernel (barrier + LSE merge)."""
    _check(q, k, v, table, requests, lengths)
    rows, heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    kv_heads = int(k.shape[1])
    split = split_for(rows, kv_heads, int(table.shape[1]))
    if split <= 1:
        raise ValueError(
            "split GQA rows kernel needs rows*kv_heads < %d" % _MAX_TASKS
        )
    kernel, _, _ = prepare(q, k, v, table, requests, lengths, scale,
                           split=split)
    counter = torch.zeros(1, dtype=torch.int32)
    ws = torch.zeros(rows * kv_heads * split * heads, head_dim + 2,
                     dtype=torch.float32)
    return kernel(
        q.contiguous(),
        _plane(k),
        _plane(v),
        table.contiguous(),
        requests.to(torch.int64).contiguous(),
        lengths.to(torch.int64).contiguous(),
        counter,
        ws,
    )


def _shape(q, k, v, table, requests, lengths, scale):
    if not supported(q, k, v, table, requests, lengths, scale):
        raise ValueError("unsupported TileLang GQA rows geometry")
    return [(tuple(q.shape), q.dtype)]


def _shape_split(q, k, v, table, requests, lengths, scale):
    """Output, then the barrier counter and merge workspace the graph owns."""
    if not supported(q, k, v, table, requests, lengths, scale):
        raise ValueError("unsupported TileLang GQA rows geometry")
    rows, heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    kv_heads = int(k.shape[1])
    split = split_for(rows, kv_heads, int(table.shape[1]))
    if split <= 1:
        raise ValueError(
            "split GQA rows kernel needs rows*kv_heads < %d" % _MAX_TASKS
        )
    return [
        (tuple(q.shape), q.dtype),
        ((1,), torch.int32),
        ((rows * kv_heads * split * heads, head_dim + 2), torch.float32),
    ]


def fallback_batches() -> set:
    """Row counts whose TileLang compile failed in this process."""
    return _fallback_batches


def configured_fallback_batches() -> set:
    """Row counts pinned to the C++ kernel by env configuration."""
    return _CONFIGURED_FALLBACK_BATCHES


def tilelang_disabled(rows) -> bool:
    """True when this row count must use the reference C++ kernel."""
    return rows in _CONFIGURED_FALLBACK_BATCHES or rows in _fallback_batches


def mark_failed(rows, exc, q, k, v, table, requests, lengths):
    """Log a failed shape and degrade it to the reference C++ kernel."""
    if rows in _fallback_batches:
        return
    _fallback_batches.add(rows)
    print(
        "[QwenGQA] rows=%d TileLang fallback to C++: %s: %s "
        "Q=%s K=%s V=%s table=%s requests=%s lengths=%s"
        % (
            rows, type(exc).__name__, exc,
            (tuple(q.shape), q.dtype),
            (tuple(k.shape), k.dtype),
            (tuple(v.shape), v.dtype),
            (tuple(table.shape), table.dtype),
            (tuple(requests.shape), requests.dtype),
            (tuple(lengths.shape), lengths.dtype),
        ),
        flush=True,
    )


def precompile_batches(*, slots, capacity, heads, head_dim, cache_tokens,
                       scale, max_rows, jobs=_PRECOMPILE_JOBS, skip=()):
    """Compile and register ``rows = 1..max_rows`` except ``skip``.

    Each shape is one thread pinned to a distinct logical CPU: a single compile
    is single threaded, so the speedup comes from compiling different shapes
    concurrently. Returns the sorted list of row counts that failed.
    """
    wanted = [r for r in range(1, max_rows + 1) if r not in set(skip)]
    if not wanted:
        return []
    dtype = torch.bfloat16
    # Only shapes and dtypes reach the compiler; contents are never read.
    q = torch.empty((max_rows, heads, head_dim), dtype=dtype)
    k = torch.empty((cache_tokens, 1, head_dim), dtype=dtype)
    v = torch.empty((cache_tokens, 1, head_dim), dtype=dtype)
    table = torch.zeros((slots, capacity), dtype=torch.int32)
    requests = torch.zeros(max_rows, dtype=torch.int64)
    lengths = torch.zeros(max_rows, dtype=torch.int64)

    total_cpus = os.cpu_count() or 1
    workers = max(1, min(int(jobs), len(wanted), total_cpus))
    started = time.perf_counter()
    failures = []
    bind_error = []

    def _compile_one(rows, cpu):
        try:
            os.sched_setaffinity(0, {cpu})
        except OSError as exc:
            if not bind_error:
                bind_error.append(exc)
                print(
                    "[QwenGQA] precompile cannot bind cpu %d: %s"
                    % (cpu, exc),
                    flush=True,
                )
        t0 = time.perf_counter()
        try:
            _, cache_hit, _ = prepare(
                q[:rows], k, v, table, requests[:rows], lengths[:rows], scale,
            )
        except Exception as exc:  # reported by mark_failed, degraded at runtime
            mark_failed(rows, exc, q[:rows], k, v, table, requests[:rows],
                        lengths[:rows])
            return rows, None, (time.perf_counter() - t0) * 1e3
        return rows, cache_hit, (time.perf_counter() - t0) * 1e3

    global _precompiling
    hits = 0
    compiles = 0
    _precompiling = True
    bar = tqdm(
        total=len(wanted),
        desc="[QwenGQA] TL gqa_rows",
        unit="shape",
        dynamic_ncols=True,
        mininterval=1.0,
        disable=False,
        file=sys.stdout,
    )
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_compile_one, rows, (rows - 1) % total_cpus)
                for rows in wanted
            ]
            for future in as_completed(futures):
                rows, cache_hit, elapsed_ms = future.result()
                if cache_hit is None:
                    failures.append(rows)
                elif cache_hit:
                    hits += 1
                else:
                    compiles += 1
                bar.set_postfix(
                    hit=hits, compiled=compiles,
                    last="%.0fms" % elapsed_ms, refresh=False,
                )
                bar.update(1)
    finally:
        _precompiling = False
        bar.close()

    failures.sort()
    print(
        "[QwenGQA] precompile done: %d shapes (%d compiled, %d hit) in "
        "%.1fs, workers=%d, failed=%s"
        % (
            len(wanted), compiles, hits, time.perf_counter() - started,
            workers, failures,
        ),
        flush=True,
    )
    return failures


def _first_gqa_layer(model):
    """Return a full-attention layer, whose attributes describe the shape."""
    from sglang.srt.layers.radix_attention import RadixAttention

    for module in model.modules():
        attn = getattr(module, "attn", None)
        if isinstance(attn, RadixAttention) and hasattr(module, "num_heads"):
            return module
    return None


def precompile_gqa_rows(runner) -> None:
    """Compile and register this shape family for rows=1..M at startup.

    Called once per scheduler process after the memory pool exists. The
    TileLang cache lives on local disk, so within a node only the rank whose
    in-node slot is 0 compiles; every other rank waits on the TP-group barrier.
    Peers register a shape lazily on first use, which is a local cache hit.
    """
    from sglang.srt.hardware_backend.cpu_kunpeng.distributed import rank_layout

    pp_size = int(runner.server_args.pp_size)
    rin_in_node = rank_layout.compute_rin_in_node(
        int(getattr(runner, "pp_rank", 0)),
        int(getattr(runner, "tp_rank", 0)),
        pp_size,
    )
    verbose = rin_in_node == 0  # one reporter per node

    def skip(reason):
        if verbose:
            print(f"[QwenGQA] precompile skipped: {reason}", flush=True)

    if not enabled():
        skip("SGLANG_KUNPENG_GQA_ROWS_TILELANG != 1")
        return
    if pp_size != 1 or runner.server_args.dp_size != 1:
        skip(
            f"pp_size={pp_size} "
            f"dp_size={runner.server_args.dp_size} (only 1/1 supported)"
        )
        return
    if runner.server_args.disaggregation_mode == "prefill":
        # The row-wise GQA attention runs on the decode instance.
        skip("prefill instance")
        return
    if runner.is_draft_worker:
        return  # the target runner in the same process precompiles
    layer = _first_gqa_layer(runner.model)
    if layer is None:
        skip("no full-attention (GQA) layer found")
        return
    heads = int(layer.num_heads)
    head_dim = int(layer.head_dim)
    kv_heads = int(getattr(layer, "num_kv_heads", 1))
    scale = float(layer.scaling)
    if kv_heads != 1 or head_dim != 256 or heads not in (2, 6):
        skip(
            f"unsupported GQA geometry hq={heads} hkv={kv_heads} "
            f"hd={head_dim} (needs hq in 2/6, hkv=1, hd=256)"
        )
        return
    table = getattr(getattr(runner, "req_to_token_pool", None), "req_to_token", None)
    kv_pool = getattr(runner, "token_to_kv_pool", None)
    if table is None or kv_pool is None:
        skip("request-to-token / KV pool unavailable")
        return
    slots, capacity = int(table.shape[0]), int(table.shape[1])
    cache_tokens = int(kv_pool.get_key_buffer(int(layer.layer_id)).shape[0])
    if slots <= 0 or capacity <= 0 or cache_tokens <= 0:
        skip(
            f"slots={slots} capacity={capacity} cache_tokens={cache_tokens}"
        )
        return
    max_rows = min(
        NATIVE_DECODE_MAX_TOKENS,
        int(get_capabilities().decode_max_tokens),
        max(int(runner.max_running_requests), int(get_capabilities().decode_max_requests)),
    )
    if max_rows <= 0:
        skip(f"max_rows={max_rows}")
        return
    if verbose:
        print(
            "[QwenGQA] precompile start: tp_rank=%d rin_in_node=%d "
            "rows=1..%d heads=%d head_dim=%d cache_tokens=%d slots=%d "
            "capacity=%d scale=%.6f cpp_fallback=%s"
            % (
                int(getattr(runner, "tp_rank", 0)), rin_in_node, max_rows,
                heads, head_dim, cache_tokens, slots, capacity, scale,
                sorted(_CONFIGURED_FALLBACK_BATCHES),
            ),
            flush=True,
        )

    import torch.distributed as dist

    from sglang.srt.distributed.parallel_state import get_tp_group

    tp_group = get_tp_group()
    failure = None
    if rin_in_node == 0:
        try:
            failures = precompile_batches(
                slots=slots,
                capacity=capacity,
                heads=heads,
                head_dim=head_dim,
                cache_tokens=cache_tokens,
                scale=scale,
                max_rows=max_rows,
                skip=_CONFIGURED_FALLBACK_BATCHES,
            )
            if failures:
                failure = (
                    "TileLang gqa_rows precompile failed for rows="
                    f"{failures}"
                )
        except BaseException as exc:
            failure = f"TileLang gqa_rows precompile crashed: {exc!r}"
    # Barrier first: a failed node warmer must not strand its peers on a later
    # collective before the assertion takes the process down.
    dist.barrier(group=tp_group.cpu_group)
    assert failure is None, failure


def register_tilelang_gqa_rows(bridge, register_dispatch):
    """Register both graph ops and their C++ replay dispatches into common_ops."""
    global _bridge, _register_call, _register_split_call
    from sglang.srt.graph import register_op

    try:
        register_call = bridge.qwen_tilelang_register_gqa_rows
        register_split_call = bridge.qwen_tilelang_register_gqa_rows_split
    except AttributeError as exc:
        raise RuntimeError(
            "sgl-kernel is missing the TileLang GQA rows graph dispatch; "
            "rebuild it from sources that include qwen_tilelang_gqa_rows.cpp"
        ) from exc
    register_call.argtypes = [ctypes.c_int64] * 6 + [
        ctypes.c_double,
        ctypes.c_void_p,
    ]
    register_call.restype = None
    register_split_call.argtypes = [ctypes.c_int64] * 7 + [
        ctypes.c_double,
        ctypes.c_void_p,
    ]
    register_split_call.restype = None
    _register_call = register_call
    _register_split_call = register_split_call
    _bridge = bridge
    register_op("qwen_gqa_rows_tilelang", _shape, gqa_rows)
    register_dispatch(bridge, "qwen_gqa_rows_tilelang",
                      "qwen_graph_gqa_rows_tilelang_dispatch")
    register_op("qwen_gqa_rows_tilelang_split", _shape_split, gqa_rows_split)
    register_dispatch(bridge, "qwen_gqa_rows_tilelang_split",
                      "qwen_graph_gqa_rows_tilelang_split_dispatch")
