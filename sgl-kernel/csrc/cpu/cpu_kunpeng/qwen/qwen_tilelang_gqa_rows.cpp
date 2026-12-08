// GraphOpRegistry dispatch for the TileLang GQA rows kernels.
//
// The kernels themselves are compiled by TileLang at runtime (one .so per
// concrete shape) and their `extern "C" void call(uint8_t* ...)` entry is
// registered here from Python. Replay therefore stays a pure C++ call: the
// common graph plans and owns every buffer, and this module only looks the
// kernel up by shape.
//
// Two kernels are dispatched here:
//
// * `qwen_graph_gqa_rows_tilelang_dispatch`: the group-shared kernel, one task
//   per (row, kv head). Seven pointers: Q, K, V, Table, Requests, Lengths, O.
// * `qwen_graph_gqa_rows_tilelang_split_dispatch`: the split-KV kernel, one
//   task per (row, kv head, split id). Adds the int32 `Counter` its in-kernel
//   atomic barrier counts on and the fp32 `WS` merge workspace, both planned
//   and owned by the graph; the counter restarts on every replay.
#include <ATen/ATen.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace {

using ScalarArg = std::variant<bool, int64_t, double, std::string>;
// rows, slots, heads, head_dim, cache_tokens, capacity, scale bits
using ShapeKey = std::array<int64_t, 7>;
// rows, slots, heads, head_dim, cache_tokens, capacity, split, scale bits
using ShapeKeySplit = std::array<int64_t, 8>;
// Q, K, V, Table, Requests, Lengths, O
using TilelangCall = void (*)(uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                              uint8_t *, uint8_t *, uint8_t *);
// Q, K, V, Table, Requests, Lengths, Counter, WS, O
using TilelangCallSplit = void (*)(uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                                   uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                                   uint8_t *);

template <typename Key>
struct ShapeKeyHash {
    std::size_t operator()(const Key &key) const {
        std::size_t hash = 1469598103934665603ull;
        for (int64_t value : key) {
            hash ^= static_cast<std::size_t>(value);
            hash *= 1099511628211ull;
        }
        return hash;
    }
};

std::mutex g_kernels_mutex;
std::unordered_map<ShapeKey, TilelangCall, ShapeKeyHash<ShapeKey>> g_kernels;
std::unordered_map<ShapeKeySplit, TilelangCallSplit,
                   ShapeKeyHash<ShapeKeySplit>>
    g_kernels_split;

int64_t scale_bits(double scale) {
    int64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(scale), "unexpected double width");
    std::memcpy(&bits, &scale, sizeof(bits));
    return bits;
}

void check(const at::Tensor &t, at::ScalarType dtype) {
    TORCH_CHECK(t.device().is_cpu() && t.scalar_type() == dtype && t.is_contiguous(),
                "TileLang GQA rows requires contiguous CPU tensors with exact dtype");
}

int64_t read_index(const at::Tensor &t, int64_t i) {
    if (t.scalar_type() == at::kInt)
        return static_cast<int64_t>(t.data_ptr<int32_t>()[i]);
    TORCH_CHECK(t.scalar_type() == at::kLong,
                "TileLang GQA rows metadata must be int32 or int64");
    return t.data_ptr<int64_t>()[i];
}

// Q, K, V, Table, Requests, Lengths and the output are laid out identically for
// both kernels: t[0..5] inputs, t[6] output. Marshals the int32/int64 metadata
// into int64 for the kernel's signature and validates the request/length ranges
// before the kernel reads them.
void validate(const std::vector<at::Tensor> &t, int64_t *requests,
              int64_t *lengths) {
    check(t[0], at::kBFloat16);
    check(t[1], at::kBFloat16);
    check(t[2], at::kBFloat16);
    check(t[3], at::kInt);
    check(t[6], at::kBFloat16);
    TORCH_CHECK(t[4].device().is_cpu() && t[5].device().is_cpu() &&
                    t[4].is_contiguous() && t[5].is_contiguous(),
                "TileLang GQA rows metadata must be contiguous CPU tensors");
    TORCH_CHECK(t[0].dim() == 3 && t[1].dim() == 3 && t[2].dim() == 3 &&
                    t[3].dim() == 2,
                "TileLang GQA rows ranks mismatch");
    const int64_t rows = t[0].size(0);
    const int64_t heads = t[0].size(1);
    const int64_t head_dim = t[0].size(2);
    const int64_t cache_tokens = t[1].size(0);
    const int64_t slots = t[3].size(0);
    const int64_t capacity = t[3].size(1);
    TORCH_CHECK(rows >= 1 && rows <= 256 && (heads == 2 || heads == 6) &&
                    head_dim == 256,
                "TileLang GQA rows unsupported geometry");
    TORCH_CHECK(t[1].size(1) == 1 && t[1].size(2) == head_dim &&
                    t[2].sizes() == t[1].sizes(),
                "TileLang GQA rows KV layout");
    TORCH_CHECK(t[4].numel() == rows && t[5].numel() == rows,
                "TileLang GQA rows metadata length");
    TORCH_CHECK(t[6].sizes() == t[0].sizes(),
                "TileLang GQA rows output shape");
    TORCH_CHECK(slots > 0 && capacity > 0 && cache_tokens > 0,
                "TileLang GQA rows table/cache geometry");
    for (int64_t i = 0; i < rows; ++i) {
        requests[i] = read_index(t[4], i);
        lengths[i] = read_index(t[5], i);
        TORCH_CHECK(requests[i] >= 0 && requests[i] < slots,
                    "TileLang GQA rows request slot out of bounds");
        TORCH_CHECK(lengths[i] >= 1 && lengths[i] <= capacity,
                    "TileLang GQA rows length out of bounds");
    }
}

} // namespace

extern "C" void qwen_tilelang_register_gqa_rows(
    int64_t rows, int64_t slots, int64_t heads, int64_t head_dim,
    int64_t cache_tokens, int64_t capacity, double scale, void *call) {
    TORCH_CHECK(call != nullptr, "TileLang GQA rows kernel entry is null");
    std::lock_guard<std::mutex> lock(g_kernels_mutex);
    g_kernels[ShapeKey{rows, slots, heads, head_dim, cache_tokens, capacity,
                       scale_bits(scale)}] = reinterpret_cast<TilelangCall>(call);
}

extern "C" void qwen_tilelang_register_gqa_rows_split(
    int64_t rows, int64_t slots, int64_t heads, int64_t head_dim,
    int64_t cache_tokens, int64_t capacity, int64_t split, double scale,
    void *call) {
    TORCH_CHECK(call != nullptr, "TileLang GQA rows split kernel entry is null");
    TORCH_CHECK(split >= 2, "TileLang GQA rows split must be at least 2");
    std::lock_guard<std::mutex> lock(g_kernels_mutex);
    g_kernels_split[ShapeKeySplit{rows, slots, heads, head_dim, cache_tokens,
                                  capacity, split, scale_bits(scale)}] =
        reinterpret_cast<TilelangCallSplit>(call);
}

extern "C" void qwen_graph_gqa_rows_tilelang_dispatch(
    std::vector<at::Tensor> &t, const std::vector<ScalarArg> &s) {
    // Q, K, V, Table, Requests, Lengths; output.
    TORCH_CHECK(t.size() == 7 && s.size() == 1,
                "TileLang GQA rows graph dispatch ABI mismatch");
    alignas(64) int64_t requests[256];
    alignas(64) int64_t lengths[256];
    validate(t, requests, lengths);

    const int64_t rows = t[0].size(0);
    const int64_t heads = t[0].size(1);
    const int64_t head_dim = t[0].size(2);
    const int64_t cache_tokens = t[1].size(0);
    const int64_t slots = t[3].size(0);
    const int64_t capacity = t[3].size(1);
    const double scale = std::get<double>(s[0]);
    const ShapeKey key{rows, slots, heads, head_dim, cache_tokens, capacity,
                       scale_bits(scale)};
    TilelangCall call = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_kernels_mutex);
        auto it = g_kernels.find(key);
        TORCH_CHECK(it != g_kernels.end(),
                    "TileLang GQA rows kernel is not compiled for rows=", rows,
                    " slots=", slots, " heads=", heads, " head_dim=", head_dim,
                    " cache_tokens=", cache_tokens, " capacity=", capacity);
        call = it->second;
    }
    call(static_cast<uint8_t *>(t[0].data_ptr()),
         static_cast<uint8_t *>(t[1].data_ptr()),
         static_cast<uint8_t *>(t[2].data_ptr()),
         static_cast<uint8_t *>(t[3].data_ptr()),
         reinterpret_cast<uint8_t *>(requests),
         reinterpret_cast<uint8_t *>(lengths),
         static_cast<uint8_t *>(t[6].data_ptr()));
}

extern "C" void qwen_graph_gqa_rows_tilelang_split_dispatch(
    std::vector<at::Tensor> &t, const std::vector<ScalarArg> &s) {
    // Q, K, V, Table, Requests, Lengths; output, barrier counter, workspace.
    TORCH_CHECK(t.size() == 9 && s.size() == 1,
                "TileLang GQA rows split graph dispatch ABI mismatch");
    alignas(64) int64_t requests[256];
    alignas(64) int64_t lengths[256];
    validate(t, requests, lengths);

    const int64_t rows = t[0].size(0);
    const int64_t heads = t[0].size(1);
    const int64_t head_dim = t[0].size(2);
    const int64_t cache_tokens = t[1].size(0);
    const int64_t kv_heads = t[1].size(1);
    const int64_t slots = t[3].size(0);
    const int64_t capacity = t[3].size(1);
    TORCH_CHECK(t[7].device().is_cpu() && t[7].is_contiguous() &&
                    t[7].scalar_type() == at::kInt && t[7].numel() == 1,
                "TileLang GQA rows split counter must be one contiguous int32");
    TORCH_CHECK(t[8].device().is_cpu() && t[8].is_contiguous() &&
                    t[8].scalar_type() == at::kFloat && t[8].dim() == 2 &&
                    t[8].size(1) == head_dim + 2,
                "TileLang GQA rows split workspace must be a contiguous float "
                "matrix of head_dim + 2 columns");
    // The workspace the graph planned for this op carries the segment count:
    // one (max, sum, acc) partial row per (row, kv head, split, query head).
    const int64_t ws_rows = t[8].size(0);
    const int64_t per_split = rows * kv_heads * heads;
    TORCH_CHECK(per_split > 0 && ws_rows % per_split == 0,
                "TileLang GQA rows split workspace rows mismatch");
    const int64_t split = ws_rows / per_split;
    TORCH_CHECK(split >= 2, "TileLang GQA rows split must be at least 2");

    // Both extra buffers are graph-owned, and the merge pass reads the
    // workspace while the barrier still writes its counter: neither may alias
    // a tensor the kernel reads or writes.
    const uintptr_t ctr_begin = reinterpret_cast<uintptr_t>(t[7].data_ptr());
    const uintptr_t ctr_end = ctr_begin + t[7].numel() * t[7].element_size();
    const uintptr_t ws_begin = reinterpret_cast<uintptr_t>(t[8].data_ptr());
    const uintptr_t ws_end = ws_begin + t[8].numel() * t[8].element_size();
    for (size_t i = 0; i < 7; ++i) {
        const uintptr_t begin = reinterpret_cast<uintptr_t>(t[i].data_ptr());
        const uintptr_t end = begin + t[i].numel() * t[i].element_size();
        TORCH_CHECK(ctr_end <= begin || end <= ctr_begin,
                    "TileLang GQA rows split counter must not alias tensors");
        TORCH_CHECK(ws_end <= begin || end <= ws_begin,
                    "TileLang GQA rows split workspace must not alias tensors");
    }

    const double scale = std::get<double>(s[0]);
    const ShapeKeySplit key{rows, slots, heads, head_dim, cache_tokens,
                            capacity, split, scale_bits(scale)};
    TilelangCallSplit call = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_kernels_mutex);
        auto it = g_kernels_split.find(key);
        TORCH_CHECK(it != g_kernels_split.end(),
                    "TileLang GQA rows split kernel is not compiled for rows=",
                    rows, " slots=", slots, " heads=", heads, " head_dim=",
                    head_dim, " cache_tokens=", cache_tokens, " capacity=",
                    capacity, " split=", split);
        call = it->second;
    }
    // The in-kernel barrier counts launches, so every replay restarts it.
    t[7].data_ptr<int32_t>()[0] = 0;
    call(static_cast<uint8_t *>(t[0].data_ptr()),
         static_cast<uint8_t *>(t[1].data_ptr()),
         static_cast<uint8_t *>(t[2].data_ptr()),
         static_cast<uint8_t *>(t[3].data_ptr()),
         reinterpret_cast<uint8_t *>(requests),
         reinterpret_cast<uint8_t *>(lengths),
         static_cast<uint8_t *>(t[7].data_ptr()),
         static_cast<uint8_t *>(t[8].data_ptr()),
         static_cast<uint8_t *>(t[6].data_ptr()));
}
