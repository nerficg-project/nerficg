#include <cuda_runtime.h>
#include <cstdint>
#include <optional>
#include <tuple>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

/*
Exact k nearest neighbor search for 3D points.
Reference points are sorted by Morton code and grouped into leaves of consecutive points. An implicit tree of axis-aligned
bounding boxes (fixed branching factor) is built bottom-up over the leaves. Each query is initialized with the leaf
containing its position in Morton order and then traverses the tree depth-first without a stack, skipping every subtree
whose bounding box is not closer than the current k-th nearest neighbor. Queries are processed in Morton order so that the
threads of a warp traverse similar parts of the tree.
*/

namespace knn {

constexpr int leaf_size = 32;
constexpr int branching = 32;
constexpr int max_levels = 8;
constexpr int max_k = 32;
constexpr int block_size = 128;

struct Hierarchy {
    int64_t offset[max_levels]; // index of the first node of each level in the box arrays
    int count[max_levels];      // number of nodes per level
    int n_levels;
};

// explicitly rounded so that box distances never exceed the distances of the points they contain (keeps pruning exact)
__device__ __forceinline__ float squared_length(const float x, const float y, const float z) {
    return __fadd_rn(__fadd_rn(__fmul_rn(x, x), __fmul_rn(y, y)), __fmul_rn(z, z));
}

__device__ __forceinline__ float box_squared_distance(const float3& q, const float4& lo, const float4& hi) {
    const float x = fmaxf(fmaxf(__fsub_rn(lo.x, q.x), __fsub_rn(q.x, hi.x)), 0.0f);
    const float y = fmaxf(fmaxf(__fsub_rn(lo.y, q.y), __fsub_rn(q.y, hi.y)), 0.0f);
    const float z = fmaxf(fmaxf(__fsub_rn(lo.z, q.z), __fsub_rn(q.z, hi.z)), 0.0f);
    return squared_length(x, y, z);
}

__device__ __forceinline__ uint64_t split_by_3(const uint32_t a) {
    uint64_t x = a & 0x1fffff;
    x = (x | x << 32) & 0x1f00000000ffff;
    x = (x | x << 16) & 0x1f0000ff0000ff;
    x = (x | x << 8) & 0x100f00f00f00f00f;
    x = (x | x << 4) & 0x10c30c30c30c30c3;
    x = (x | x << 2) & 0x1249249249249249;
    return x;
}

__global__ void morton_codes_cu(
    const float3* __restrict__ points,
    const float3* __restrict__ minimum,
    const float* __restrict__ extent,
    int64_t* __restrict__ codes,
    const int n_points)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;
    const float3 p = points[idx];
    const float3 min = minimum[0];
    const float extent_rcp = 1.0f / extent[0];
    constexpr float factor = 2097151.0f; // 2^21 - 1
    const uint32_t x = static_cast<uint32_t>(__saturatef((p.x - min.x) * extent_rcp) * factor);
    const uint32_t y = static_cast<uint32_t>(__saturatef((p.y - min.y) * extent_rcp) * factor);
    const uint32_t z = static_cast<uint32_t>(__saturatef((p.z - min.z) * extent_rcp) * factor);
    codes[idx] = static_cast<int64_t>(split_by_3(x) | split_by_3(y) << 1 | split_by_3(z) << 2);
}

__global__ void gather_points_cu(
    const float3* __restrict__ points,
    const int64_t* __restrict__ order,
    float4* __restrict__ sorted_points,
    const int n_points)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;
    const int original_idx = static_cast<int>(order[idx]);
    const float3 p = points[original_idx];
    sorted_points[idx] = make_float4(p.x, p.y, p.z, __int_as_float(original_idx));
}

__global__ void leaf_boxes_cu(
    const float4* __restrict__ sorted_points,
    float4* __restrict__ box_min,
    float4* __restrict__ box_max,
    const int n_points,
    const int n_leaves)
{
    const int leaf = blockIdx.x * blockDim.x + threadIdx.x;
    if (leaf >= n_leaves) return;
    const int end = min((leaf + 1) * leaf_size, n_points);
    float3 lo = make_float3(INFINITY, INFINITY, INFINITY);
    float3 hi = make_float3(-INFINITY, -INFINITY, -INFINITY);
    for (int i = leaf * leaf_size; i < end; ++i) {
        const float4 p = sorted_points[i];
        lo = make_float3(fminf(lo.x, p.x), fminf(lo.y, p.y), fminf(lo.z, p.z));
        hi = make_float3(fmaxf(hi.x, p.x), fmaxf(hi.y, p.y), fmaxf(hi.z, p.z));
    }
    box_min[leaf] = make_float4(lo.x, lo.y, lo.z, 0.0f);
    box_max[leaf] = make_float4(hi.x, hi.y, hi.z, 0.0f);
}

__global__ void node_boxes_cu(
    float4* __restrict__ box_min,
    float4* __restrict__ box_max,
    const int64_t child_offset,
    const int n_children,
    const int64_t node_offset,
    const int n_nodes)
{
    const int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= n_nodes) return;
    const int end = min((node + 1) * branching, n_children);
    float4 lo = make_float4(INFINITY, INFINITY, INFINITY, 0.0f);
    float4 hi = make_float4(-INFINITY, -INFINITY, -INFINITY, 0.0f);
    for (int i = node * branching; i < end; ++i) {
        const float4 child_lo = box_min[child_offset + i];
        const float4 child_hi = box_max[child_offset + i];
        lo = make_float4(fminf(lo.x, child_lo.x), fminf(lo.y, child_lo.y), fminf(lo.z, child_lo.z), 0.0f);
        hi = make_float4(fmaxf(hi.x, child_hi.x), fmaxf(hi.y, child_hi.y), fmaxf(hi.z, child_hi.z), 0.0f);
    }
    box_min[node_offset + node] = lo;
    box_max[node_offset + node] = hi;
}

// K is the compile-time capacity of the neighbor list, k <= K the requested number of neighbors
template <int K>
__global__ void __launch_bounds__(block_size) knn_cu(
    const float4* __restrict__ sorted_points,
    const float4* __restrict__ box_min,
    const float4* __restrict__ box_max,
    const Hierarchy hierarchy,
    const float3* __restrict__ sorted_queries, // nullptr: the reference points themselves are the queries
    const int64_t* __restrict__ query_order,
    const int64_t* __restrict__ query_rank,
    float* __restrict__ squared_distances,
    int64_t* __restrict__ indices,
    const int n_points,
    const int n_queries,
    const int k)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_queries) return;
    const bool self_query = sorted_queries == nullptr;
    float3 q;
    int64_t rank, row;
    if (self_query) {
        const float4 p = sorted_points[idx];
        q = make_float3(p.x, p.y, p.z);
        rank = idx;
        row = __float_as_int(p.w);
    }
    else {
        q = sorted_queries[idx];
        rank = min(query_rank[idx], static_cast<int64_t>(n_points - 1));
        row = query_order[idx];
    }
    const int excluded = self_query ? idx : -1;

    // ascending neighbor list; constant indices only so that it stays in registers
    float best_distances[K];
    int best_indices[K];
    #pragma unroll
    for (int j = 0; j < K; ++j) best_distances[j] = INFINITY;
    float worst = INFINITY;

    const auto scan_leaf = [&](const int leaf) {
        const int end = min((leaf + 1) * leaf_size, n_points);
        for (int i = leaf * leaf_size; i < end; ++i) {
            if (i == excluded) continue;
            const float4 p = sorted_points[i];
            const float d = squared_length(__fsub_rn(p.x, q.x), __fsub_rn(p.y, q.y), __fsub_rn(p.z, q.z));
            if (d >= worst) continue;
            const int original_idx = __float_as_int(p.w);
            bool placed = false;
            #pragma unroll
            for (int j = K - 1; j > 0; --j) {
                if (j < k && !placed) {
                    if (best_distances[j - 1] > d) {
                        best_distances[j] = best_distances[j - 1];
                        best_indices[j] = best_indices[j - 1];
                    }
                    else {
                        best_distances[j] = d;
                        best_indices[j] = original_idx;
                        placed = true;
                    }
                }
            }
            if (!placed) {
                best_distances[0] = d;
                best_indices[0] = original_idx;
            }
            #pragma unroll
            for (int j = 0; j < K; ++j)
                if (j == k - 1) worst = best_distances[j];
        }
    };

    // the leaf containing the query in Morton order provides a tight initial bound
    const int start_leaf = static_cast<int>(rank / leaf_size);
    scan_leaf(start_leaf);

    // stackless depth-first traversal of the implicit tree
    const int top = hierarchy.n_levels - 1;
    int level = top;
    int node = 0;
    while (true) {
        const bool visit = (level > 0 || node != start_leaf) && box_squared_distance(
            q, box_min[hierarchy.offset[level] + node], box_max[hierarchy.offset[level] + node]
        ) < worst;
        if (visit && level > 0) {
            --level;
            node *= branching;
            continue;
        }
        if (visit) scan_leaf(node);
        ++node;
        // move up once all children of the parent are done
        while (level < top && (node % branching == 0 || node >= hierarchy.count[level])) {
            node = (node - 1) / branching + 1;
            ++level;
        }
        if (level == top && node >= hierarchy.count[top]) break;
    }

    #pragma unroll
    for (int j = 0; j < K; ++j) {
        if (j < k) {
            squared_distances[row * k + j] = best_distances[j];
            indices[row * k + j] = best_indices[j];
        }
    }
}

torch::Tensor morton_codes(const torch::Tensor& points, const torch::Tensor& minimum, const torch::Tensor& extent) {
    const int n_points = points.size(0);
    auto codes = torch::empty({n_points}, points.options().dtype(torch::kLong));
    morton_codes_cu<<<(n_points + block_size - 1) / block_size, block_size, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float3*>(points.data_ptr<float>()),
        reinterpret_cast<const float3*>(minimum.data_ptr<float>()),
        extent.data_ptr<float>(),
        codes.data_ptr<int64_t>(),
        n_points
    );
    return codes;
}

void check_points(const torch::Tensor& points, const char* name) {
    TORCH_CHECK(points.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(points.dtype() == torch::kFloat32, name, " must be float32");
    TORCH_CHECK(points.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(points.dim() == 2 && points.size(1) == 3, name, " must have shape (N, 3)");
}

std::tuple<torch::Tensor, torch::Tensor> knn(
    const torch::Tensor& points,
    const std::optional<torch::Tensor>& queries,
    const int64_t k)
{
    check_points(points, "points");
    const at::cuda::CUDAGuard device_guard(points.device());
    if (queries.has_value()) check_points(queries.value(), "queries");
    TORCH_CHECK(k >= 1 && k <= max_k, "k must be in [1, ", max_k, "]");
    TORCH_CHECK(points.size(0) < (int64_t(1) << 31), "number of points must be below 2^31");
    const int64_t n_candidates = queries.has_value() ? points.size(0) : points.size(0) - 1; // self queries exclude themselves
    TORCH_CHECK(k <= n_candidates, "k = ", k, " exceeds the number of available neighbors (", n_candidates, ")");
    const int n_points = points.size(0);
    const int n_queries = queries.has_value() ? queries.value().size(0) : n_points;
    auto squared_distances = torch::empty({n_queries, k}, points.options());
    auto indices = torch::empty({n_queries, k}, points.options().dtype(torch::kLong));
    if (n_queries == 0) return {squared_distances, indices};
    auto stream = at::cuda::getCurrentCUDAStream();

    // sort reference points by Morton code
    auto [minimum, maximum] = points.aminmax(0);
    const torch::Tensor extent = (maximum - minimum).amax().clamp_min(1e-30);
    auto [sorted_codes, order] = morton_codes(points, minimum, extent).sort(true, 0, false);
    auto sorted_points = torch::empty({n_points, 4}, points.options());
    gather_points_cu<<<(n_points + block_size - 1) / block_size, block_size, 0, stream>>>(
        reinterpret_cast<const float3*>(points.data_ptr<float>()),
        order.data_ptr<int64_t>(),
        reinterpret_cast<float4*>(sorted_points.data_ptr<float>()),
        n_points
    );

    // bounding box hierarchy, level 0 = leaves
    Hierarchy hierarchy{};
    hierarchy.count[0] = (n_points + leaf_size - 1) / leaf_size;
    hierarchy.n_levels = 1;
    int64_t n_nodes = hierarchy.count[0];
    while (hierarchy.count[hierarchy.n_levels - 1] > branching) {
        hierarchy.offset[hierarchy.n_levels] = n_nodes;
        hierarchy.count[hierarchy.n_levels] = (hierarchy.count[hierarchy.n_levels - 1] + branching - 1) / branching;
        n_nodes += hierarchy.count[hierarchy.n_levels];
        ++hierarchy.n_levels;
    }
    auto box_min = torch::empty({n_nodes, 4}, points.options());
    auto box_max = torch::empty({n_nodes, 4}, points.options());
    float4* box_min_ptr = reinterpret_cast<float4*>(box_min.data_ptr<float>());
    float4* box_max_ptr = reinterpret_cast<float4*>(box_max.data_ptr<float>());
    leaf_boxes_cu<<<(hierarchy.count[0] + block_size - 1) / block_size, block_size, 0, stream>>>(
        reinterpret_cast<const float4*>(sorted_points.data_ptr<float>()),
        box_min_ptr,
        box_max_ptr,
        n_points,
        hierarchy.count[0]
    );
    for (int level = 1; level < hierarchy.n_levels; ++level) {
        node_boxes_cu<<<(hierarchy.count[level] + block_size - 1) / block_size, block_size, 0, stream>>>(
            box_min_ptr,
            box_max_ptr,
            hierarchy.offset[level - 1],
            hierarchy.count[level - 1],
            hierarchy.offset[level],
            hierarchy.count[level]
        );
    }

    // sort external queries by Morton code and locate them in the reference order
    torch::Tensor sorted_queries, query_order, query_rank;
    if (queries.has_value()) {
        auto [sorted_query_codes, query_order_] = morton_codes(queries.value(), minimum, extent).sort(true, 0, false);
        query_order = query_order_;
        sorted_queries = queries.value().index_select(0, query_order);
        query_rank = torch::searchsorted(sorted_codes, sorted_query_codes);
    }

    #define KNN_LAUNCH(K) knn_cu<K><<<(n_queries + block_size - 1) / block_size, block_size, 0, stream>>>( \
        reinterpret_cast<const float4*>(sorted_points.data_ptr<float>()), \
        box_min_ptr, \
        box_max_ptr, \
        hierarchy, \
        queries.has_value() ? reinterpret_cast<const float3*>(sorted_queries.data_ptr<float>()) : nullptr, \
        queries.has_value() ? query_order.data_ptr<int64_t>() : nullptr, \
        queries.has_value() ? query_rank.data_ptr<int64_t>() : nullptr, \
        squared_distances.data_ptr<float>(), \
        indices.data_ptr<int64_t>(), \
        n_points, \
        n_queries, \
        static_cast<int>(k) \
    )
    if (k <= 4) KNN_LAUNCH(4);
    else if (k <= 8) KNN_LAUNCH(8);
    else if (k <= 16) KNN_LAUNCH(16);
    else KNN_LAUNCH(32);
    #undef KNN_LAUNCH

    return {squared_distances, indices};
}

} // namespace knn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("knn", &knn::knn);
}
