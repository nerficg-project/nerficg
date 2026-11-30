#include <cuda_runtime.h>
#include <cstdint>
#include <mutex>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/cuda/CUDAGuard.h>
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
// hipRAND has no counterpart of curand_Philox4x32_10, so define the same
// Philox4x32-10 bijection (Random123): ten rounds with the key bumped in between.
__device__ inline uint4 curand_Philox4x32_10(uint4 counter, uint2 key) {
    for (int round = 0; round < 10; round++) {
        if (round > 0) key = make_uint2(key.x + 0x9E3779B9u, key.y + 0xBB67AE85u);
        const uint32_t hi0 = __umulhi(0xD2511F53u, counter.x);
        const uint32_t hi1 = __umulhi(0xCD9E8D57u, counter.z);
        counter = make_uint4(hi1 ^ counter.y ^ key.x, 0xCD9E8D57u * counter.z, hi0 ^ counter.w ^ key.y, 0xD2511F53u * counter.x);
    }
    return counter;
}
#define __trap() __builtin_trap()
#else
#include <curand_philox4x32_x.h>
#endif

__global__ void multinomial_cu(
    const double* __restrict__ cdf,
    int64_t* __restrict__ indices,
    const int64_t n_categories,
    const int64_t n_samples,
    const uint64_t seed,
    const uint64_t offset)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;
    const double total = cdf[n_categories - 1];
    if (!(total > 0.0 && total < INFINITY)) __trap(); // weights must have a positive finite sum
    const uint64_t counter = offset / 4;
    const uint4 bits = curand_Philox4x32_10(
        make_uint4(static_cast<uint32_t>(counter), static_cast<uint32_t>(counter >> 32), static_cast<uint32_t>(idx), static_cast<uint32_t>(idx >> 32)),
        make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32))
    );
    // uniform in [0, 1) with 53 random bits, scaled and kept below the total (reaching it selects the last category even with zero weight)
    const double u = (static_cast<double>(bits.x >> 5) * 67108864.0 + static_cast<double>(bits.y >> 6)) * (1.0 / 9007199254740992.0);
    const int64_t value_bits = __double_as_longlong(fmin(u * total, nextafter(total, 0.0)));
    // first category with cdf > value, never a zero-weight one (also for u = 0); nonnegative doubles order like their bits as int64,
    // which avoids slow fp64 comparisons
    const int64_t* cdf_bits = reinterpret_cast<const int64_t*>(cdf);
    int64_t first = 0, last = n_categories - 1;
    while (first < last) {
        const int64_t middle = first + (last - first) / 2;
        if (cdf_bits[middle] > value_bits) last = middle;
        else first = middle + 1;
    }
    indices[idx] = first;
}

torch::Tensor multinomial(const torch::Tensor& weights, const int64_t n_samples) {
    TORCH_CHECK(weights.is_cuda(), "weights must be a CUDA tensor");
    const at::cuda::CUDAGuard device_guard(weights.device());
    TORCH_CHECK(weights.is_floating_point(), "weights must be a floating point tensor");
    TORCH_CHECK(weights.dim() == 1 && weights.size(0) > 0, "weights must have shape (N,) with N > 0");
    TORCH_CHECK(n_samples >= 0, "n_samples must be nonnegative");

    auto indices = torch::empty({n_samples}, weights.options().dtype(torch::kLong));
    if (n_samples == 0) return indices;
    auto cdf = weights.to(torch::kFloat64).cumsum(0); // a float32 prefix sum loses small weights for many categories

    // draw philox seed and offset from torch's cuda generator
    uint64_t seed, offset;
    {
        auto* generator = at::check_generator<at::CUDAGeneratorImpl>(at::cuda::detail::getDefaultCUDAGenerator(weights.device().index()));
        std::lock_guard<std::mutex> lock(generator->mutex_);
        std::tie(seed, offset) = generator->philox_engine_inputs(4);
    }

    constexpr uint32_t block_size = 256;
    const uint32_t grid_size = (n_samples + block_size - 1) / block_size;
    auto stream = at::cuda::getCurrentCUDAStream();
    multinomial_cu<<<grid_size, block_size, 0, stream>>>(
        cdf.data_ptr<double>(),
        indices.data_ptr<int64_t>(),
        cdf.size(0),
        n_samples,
        seed,
        offset
    );

    return indices;
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("multinomial", &multinomial);
}
