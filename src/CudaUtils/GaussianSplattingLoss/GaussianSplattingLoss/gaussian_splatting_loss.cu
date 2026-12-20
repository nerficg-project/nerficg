#include <cuda_runtime.h>
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

/*
Fused L1 and DSSIM losses as used by 3D Gaussian Splatting. The SSIM uses an 11x11 Gaussian window
(sigma = 1.5) and zero padding.
Input and target are float32 tensors of shape (C, H, W).
An optional (H, W) weight map scales the per-pixel losses, optional (H, W) L1 and DSSIM maps receive the per-pixel
losses averaged over all channels.
The SSIM kernels are based on fused-ssim (https://github.com/rahul-goel/fused-ssim, MIT license, Copyright (c) 2024 Rahul
Goel): the forward computes the SSIM with separable convolutions in shared memory and stores its partial derivatives w.r.t.
mu1, sigma1^2, and sigma12, which the backward convolves again to obtain the gradient w.r.t. the input.
*/

namespace {

constexpr int block_size_x = 16;
constexpr int block_size_y = 16;
constexpr int block_size = block_size_x * block_size_y;
constexpr int halo = 5;
constexpr int tile_size_x = block_size_x + 2 * halo;
constexpr int tile_size_y = block_size_y + 2 * halo;
constexpr float C1 = 0.01f * 0.01f;
constexpr float C2 = 0.03f * 0.03f;

// normalized Gaussian weights (sigma = 1.5) indexed by the distance to the window center
__constant__ float gaussian_weights[halo + 1] = {
    0.26601171493530273f,
    0.21300552785396576f,
    0.10936068743467331f,
    0.036000773310661316f,
    0.0075987582094967365f,
    0.001028380123898387f
};

__device__ __forceinline__ float warp_sum(float value) {
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
    // HIP's _sync shuffles need a 64-bit mask; offsets below 32 also sum 32-lane groups on 64-wide wavefronts
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor(value, offset);
#else
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor_sync(0xffffffffu, value, offset);
#endif
    return value;
}

__global__ void forward_cu(
    const float* __restrict__ input,
    const float* __restrict__ target,
    const float* __restrict__ weight,
    float* __restrict__ partials,
    float* __restrict__ losses,
    float* __restrict__ l1_map,
    float* __restrict__ dssim_map,
    const float n_values_rcp,
    const int width,
    const int height,
    const int n_channels,
    const int64_t n_values)
{
    __shared__ float2 tile[tile_size_y][tile_size_x];
    // horizontally convolved x, x^2, y, y^2, xy
    __shared__ float horizontal[tile_size_y][block_size_x][5];
    const int tile_x = blockIdx.x * block_size_x, tile_y = blockIdx.y * block_size_y;
    const int x = tile_x + threadIdx.x, y = tile_y + threadIdx.y;
    const bool active = x < width && y < height;
    const int pixel = y * width + x;
    const float pixel_weight = active && weight != nullptr ? weight[pixel] : 1.0f;
    float l1_sum = 0.0f, dssim_sum = 0.0f;
    for (int channel = 0; channel < n_channels; ++channel) {
        const int64_t channel_offset = static_cast<int64_t>(channel) * width * height;

        // load input and target tile with zero padding
        for (int idx = threadIdx.y * block_size_x + threadIdx.x; idx < tile_size_x * tile_size_y; idx += block_size) {
            const int local_x = idx % tile_size_x, local_y = idx / tile_size_x;
            const int load_x = tile_x + local_x - halo, load_y = tile_y + local_y - halo;
            const bool inside = load_x >= 0 && load_x < width && load_y >= 0 && load_y < height;
            const int64_t load_idx = channel_offset + load_y * width + load_x;
            tile[local_y][local_x] = inside ? make_float2(input[load_idx], target[load_idx]) : make_float2(0.0f, 0.0f);
        }
        __syncthreads();

        // horizontal pass
        for (int local_y = threadIdx.y; local_y < tile_size_y; local_y += block_size_y) {
            const int local_x = threadIdx.x + halo;
            float sum_x = 0.0f, sum_xx = 0.0f, sum_y = 0.0f, sum_yy = 0.0f, sum_xy = 0.0f;
            #pragma unroll
            for (int d = 1; d <= halo; ++d) {
                const float w = gaussian_weights[d];
                const float2 left = tile[local_y][local_x - d];
                const float2 right = tile[local_y][local_x + d];
                sum_x += (left.x + right.x) * w;
                sum_xx += (left.x * left.x + right.x * right.x) * w;
                sum_y += (left.y + right.y) * w;
                sum_yy += (left.y * left.y + right.y * right.y) * w;
                sum_xy += (left.x * left.y + right.x * right.y) * w;
            }
            const float w = gaussian_weights[0];
            const float2 center = tile[local_y][local_x];
            horizontal[local_y][threadIdx.x][0] = sum_x + center.x * w;
            horizontal[local_y][threadIdx.x][1] = sum_xx + center.x * center.x * w;
            horizontal[local_y][threadIdx.x][2] = sum_y + center.y * w;
            horizontal[local_y][threadIdx.x][3] = sum_yy + center.y * center.y * w;
            horizontal[local_y][threadIdx.x][4] = sum_xy + center.x * center.y * w;
        }
        __syncthreads();

        // vertical pass, SSIM, and L1
        if (active) {
            const float2 center = tile[threadIdx.y + halo][threadIdx.x + halo];
            l1_sum += fabsf(center.x - center.y);
            const int local_y = threadIdx.y + halo;
            float sums[5];
            #pragma unroll
            for (int i = 0; i < 5; ++i) {
                float sum = 0.0f;
                #pragma unroll
                for (int d = 1; d <= halo; ++d) sum += (horizontal[local_y - d][threadIdx.x][i] + horizontal[local_y + d][threadIdx.x][i]) * gaussian_weights[d];
                sums[i] = sum + horizontal[local_y][threadIdx.x][i] * gaussian_weights[0];
            }
            const float mu1 = sums[0], mu2 = sums[2];
            const float mu1_sq = mu1 * mu1, mu2_sq = mu2 * mu2;
            const float sigma1_sq = fmaxf(0.0f, sums[1] - mu1_sq);
            const float sigma2_sq = fmaxf(0.0f, sums[3] - mu2_sq);
            const float sigma12 = sums[4] - mu1 * mu2;
            const float A = mu1_sq + mu2_sq + C1;
            const float B = sigma1_sq + sigma2_sq + C2;
            const float C = 2.0f * mu1 * mu2 + C1;
            const float D = 2.0f * sigma12 + C2;
            const float ssim = (C * D) / (A * B);
            const bool clamped = ssim < -1.0f || ssim > 1.0f;
            dssim_sum += 1.0f - fmaxf(-1.0f, fminf(1.0f, ssim));
            // weighted partial derivatives of the SSIM w.r.t. mu1, sigma1^2, and sigma12 (zero if clamped)
            const int64_t idx = channel_offset + pixel;
            partials[idx] = clamped ? 0.0f : pixel_weight * (
                (mu2 * 2.0f * D) / (A * B)
                - (mu2 * 2.0f * C) / (A * B)
                - (mu1 * 2.0f * C * D) / (A * A * B)
                + (mu1 * 2.0f * C * D) / (A * B * B)
            );
            partials[n_values + idx] = clamped ? 0.0f : pixel_weight * (-C * D) / (A * B * B);
            partials[2 * n_values + idx] = clamped ? 0.0f : pixel_weight * (2.0f * C) / (A * B);
        }
        // the next channel reuses the shared memory
        __syncthreads();
    }
    if (active && l1_map != nullptr) l1_map[pixel] = l1_sum / n_channels;
    if (active && dssim_map != nullptr) dssim_map[pixel] = dssim_sum / n_channels;

    // block sums (warp shuffles, then the first warp over the warp sums), one atomic per loss and block
    __shared__ float warp_sums[2][block_size / 32];
    const int thread_rank = threadIdx.y * block_size_x + threadIdx.x;
    const int lane = thread_rank % 32, warp = thread_rank / 32;
    float l1 = warp_sum(pixel_weight * l1_sum);
    float dssim = warp_sum(pixel_weight * dssim_sum);
    if (lane == 0) {
        warp_sums[0][warp] = l1;
        warp_sums[1][warp] = dssim;
    }
    __syncthreads();
    if (warp != 0) return;
    const bool has_sum = lane < block_size / 32;
    l1 = warp_sum(has_sum ? warp_sums[0][lane] : 0.0f) * n_values_rcp;
    dssim = warp_sum(has_sum ? warp_sums[1][lane] : 0.0f) * n_values_rcp;
    if (lane == 0) {
        atomicAdd(&losses[0], l1);
        atomicAdd(&losses[1], dssim);
    }
}

__global__ void backward_cu(
    const float* __restrict__ grad_losses,
    const float* __restrict__ input,
    const float* __restrict__ target,
    const float* __restrict__ partials,
    const float* __restrict__ weight,
    const float* __restrict__ dssim_map,
    float* __restrict__ grad_input,
    float* __restrict__ grad_weight,
    const float n_values_rcp,
    const int width,
    const int height,
    const int n_channels,
    const int64_t n_values)
{
    __shared__ float tile[3][tile_size_y][tile_size_x];
    __shared__ float horizontal[tile_size_y][block_size_x][3];
    const int tile_x = blockIdx.x * block_size_x, tile_y = blockIdx.y * block_size_y;
    const int x = tile_x + threadIdx.x, y = tile_y + threadIdx.y;
    const bool active = x < width && y < height;
    const int pixel = y * width + x;
    const float pixel_weight = active && weight != nullptr ? weight[pixel] : 1.0f;
    const float grad_l1 = grad_losses[0] * n_values_rcp;
    const float grad_dssim = grad_losses[1] * n_values_rcp;
    float l1_sum = 0.0f;
    for (int channel = 0; channel < n_channels; ++channel) {
        const int64_t channel_offset = static_cast<int64_t>(channel) * width * height;

        // load partial derivatives tile with zero padding
        for (int idx = threadIdx.y * block_size_x + threadIdx.x; idx < tile_size_x * tile_size_y; idx += block_size) {
            const int local_x = idx % tile_size_x, local_y = idx / tile_size_x;
            const int load_x = tile_x + local_x - halo, load_y = tile_y + local_y - halo;
            const bool inside = load_x >= 0 && load_x < width && load_y >= 0 && load_y < height;
            const int64_t load_idx = channel_offset + load_y * width + load_x;
            #pragma unroll
            for (int i = 0; i < 3; ++i) tile[i][local_y][local_x] = inside ? partials[i * n_values + load_idx] : 0.0f;
        }
        __syncthreads();

        // horizontal pass
        for (int local_y = threadIdx.y; local_y < tile_size_y; local_y += block_size_y) {
            const int local_x = threadIdx.x + halo;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                float sum = 0.0f;
                #pragma unroll
                for (int d = 1; d <= halo; ++d) sum += (tile[i][local_y][local_x - d] + tile[i][local_y][local_x + d]) * gaussian_weights[d];
                horizontal[local_y][threadIdx.x][i] = sum + tile[i][local_y][local_x] * gaussian_weights[0];
            }
        }
        __syncthreads();

        // vertical pass and chain rule
        if (active) {
            const int local_y = threadIdx.y + halo;
            float sums[3];
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                float sum = 0.0f;
                #pragma unroll
                for (int d = 1; d <= halo; ++d) sum += (horizontal[local_y - d][threadIdx.x][i] + horizontal[local_y + d][threadIdx.x][i]) * gaussian_weights[d];
                sums[i] = sum + horizontal[local_y][threadIdx.x][i] * gaussian_weights[0];
            }
            const int64_t idx = channel_offset + pixel;
            const float value = input[idx], target_value = target[idx];
            const float difference = value - target_value;
            l1_sum += fabsf(difference);
            const float grad_ssim = sums[0] + 2.0f * value * sums[1] + target_value * sums[2];
            grad_input[idx] = grad_l1 * pixel_weight * static_cast<float>((difference > 0.0f) - (difference < 0.0f)) - grad_dssim * grad_ssim;
        }
        // the next channel reuses the shared memory
        __syncthreads();
    }
    // the DSSIM map holds the mean over all channels
    if (active && grad_weight != nullptr) grad_weight[pixel] = grad_l1 * l1_sum + grad_dssim * n_channels * dssim_map[pixel];
}

}

// returns the losses (L1, DSSIM) and the partial derivatives of the SSIM needed by the backward
std::tuple<torch::Tensor, torch::Tensor> forward(
    const torch::Tensor& input,
    const torch::Tensor& target,
    const std::optional<torch::Tensor>& weight,
    const std::optional<torch::Tensor>& l1_map,
    const std::optional<torch::Tensor>& dssim_map)
{
    TORCH_CHECK(input.is_cuda() && input.dtype() == torch::kFloat32, "input must be a float32 CUDA tensor");
    const at::cuda::CUDAGuard device_guard(input.device());
    TORCH_CHECK(input.dim() == 3, "input must have shape (C, H, W)");
    TORCH_CHECK(target.device() == input.device() && target.dtype() == torch::kFloat32 && target.sizes() == input.sizes(), "target must match input");
    const int n_channels = input.size(0), height = input.size(1), width = input.size(2);
    const int64_t n_pixels = static_cast<int64_t>(width) * height;
    TORCH_CHECK(!weight.has_value() || (weight->dtype() == torch::kFloat32 && weight->numel() == n_pixels), "weight must be float32 with H x W elements");
    for (const auto& map : {l1_map, dssim_map})
        TORCH_CHECK(!map.has_value() || (map->dtype() == torch::kFloat32 && map->is_contiguous() && map->numel() == n_pixels), "loss maps must be contiguous float32 with H x W elements");

    const int64_t n_values = input.numel();
    const torch::Tensor weight_contiguous = weight.has_value() ? weight->contiguous() : torch::Tensor();
    auto losses = torch::zeros({2}, input.options());
    auto partials = torch::empty({3, n_values}, input.options());
    const dim3 grid((width + block_size_x - 1) / block_size_x, (height + block_size_y - 1) / block_size_y);
    forward_cu<<<grid, dim3(block_size_x, block_size_y), 0, at::cuda::getCurrentCUDAStream()>>>(
        input.contiguous().data_ptr<float>(),
        target.contiguous().data_ptr<float>(),
        weight.has_value() ? weight_contiguous.data_ptr<float>() : nullptr,
        partials.data_ptr<float>(),
        losses.data_ptr<float>(),
        l1_map.has_value() ? l1_map->data_ptr<float>() : nullptr,
        dssim_map.has_value() ? dssim_map->data_ptr<float>() : nullptr,
        static_cast<float>(1.0 / static_cast<double>(n_values)),
        width,
        height,
        n_channels,
        n_values
    );
    return {losses, partials};
}

// returns the gradients w.r.t. the input and the weight
std::tuple<torch::Tensor, std::optional<torch::Tensor>> backward(
    const torch::Tensor& grad_losses,
    const torch::Tensor& input,
    const torch::Tensor& target,
    const torch::Tensor& partials,
    const std::optional<torch::Tensor>& weight,
    const std::optional<torch::Tensor>& dssim_map)
{
    const at::cuda::CUDAGuard device_guard(input.device());
    const int n_channels = input.size(0), height = input.size(1), width = input.size(2);
    const int64_t n_values = input.numel();
    auto grad_input = torch::empty(input.sizes(), input.options());
    const torch::Tensor weight_contiguous = weight.has_value() ? weight->contiguous() : torch::Tensor();
    std::optional<torch::Tensor> grad_weight;
    if (weight.has_value()) grad_weight = torch::empty_like(weight_contiguous);
    const dim3 grid((width + block_size_x - 1) / block_size_x, (height + block_size_y - 1) / block_size_y);
    backward_cu<<<grid, dim3(block_size_x, block_size_y), 0, at::cuda::getCurrentCUDAStream()>>>(
        grad_losses.contiguous().data_ptr<float>(),
        input.contiguous().data_ptr<float>(),
        target.contiguous().data_ptr<float>(),
        partials.data_ptr<float>(),
        weight.has_value() ? weight_contiguous.data_ptr<float>() : nullptr,
        weight.has_value() ? dssim_map->data_ptr<float>() : nullptr,
        grad_input.data_ptr<float>(),
        weight.has_value() ? grad_weight->data_ptr<float>() : nullptr,
        static_cast<float>(1.0 / static_cast<double>(n_values)),
        width,
        height,
        n_channels,
        n_values
    );
    return {grad_input, grad_weight};
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward);
    m.def("backward", &backward);
}
