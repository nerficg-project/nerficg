#include <cuda_runtime.h>
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <math_constants.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace cg = cooperative_groups;

/*
Color coding as in
1. Baker et al., "A Database and Evaluation Methodology for Optical Flow", ICCV 2007
2. https://github.com/pytorch/vision/blob/v0.23.0/torchvision/utils.py (flow_to_image)
*/

// strided view of a 3D image tensor (CxHxW or HxWxC)
struct ImageAccessor {
    int64_t stride_c, stride_y, stride_x;
    __device__ __forceinline__ int64_t offset(const int c, const int y, const int x) const {
        return c * stride_c + y * stride_y + x * stride_x;
    }
};

// Middlebury color wheel with 55 entries: red, yellow, green, cyan, blue, and magenta with 15, 6, 4, 11, 13, and 6 steps
__device__ __forceinline__ float3 wheel_color(int k) {
    if (k < 15) return make_float3(1.0f, (255 * k / 15) / 255.0f, 0.0f);
    k -= 15;
    if (k < 6) return make_float3(1.0f - (255 * k / 6) / 255.0f, 1.0f, 0.0f);
    k -= 6;
    if (k < 4) return make_float3(0.0f, 1.0f, (255 * k / 4) / 255.0f);
    k -= 4;
    if (k < 11) return make_float3(0.0f, 1.0f - (255 * k / 11) / 255.0f, 1.0f);
    k -= 11;
    if (k < 13) return make_float3((255 * k / 13) / 255.0f, 0.0f, 1.0f);
    k -= 13;
    return make_float3(1.0f, 0.0f, 1.0f - (255 * k / 6) / 255.0f);
}

// maximum squared flow magnitude over the pixels with mask > 0.99; non-negative floats order like their bit patterns
__global__ void max_squared_magnitude_cu(
    const float* __restrict__ flow,
    const ImageAccessor flow_accessor,
    const float* __restrict__ mask,
    const ImageAccessor mask_accessor,
    uint32_t* __restrict__ max_squared_magnitude,
    const int width,
    const int n_pixels)
{
    const cg::thread_block_tile<32> warp = cg::tiled_partition<32>(cg::this_thread_block());
    float value = 0.0f;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n_pixels; idx += gridDim.x * blockDim.x) {
        const int y = idx / width;
        const int x = idx - y * width;
        if (mask != nullptr && !(mask[mask_accessor.offset(0, y, x)] > 0.99f)) continue;
        const float u = flow[flow_accessor.offset(0, y, x)];
        const float v = flow[flow_accessor.offset(1, y, x)];
        value = fmaxf(value, u * u + v * v);
    }
    value = cg::reduce(warp, value, cg::greater<float>());
    if (warp.thread_rank() == 0) atomicMax(max_squared_magnitude, __float_as_uint(value));
}

// hue encodes the direction, saturation the relative magnitude (fixed maximum if max_squared_magnitude is nullptr);
// magnitudes beyond the maximum darken the color
__global__ void colorize_optical_flow_cu(
    const float* __restrict__ flow,
    const ImageAccessor flow_accessor,
    const float* __restrict__ mask,
    const ImageAccessor mask_accessor,
    const uint32_t* __restrict__ max_squared_magnitude,
    const float fixed_max_magnitude,
    const float exponent,
    float* __restrict__ image,
    const ImageAccessor image_accessor,
    const int width,
    const int n_pixels)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pixels) return;
    const int y = idx / width;
    const int x = idx - y * width;
    const float u = flow[flow_accessor.offset(0, y, x)];
    const float v = flow[flow_accessor.offset(1, y, x)];
    const float max_magnitude = max_squared_magnitude != nullptr ? sqrtf(__uint_as_float(max_squared_magnitude[0])) : fixed_max_magnitude;
    const float radius = max_magnitude > 0.0f ? powf(sqrtf(u * u + v * v) / max_magnitude, exponent) : 0.0f;
    const float position = (atan2f(-v, -u) * (1.0f / CUDART_PI_F) + 1.0f) * 0.5f * 54.0f;
    const int k0 = min(static_cast<int>(position), 54);
    const float f = position - k0;
    const float3 color0 = wheel_color(k0);
    const float3 color1 = wheel_color(k0 == 54 ? 0 : k0 + 1);
    const float color[3] = {color0.x + f * (color1.x - color0.x), color0.y + f * (color1.y - color0.y), color0.z + f * (color1.z - color0.z)};
    const float weight = mask != nullptr ? mask[mask_accessor.offset(0, y, x)] : 1.0f;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float value = radius <= 1.0f ? 1.0f - radius * (1.0f - color[c]) : 0.75f * color[c];
        image[image_accessor.offset(c, y, x)] = weight * value;
    }
}

ImageAccessor make_accessor(const torch::Tensor& tensor, const bool channels_first) {
    return channels_first
        ? ImageAccessor{tensor.stride(0), tensor.stride(1), tensor.stride(2)}
        : ImageAccessor{tensor.stride(2), tensor.stride(0), tensor.stride(1)};
}

torch::Tensor colorize_optical_flow(const torch::Tensor& flow, const std::optional<double> max_magnitude, const std::optional<torch::Tensor>& mask, const double exponent) {
    TORCH_CHECK(flow.is_cuda() && flow.dtype() == torch::kFloat32, "flow must be a float32 CUDA tensor");
    const at::cuda::CUDAGuard device_guard(flow.device());
    TORCH_CHECK(flow.dim() == 3 && (flow.size(0) == 2 || flow.size(2) == 2), "flow must have shape (2, H, W) or (H, W, 2)");
    const bool channels_first = flow.size(0) == 2;
    const int height = channels_first ? flow.size(1) : flow.size(0);
    const int width = channels_first ? flow.size(2) : flow.size(1);
    const int n_pixels = height * width;
    const float* mask_ptr = mask.has_value() ? mask->data_ptr<float>() : nullptr;
    const ImageAccessor mask_accessor = mask.has_value() ? make_accessor(*mask, channels_first) : ImageAccessor{};
    const ImageAccessor flow_accessor = make_accessor(flow, channels_first);
    torch::Tensor image = channels_first ? torch::empty({3, height, width}, flow.options()) : torch::empty({height, width, 3}, flow.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int block_size = 256;
    const int grid_size = (n_pixels + block_size - 1) / block_size;
    torch::Tensor max_squared_magnitude;
    if (!max_magnitude.has_value()) {
        max_squared_magnitude = torch::zeros({1}, flow.options().dtype(torch::kInt32));
        max_squared_magnitude_cu<<<std::min(grid_size, 1024), block_size, 0, stream>>>(
            flow.data_ptr<float>(), flow_accessor,
            mask_ptr, mask_accessor,
            reinterpret_cast<uint32_t*>(max_squared_magnitude.data_ptr<int32_t>()),
            width, n_pixels
        );
    }
    colorize_optical_flow_cu<<<grid_size, block_size, 0, stream>>>(
        flow.data_ptr<float>(), flow_accessor,
        mask_ptr, mask_accessor,
        max_magnitude.has_value() ? nullptr : reinterpret_cast<const uint32_t*>(max_squared_magnitude.data_ptr<int32_t>()),
        max_magnitude.value_or(0.0),
        exponent,
        image.data_ptr<float>(), make_accessor(image, channels_first),
        width, n_pixels
    );
    return image;
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("colorize_optical_flow", &colorize_optical_flow);
}
