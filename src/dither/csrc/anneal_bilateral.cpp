#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <optional>
#include "anneal_bilateral.h"

std::vector<at::Tensor> bilateral_phase_cuda(
    std::vector<at::Tensor> residuals, at::Tensor indices,
    at::Tensor target, at::Tensor palette, at::Tensor kernels,
    at::Tensor quadratic, at::Tensor channels, at::Tensor proposed,
    at::Tensor uniform, std::vector<double> weights,
    int64_t row_offset, int64_t col_offset, double sigma, double temperature,
    bool greedy, std::optional<at::Tensor> controls, bool use_range) {
    TORCH_CHECK(indices.is_cuda() && indices.is_contiguous() && indices.scalar_type() == at::kInt,
      "indices must be contiguous CUDA int32");
    TORCH_CHECK(indices.dim() == 2 && indices.size(0) > 0 && indices.size(1) > 0,
      "indices must be a nonempty (H, W) frame");
    c10::cuda::CUDAGuard guard(indices.device());
    auto check_float = [&](const at::Tensor& tensor) {
    TORCH_CHECK(tensor.device() == indices.device() && tensor.is_contiguous()
      && tensor.scalar_type() == at::kFloat, "expected contiguous float32 on indices device");
    };
    check_float(target); check_float(palette); check_float(kernels);
    check_float(quadratic); check_float(channels); check_float(uniform);
    const int scales = residuals.size();
    TORCH_CHECK(scales > 0 && scales <= kAnnealMaxScales && weights.size() == scales,
      "expected one weight per residual, at most 8 scales");
    if (controls.has_value()) {
      check_float(*controls);
      TORCH_CHECK(controls->numel() == scales + 1 || controls->numel() == scales + 3,
        "controls must contain scale weights, temperature, and optional phase offsets");
    }
    TORCH_CHECK(kernels.dim() == 3 && kernels.size(0) == scales
      && kernels.size(1) == kernels.size(2), "kernels must be (S, W, W)");
    const int window = kernels.size(1);
    TORCH_CHECK(window >= 3 && window <= 31 && window % 2 == 1, "window must be odd, 3..31");
    const int height = indices.size(0), width = indices.size(1), radius = window / 2;
    TORCH_CHECK(row_offset >= 0 && row_offset < window && col_offset >= 0 && col_offset < window,
      "invalid phase offset");
    TORCH_CHECK(sigma > 0.0, "range sigma must be positive");
    TORCH_CHECK(target.sizes() == at::IntArrayRef({3, height + 2 * radius, width + 2 * radius}),
      "target must be padded (3, H+2r, W+2r)");
    TORCH_CHECK(palette.dim() == 2 && palette.size(1) == 3 && channels.numel() == 3,
      "palette must be (N, 3), channels must have 3 weights");
    TORCH_CHECK(quadratic.sizes() == at::IntArrayRef({scales, height, width}), "quadratic must be (S, H, W)");
    const int rows = row_offset < height ? (height - 1 - row_offset) / window + 1 : 0;
    const int columns = col_offset < width ? (width - 1 - col_offset) / window + 1 : 0;
    const int count = rows * columns;
    TORCH_CHECK(proposed.device() == indices.device() && proposed.is_contiguous()
      && proposed.scalar_type() == at::kInt && proposed.numel() == count,
      "proposed must contain one contiguous CUDA int32 ink per phase pixel");
    TORCH_CHECK(greedy || uniform.numel() == count, "uniform must have one draw per phase pixel");
    auto deltas = at::empty({count}, target.options());
    auto accepted = at::empty({count}, target.options().dtype(at::kBool));
    BilateralPhase phase{};
    for (int scale = 0; scale < scales; ++scale) {
    check_float(residuals[scale]);
    TORCH_CHECK(residuals[scale].sizes() == target.sizes(), "residual must match padded target");
    phase.residuals[scale] = residuals[scale].data_ptr<float>();
    phase.weights[scale] = weights[scale];
    }
    phase.indices = indices.data_ptr<int>(); phase.target = target.data_ptr<float>();
    phase.palette = palette.data_ptr<float>(); phase.kernels = kernels.data_ptr<float>();
    phase.quadratic = quadratic.data_ptr<float>(); phase.channels = channels.data_ptr<float>();
    phase.proposed = proposed.data_ptr<int>(); phase.uniform = uniform.data_ptr<float>();
    phase.controls = controls.has_value() ? controls->data_ptr<float>() : nullptr;
    phase.offsets = controls.has_value() && controls->numel() == scales + 3
      ? controls->data_ptr<float>() + scales + 1 : nullptr;
    phase.deltas = deltas.data_ptr<float>(); phase.accepted = accepted.data_ptr<bool>();
    phase.height = height; phase.width = width; phase.window = window; phase.scales = scales;
    phase.columns = columns; phase.row_offset = row_offset; phase.col_offset = col_offset;
    phase.range_denominator = 2.0 * sigma * sigma; phase.temperature = temperature;
    phase.greedy = greedy; phase.use_range = use_range;
    C10_CUDA_CHECK(static_cast<cudaError_t>(
        launch_bilateral_phase(phase, count, c10::cuda::getCurrentCUDAStream().stream())));
    return {deltas, accepted};
  }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("bilateral_phase", &bilateral_phase_cuda,
      pybind11::arg("residuals"), pybind11::arg("indices"), pybind11::arg("target"),
      pybind11::arg("palette"), pybind11::arg("kernels"), pybind11::arg("quadratic"),
      pybind11::arg("channels"), pybind11::arg("proposed"), pybind11::arg("uniform"),
      pybind11::arg("weights"), pybind11::arg("row_offset"), pybind11::arg("col_offset"),
      pybind11::arg("sigma"), pybind11::arg("temperature"), pybind11::arg("greedy"),
      pybind11::arg("controls") = pybind11::none(), pybind11::arg("use_range") = true);
}