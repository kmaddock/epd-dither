// Floyd-Steinberg error diffusion: the sequential inner loop only.
//
// The vectorisable parts (sRGB -> linear on the way in, index -> colour on the
// way out) stay in numpy. This kernel exists because the scan is a genuine
// per-pixel dependency chain that cannot be vectorised: at 20.9 kpx/s in Python
// a single 1600x1067 frame took 81.6 s.
//
// Arithmetic mirrors the numpy reference exactly -- float32 throughout, the
// same clamp-then-select form of linear_to_srgb, and the same first-minimum
// argmin -- so the two implementations agree index for index.

#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace {

// float32(1.0 / 2.4). Deliberately NOT 1.0f / 2.4f: numpy casts the double
// exponent to float32, which lands on 0.41666666, while dividing in float
// gives 0.41666663 and shifts the last bit of every encoded value.
constexpr float kInverseGamma = static_cast<float>(1.0 / 2.4);

inline float linear_to_srgb(float v) {
  v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
  return v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, kInverseGamma) - 0.055f;
}

inline int64_t nearest_index(
    const float* __restrict palette, int64_t colours, float r, float g, float b) {
  int64_t best = 0;
  float best_distance = std::numeric_limits<float>::infinity();
  for (int64_t i = 0; i < colours; ++i) {
    const float dr = r - palette[i * 3 + 0];
    const float dg = g - palette[i * 3 + 1];
    const float db = b - palette[i * 3 + 2];
    const float distance = dr * dr + dg * dg + db * db;
    if (distance < best_distance) {
      best_distance = distance;
      best = i;
    }
  }
  return best;
}

}  // namespace

// linear: (H, W, 3) float32, already converted from sRGB.
// palette_srgb / palette_linear: (N, 3) float32, the same inks in both spaces.
// noise: (H, W, 3) float32 offsets on the ink decision only, or an empty tensor.
// gates: (4, H, W) uint8, one open/closed map per diffusion direction in the
//   order right (0,1), below-left (1,-1), below (1,0), below-right (1,1), or an
//   empty tensor for the ungated kernel. A closed gate drops the term entirely:
//   the donor keeps its error rather than bleeding it across a contour.
// Returns (H, W) uint8 palette indices.
static torch::Tensor scan(
    torch::Tensor linear,
    torch::Tensor palette_srgb,
    torch::Tensor palette_linear,
    torch::Tensor noise,
    torch::Tensor gates) {
  TORCH_CHECK(linear.dim() == 3 && linear.size(2) == 3, "linear must be (H, W, 3)");
  TORCH_CHECK(palette_srgb.dim() == 2 && palette_srgb.size(1) == 3, "palette must be (N, 3)");
  TORCH_CHECK(
      palette_srgb.sizes() == palette_linear.sizes(), "palette spaces must have equal shape");
  TORCH_CHECK(palette_srgb.size(0) <= 255, "palette must fit in uint8 indices");

  const bool jittered = noise.defined() && noise.numel() > 0;
  if (jittered) {
    TORCH_CHECK(noise.sizes() == linear.sizes(), "noise must match the image shape");
    noise = noise.to(torch::kFloat32).contiguous();
  }

  const bool gated = gates.defined() && gates.numel() > 0;
  if (gated) {
    TORCH_CHECK(
        gates.dim() == 3 && gates.size(0) == 4 && gates.size(1) == linear.size(0) &&
            gates.size(2) == linear.size(1),
        "gates must be (4, H, W)");
    gates = gates.to(torch::kBool).contiguous();
  }

  // Copied rather than aliased: the scan writes diffused error back into it.
  torch::Tensor work = linear.to(torch::kFloat32).contiguous().clone();
  torch::Tensor srgb = palette_srgb.to(torch::kFloat32).contiguous();
  torch::Tensor lin = palette_linear.to(torch::kFloat32).contiguous();

  const int64_t height = work.size(0);
  const int64_t width = work.size(1);
  const int64_t colours = srgb.size(0);

  torch::Tensor indices = torch::empty({height, width}, work.options().dtype(torch::kUInt8));

  float* __restrict work_data = work.data_ptr<float>();
  const float* __restrict noise_data = jittered ? noise.data_ptr<float>() : nullptr;
  const float* __restrict srgb_data = srgb.data_ptr<float>();
  const float* __restrict linear_data = lin.data_ptr<float>();
  const bool* __restrict gate_data = gated ? gates.data_ptr<bool>() : nullptr;
  uint8_t* __restrict index_data = indices.data_ptr<uint8_t>();

  const int64_t stride = width * 3;
  for (int64_t y = 0; y < height; ++y) {
    float* row = work_data + y * stride;
    float* next_row = (y + 1 < height) ? row + stride : nullptr;
    for (int64_t x = 0; x < width; ++x) {
      float* pixel = row + x * 3;
      const float old_r = pixel[0];
      const float old_g = pixel[1];
      const float old_b = pixel[2];

      // The jitter moves the decision but never the residual below, so a
      // sub-threshold error flips an ink instead of being diffused away.
      float pick_r = old_r;
      float pick_g = old_g;
      float pick_b = old_b;
      if (noise_data != nullptr) {
        const float* offset = noise_data + y * stride + x * 3;
        pick_r += offset[0];
        pick_g += offset[1];
        pick_b += offset[2];
      }

#if 1
      const int64_t index = nearest_index(
          srgb_data,
          colours,
          linear_to_srgb(pick_r),
          linear_to_srgb(pick_g),
          linear_to_srgb(pick_b));
#else
      const int64_t index = nearest_index(
          linear_data,
          colours,
          pick_r,
          pick_g,
          pick_b);
#endif
      index_data[y * width + x] = static_cast<uint8_t>(index);

      const float error_r = old_r - linear_data[index * 3 + 0];
      const float error_g = old_g - linear_data[index * 3 + 1];
      const float error_b = old_b - linear_data[index * 3 + 2];

      if (x + 1 < width && (!gate_data || gate_data[0 * height * width + y * width + x])) {
        float* right = pixel + 3;
        right[0] += error_r * (7.0f / 16.0f);
        right[1] += error_g * (7.0f / 16.0f);
        right[2] += error_b * (7.0f / 16.0f);
      }
      if (next_row != nullptr) {
        if (x > 0 && (!gate_data || gate_data[1 * height * width + y * width + x])) {
          float* below_left = next_row + (x - 1) * 3;
          below_left[0] += error_r * (3.0f / 16.0f);
          below_left[1] += error_g * (3.0f / 16.0f);
          below_left[2] += error_b * (3.0f / 16.0f);
        }
        if (!gate_data || gate_data[2 * height * width + y * width + x]) {
          float* below = next_row + x * 3;
          below[0] += error_r * (5.0f / 16.0f);
          below[1] += error_g * (5.0f / 16.0f);
          below[2] += error_b * (5.0f / 16.0f);
        }
        if (x + 1 < width && (!gate_data || gate_data[3 * height * width + y * width + x])) {
          float* below_right = next_row + (x + 1) * 3;
          below_right[0] += error_r * (1.0f / 16.0f);
          below_right[1] += error_g * (1.0f / 16.0f);
          below_right[2] += error_b * (1.0f / 16.0f);
        }
      }
    }
  }

  return indices;
}

torch::Tensor floyd_steinberg_indices(
    torch::Tensor linear, torch::Tensor palette_srgb, torch::Tensor palette_linear) {
  return scan(linear, palette_srgb, palette_linear, torch::Tensor(), torch::Tensor());
}

torch::Tensor blue_noise_floyd_steinberg_indices(
    torch::Tensor linear,
    torch::Tensor noise,
    torch::Tensor palette_srgb,
    torch::Tensor palette_linear) {
  return scan(linear, palette_srgb, palette_linear, noise, torch::Tensor());
}

torch::Tensor edge_gate_floyd_steinberg_indices(
    torch::Tensor linear,
    torch::Tensor gates,
    torch::Tensor palette_srgb,
    torch::Tensor palette_linear) {
  return scan(linear, palette_srgb, palette_linear, torch::Tensor(), gates);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "floyd_steinberg_indices",
      &floyd_steinberg_indices,
      "Floyd-Steinberg error diffusion, linear residual and sRGB ink choice");
  m.def(
      "blue_noise_floyd_steinberg_indices",
      &blue_noise_floyd_steinberg_indices,
      "Floyd-Steinberg with the ink decision offset by per-pixel noise");
  m.def(
      "edge_gate_floyd_steinberg_indices",
      &edge_gate_floyd_steinberg_indices,
      "Floyd-Steinberg whose diffusion terms are gated by per-direction edge maps");
}
