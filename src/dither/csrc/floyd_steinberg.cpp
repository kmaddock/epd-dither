// Floyd-Steinberg error diffusion: the sequential inner loop only.
//
// The vectorisable parts (sRGB -> linear on the way in, index -> colour on the
// way out) stay in numpy. This kernel exists because the scan is a genuine
// per-pixel dependency chain that cannot be vectorised: at 20.9 kpx/s in Python
// a single 1600x1067 frame took 81.6 s.
//
// Arithmetic mirrors the numpy reference: unclipped float32 linear light
// and first-minimum palette selection. The build disables multiply-add
// contraction so each diffusion update rounds the same way as numpy.

#include <torch/extension.h>

#include <cstdint>
#include <limits>

namespace {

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
// palette_linear: (N, 3) float32, in linear light.
// noise: (H, W, 3) float32 offsets on the ink decision only, or an empty tensor.
// gates: (5, H, W) bool, in the order right, left, below-left, below, below-right,
//   or an empty tensor for the ungated kernel. Closed gates redirect error.
// Returns (H, W) uint8 palette indices.
static torch::Tensor scan(
    torch::Tensor linear,
    torch::Tensor palette_linear,
    torch::Tensor noise,
    torch::Tensor gates,
    bool conserve_at_boundary = false) {
  TORCH_CHECK(linear.dim() == 3 && linear.size(2) == 3, "linear must be (H, W, 3)");
  TORCH_CHECK(palette_linear.dim() == 2 && palette_linear.size(1) == 3, "palette must be (N, 3)");
  TORCH_CHECK(palette_linear.size(0) <= 255, "palette must fit in uint8 indices");

  const bool jittered = noise.defined() && noise.numel() > 0;
  if (jittered) {
    TORCH_CHECK(noise.sizes() == linear.sizes(), "noise must match the image shape");
    noise = noise.to(torch::kFloat32).contiguous();
  }

  const bool gated = gates.defined() && gates.numel() > 0;
  if (gated) {
    TORCH_CHECK(
        gates.dim() == 3 && gates.size(0) == 5 && gates.size(1) == linear.size(0) &&
            gates.size(2) == linear.size(1),
        "gates must be (5, H, W)");
    gates = gates.to(torch::kBool).contiguous();
  }

  // Copied rather than aliased: the scan writes diffused error back into it.
  torch::Tensor work = linear.to(torch::kFloat32).contiguous().clone();
  torch::Tensor lin = palette_linear.to(torch::kFloat32).contiguous();

  const int64_t height = work.size(0);
  const int64_t width = work.size(1);
  const int64_t colours = lin.size(0);

  torch::Tensor indices = torch::empty({height, width}, work.options().dtype(torch::kUInt8));

  float* __restrict work_data = work.data_ptr<float>();
  const float* __restrict noise_data = jittered ? noise.data_ptr<float>() : nullptr;
  const float* __restrict linear_data = lin.data_ptr<float>();
  const bool* __restrict gate_data = gated ? gates.data_ptr<bool>() : nullptr;
  uint8_t* __restrict index_data = indices.data_ptr<uint8_t>();

  const int64_t stride = width * 3;
  const int64_t plane = height * width;
  for (int64_t y = 0; y < height; ++y) {
    float* row = work_data + y * stride;
    float* next_row = (y + 1 < height) ? row + stride : nullptr;
    const bool reversed = y % 2 != 0;
    const int64_t step = reversed ? -1 : 1;
    const int64_t stop = reversed ? -1 : width;
    const int64_t side_gate = reversed ? 1 : 0;
    const int64_t back_gate = reversed ? 4 : 2;
    const int64_t forward_gate = reversed ? 2 : 4;
    for (int64_t x = reversed ? width - 1 : 0; x != stop; x += step) {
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

      const int64_t position = y * width + x;
      const int64_t index = nearest_index(linear_data, colours, pick_r, pick_g, pick_b);
      index_data[position] = static_cast<uint8_t>(index);

      const float error_r = old_r - linear_data[index * 3 + 0];
      const float error_g = old_g - linear_data[index * 3 + 1];
      const float error_b = old_b - linear_data[index * 3 + 2];

      const int64_t forward = x + step;
      const int64_t back = x - step;
      const bool has_forward = 0 <= forward && forward < width;
      const bool has_back = next_row && 0 <= back && back < width;
      const bool has_diagonal = next_row && has_forward;
      bool send_side = has_forward && (!gate_data || gate_data[side_gate * plane + position]);
      bool send_back = has_back && (!gate_data || gate_data[back_gate * plane + position]);
      bool send_below = next_row && (!gate_data || gate_data[3 * plane + position]);
      bool send_diagonal = has_diagonal && (!gate_data || gate_data[forward_gate * plane + position]);
      float scale = 1.0f / 16.0f;
      if (gate_data || conserve_at_boundary) {
        const int total = 7 * has_forward + 3 * has_back + 5 * (next_row != nullptr) + has_diagonal;
        const int allowed = 7 * send_side + 3 * send_back + 5 * send_below + send_diagonal;
        const int budget = conserve_at_boundary ? total : 16;
        if (allowed) {
          scale = static_cast<float>(total) / (allowed * budget);
        } else if (total) {
          send_side = has_forward;
          send_back = has_back;
          send_below = next_row != nullptr;
          send_diagonal = has_diagonal;
          scale = 1.0f / budget;
        }
      }
      if (send_side) {
        float* side = row + forward * 3;
        side[0] += error_r * (7.0f * scale);
        side[1] += error_g * (7.0f * scale);
        side[2] += error_b * (7.0f * scale);
      }
      if (send_back) {
        float* below_back = next_row + back * 3;
        below_back[0] += error_r * (3.0f * scale);
        below_back[1] += error_g * (3.0f * scale);
        below_back[2] += error_b * (3.0f * scale);
      }
      if (send_below) {
        float* below = next_row + x * 3;
        below[0] += error_r * (5.0f * scale);
        below[1] += error_g * (5.0f * scale);
        below[2] += error_b * (5.0f * scale);
      }
      if (send_diagonal) {
        float* below_forward = next_row + forward * 3;
        below_forward[0] += error_r * scale;
        below_forward[1] += error_g * scale;
        below_forward[2] += error_b * scale;
      }
    }
  }

  return indices;
}

torch::Tensor floyd_steinberg_indices(torch::Tensor linear, torch::Tensor palette_linear) {
  return scan(linear, palette_linear, torch::Tensor(), torch::Tensor());
}

torch::Tensor blue_noise_floyd_steinberg_indices(
    torch::Tensor linear, torch::Tensor noise, torch::Tensor palette_linear) {
  return scan(linear, palette_linear, noise, torch::Tensor());
}

torch::Tensor edge_gate_floyd_steinberg_indices(
    torch::Tensor linear, torch::Tensor gates, torch::Tensor palette_linear) {
  return scan(linear, palette_linear, torch::Tensor(), gates);
}

torch::Tensor finish_dizzy_indices(
    torch::Tensor linear, torch::Tensor palette_linear, torch::Tensor gates) {
  return scan(linear, palette_linear, torch::Tensor(), gates, true);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("finish_dizzy_indices", &finish_dizzy_indices, "Diffuse and quantise deferred Dizzy pixels");
  m.def(
      "floyd_steinberg_indices",
      &floyd_steinberg_indices,
      "Serpentine Floyd-Steinberg error diffusion in linear light");
  m.def(
      "blue_noise_floyd_steinberg_indices",
      &blue_noise_floyd_steinberg_indices,
      "Floyd-Steinberg with the ink decision offset by per-pixel noise");
  m.def(
      "edge_gate_floyd_steinberg_indices",
      &edge_gate_floyd_steinberg_indices,
      "Floyd-Steinberg whose diffusion terms are gated by per-direction edge maps");
}
