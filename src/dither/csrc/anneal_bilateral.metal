#include <metal_stdlib>
using namespace metal;

kernel void bilateral_phase(
    device float* residual0, device float* residual1,
    device float* residual2, device float* residual3,
    device float* residual4, device float* residual5,
    device float* residual6, device float* residual7,
    device int* indices, device const float* target,
    device const float* palette, device const float* kernels,
    device const float* quadratic, device const float* channels,
    device const int* proposed, device const float* uniform,
    device float* deltas, device bool* accepted,
    device const float* controls, constant long* dimensions,
    constant float* parameters,
    uint candidate [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]) {
  device float* residuals[] = {
    residual0, residual1, residual2, residual3,
    residual4, residual5, residual6, residual7
  };
  const int height = dimensions[0], width = dimensions[1];
  const int window = dimensions[2], columns = dimensions[3];
  const int scales = dimensions[6];
  const bool greedy = dimensions[7], has_controls = dimensions[8];
  const bool use_range = dimensions[10];
  const int row_offset = dimensions[9] ? int(controls[scales + 1]) : int(dimensions[4]);
  const int col_offset = dimensions[9] ? int(controls[scales + 2]) : int(dimensions[5]);
  const int row = row_offset + (int(candidate) / columns) * window;
  const int col = col_offset + (int(candidate) % columns) * window;
  const int pixel = row * width + col;
  const int radius = window / 2, padded_width = width + 2 * radius;
  const int padded_plane = (height + 2 * radius) * padded_width;
  const int taps = window * window;
  threadgroup float ranges[961];
  threadgroup float reduction[256];
  threadgroup float change[3];
  threadgroup bool take;
  const int next_ink = proposed[candidate];
  if (lane == 0) {
    const int old_ink = indices[pixel];
    for (int channel = 0; channel < 3; ++channel) {
      change[channel] = palette[next_ink * 3 + channel] - palette[old_ink * 3 + channel];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float subtotal = 0.0f;
  for (int tap = int(lane); tap < taps; tap += 256) {
    const int padded_row = row + tap / window, padded_col = col + tap % window;
    const int frame_row = padded_row - radius, frame_col = padded_col - radius;
    const bool inside = frame_row >= 0 && frame_row < height && frame_col >= 0 && frame_col < width;
    const int offset = padded_row * padded_width + padded_col;
    float range = 1.0f;
    if (use_range) {
      float distance = 0.0f;
      for (int channel = 0; channel < 3; ++channel) {
        const float difference = target[channel * padded_plane + offset]
            - target[channel * padded_plane + (row + radius) * padded_width + col + radius];
        distance += difference * difference;
      }
      range = precise::exp(-distance / parameters[8]);
    }
    ranges[tap] = range;
    if (inside) {
      for (int scale = 0; scale < scales; ++scale) {
        const float guided = range * kernels[scale * taps + tap];
        const float weight = has_controls ? controls[scale] : parameters[scale];
        for (int channel = 0; channel < 3; ++channel) {
          subtotal += weight * channels[channel] * (2.0f * change[channel])
              * (residuals[scale][channel * padded_plane + offset] * guided);
        }
      }
    }
  }
  reduction[lane] = subtotal;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int stride = 128; stride > 0; stride /= 2) {
    if (int(lane) < stride) reduction[lane] += reduction[lane + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lane == 0) {
    float delta = reduction[0];
    for (int scale = 0; scale < scales; ++scale) {
      float squared_change = 0.0f;
      for (int channel = 0; channel < 3; ++channel) {
        squared_change += change[channel] * change[channel] * channels[channel];
      }
      const float weight = has_controls ? controls[scale] : parameters[scale];
      delta += weight * squared_change * quadratic[scale * height * width + pixel];
    }
    take = delta <= 0.0f;
    const float temperature = has_controls ? controls[scales] : parameters[9];
    if (!greedy && temperature > 0.0f) {
      take = take || precise::log(max(uniform[candidate], 0x1p-126f)) < -delta / temperature;
    }
    deltas[candidate] = delta;
    accepted[candidate] = take;
    if (take) indices[pixel] = next_ink;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!take) return;
  for (int tap = int(lane); tap < taps; tap += 256) {
    const int padded_row = row + tap / window, padded_col = col + tap % window;
    const int frame_row = padded_row - radius, frame_col = padded_col - radius;
    if (frame_row < 0 || frame_row >= height || frame_col < 0 || frame_col >= width) continue;
    const int offset = padded_row * padded_width + padded_col;
    for (int scale = 0; scale < scales; ++scale) {
      const float guided = ranges[tap] * kernels[scale * taps + tap];
      for (int channel = 0; channel < 3; ++channel) {
        residuals[scale][channel * padded_plane + offset] += change[channel] * guided;
      }
    }
  }
}