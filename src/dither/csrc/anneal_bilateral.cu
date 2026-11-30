#include "anneal_bilateral.h"
#include <cuda_runtime.h>
#include <cfloat>

namespace {
constexpr int kThreads = 256;

__global__ void bilateral_phase_kernel(BilateralPhase phase) {
  const int candidate = blockIdx.x;
  const int lane = threadIdx.x;
  const int row_offset = phase.offsets ? static_cast<int>(phase.offsets[0]) : phase.row_offset;
  const int col_offset = phase.offsets ? static_cast<int>(phase.offsets[1]) : phase.col_offset;
  const int row = row_offset + (candidate / phase.columns) * phase.window;
  const int col = col_offset + (candidate % phase.columns) * phase.window;
  const int pixel = row * phase.width + col;
  const int radius = phase.window / 2;
  const int padded_width = phase.width + 2 * radius;
  const int padded_plane = (phase.height + 2 * radius) * padded_width;
  const int taps = phase.window * phase.window;
  extern __shared__ float scratch[];
  float* ranges = scratch;
  float* reduction = scratch + taps;
  __shared__ float change[3];
  __shared__ bool take;
  const int next_ink = phase.proposed[candidate];
  if (lane == 0) {
    const int old_ink = phase.indices[pixel];
    for (int channel = 0; channel < 3; ++channel) {
      change[channel] = phase.palette[next_ink * 3 + channel]
          - phase.palette[old_ink * 3 + channel];
    }
  }
  __syncthreads();
  float subtotal = 0.0f;
  for (int tap = lane; tap < taps; tap += kThreads) {
    const int padded_row = row + tap / phase.window;
    const int padded_col = col + tap % phase.window;
    const int frame_row = padded_row - radius;
    const int frame_col = padded_col - radius;
    const bool inside = frame_row >= 0 && frame_row < phase.height
        && frame_col >= 0 && frame_col < phase.width;
    const int offset = padded_row * padded_width + padded_col;
    float range = 1.0f;
    if (phase.use_range) {
      float distance = 0.0f;
      for (int channel = 0; channel < 3; ++channel) {
        const float difference = phase.target[channel * padded_plane + offset]
            - phase.target[channel * padded_plane + (row + radius) * padded_width + col + radius];
        distance += difference * difference;
      }
      range = expf(-distance / phase.range_denominator);
    }
    ranges[tap] = range;
    if (inside) {
      for (int scale = 0; scale < phase.scales; ++scale) {
        const float guided = range * phase.kernels[scale * taps + tap];
        const float weight = phase.controls ? phase.controls[scale] : phase.weights[scale];
        for (int channel = 0; channel < 3; ++channel) {
          subtotal += weight * phase.channels[channel]
              * (2.0f * change[channel])
              * (phase.residuals[scale][channel * padded_plane + offset] * guided);
        }
      }
    }
  }
  reduction[lane] = subtotal;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride /= 2) {
    if (lane < stride) reduction[lane] += reduction[lane + stride];
    __syncthreads();
  }
  if (lane == 0) {
    float delta = reduction[0];
    for (int scale = 0; scale < phase.scales; ++scale) {
      float quadratic = 0.0f;
      for (int channel = 0; channel < 3; ++channel) {
        quadratic += change[channel] * change[channel] * phase.channels[channel];
      }
      const float weight = phase.controls ? phase.controls[scale] : phase.weights[scale];
      delta += weight * quadratic
          * phase.quadratic[scale * phase.height * phase.width + pixel];
    }
    take = delta <= 0.0f;
    const float temperature = phase.controls ? phase.controls[phase.scales] : phase.temperature;
    if (!phase.greedy && temperature > 0.0f) {
      take = take || logf(fmaxf(phase.uniform[candidate], FLT_MIN)) < -delta / temperature;
    }
    phase.deltas[candidate] = delta;
    phase.accepted[candidate] = take;
    if (take) phase.indices[pixel] = next_ink;
  }
  __syncthreads();
  if (!take) return;
  for (int tap = lane; tap < taps; tap += kThreads) {
    const int padded_row = row + tap / phase.window;
    const int padded_col = col + tap % phase.window;
    const int frame_row = padded_row - radius;
    const int frame_col = padded_col - radius;
    if (frame_row < 0 || frame_row >= phase.height || frame_col < 0 || frame_col >= phase.width) continue;
    const int offset = padded_row * padded_width + padded_col;
    for (int scale = 0; scale < phase.scales; ++scale) {
      const float guided = ranges[tap] * phase.kernels[scale * taps + tap];
      for (int channel = 0; channel < 3; ++channel) {
        phase.residuals[scale][channel * padded_plane + offset] += change[channel] * guided;
      }
    }
  }
}
}

int launch_bilateral_phase(BilateralPhase phase, int count, void* stream) {
  if (count > 0) {
  bilateral_phase_kernel<<<count, kThreads, (phase.window * phase.window + kThreads) * sizeof(float),
    static_cast<cudaStream_t>(stream)>>>(phase);
  }
  return static_cast<int>(cudaGetLastError());
}