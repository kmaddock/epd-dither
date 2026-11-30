#pragma once

constexpr int kAnnealMaxScales = 8;

struct BilateralPhase {
  float* residuals[kAnnealMaxScales];
  float weights[kAnnealMaxScales];
  int* indices;
  const float* target;
  const float* palette;
  const float* kernels;
  const float* quadratic;
  const float* channels;
  const int* proposed;
  const float* uniform;
  const float* controls;
  const float* offsets;
  float* deltas;
  bool* accepted;
  int height, width, window, scales, columns, row_offset, col_offset;
  float range_denominator, temperature;
  bool greedy, use_range;
};

int launch_bilateral_phase(BilateralPhase phase, int count, void* stream);