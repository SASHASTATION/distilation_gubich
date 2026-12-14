#pragma once
#include <cmath>
#include "student_weights.h"

namespace traffic_student {

template <std::size_t In, std::size_t Out>
inline void dense(const float (&input)[In], const float (&weights)[Out][In],
                  const float (&bias)[Out], float (&output)[Out], bool relu) {
  for (std::size_t row = 0; row < Out; ++row) {
    float sum = bias[row];
    for (std::size_t col = 0; col < In; ++col) {
      sum += weights[row][col] * input[col];
    }
    output[row] = relu && sum < 0.0f ? 0.0f : sum;
  }
}

inline bool forward(const float (&input)[kInputSize], float (&output)[kOutputSize]) {
  for (std::size_t i = 0; i < kInputSize; ++i) {
    if (!std::isfinite(input[i])) return false;
  }
  float hidden1[kHidden1Size];
  float hidden2[kHidden2Size];
  dense(input, kW1, kB1, hidden1, true);
  dense(hidden1, kW2, kB2, hidden2, true);
  dense(hidden2, kW3, kB3, output, false);
  return std::isfinite(output[0]) && std::isfinite(output[1]);
}

inline int action(const float (&output)[kOutputSize]) {
  return output[1] > output[0] ? 1 : 0;
}

inline bool selfTest(float& maximum_error) {
  maximum_error = 0.0f;
  bool passed = true;
  for (std::size_t row = 0; row < kSelfTestCount; ++row) {
    float output[kOutputSize];
    if (!forward(kSelfTestInputs[row], output)) return false;
    for (std::size_t col = 0; col < kOutputSize; ++col) {
      const float error = std::fabs(output[col] - kSelfTestOutputs[row][col]);
      if (error > maximum_error) maximum_error = error;
      if (error > 0.00005f * (1.0f + std::fabs(kSelfTestOutputs[row][col]))) passed = false;
    }
    if (action(output) != kSelfTestActions[row]) passed = false;
  }
  return passed;
}

}  // namespace traffic_student
