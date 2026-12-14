// Host-only parity runner. Kept outside the Arduino sketch directory.
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include "student_model.h"

void dumpValue(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  std::cout << std::hex << std::setw(8) << std::setfill('0') << bits << '\n';
}

template <std::size_t N> void dump(const float (&values)[N]) {
  for (std::size_t i = 0; i < N; ++i) dumpValue(values[i]);
}
template <std::size_t R, std::size_t C> void dump(const float (&values)[R][C]) {
  for (std::size_t i = 0; i < R; ++i) dump(values[i]);
}

int main(int argc, char** argv) {
  using namespace traffic_student;
  if (argc == 2 && std::string(argv[1]) == "--dump-weights") {
    dump(kW1); dump(kB1); dump(kW2); dump(kB2); dump(kW3); dump(kB3);
    return 0;
  }
  if (argc == 2 && std::string(argv[1]) == "--self-test") {
    float error;
    const bool passed = selfTest(error);
    std::cout << (passed ? "OK " : "FAIL ") << std::setprecision(9) << error << '\n';
    return passed ? 0 : 1;
  }
  float input[kInputSize];
  while (std::cin >> input[0]) {
    for (std::size_t i = 1; i < kInputSize; ++i) {
      if (!(std::cin >> input[i])) return 2;
    }
    float output[kOutputSize];
    if (!forward(input, output)) return 3;
    std::cout << std::setprecision(9) << output[0] << ' ' << output[1] << ' ' << action(output) << '\n';
  }
  return std::cin.eof() ? 0 : 4;
}
