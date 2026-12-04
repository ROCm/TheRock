// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <thread>

int main(int argc, char **) {
  int value = 0;
  std::thread worker([&] { value = 1; });
  if (argc > 1)
    value = 2;
  worker.join();
  return value == 0;
}
