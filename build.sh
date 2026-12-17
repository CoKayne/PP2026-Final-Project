#!/bin/bash
# Build everything into bin/.   bash build.sh
#   NVCC   nvcc to use (default: nvcc on PATH)      CXX   host C++ compiler (default: g++)
#   ARCH   GPU architecture (default: sm_90 = H100)
set -e
cd "$(dirname "$0")"
NVCC=${NVCC:-nvcc}; CXX=${CXX:-g++}
mkdir -p bin
for p in dp_clean_one_card dp_clean dp_v5; do
  $NVCC -ccbin "$CXX" -O3 -std=c++17 -arch=${ARCH:-sm_90} src/$p.cu -o bin/$p
done
$CXX -O3 -std=c++17 -pthread -march=native src/cpu_dp.cpp -o bin/cpu_dp
echo "built: $(echo bin/*)"
