#!/usr/bin/env bash
set -euo pipefail

export PATH="/opt/cuda/bin:${PATH}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"
BUILD_TYPE="${1:-Release}"

echo "[build] nvcc: $(which nvcc)"
nvcc --version | tail -n 2

cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DCMAKE_CUDA_COMPILER="/opt/cuda/bin/nvcc" \
    -DCMAKE_CUDA_ARCHITECTURES="86"

cmake --build "${BUILD_DIR}" -j

echo "[build] Linkage check (CUDA 13 expected):"
ldd "${BUILD_DIR}/cascade_engine" | grep -E 'cuda|cublas' || true
echo "[build] Binary ready: ${BUILD_DIR}/cascade_engine"
