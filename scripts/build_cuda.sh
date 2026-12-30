#!/usr/bin/env bash
# build_cuda.sh — Apply PhaseAttn v3.0 native ggml-cuda patch to llama.cpp v1.2.0
# and compile llama-server, llama-bench, llama-perplexity, test-backend-ops, and
# the standalone CPU-vs-CUDA kernel parity suite (phaseattn_cuda_parity).
#
# Usage:
#   CUDA_ARCH=120-real ./scripts/build_cuda.sh
#   CUDA_ARCH=89-real JOBS=8 ./scripts/build_cuda.sh
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
LLAMACPP_BASE="7b923e60af99239b876f33c192b736623ab573cf"
PATCH_FILE="$REPO_ROOT/patches/phaseattn_llamacpp_cuda_7b923e60a.patch"
PARITY_SRC="$REPO_ROOT/tests/phaseattn_cuda_parity.cu"

WORK_DIR=${WORK_DIR:-$REPO_ROOT/build/llama.cpp}
CUDA_ARCH=${CUDA_ARCH:-native}
FA_QUANTS=${FA_QUANTS:-"f16-f16;bf16-bf16;q4_0-q4_0;q8_0-q8_0;f8_e4m3-f8_e4m3;phase_q3-phase_q3;phase_q2-phase_q2;phase_e8-phase_e8;phase_q2-phase_e8;phase_q3-phase_q2;phase_q3-phase_e8"}
JOBS=${JOBS:-$(nproc 2>/dev/null || echo 4)}

if [ ! -d "$WORK_DIR/.git" ]; then
  mkdir -p "$(dirname "$WORK_DIR")"
  git clone --no-checkout https://github.com/ggml-org/llama.cpp.git "$WORK_DIR"
fi

git -C "$WORK_DIR" fetch --depth 1 origin "$LLAMACPP_BASE"
git -C "$WORK_DIR" checkout --force "$LLAMACPP_BASE"
git -C "$WORK_DIR" clean -fdx

git -C "$WORK_DIR" apply --check "$PATCH_FILE"
git -C "$WORK_DIR" apply "$PATCH_FILE"

cmake -S "$WORK_DIR" -B "$WORK_DIR/build-cuda" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DGGML_CUDA_FA_QUANTS="$FA_QUANTS" \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=ON

cmake --build "$WORK_DIR/build-cuda" \
  --target llama-server llama-bench llama-perplexity test-backend-ops \
  -j "$JOBS"

# Build standalone CPU-vs-CUDA kernel parity verifier
NVCC_ARCH_FLAG=""
case "$CUDA_ARCH" in
  native) NVCC_ARCH_FLAG="-arch=native" ;;
  *-real) NVCC_ARCH_FLAG="-gencode=arch=compute_${CUDA_ARCH%-real},code=sm_${CUDA_ARCH%-real}" ;;
  *)      NVCC_ARCH_FLAG="-arch=sm_${CUDA_ARCH}" ;;
esac

nvcc -O2 -std=c++17 $NVCC_ARCH_FLAG \
  -I"$WORK_DIR/ggml/include" \
  -I"$WORK_DIR/ggml/src" \
  -I"$WORK_DIR/ggml/src/ggml-cuda" \
  "$PARITY_SRC" \
  -L"$WORK_DIR/build-cuda/bin" \
  -Wl,-rpath,"$WORK_DIR/build-cuda/bin" \
  -lggml -lggml-base -lggml-cpu -lggml-cuda -lcudart \
  -o "$WORK_DIR/build-cuda/bin/phaseattn_cuda_parity"

echo "Build complete: $WORK_DIR/build-cuda/bin/{llama-server,llama-bench,llama-perplexity,test-backend-ops,phaseattn_cuda_parity}"
