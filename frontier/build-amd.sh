#!/bin/bash
# Build the four probe executables on Frontier with PrgEnv-amd with amd/10.0.0 + ROCm 10.0.0 (CC).
# A login node is fine.
# Usage: frontier/build-amd.sh [SRC_DIR [BUILD_DIR]]
# SRC_DIR defaults to the repository root (the directory above this script) and
# BUILD_DIR to build-amd/ in the current directory.
set -e
SRC=$(cd "${1:-$(dirname "$0")/..}" && pwd)
if [ ! -f "$SRC/omp_hipblas_daxpy.cpp" ]; then
  echo "omp_hipblas_daxpy.cpp not found in $SRC" >&2
  exit 1
fi
mkdir -p "${2:-build-amd}" && cd "${2:-build-amd}"
module -q reset
module -q load PrgEnv-amd amd/10.0.0 craype-accel-amd-gfx90a rocm/10.0.0
module -t list > modules.txt 2>&1
CC --version | head -1
ls "$ROCM_PATH"/include/rocprofiler-sdk-roctx/roctx.h
which rocprofv3
FLAGS="-O2 -std=c++17 -fopenmp -D__HIP_PLATFORM_AMD__ -DTRACE_ROCTX -I$ROCM_PATH/include"
LIBS="-L$ROCM_PATH/lib -lhipblas -lamdhip64 -lrocprofiler-sdk-roctx"
CC $FLAGS "$SRC"/omp_hipblas_daxpy.cpp $LIBS -o probe
CC $FLAGS -DCONTROL_ONLY "$SRC"/omp_hipblas_daxpy.cpp $LIBS -o probe-control
CC $FLAGS -DINIT_NOWAIT_DEPEND "$SRC"/omp_hipblas_daxpy.cpp $LIBS -o probe-initdep
CC $FLAGS -DINIT_NOWAIT_DEPEND -DCONTROL_ONLY "$SRC"/omp_hipblas_daxpy.cpp $LIBS -o probe-initdep-control
sha256sum "$SRC"/omp_hipblas_daxpy.cpp "$SRC"/check_daxpy_trace.py probe probe-control \
  probe-initdep probe-initdep-control
