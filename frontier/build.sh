#!/bin/bash
# Build the probe and its control-only variant on Frontier (login node is fine).
# Usage: frontier/build.sh SRC_DIR BUILD_DIR
set -e
SRC=$(cd "$1" && pwd)
mkdir -p "$2" && cd "$2"
module -q reset
module -q load PrgEnv-cray cce/21.0.4 craype-accel-amd-gfx90a rocm/7.0.2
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
