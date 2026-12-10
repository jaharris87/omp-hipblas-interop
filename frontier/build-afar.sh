#!/bin/bash
# Build the four probe executables on Frontier with AFAR 24.4 (AMD clang 24.0.0git) through AFAR's mpic++.
# A login node is fine.
# Usage: frontier/build-afar.sh [SRC_DIR [BUILD_DIR]]
# SRC_DIR defaults to the repository root (the directory above this script) and
# BUILD_DIR to build-afar/ in the current directory.
set -e
SRC=$(cd "${1:-$(dirname "$0")/..}" && pwd)
if [ ! -f "$SRC/omp_hipblas_daxpy.cpp" ]; then
  echo "omp_hipblas_daxpy.cpp not found in $SRC" >&2
  exit 1
fi
mkdir -p "${2:-build-afar}" && cd "${2:-build-afar}"
module -q reset
module -q load PrgEnv-amd craype-accel-amd-gfx90a rocm
module -q use /sw/crusher/ums/compilers/modulefiles/afar
module -q load 24.4.0-10.3.0-a71da8f
module -t list > modules.txt 2>&1
mpic++ --version | head -1
ls "$ROCM_PATH"/include/rocprofiler-sdk-roctx/roctx.h
which rocprofv3
FLAGS="-O2 -std=c++17 -fopenmp -fopenmp-version=60 --offload-arch=gfx90a -D__HIP_PLATFORM_AMD__ -DTRACE_ROCTX -I$ROCM_PATH/include"
MPI_RPATH=$(mpic++ -show | tr ' ' '\n' | sed -n 's/^-L/-Wl,-rpath,/p' | tr '\n' ' ')
LIBS="-L$ROCM_PATH/lib -Wl,-rpath,$ROCM_PATH/lib -lhipblas -lamdhip64 -lrocprofiler-sdk-roctx $MPI_RPATH"
mpic++ $FLAGS "$SRC"/omp_hipblas_daxpy.cpp $LIBS -o probe
mpic++ $FLAGS -DCONTROL_ONLY "$SRC"/omp_hipblas_daxpy.cpp $LIBS -o probe-control
mpic++ $FLAGS -DINIT_NOWAIT_DEPEND "$SRC"/omp_hipblas_daxpy.cpp $LIBS -o probe-initdep
mpic++ $FLAGS -DINIT_NOWAIT_DEPEND -DCONTROL_ONLY "$SRC"/omp_hipblas_daxpy.cpp $LIBS -o probe-initdep-control
sha256sum "$SRC"/omp_hipblas_daxpy.cpp "$SRC"/check_daxpy_trace.py probe probe-control \
  probe-initdep probe-initdep-control
