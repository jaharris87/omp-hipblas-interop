#!/bin/bash
# Build the Fortran probe (omp_hipblas_daxpy.F90) on Frontier with one toolchain.
# A login node is fine.
# Usage: frontier/build-fortran.sh cce|amd|afar [SRC_DIR [BUILD_DIR]]
#   cce   CCE 21.0.4 + ROCm 7.0.2 (PrgEnv-cray, ftn)
#   amd   ROCm 10.0.0 amdflang (AMD flang 23.0.0git), called directly
#   afar  AFAR 24.4 amdflang (AMD flang 24.0.0git), with -fopenmp-version=60
# SRC_DIR defaults to the repository root and BUILD_DIR to build-fortran-<toolchain>/.
# Makes probe-f, probe-f-control, probe-f-initdep and probe-f-initdep-control.
set -e
TC=$1
SRC=$(cd "${2:-$(dirname "$0")/..}" && pwd)
if [ ! -f "$SRC/omp_hipblas_daxpy.F90" ]; then
  echo "omp_hipblas_daxpy.F90 not found in $SRC" >&2
  exit 1
fi
module -q reset
case $TC in
  cce)
    module -q load PrgEnv-cray cce/21.0.4 craype-accel-amd-gfx90a rocm/7.0.2
    FC=ftn; FFLAGS="-O2 -fopenmp" ;;
  amd)
    # The PrgEnv-amd ftn wrapper for amd/10.0.0 fails with "Child failed to exec",
    # so amdflang is called directly.
    module -q load PrgEnv-amd amd/10.0.0 craype-accel-amd-gfx90a rocm/10.0.0
    FC=$ROCM_PATH/lib/llvm/bin/amdflang; FFLAGS="-O2 -fopenmp --offload-arch=gfx90a" ;;
  afar)
    module -q load PrgEnv-amd craype-accel-amd-gfx90a rocm
    module -q use /sw/crusher/ums/compilers/modulefiles/afar
    module -q load 24.4.0-10.3.0-a71da8f
    FC=amdflang; FFLAGS="-O2 -fopenmp -fopenmp-version=60 --offload-arch=gfx90a" ;;
  *)
    echo "Usage: $0 cce|amd|afar [SRC_DIR [BUILD_DIR]]" >&2
    exit 1 ;;
esac
mkdir -p "${3:-build-fortran-$TC}" && cd "${3:-build-fortran-$TC}"
module -t list > modules.txt 2>&1
$FC --version 2>&1 | head -1
FFLAGS="$FFLAGS -DTRACE_ROCTX"
LIBS="-L$ROCM_PATH/lib -Wl,-rpath,$ROCM_PATH/lib -lhipblas -lamdhip64 -lrocprofiler-sdk-roctx"
$FC $FFLAGS "$SRC"/omp_hipblas_daxpy.F90 $LIBS -o probe-f
$FC $FFLAGS -DCONTROL_ONLY "$SRC"/omp_hipblas_daxpy.F90 $LIBS -o probe-f-control
$FC $FFLAGS -DINIT_NOWAIT_DEPEND "$SRC"/omp_hipblas_daxpy.F90 $LIBS -o probe-f-initdep
$FC $FFLAGS -DINIT_NOWAIT_DEPEND -DCONTROL_ONLY "$SRC"/omp_hipblas_daxpy.F90 $LIBS \
  -o probe-f-initdep-control
sha256sum "$SRC"/omp_hipblas_daxpy.F90 probe-f probe-f-control probe-f-initdep \
  probe-f-initdep-control
