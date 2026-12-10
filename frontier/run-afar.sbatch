#!/bin/bash
#SBATCH -A ast137
#SBATCH -J omp-hipblas-interop
#SBATCH -p service
#SBATCH -q develop
#SBATCH -N 1
#SBATCH -t 00:20:00
#SBATCH -o %x-%j.out
# Traced runs of the interop probe on one MI250X GCD, built with AFAR 24.4 (AMD clang 24.0.0git)
# by frontier/build-afar.sh. Edit the #SBATCH account, partition and QOS for your allocation.
# Submit from the repository root; executables are read from build-afar/ and
# outputs go to runs/<job id>/. SRC and BUILD override the source and build directories.
# PROBE and CONTROL select the executables, e.g.
#   sbatch --export=ALL,PROBE=probe-initdep,CONTROL=probe-initdep-control frontier/run-afar.sbatch

W=${W:-$SLURM_SUBMIT_DIR}
S=${SRC:-$W}
if [ -z "$SRC" ] && [ ! -f "$S/omp_hipblas_daxpy.cpp" ]; then S=$W/src; fi
B=${BUILD:-$W/build-afar}
if [ ! -f "$S/check_daxpy_trace.py" ]; then
  echo "check_daxpy_trace.py not found in $S (set SRC)" >&2
  exit 1
fi
if [ ! -x "$B/${PROBE:-probe}" ] || [ ! -x "$B/${CONTROL:-probe-control}" ]; then
  echo "${PROBE:-probe} or ${CONTROL:-probe-control} not built in $B (set BUILD)" >&2
  exit 1
fi
P=$B/${PROBE:-probe}            # paired executable
C=$B/${CONTROL:-probe-control}  # control-only executable
RUN=$W/runs/$SLURM_JOB_ID
mkdir -p "$RUN" && cd "$RUN" || exit 1

module -q reset
module -q load PrgEnv-amd craype-accel-amd-gfx90a rocm
module -q use /sw/crusher/ums/compilers/modulefiles/afar
module -q load 24.4.0-10.3.0-a71da8f
module -q load cray-python/3.12.12
module -t list > modules.txt 2>&1
{ hostname; date; scontrol show job "$SLURM_JOB_ID"; } > job.txt 2>&1
sha256sum "$S"/omp_hipblas_daxpy.cpp "$S"/check_daxpy_trace.py "$P" "$C" > sha256.txt

export LD_LIBRARY_PATH="${CRAY_LD_LIBRARY_PATH}:${LD_LIBRARY_PATH}"

export OMP_TARGET_OFFLOAD=MANDATORY OMP_NUM_THREADS=2
LAUNCH="srun -N1 -n1 -c7 --gpus-per-task=1 --gpu-bind=closest -t 5"
$LAUNCH bash -c 'echo ROCR_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES; taskset -cp $$' > placement.txt 2>&1

# Untraced run: values only.
$LAUNCH "$P" > untraced.txt 2>&1
echo "exit $?" >> untraced.txt

# Traced runs: paired (interop + control) at two producer delays, then control only.
trace() {  # trace NAME EXE ARGS...
  local name=$1; shift
  $LAUNCH rocprofv3 --kernel-trace --marker-trace --output-format csv -d "$RUN/$name" -o "$name" \
    -- "$@" > "$name.out" 2>&1
  echo "probe+rocprofv3 exit $?" >> "$name.out"
  local k m
  k=$(find "$RUN/$name" -name '*kernel_trace.csv' | head -1)
  m=$(find "$RUN/$name" -name '*marker_api_trace.csv' | head -1)
  if [ -z "$k" ] || [ -z "$m" ]; then
    # The probe exits before its first marker when interop is unavailable; see $name.out.
    echo "No kernel or marker trace written; see $name.out" > "$name.check.txt"
    return
  fi
  python3 "$S"/check_daxpy_trace.py "$k" "$m" --list-kernels > "$name.kernels.txt" 2>&1
  python3 "$S"/check_daxpy_trace.py "$k" "$m" > "$name.check.txt" 2>&1
  echo "checker exit $?" >> "$name.check.txt"
}
trace paired-d128 "$P" 67108864 128
trace paired-d1024 "$P" 67108864 1024
trace control-d1024 "$C" 67108864 1024

tail -n 40 "$RUN"/*.check.txt
