# OpenMP interop + hipBLAS handoff probe

This probe tests whether an OpenMP `interop` object lets a code keep this sequence
ordered on the GPU without the host waiting:

1. an OpenMP target kernel (producer),
2. a hipBLAS call on the interop `targetsync` stream,
3. another OpenMP target kernel that reads the library result (consumer).

The question comes from XNet, a thermonuclear reaction-network code. Its OpenACC
build gets this behaviour by running the library on the queue's own stream
(`acc_get_cuda_stream`). Its OpenMP build currently puts `taskwait depend` before
each library call and a stream synchronize after it, so the host waits at both
points.

## The pattern

`omp_hipblas_daxpy.cpp` creates the interop object once and binds hipBLAS to its
stream:

```cpp
#pragma omp interop init(prefer_type("hip"), targetsync: io)
hipblasSetStream(handle, (hipStream_t) omp_get_interop_ptr(io, omp_ipr_targetsync, &rc));
```

Each pass then hands off in both directions with `interop use`:

```cpp
prepare_inputs(...);   // target teams ... nowait depend(out: ready)
#pragma omp interop use(io) nowait depend(in: ready)
hipblasDaxpy(handle, ...);
#pragma omp interop use(io) nowait depend(out: done)
scale_output(...);     // target teams ... nowait depend(in: done)
#pragma omp taskwait
```

The desired behaviour is that the host returns from every line above at once,
and the GPU runs prepare, daxpy and scale in that order.

`omp_hipblas_daxpy.F90` is the same program in Fortran. It has the same passes,
build options and ROCTx markers, so `check_daxpy_trace.py` reads its traces too.
It calls hipBLAS and HIP through `bind(C)` interfaces, without hipfort:

```fortran
!$omp interop init(prefer_type("hip"), targetsync: io)
...
call prepare_inputs(n, delay, x, y, sink, ready)   ! target teams ... nowait depend(out:ready)
!$omp interop use(io) nowait depend(in:ready)
call check(hipblasDaxpy(handle, n, alpha, dx, 1, dy, 1), 'hipblasDaxpy')
!$omp interop use(io) nowait depend(out:done)
call scale_output(n, y, done)                      ! target teams ... nowait depend(in:done)
!$omp taskwait
```

In the Fortran version, `x = i` and `y = 2(i-1)`, so a correct pass ends with
`y = 10i - 4`.

## What the probe measures

The program runs three passes on n = 2^26 doubles:
- **Warm-up:** an untimed pass with the handoffs.
- **Interop:** a measured pass with the handoffs.
- **Control:** the same handle and stream, with both `interop use` constructs removed.

The producer does a per-element delay loop so that it runs for tens to hundreds of
milliseconds. Each pass checks the values in `y`.

Arguments: `./probe [elements [prepare_delay_iterations]]` (defaults 2^26 and 128).

| Build option | Effect |
| --- | --- |
| `-DTRACE_ROCTX` | ROCTx markers before and after each host call, for `rocprofv3 --marker-trace` |
| `-DCONTROL_ONLY` | warm-up, then only the control pass |
| `-DINIT_NOWAIT_DEPEND` | the one-time `interop init` also carries `nowait depend(inout: token)`, then `taskwait` |

`check_daxpy_trace.py KERNEL_CSV MARKER_CSV` matches the markers with the
rocprofv3 kernel times. It reports two things:
- whether the GPU kept the order;
- for each handoff, whether the host returned before the GPU work it depends on
  had finished.

Exit codes:

| Code | Meaning |
| --- | --- |
| 0 | ordered, and all four host returns early |
| 1 | the interop pass is out of order |
| 2 | inconclusive timing or trace |
| 3 | GPU work finished inside a host call, which is consistent with a host wait |

`--list-kernels` prints the kernel names in the trace.

If `interop init` gives no usable HIP object, the probe prints "The OpenMP runtime
did not provide HIP interop." and exits 1. "No usable object" means `omp_interop_none`,
or a foreign-runtime ID other than HIP (5).

## Building and running on Frontier

Each toolchain has a build script and a batch script. Run both from the
repository root. The build is fine on a login node.

| Toolchain | Build | Run | Executables |
| --- | --- | --- | --- |
| CCE 21.0.4, ROCm 7.0.2 (`PrgEnv-cray`, `CC`) | `bash frontier/build.sh` | `sbatch frontier/run.sbatch` | `build/` |
| ROCm 10.0.0 LLVM, AMD clang 23.0.0git (`PrgEnv-amd`, `amd/10.0.0`, `rocm/10.0.0`, `CC`) | `bash frontier/build-amd.sh` | `sbatch frontier/run-amd.sbatch` | `build-amd/` |
| AFAR 24.4, AMD clang 24.0.0git (AFAR's `mpic++`, `-fopenmp-version=60`) | `bash frontier/build-afar.sh` | `sbatch frontier/run-afar.sbatch` | `build-afar/` |

Each build script makes four executables:
- `probe`
- `probe-control`
- `probe-initdep` (`-DINIT_NOWAIT_DEPEND`)
- `probe-initdep-control` (`-DINIT_NOWAIT_DEPEND` and `-DCONTROL_ONLY`)

The batch scripts run on one GCD with `OMP_TARGET_OFFLOAD=MANDATORY OMP_NUM_THREADS=2`:
- an untraced run;
- traced paired runs (interop and control) at delays 128 and 1024;
- a traced control-only run at delay 1024.

Outputs go to `runs/<job id>/`, one `*.check.txt` per traced run.

- **Allocation:** edit the `#SBATCH` account (`-A`), partition and QOS lines for your allocation.
- **Choosing executables:** pass `PROBE` and `CONTROL`, for example
  `sbatch --export=ALL,PROBE=probe-initdep,CONTROL=probe-initdep-control frontier/run.sbatch`.
- **Other directories:** `SRC` and `BUILD` override the source and build directories.
- **AFAR libraries:** AFAR's `mpic++` links a separate cray-mpich and cray-pmi build. So
  `build-afar.sh` adds an rpath for every `-L` directory that `mpic++ -show` prints.
  The probe makes no MPI calls.

### Fortran

```bash
bash frontier/build-fortran.sh cce     # or amd, afar; executables in build-fortran-<toolchain>/
sbatch --export=ALL,BUILD=$PWD/build-fortran-cce,PROBE=probe-f,CONTROL=probe-f-control frontier/run.sbatch
```

`build-fortran.sh` builds `probe-f`, `probe-f-control`, `probe-f-initdep` and
`probe-f-initdep-control` with the same options as the C++ scripts.
- **`amd`:** calls ROCm 10.0.0's `amdflang` directly, because the `PrgEnv-amd`
  `ftn` wrapper for `amd/10.0.0` fails with "Child failed to exec".
- **`afar`:** adds `-fopenmp-version=60`.

## Results on Frontier (December 2026)

Each row is one MI250X GCD.

| Job | Toolchain | One-time init | `targetsync` | Interop pass | Control | Checker |
| --- | --- | --- | --- | --- | --- | --- |
| 6133229 | CCE 21.0.4 | `nowait depend` | non-null stream | ordered, correct | out of order, wrong values | 3 (host waits) |
| 6133212 | CCE 21.0.4 | plain | HIP null stream | ordered, correct | ordered, correct | 3 (host waits) |
| 6143250 | ROCm 10.0.0 LLVM | plain | no interop object | not run | not run | - |
| 6143410 | AFAR 24.4 | plain | no interop object | not run | not run | - |

An earlier CCE run (6132773) called `interop init ... nowait depend(in: ready)` in
every pass in place of the first `interop use`. It got a new non-null stream each
time, and the host waited in the same two places.

### CCE: ordered, but the host waits at both handoffs

Host calls in the interop pass, job 6133229 (producer delay 1024; delay 128 agrees
to within 0.01 ms):

| Call | Time in call | GPU end minus host return | Reading |
| --- | --- | --- | --- |
| `interop use(io) nowait depend(in: ready)` | 201.074 ms | -0.035 ms | host waited for the producer |
| `hipblasDaxpy` | 0.014 ms | -0.050 ms | producer already finished |
| `interop use(io) nowait depend(out: done)` | 0.031 ms | +1.191 ms | returned before the daxpy finished |
| `target ... nowait depend(in: done)` | 1.235 ms | -0.044 ms | host waited for the daxpy |

- **Ordering:** the interop pass ran in order with correct values. The control, on
  the same non-null stream, ran out of order with wrong values. So the
  `interop use` constructs do the ordering.
- **Host waits:**
  - `interop use ... depend(in:)` does not return until the producer finishes.
  - `interop use ... depend(out:)` returns at once, but the next `target nowait`
    that depends on it does not return until the library call finishes.
- **Cost:** for the host this is the same as `taskwait depend` plus a stream
  synchronize.
- **Null stream:** a plain `interop init` returns the HIP null stream (job 6133212).
  On it, the control is also ordered and the host never waits, but through HIP's
  null-stream synchronization, not through OpenMP.

### ROCm LLVM and AFAR: no `targetsync` interop on AMD GPUs

With both AMD LLVM toolchains, `interop init(prefer_type("hip"), targetsync: io)`
gives no interop object (both jobs ran the plain one-time init). The LLVM offload runtime
does this on purpose. In `offload/libompaccsupport/include/OpenMP/BackendConfig/AMDGPUConfig.h`:

```cpp
// TODO: update once targetsync is supported.
if (InteropType == kmp_interop_type_targetsync)
  return NoInteropSpec;
return interop_spec_t{/*fr_id=*/omp_ifr_hsa, ...};
```

On 10 Dec 2026 this check was in both upstream llvm/llvm-project `main` (1099d29c4e)
and ROCm/llvm-project `amd-staging` (262dc61c31). It moved there from the AMD GPU
plugin through llvm/llvm-project#234165 and #241176. The same code also notes that
the `prefer_type` list "is not honored yet". Non-`targetsync` requests get an HSA
object, not a HIP one.

### Fortran: AMD flang does not compile `interop use ... depend`

CCE 21.0.4 builds `omp_hipblas_daxpy.F90`. Neither AMD flang builds it.
These are compile-only results from a Frontier login node:

| Compiler | Result |
| --- | --- |
| ROCm 10.0.0 `amdflang` (AMD flang 23.0.0git, ROCm/llvm-project 8f497e0992), with or without `-fopenmp-version=60` | rejects both `interop use(io) nowait depend(...)` lines with "A DEPEND clause can only appear on the directive if the interop-type includes TARGETSYNC" |
| AFAR 24.4 `amdflang` (AMD flang 24.0.0git, ROCm/llvm-project af5d6a9790), `-fopenmp-version=60` | accepts `interop init`, then fails while lowering the first `interop use`: "not yet implemented: Unhandled clause depend in omp.interop.use operation" |

The ROCm 10.0.0 error is wrong for this program. `io` was initialized with
`targetsync`, and OpenMP 5.1 allows `depend` on `interop use` for such an object.
Even if both compilers accepted the program, it would then reach the runtime
limitation above, as the C++ version does.

## What would make this work on AMD GPUs

- **HIP `targetsync` interop:** the LLVM offload runtime would return a
  `hipStream_t` for `prefer_type("hip")`.
- **Fortran:** AMD flang would accept `depend` on `interop use` and lower it.
- **Handoffs on the GPU:** `interop use ... nowait depend(...)` would resolve its
  dependences on the GPU, for example with HIP events between the OpenMP queue and
  the `targetsync` stream. The host should not have to wait for the producer or the
  library call.

## Limitations

- **One thread:** one OpenMP thread submits all work. The probe does not test
  several threads with their own library streams.
- **Scope:** one GCD, a single daxpy, and one job per configuration.
- **AMD toolchains:** they stop at `interop init` (C++) or at compile time
  (Fortran), so neither their ordering nor their host timing has been measured.
- **Fortran version:** it has been compiled with CCE but not yet run.
