# OpenMP interop + hipBLAS handoff probe

Tests whether an OpenMP `interop` construct can order an OpenMP target kernel,
a hipBLAS call on the interop `targetsync` stream, and a second OpenMP kernel
without the host waiting at either handoff.

- `omp_hipblas_daxpy.cpp` follows the pattern XNet would use: one
  `interop init(prefer_type("hip"), targetsync: io)` and `hipblasSetStream`
  before any work, then per call

  ```cpp
  prepare_inputs(...);   // target teams ... nowait depend(out: ready)
  #pragma omp interop use(io) nowait depend(in: ready)
  hipblasDaxpy(handle, ...);
  #pragma omp interop use(io) nowait depend(out: done)
  scale_output(...);     // target teams ... nowait depend(in: done)
  ```

  It runs three passes: a warm-up, an interop pass, and a control that omits
  both `interop use` constructs but uses the same handle and stream.
  `-DCONTROL_ONLY` measures only the control. `-DTRACE_ROCTX` adds host ROCTx
  markers around each call.
- `check_daxpy_trace.py` reads rocprofv3 kernel and marker CSVs and reports,
  for each handoff, whether the host returned before the preceding GPU work
  finished. Run it with `--help` for the exit codes.
- `frontier/build.sh` and `frontier/run.sbatch` build and run it on Frontier
  (CCE 21.0.4, ROCm 7.0.2, one MI250X GCD).

From the repository root:

```bash
bash frontier/build.sh                # sources in ., executables in build/
sbatch frontier/run.sbatch            # outputs in runs/<job id>/
```

`build.sh` also takes a source and a build directory (`bash frontier/build.sh SRC_DIR BUILD_DIR`).
`run.sbatch` takes `SRC`, `BUILD`, `PROBE` and `CONTROL` through `sbatch --export=ALL,...`.

The probe runs one OpenMP thread issuing work, so it does not test how several
threads' library streams interact.

Results on Frontier (CCE 21.0.4, ROCm 7.0.2):

- `results/frontier-6133229/`: this version built with `-DINIT_NOWAIT_DEPEND`,
  which gives a non-null stream. The `interop use` constructs do the ordering
  (the control is out of order), and the host waits inside
  `interop use ... depend(in:)` for the producer and at the `target nowait`
  after `interop use ... depend(out:)` for the library call. This is the main
  result.
- `results/frontier-6133212/`: this version without `-DINIT_NOWAIT_DEPEND`. `interop init` returns the HIP
  null stream; the host waits inside `interop use ... depend(in:)` for the
  producer and at the `target nowait` after `interop use ... depend(out:)`
  for the library call.
- `results/frontier-6132773/`: an earlier version (commit 57a025c) that called
  `interop init ... nowait depend(in: ready)` in every pass instead of
  `interop use`. That init returned a new non-null stream, the control showed
  that the interop constructs do the ordering, and the host waited at the same
  two places.
