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

```bash
bash frontier/build.sh src build      # from a work directory holding src/
sbatch frontier/run.sbatch            # from the same work directory
```

The probe runs one OpenMP thread issuing work, so it does not test how several
threads' library streams interact.

`results/frontier-6132773/` came from an earlier version (commit 57a025c) that
called `interop init ... nowait depend(in: ready)` in every pass instead of
`interop use`.
