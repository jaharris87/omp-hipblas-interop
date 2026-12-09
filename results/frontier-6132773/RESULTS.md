# Frontier job 6132773 (2026-12-09)

- Node frontier10244, one MI250X GCD (`ROCR_VISIBLE_DEVICES=0`), cores 49-55.
- CCE 21.0.4 (`CC`), ROCm 7.0.2, cpe/26.03; full list in `modules.txt`.
- Source at commit 57a025c; file and executable hashes in `sha256.txt`.
- `OMP_TARGET_OFFLOAD=MANDATORY OMP_NUM_THREADS=2`,
  `srun -N1 -n1 -c7 --gpus-per-task=1 --gpu-bind=closest`, traced with
  `rocprofv3 --kernel-trace --marker-trace --output-format csv`.
- n = 2^26 elements. Producer delay 128 and 1024 iterations per element.

## Results

| Run | prepare (ms) | GPU order, interop | GPU order, control | Values interop / control | Checker exit |
| --- | --- | --- | --- | --- | --- |
| paired, delay 128 | 25.3 | ordered | daxpy overlapped prepare | PASS / FAIL | 3 |
| paired, delay 1024 | 199.4 | ordered | daxpy overlapped prepare | PASS / FAIL | 3 |
| control only, delay 1024 | 200.6 | - | daxpy and scale overlapped prepare | - / FAIL | 0 |

The untraced run gave the same values (warm-up and interop PASS, control FAIL).

Host calls in the interop pass (delay 1024; delay 128 matches to within 0.01 ms):

| Call | Predecessor | Call time (ms) | GPU end minus host return (ms) | Reading |
| --- | --- | --- | --- | --- |
| `interop init ... nowait depend(in: ready)` | prepare | 199.387 | -0.022 | host waited for prepare |
| targetsync query, `hipblasSetStream`, `hipblasDaxpy` | prepare | 0.029 | -0.053 | prepare already done |
| `interop use(io) nowait depend(out: done)` | daxpy | 0.031 | +1.209 | returned early |
| `target ... nowait depend(in: done)` (scale) | daxpy | 1.253 | -0.045 | host waited for the daxpy |

## Reading

- CCE returned a non-null `targetsync` stream here, a new one for each
  `interop init` (for example 0x493240, then 0xbb3bef0). The Fortran probe in
  XNet issue 305 got the null stream (0x0) from `interop init` without
  `depend` or `nowait`. Which difference causes this was not investigated.
- On that stream the interop constructs do the ordering: the interop pass ran
  prepare, daxpy and scale in order with correct values, and the control, on
  the same handle and stream without the two constructs, overlapped them and
  produced wrong values.
- The host still waits at both handoffs:
  - `interop init ... nowait depend(in: ready)` does not return until the
    producer kernel finishes.
  - `interop use ... nowait depend(out: done)` returns at once, but the next
    `target ... nowait depend(in: done)` does not return until the daxpy
    finishes. This matches the CCE documentation that a `nowait` GPU construct
    depending on an outstanding CPU task blocks the host.
  - Both returns come 20-50 us after the GPU work ends, which points to a wait
    rather than a slow call.
- The GPU gaps between kernels (about 35-60 us) match the host's resubmission
  times, so the GPU ordering is driven by the host rather than by device-side
  stream dependences.
