# Frontier job 6133212 (2026-12-09): init once, `interop use` per handoff

- Node frontier10251, one MI250X GCD (`ROCR_VISIBLE_DEVICES=0`), cores 49-55.
- CCE 21.0.4 (`CC`), ROCm 7.0.2, cpe/26.03; full list in `modules.txt`.
- Source at commit a5524ca; file and executable hashes in `sha256.txt`.
- `OMP_TARGET_OFFLOAD=MANDATORY OMP_NUM_THREADS=2`,
  `srun -N1 -n1 -c7 --gpus-per-task=1 --gpu-bind=closest`, traced with
  `rocprofv3 --kernel-trace --marker-trace --output-format csv`.
- n = 2^26 elements. Producer delay 128 and 1024 iterations per element.

## Results

`interop init(prefer_type("hip"), targetsync: io)`, with no `depend` or
`nowait`, returned the HIP null stream (0x0) in every run.

| Run | prepare (ms) | GPU order, interop | GPU order, control | Values interop / control | Checker exit |
| --- | --- | --- | --- | --- | --- |
| paired, delay 128 | 25.5 | ordered | ordered | PASS / PASS | 3 |
| paired, delay 1024 | 201.5 | ordered | ordered | PASS / PASS | 3 |
| control only, delay 1024 | 200.5 | - | ordered | - / PASS | 0 |

The untraced run gave the same values (all PASS).

Host calls in the interop pass (delay 1024; delay 128 differs by under 0.02 ms):

| Call | Predecessor | Call time (ms) | GPU end minus host return (ms) | Reading |
| --- | --- | --- | --- | --- |
| `interop use(io) nowait depend(in: ready)` | prepare | 201.579 | -0.045 | host waited for prepare |
| `hipblasDaxpy` | prepare | 0.018 | -0.065 | prepare already done |
| `interop use(io) nowait depend(out: done)` | daxpy | 0.065 | +1.172 | returned early |
| `target ... nowait depend(in: done)` (scale) | daxpy | 1.261 | -0.090 | host waited for the daxpy |

Host calls in the control pass (same handle and null stream, no `interop use`):

| Call | Predecessor | Call time (ms) | GPU end minus host return (ms) |
| --- | --- | --- | --- |
| `hipblasDaxpy` | prepare | 0.014 | +202.090 |
| `target ... nowait depend(in: done)` (scale) | daxpy | 0.775 | +202.568 |

## Reading

- Job 6132773 called `interop init ... nowait depend(in: ready)` in every pass
  and got a new non-null stream each time. A plain `interop init` returns the
  null stream.
  This is also what the Fortran probe in XNet issue 305 got, so the language
  is not what decides the stream.
- The host waits at the same two places as before: inside the
  `interop use ... depend(in:)` until the producer finishes, and at the
  `target nowait` that depends on the `interop use ... depend(out:)` until the
  daxpy finishes. Both return 45-90 us after the GPU work ends.
- Because the stream is the null stream, the control is ordered too, so these
  runs cannot show that the `interop use` constructs do the ordering. Job
  6132773, on a non-null stream, showed that they do.
- In the control the host never waited and the GPU still ran prepare, daxpy
  and scale in order, through HIP's null-stream synchronization with CCE's
  streams. That ordering is not an OpenMP guarantee, and it also orders the
  library call against all other blocking streams on the device, so with
  several threads it would serialize their work. One thread was tested.
