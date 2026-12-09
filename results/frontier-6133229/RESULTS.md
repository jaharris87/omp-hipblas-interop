# Frontier job 6133229 (2026-12-09): init once with nowait/depend, `interop use` per handoff

- Node frontier10251, one MI250X GCD (`ROCR_VISIBLE_DEVICES=0`), cores 49-55.
- CCE 21.0.4 (`CC`), ROCm 7.0.2, cpe/26.03; full list in `modules.txt`.
- Source at commit d5bfee3, built with `-DINIT_NOWAIT_DEPEND`
  (`probe-initdep`, `probe-initdep-control`); hashes in `sha256.txt`.
- `OMP_TARGET_OFFLOAD=MANDATORY OMP_NUM_THREADS=2`,
  `srun -N1 -n1 -c7 --gpus-per-task=1 --gpu-bind=closest`, traced with
  `rocprofv3 --kernel-trace --marker-trace --output-format csv`.
- n = 2^26 elements. Producer delay 128 and 1024 iterations per element.

The interop object is created once, before any pass:

```cpp
#pragma omp interop init(prefer_type("hip"), targetsync: io) nowait depend(inout: init_token)
#pragma omp taskwait
```

It returned a non-null `targetsync` stream (for example 0x6c79370), used for
all passes of a run.

## Results

| Run | prepare (ms) | GPU order, interop | GPU order, control | Values interop / control | Checker exit |
| --- | --- | --- | --- | --- | --- |
| paired, delay 128 | 25.5 | ordered | daxpy overlapped prepare | PASS / FAIL | 3 |
| paired, delay 1024 | 201.1 | ordered | daxpy overlapped prepare | PASS / FAIL | 3 |
| control only, delay 1024 | 201.6 | - | daxpy and scale overlapped prepare | - / FAIL | 0 |

The untraced run gave the same values (warm-up and interop PASS, control FAIL).

Host calls in the interop pass (delay 1024; delay 128 differs by under 0.01 ms):

| Call | Predecessor | Call time (ms) | GPU end minus host return (ms) | Reading |
| --- | --- | --- | --- | --- |
| `interop use(io) nowait depend(in: ready)` | prepare | 201.074 | -0.035 | host waited for prepare |
| `hipblasDaxpy` | prepare | 0.014 | -0.050 | prepare already done |
| `interop use(io) nowait depend(out: done)` | daxpy | 0.031 | +1.191 | returned early |
| `target ... nowait depend(in: done)` (scale) | daxpy | 1.235 | -0.044 | host waited for the daxpy |

## Reading

- This is the pattern XNet would use, on a real stream. The interop pass is
  ordered with correct values, and the control, on the same handle and stream
  without the two `interop use` constructs, overlaps the daxpy with the
  producer and gives wrong values. So the `interop use` constructs do the
  ordering.
- The host waits at both handoffs:
  - `interop use ... nowait depend(in: ready)` does not return until the
    producer kernel finishes.
  - `interop use ... nowait depend(out: done)` returns at once, but the
    following `target ... nowait depend(in: done)` does not return until the
    daxpy finishes.
  - Both return 35-45 us after the GPU work ends.
- For the host this is the same as `taskwait depend` before the library call
  and a stream synchronize after it, except that the second wait happens at
  the first construct that depends on the handoff.
