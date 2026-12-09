// Frontier: load PrgEnv-cray, craype-accel-amd-gfx90a and rocm.
// CC -O2 -std=c++17 -fopenmp -D__HIP_PLATFORM_AMD__ -DTRACE_ROCTX -I"$ROCM_PATH/include" omp_hipblas_daxpy.cpp -L"$ROCM_PATH/lib" -lhipblas -lamdhip64 -lrocprofiler-sdk-roctx -o probe
// Run on one visible GPU: ./probe [elements [prepare_delay_iterations]]
// Default: warm-up, measured interop, then a control on the SAME handle and stream.
// -DCONTROL_ONLY: full interop warm-up, then only the control is measured.

#include <omp.h>
#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef TRACE_ROCTX
#include <rocprofiler-sdk-roctx/roctx.h>
static void mark(const char* label) { roctxMarkA(label); }
#else
static void mark(const char*) {}
#endif

static void check(hipblasStatus_t status, const char* call) {
    if (status != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "%s failed (hipBLAS status %d)\n", call, int(status));
        std::exit(EXIT_FAILURE);
    }
}

static void check(hipError_t status, const char* call) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s failed: %s\n", call, hipGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

// OpenMP 5.1 uses int* for status, 6.0 uses omp_interop_rc_t*.
template<class Status>
static hipStream_t get_stream(omp_interop_t io,
    void* (*get_ptr)(omp_interop_t, omp_interop_property_t, Status*)) {
    constexpr int hip_id = 5;  // OpenMP Additional Definitions, foreign-runtime IDs
    if (io == omp_interop_none || omp_get_interop_int(io, omp_ipr_fr_id, nullptr) != hip_id) {
        std::fputs("The OpenMP runtime did not provide HIP interop.\n", stderr);
        std::exit(EXIT_FAILURE);
    }
    Status rc{};
    void* ptr = get_ptr(io, omp_ipr_targetsync, &rc);
    if (rc != omp_irc_success) {
        std::fprintf(stderr, "omp_ipr_targetsync query failed (status %d)\n", int(rc));
        std::exit(EXIT_FAILURE);
    }
    return static_cast<hipStream_t>(ptr);  // nullptr denotes a valid HIP stream
}

static void prepare_inputs(int n, int delay, double* x, double* y, int& ready) {
    #pragma omp target teams distribute parallel for nowait \
            is_device_ptr(x, y) depend(out: ready)
    for (int i = 0; i < n; ++i) {
        // Volatile makes the adjustable per-element delay observable to the compiler.
        volatile unsigned state = static_cast<unsigned>(i);
        for (int j = 0; j < delay; ++j)
            state = 1664525u * state + 1013904223u;
        x[i] = i + 1.0;
        y[i] = 2.0 * i;
    }
}

static void scale_output(int n, double* y, int& done) {
    #pragma omp target teams distribute parallel for nowait is_device_ptr(y) depend(in: done)
    for (int i = 0; i < n; ++i)
        y[i] *= 2;
}

// All target tasks are siblings. Only the true specialization creates the two
// handoffs. The false specialization reuses the stream from the preceding pass.
template<bool handoffs>
static void run_pass(const char* label, int n, int delay, double* x, double* y,
                     hipblasHandle_t handle, omp_interop_t& io, hipStream_t& stream) {
    const double alpha = 3.0;
    int ready, done;
    mark(label);
    prepare_inputs(n, delay, x, y, ready);
    mark("prepare returned");
    if constexpr (handoffs) {
        mark("init begin");
        #pragma omp interop init(prefer_type("hip"), targetsync: io) nowait depend(in: ready)
        mark("init returned");
    }
    // The daxpy bracket includes the targetsync query and stream binding, so a
    // host wait in either is attributed to the daxpy submission.
    mark("daxpy begin");
    if constexpr (handoffs)
        stream = get_stream(io, omp_get_interop_ptr);
    check(hipblasSetStream(handle, stream), "hipblasSetStream");
    check(hipblasDaxpy(handle, n, &alpha, x, 1, y, 1), "hipblasDaxpy");
    mark("daxpy returned");
    if constexpr (handoffs) {
        mark("use begin");
        #pragma omp interop use(io) nowait depend(out: done)
        mark("use returned");
    }
    mark("scale begin");
    scale_output(n, y, done);
    mark("scale returned");
    #pragma omp taskwait
    mark("taskwait returned");
    // The control's OpenMP taskwait covers only its OpenMP tasks. Drain HIP
    // before checking data or reusing the buffers, outside the handoff timings.
    check(hipStreamSynchronize(stream), "hipStreamSynchronize");
    mark("pass drained");
    std::printf("%s: handle=%p  stream=%p%s\n", label, static_cast<void*>(handle),
                static_cast<void*>(stream), stream ? "" : " (HIP null stream)");
}

static bool check_values(const char* pass, std::vector<double>& host_y, double* device_y) {
    check(hipMemcpy(host_y.data(), device_y, host_y.size() * sizeof(double),
                    hipMemcpyDeviceToHost), "copy y to host");
    for (size_t i = 0; i < host_y.size(); ++i) {
        const double expected = 10.0 * i + 6;
        if (host_y[i] != expected) {
            std::printf("%s values: FAIL y[%zu]=%g, expected %g\n", pass, i, host_y[i], expected);
            return false;
        }
    }
    std::printf("%s values: PASS\n", pass);
    return true;
}

static bool number(const char* text, int minimum, int& value) {
    const char* end = text + std::strlen(text);
    auto result = std::from_chars(text, end, value);
    return result.ec == std::errc{} && result.ptr == end && value >= minimum;
}

int main(int argc, char** argv) {
    int n = 1 << 26, delay = 128;
    if (argc > 3 || (argc > 1 && !number(argv[1], 1, n)) ||
        (argc > 2 && !number(argv[2], 0, delay))) {
        std::fprintf(stderr, "Usage: %s [elements [prepare_delay_iterations]]\n", argv[0]);
        return EXIT_FAILURE;
    }
    omp_set_default_device(0);
    if (omp_get_num_devices() < 1) {
        std::fputs("OpenMP must see GPU 0.\n", stderr);
        return EXIT_FAILURE;
    }
    check(hipSetDevice(0), "hipSetDevice");
    hipblasHandle_t handle;
    check(hipblasCreate(&handle), "hipblasCreate");
    hipStream_t stream{};
    omp_interop_t warm = omp_interop_none;
#ifndef CONTROL_ONLY
    omp_interop_t measured = omp_interop_none;
#endif
    std::vector<double> host_x(n), host_y(n);
    double *x = host_x.data(), *y = host_y.data();
    bool ok = true;
    std::printf("n=%d, prepare delay=%d iterations per element\n", n, delay);
    #pragma omp target data map(alloc: x[0:n], y[0:n]) use_device_ptr(x, y)
    {
        #pragma omp parallel
        #pragma omp masked
        {
            run_pass<true>("warmup begin", n, delay, x, y, handle, warm, stream);
            ok = check_values("warmup", host_y, y);
#ifndef CONTROL_ONLY
            run_pass<true>("interop begin", n, delay, x, y, handle, measured, stream);
            ok = check_values("interop", host_y, y) && ok;
#endif
            run_pass<false>("control begin", n, delay, x, y, handle, warm, stream);
            // An unordered negative control may produce different values.
            check_values("control", host_y, y);
        }
    }
    check(hipblasDestroy(handle), "hipblasDestroy");
#ifndef CONTROL_ONLY
    #pragma omp interop destroy(measured)
#endif
    #pragma omp interop destroy(warm)
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
