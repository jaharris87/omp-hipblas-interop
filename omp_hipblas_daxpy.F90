! Fortran version of omp_hipblas_daxpy.cpp: the same passes, handoffs and ROCTx markers.
! Frontier (CCE): ftn -O2 -fopenmp -DTRACE_ROCTX omp_hipblas_daxpy.F90 \
!   -L"$ROCM_PATH/lib" -lhipblas -lamdhip64 -lrocprofiler-sdk-roctx -o probe-f
! Run on one visible GPU: ./probe-f [elements [prepare_delay_iterations]]
! One interop object is created before the passes and destroyed after them. Each pass hands
! off with interop use. Default: warm-up, measured interop pass, then a control on the SAME
! handle and stream. -DCONTROL_ONLY: interop warm-up, then only the control.
! -DINIT_NOWAIT_DEPEND: the one-time init also carries nowait and a placeholder depend.

Module probe_api
  Use, Intrinsic :: iso_c_binding
  Implicit None

  ! Declared here because not every omp_lib provides the interop query routines.
  ! Values are from the OpenMP 5.1 definitions; HIP is foreign-runtime ID 5.
  Integer, Parameter :: omp_interop_kind = c_intptr_t
  Integer(omp_interop_kind), Parameter :: omp_interop_none = 0
  Integer(c_int), Parameter :: omp_ipr_fr_id = -1, omp_ipr_targetsync = -9
  Integer(c_int), Parameter :: omp_irc_success = 0, hip_fr_id = 5

  Interface
    Type(c_ptr) Function omp_get_interop_ptr(interop, property_id, ret_code) &
        & Bind(C, name='omp_get_interop_ptr')
      Import :: c_ptr, c_int, c_intptr_t
      Integer(c_intptr_t), Value :: interop
      Integer(c_int), Value :: property_id
      Integer(c_int) :: ret_code
    End Function omp_get_interop_ptr
    Integer(c_intptr_t) Function omp_get_interop_int(interop, property_id, ret_code) &
        & Bind(C, name='omp_get_interop_int')
      Import :: c_int, c_intptr_t
      Integer(c_intptr_t), Value :: interop
      Integer(c_int), Value :: property_id
      Integer(c_int) :: ret_code
    End Function omp_get_interop_int
    Integer(c_int) Function hipSetDevice(device) Bind(C, name='hipSetDevice')
      Import :: c_int
      Integer(c_int), Value :: device
    End Function hipSetDevice
    Integer(c_int) Function hipStreamSynchronize(stream) Bind(C, name='hipStreamSynchronize')
      Import :: c_int, c_ptr
      Type(c_ptr), Value :: stream
    End Function hipStreamSynchronize
    Integer(c_int) Function hipblasCreate(handle) Bind(C, name='hipblasCreate')
      Import :: c_int, c_ptr
      Type(c_ptr) :: handle
    End Function hipblasCreate
    Integer(c_int) Function hipblasDestroy(handle) Bind(C, name='hipblasDestroy')
      Import :: c_int, c_ptr
      Type(c_ptr), Value :: handle
    End Function hipblasDestroy
    Integer(c_int) Function hipblasSetStream(handle, stream) Bind(C, name='hipblasSetStream')
      Import :: c_int, c_ptr
      Type(c_ptr), Value :: handle, stream
    End Function hipblasSetStream
    Integer(c_int) Function hipblasDaxpy(handle, n, alpha, x, incx, y, incy) &
        & Bind(C, name='hipblasDaxpy')
      Import :: c_int, c_ptr, c_double
      Type(c_ptr), Value :: handle, x, y
      Integer(c_int), Value :: n, incx, incy
      Real(c_double) :: alpha
    End Function hipblasDaxpy
#if defined(TRACE_ROCTX)
    Subroutine roctxMarkA(message) Bind(C, name='roctxMarkA')
      Import :: c_char
      Character(kind=c_char) :: message(*)
    End Subroutine roctxMarkA
#endif
  End Interface

Contains

  Subroutine mark(label)
    Character(*), Intent(in) :: label
#if defined(TRACE_ROCTX)
    Call roctxMarkA(label//c_null_char)
#endif
  End Subroutine mark

  Subroutine check(status, call)
    Integer(c_int), Intent(in) :: status
    Character(*), Intent(in) :: call
    If ( status /= 0 ) Then
      Write(*,"(a,a,i0,a)") call, ' failed (status ', status, ')'
      Stop 1
    EndIf
  End Subroutine check

  Function hex(p) Result(text)
    Type(c_ptr), Intent(in) :: p
    Character(20) :: text
    Write(text,"('0x',z0)") Transfer(p, 0_c_intptr_t)
  End Function hex

  Function get_stream(io) Result(stream)
    Integer(omp_interop_kind), Intent(in) :: io
    Type(c_ptr) :: stream
    Integer(c_int) :: rc
    rc = omp_irc_success
    If ( io == omp_interop_none ) Then
      Write(*,"(a)") 'The OpenMP runtime did not provide HIP interop (omp_interop_none).'
      Stop 1
    EndIf
    If ( omp_get_interop_int(io, omp_ipr_fr_id, rc) /= hip_fr_id ) Then
      Write(*,"(a)") 'The OpenMP runtime did not provide HIP interop (fr_id is not HIP).'
      Stop 1
    EndIf
    stream = omp_get_interop_ptr(io, omp_ipr_targetsync, rc)
    If ( rc /= omp_irc_success ) Then
      Write(*,"(a,i0,a)") 'omp_ipr_targetsync query failed (status ', rc, ')'
      Stop 1
    EndIf
    ! A null pointer is a valid HIP stream (the null stream).
  End Function get_stream

  Subroutine prepare_inputs(n, delay, x, y, sink, ready)
    Integer, Intent(in) :: n, delay
    Real(c_double), Intent(inout) :: x(n), y(n), sink(n)
    Integer, Intent(inout) :: ready
    Integer :: i, k
    Real(c_double) :: s
    !$omp target teams distribute parallel do nowait depend(out:ready) private(s,k)
    Do i = 1, n
      ! Per-element arithmetic delay; sink keeps the result live.
      s = 1.0_c_double + Real(i, c_double)*1.0e-6_c_double
      Do k = 1, delay
        s = sqrt(s + 1.0_c_double)
      EndDo
      sink(i) = s
      x(i) = Real(i, c_double)
      y(i) = 2.0_c_double*Real(i - 1, c_double)
    EndDo
    !$omp end target teams distribute parallel do
  End Subroutine prepare_inputs

  Subroutine scale_output(n, y, done)
    Integer, Intent(in) :: n
    Real(c_double), Intent(inout) :: y(n)
    Integer, Intent(inout) :: done
    Integer :: i
    !$omp target teams distribute parallel do nowait depend(in:done)
    Do i = 1, n
      y(i) = 2.0_c_double*y(i)
    EndDo
    !$omp end target teams distribute parallel do
  End Subroutine scale_output

  ! All target tasks are siblings. Only handoffs = .true. creates the two interop use
  ! constructs. Both kinds of pass use the same interop object, handle and stream.
  Subroutine run_pass(label, handoffs, n, delay, x, y, sink, dx, dy, handle, io, stream)
    Character(*), Intent(in) :: label
    Logical, Intent(in) :: handoffs
    Integer, Intent(in) :: n, delay
    Real(c_double), Intent(inout) :: x(n), y(n), sink(n)
    Type(c_ptr), Intent(in) :: dx, dy, handle, stream
    Integer(omp_interop_kind), Intent(in) :: io
    Real(c_double) :: alpha
    Integer :: ready, done
    alpha = 3.0_c_double
    ready = 0
    done = 0
    Call mark(label)
    Call prepare_inputs(n, delay, x, y, sink, ready)
    Call mark('prepare returned')
    If ( handoffs ) Then
      ! OpenMP -> HIP: later work on the targetsync stream waits for prepare.
      Call mark('use-in begin')
      !$omp interop use(io) nowait depend(in:ready)
      Call mark('use-in returned')
    EndIf
    Call mark('daxpy begin')
    Call check(hipblasDaxpy(handle, Int(n, c_int), alpha, dx, 1_c_int, dy, 1_c_int), 'hipblasDaxpy')
    Call mark('daxpy returned')
    If ( handoffs ) Then
      ! HIP -> OpenMP: done is released when earlier stream work completes.
      Call mark('use-out begin')
      !$omp interop use(io) nowait depend(out:done)
      Call mark('use-out returned')
    EndIf
    Call mark('scale begin')
    Call scale_output(n, y, done)
    Call mark('scale returned')
    !$omp taskwait
    Call mark('taskwait returned')
    ! The control's taskwait covers only its OpenMP tasks. Drain HIP before checking data
    ! or reusing the buffers, outside the handoff timings.
    Call check(hipStreamSynchronize(stream), 'hipStreamSynchronize')
    Call mark('pass drained')
    Write(*,"(a,': handle=',a,'  stream=',a)") label, Trim(hex(handle)), Trim(hex(stream))
  End Subroutine run_pass

  Logical Function check_values(pass, n, y) Result(ok)
    Character(*), Intent(in) :: pass
    Integer, Intent(in) :: n
    Real(c_double), Intent(inout) :: y(n)
    Integer :: i
    !$omp target update from(y)
    ok = .true.
    Do i = 1, n
      ! x = i, y = 2(i-1); daxpy y = 3x + y = 5i - 2; scale y = 10i - 4.
      If ( y(i) /= 10.0_c_double*Real(i, c_double) - 4.0_c_double ) Then
        Write(*,"(a,' values: FAIL y(',i0,')=',g0,', expected ',g0)") pass, i, y(i), &
          & 10.0_c_double*Real(i, c_double) - 4.0_c_double
        ok = .false.
        Return
      EndIf
    EndDo
    Write(*,"(a,' values: PASS')") pass
  End Function check_values

End Module probe_api

Program omp_hipblas_daxpy
  Use, Intrinsic :: iso_c_binding
  Use omp_lib, Only: omp_get_num_devices, omp_set_default_device, omp_get_default_device, &
    & omp_get_mapped_ptr
  Use probe_api
  Implicit None
  Integer :: n, delay, nargs, ios, dev
  Character(32) :: arg
  Real(c_double), Allocatable, Target :: x(:), y(:), sink(:)
  Type(c_ptr) :: handle, stream, dx, dy
  ! Volatile: CCE 21.0.4 at -O2 has folded an interop object back to omp_interop_none after
  ! interop init when the init was inlined (see the XNet probe).
  Integer(omp_interop_kind), Volatile :: io
  Logical :: ok, ignored
#if defined(INIT_NOWAIT_DEPEND)
  Integer :: init_token
#endif

  n = 2**26
  delay = 128
  nargs = command_argument_count()
  ios = 0
  If ( nargs > 2 ) ios = 1
  If ( nargs >= 1 .and. ios == 0 ) Then
    Call get_command_argument(1, arg)
    Read(arg,*,iostat=ios) n
    If ( ios == 0 .and. n < 1 ) ios = 1
  EndIf
  If ( nargs >= 2 .and. ios == 0 ) Then
    Call get_command_argument(2, arg)
    Read(arg,*,iostat=ios) delay
    If ( ios == 0 .and. delay < 0 ) ios = 1
  EndIf
  If ( ios /= 0 ) Then
    Write(*,"(a)") 'Usage: probe-f [elements [prepare_delay_iterations]]'
    Stop 1
  EndIf

  Call omp_set_default_device(0)
  If ( omp_get_num_devices() < 1 ) Then
    Write(*,"(a)") 'OpenMP must see GPU 0.'
    Stop 1
  EndIf
  Call check(hipSetDevice(0_c_int), 'hipSetDevice')
  handle = c_null_ptr
  Call check(hipblasCreate(handle), 'hipblasCreate')

  ! Once, before any pass: create the interop object and bind its stream.
  io = omp_interop_none
#if defined(INIT_NOWAIT_DEPEND)
  ! CCE 21.0.4 returns the HIP null stream for a plain init but a new stream when init
  ! carries nowait and depend. The token orders nothing else.
  init_token = 0
  !$omp interop init(prefer_type("hip"), targetsync: io) nowait depend(inout:init_token)
  !$omp taskwait
#else
  !$omp interop init(prefer_type("hip"), targetsync: io)
#endif
  stream = get_stream(io)
  Call check(hipblasSetStream(handle, stream), 'hipblasSetStream')
  Write(*,"('interop init: handle=',a,'  stream=',a)") Trim(hex(handle)), Trim(hex(stream))

  Allocate (x(n), y(n), sink(n))
  Write(*,"('n=',i0,', prepare delay=',i0,' iterations per element')") n, delay
  !$omp target enter data map(alloc:x,y,sink)
  dev = omp_get_default_device()
  dx = omp_get_mapped_ptr(c_loc(x), dev)
  dy = omp_get_mapped_ptr(c_loc(y), dev)
  ok = .true.

  !$omp parallel
  !$omp masked
  Call run_pass('warmup begin', .true., n, delay, x, y, sink, dx, dy, handle, io, stream)
  ok = check_values('warmup', n, y)
#if !defined(CONTROL_ONLY)
  Call run_pass('interop begin', .true., n, delay, x, y, sink, dx, dy, handle, io, stream)
  ok = check_values('interop', n, y) .and. ok
#endif
  Call run_pass('control begin', .false., n, delay, x, y, sink, dx, dy, handle, io, stream)
  ! An unordered negative control may produce different values.
  ignored = check_values('control', n, y)
  !$omp end masked
  !$omp end parallel

  !$omp target exit data map(delete:x,y,sink)
  Call check(hipblasDestroy(handle), 'hipblasDestroy')
  !$omp interop destroy(io)
  If ( .not. ok ) Stop 1
End Program omp_hipblas_daxpy
