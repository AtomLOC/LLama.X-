# Intel backends

Everything below was enumerated on this machine: Intel Core 7 350 (6 cores,
AVX2 + FMA + F16C, no AVX-VNNI), Intel Xe2 iGPU (16 EUs, OpenCL 3.0 NEO, Level Zero device
0xfd80), Intel NPU (`Intel(R) AI Boost`, Level Zero device 0xfd3e).

## CPU

The complete path. `llz run` executes the whole graph.

- One library built for **x86-64-v3**: AVX2, FMA, F16C, BMI2, POPCNT, SSE4.2.
  Any Intel Core from Haswell (2013) onward has all of it, so one binary is
  safe on every target machine and still gets 256-bit FMA.
- `llz devices` prints the detected features; `llz version` prints the kernel
  ABI version.
- Quantized weights are used **in place** — the file's Q4_0/Q8_0 blocks are the
  kernel's input. Only F16 tensors are converted, and only the norm vectors and
  the embedding row are ever dequantized to f32.

Measured Q4_0 GEMV, 16384x4096:

| path | GFLOPS |
|---|---|
| scalar reference | 3.7 |
| Zig, 1 thread | 30.3 |
| Zig, 6 threads | 80.6 |

## iGPU (and dGPU)

Two APIs are used, for different purposes:

- **Level Zero** (`ze_loader.dll`) for enumeration: drivers → devices →
  `zeDeviceGetProperties`, which gives the name, vendor/device id and the
  integrated flag. This is also what surfaces the NPU.
- **OpenCL** (`OpenCL.dll`) for compute. The runtime loads the DLL, walks
  platforms and GPU devices, builds a program at startup and keeps it:

```c
__kernel void gemv_q4_0(__global const uchar* w, __global const uchar* xq,
                        __global float* y, const int n_out, const int nb)
```

The kernel reads the same 18-byte Q4_0 blocks the CPU kernel reads, so weights
never change representation. Uploaded weights are cached by pointer, so only
activations move per call.

Status: kernels run and agree with the CPU to `2e-5` (`max|err|` column of
`bench-kernels`). The graph does not offload layers to the GPU yet — the planner
marks the device and the runtime reports it, but `gemv` dispatch still goes to
the CPU. The next step is a `Backend::gemv` trait object plus a residency plan
for weights (this iGPU shares system memory, so the upload cost is a copy, not a
PCIe transfer).

## NPU

The NPU appears through Level Zero as `ZE_DEVICE_TYPE_VPU` (5), which is how
Intel's NPU driver reports itself; `llz devices` prints it as `Intel(R) AI Boost`.

There is no NPU execution path in this port yet. The realistic routes are
OpenVINO's graph API (the vendor path, with an NPU plugin) or Level Zero's
`zeGraph` extension. Neither is wired up, and no NPU throughput is claimed.

## Adding a backend

1. Device discovery in `crates/llz/src/backend/mod.rs` (`Devices::detect`).
2. A module like `opencl.rs`: load the API, keep handles, expose `gemv_*`.
3. Route through `Cpu::gemv` (or a new `Backend` enum) keyed by the plan's
   `device` field.
4. Add the path to `bench-kernels` with a `max|err|` comparison against the CPU
   so correctness is checked, not assumed.
