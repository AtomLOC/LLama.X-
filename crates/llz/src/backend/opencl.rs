//! Intel iGPU / dGPU backend through OpenCL, loaded from `OpenCL.dll` at
//! runtime. Two kernels are shipped: an f32 GEMV and a Q4_0 GEMV that reads
//! GGUF blocks directly, so quantized weights never leave the GPU once
//! uploaded.

#![allow(non_snake_case)]

use std::collections::HashMap;
use std::ffi::c_void;

pub const CL_DEVICE_TYPE_GPU: u64 = 1 << 2;

// CL_DEVICE_TYPE selector bits, kept next to the GPU query used below so a
// CPU/accelerator enumeration can be added without re-deriving the values.
#[allow(dead_code)]
const CL_DEVICE_TYPE: u32 = 0x1000;
const CL_DEVICE_MAX_COMPUTE_UNITS: u32 = 0x1002;
const CL_DEVICE_MAX_CLOCK_FREQUENCY: u32 = 0x100C;
const CL_DEVICE_GLOBAL_MEM_SIZE: u32 = 0x101F;
const CL_DEVICE_NAME: u32 = 0x102B;
const CL_DEVICE_VENDOR: u32 = 0x102C;
const CL_DEVICE_VERSION: u32 = 0x102F;
const CL_DEVICE_EXTENSIONS: u32 = 0x1030;

const CL_MEM_READ_ONLY: u64 = 1 << 2;
const CL_MEM_WRITE_ONLY: u64 = 1 << 1;
const CL_MEM_COPY_HOST_PTR: u64 = 1 << 5;

#[derive(Debug, Clone)]
pub struct ClDevice {
    pub name: String,
    // vendor/is_gpu/fp16 are reported by device selection but not consumed by
    // the current iGPU-only path; they stay so the planner can use them.
    #[allow(dead_code)]
    pub vendor: String,
    pub version: String,
    pub compute_units: u32,
    pub clock_mhz: u32,
    pub global_mem: u64,
    #[allow(dead_code)]
    pub is_gpu: bool,
    #[allow(dead_code)]
    pub fp16: bool,
}

#[cfg(windows)]
const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;

#[cfg(windows)]
mod dynlib {
    use std::ffi::c_void;
    extern "system" {
        pub fn LoadLibraryExA(name: *const u8, file: *mut c_void, flags: u32) -> *mut c_void;
        pub fn GetProcAddress(h: *mut c_void, name: *const u8) -> *mut c_void;
    }
}

#[cfg(windows)]
fn load_lib(name: &str) -> Option<*mut c_void> {
    let mut c = Vec::with_capacity(name.len() + 1);
    c.extend_from_slice(name.as_bytes());
    c.push(0);
    // Only System32 is searched. A bare name searches the application's own
    // directory first, so a planted driver DLL beside llz.exe would load.
    let h = unsafe { dynlib::LoadLibraryExA(c.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
    if h.is_null() {
        None
    } else {
        Some(h)
    }
}

#[cfg(not(windows))]
fn load_lib(_name: &str) -> Option<*mut c_void> {
    None
}

fn sym(h: *mut c_void, name: &str) -> Option<*mut c_void> {
    #[cfg(windows)]
    {
        let mut c = Vec::with_capacity(name.len() + 1);
        c.extend_from_slice(name.as_bytes());
        c.push(0);
        let p = unsafe { dynlib::GetProcAddress(h, c.as_ptr()) };
        if p.is_null() {
            None
        } else {
            Some(p)
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (h, name);
        None
    }
}

macro_rules! bind {
    ($h:expr, $name:literal, $ty:ty) => {
        match sym($h, $name) {
            Some(p) => Some(unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }),
            None => None,
        }
    };
}

type ClGetPlatformIDs = unsafe extern "system" fn(u32, *mut *mut c_void, *mut u32) -> i32;
type ClGetDeviceIDs = unsafe extern "system" fn(*mut c_void, u64, u32, *mut *mut c_void, *mut u32) -> i32;
type ClGetDeviceInfo =
    unsafe extern "system" fn(*mut c_void, u32, usize, *mut c_void, *mut usize) -> i32;
type ClCreateContext = unsafe extern "system" fn(
    *const c_void,
    u32,
    *const *mut c_void,
    Option<unsafe extern "system" fn(*const i8, *const c_void, usize, *mut c_void)>,
    *mut c_void,
    *mut i32,
) -> *mut c_void;
type ClCreateCommandQueue =
    unsafe extern "system" fn(*mut c_void, *mut c_void, u64, *mut i32) -> *mut c_void;
type ClCreateProgramWithSource = unsafe extern "system" fn(
    *mut c_void,
    u32,
    *const *const i8,
    *const usize,
    *mut i32,
) -> *mut c_void;
type ClBuildProgram = unsafe extern "system" fn(
    *mut c_void,
    u32,
    *const *mut c_void,
    *const i8,
    Option<unsafe extern "system" fn(*mut c_void, *mut c_void)>,
    *mut c_void,
) -> i32;
type ClGetProgramBuildInfo =
    unsafe extern "system" fn(*mut c_void, *mut c_void, u32, usize, *mut c_void, *mut usize) -> i32;
type ClCreateKernel = unsafe extern "system" fn(*mut c_void, *const i8, *mut i32) -> *mut c_void;
type ClCreateBuffer =
    unsafe extern "system" fn(*mut c_void, u64, usize, *mut c_void, *mut i32) -> *mut c_void;
type ClSetKernelArg =
    unsafe extern "system" fn(*mut c_void, u32, usize, *const c_void) -> i32;
type ClEnqueueNDRangeKernel = unsafe extern "system" fn(
    *mut c_void,
    *mut c_void,
    u32,
    *const usize,
    *const usize,
    *const usize,
    u32,
    *const *mut c_void,
    *mut *mut c_void,
) -> i32;
type ClEnqueueReadBuffer = unsafe extern "system" fn(
    *mut c_void,
    *mut c_void,
    u32,
    usize,
    usize,
    *mut c_void,
    u32,
    *const *mut c_void,
    *mut *mut c_void,
) -> i32;
type ClFinish = unsafe extern "system" fn(*mut c_void) -> i32;
type ClReleaseMemObject = unsafe extern "system" fn(*mut c_void) -> i32;
type ClReleaseKernel = unsafe extern "system" fn(*mut c_void) -> i32;
type ClReleaseProgram = unsafe extern "system" fn(*mut c_void) -> i32;
type ClReleaseCommandQueue = unsafe extern "system" fn(*mut c_void) -> i32;
type ClReleaseContext = unsafe extern "system" fn(*mut c_void) -> i32;

struct Fns {
    clGetPlatformIDs: ClGetPlatformIDs,
    clGetDeviceIDs: ClGetDeviceIDs,
    clGetDeviceInfo: ClGetDeviceInfo,
    clCreateContext: ClCreateContext,
    clCreateCommandQueue: ClCreateCommandQueue,
    clCreateProgramWithSource: ClCreateProgramWithSource,
    clBuildProgram: ClBuildProgram,
    clGetProgramBuildInfo: ClGetProgramBuildInfo,
    clCreateKernel: ClCreateKernel,
    clCreateBuffer: ClCreateBuffer,
    clSetKernelArg: ClSetKernelArg,
    clEnqueueNDRangeKernel: ClEnqueueNDRangeKernel,
    clEnqueueReadBuffer: ClEnqueueReadBuffer,
    clFinish: ClFinish,
    clReleaseMemObject: ClReleaseMemObject,
    clReleaseKernel: ClReleaseKernel,
    clReleaseProgram: ClReleaseProgram,
    clReleaseCommandQueue: ClReleaseCommandQueue,
    clReleaseContext: ClReleaseContext,
}

const KERNEL_SRC: &str = r#"
__kernel void gemv_f32(__global const float* w, __global const float* x, __global float* y, const int n_out, const int k) {
    int row = get_global_id(0);
    if (row >= n_out) return;
    float acc = 0.0f;
    __global const float* wr = w + (long)row * k;
    for (int i = 0; i < k; ++i) acc += wr[i] * x[i];
    y[row] = acc;
}

// Q4_0 blocks: { half d; uchar qs[16]; } = 18 bytes per 32 values.
__kernel void gemv_q4_0(__global const uchar* w, __global const uchar* xq, __global float* y, const int n_out, const int nb) {
    int row = get_global_id(0);
    if (row >= n_out) return;
    __global const uchar* wr = w + (long)row * nb * 18;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        __global const uchar* blk = wr + b * 18;
        float d = vload_half(0, (__global const half*)(blk));
        __global const uchar* qs = blk + 2;
        __global const uchar* xb = xq + b * 34;
        float dx = vload_half(0, (__global const half*)(xb));
        __global const char* xq8 = (__global const char*)(xb + 2);
        int isum = 0;
        for (int i = 0; i < 16; ++i) {
            int lo = (int)(qs[i] & 0x0F) - 8;
            int hi = (int)(qs[i] >> 4) - 8;
            isum += lo * (int)xq8[i] + hi * (int)xq8[i + 16];
        }
        sum += (float)isum * d * dx;
    }
    y[row] = sum;
}
"#;

pub struct OpenCl {
    f: Fns,
    devices: Vec<ClDevice>,
    // kept for the platform accessor below (context creation is platform-wide)
    #[allow(dead_code)]
    platform: *mut c_void,
    device: *mut c_void,
    context: *mut c_void,
    queue: *mut c_void,
    program: *mut c_void,
    k_gemv_f32: *mut c_void,
    k_gemv_q4_0: *mut c_void,
    cache: HashMap<(usize, usize, u64), (*mut c_void, usize)>,
    pub compiled: bool,
    build_log: String,
}

unsafe impl Send for OpenCl {}

impl OpenCl {
    pub fn open() -> Option<OpenCl> {
        let h = load_lib("OpenCL.dll").or_else(|| load_lib("libOpenCL.so.1"))?;
        let f = Fns {
            clGetPlatformIDs: bind!(h, "clGetPlatformIDs", ClGetPlatformIDs)?,
            clGetDeviceIDs: bind!(h, "clGetDeviceIDs", ClGetDeviceIDs)?,
            clGetDeviceInfo: bind!(h, "clGetDeviceInfo", ClGetDeviceInfo)?,
            clCreateContext: bind!(h, "clCreateContext", ClCreateContext)?,
            clCreateCommandQueue: bind!(h, "clCreateCommandQueue", ClCreateCommandQueue)?,
            clCreateProgramWithSource: bind!(h, "clCreateProgramWithSource", ClCreateProgramWithSource)?,
            clBuildProgram: bind!(h, "clBuildProgram", ClBuildProgram)?,
            clGetProgramBuildInfo: bind!(h, "clGetProgramBuildInfo", ClGetProgramBuildInfo)?,
            clCreateKernel: bind!(h, "clCreateKernel", ClCreateKernel)?,
            clCreateBuffer: bind!(h, "clCreateBuffer", ClCreateBuffer)?,
            clSetKernelArg: bind!(h, "clSetKernelArg", ClSetKernelArg)?,
            clEnqueueNDRangeKernel: bind!(h, "clEnqueueNDRangeKernel", ClEnqueueNDRangeKernel)?,
            clEnqueueReadBuffer: bind!(h, "clEnqueueReadBuffer", ClEnqueueReadBuffer)?,
            clFinish: bind!(h, "clFinish", ClFinish)?,
            clReleaseMemObject: bind!(h, "clReleaseMemObject", ClReleaseMemObject)?,
            clReleaseKernel: bind!(h, "clReleaseKernel", ClReleaseKernel)?,
            clReleaseProgram: bind!(h, "clReleaseProgram", ClReleaseProgram)?,
            clReleaseCommandQueue: bind!(h, "clReleaseCommandQueue", ClReleaseCommandQueue)?,
            clReleaseContext: bind!(h, "clReleaseContext", ClReleaseContext)?,
        };

        let mut nplat = 0u32;
        if unsafe { (f.clGetPlatformIDs)(0, std::ptr::null_mut(), &mut nplat) } != 0 || nplat == 0 {
            return None;
        }
        let mut plats = vec![std::ptr::null_mut::<c_void>(); nplat as usize];
        if unsafe { (f.clGetPlatformIDs)(nplat, plats.as_mut_ptr(), &mut nplat) } != 0 {
            return None;
        }

        let mut devices = Vec::new();
        let mut chosen: Option<(*mut c_void, *mut c_void)> = None;
        for &p in &plats {
            let mut ndev = 0u32;
            if unsafe { (f.clGetDeviceIDs)(p, CL_DEVICE_TYPE_GPU, 0, std::ptr::null_mut(), &mut ndev) } != 0
                || ndev == 0
            {
                continue;
            }
            let mut devs = vec![std::ptr::null_mut::<c_void>(); ndev as usize];
            if unsafe { (f.clGetDeviceIDs)(p, CL_DEVICE_TYPE_GPU, ndev, devs.as_mut_ptr(), &mut ndev) } != 0 {
                continue;
            }
            for &d in &devs {
                let name = dev_info_string(&f, d, CL_DEVICE_NAME);
                let vendor = dev_info_string(&f, d, CL_DEVICE_VENDOR);
                let version = dev_info_string(&f, d, CL_DEVICE_VERSION);
                let ext = dev_info_string(&f, d, CL_DEVICE_EXTENSIONS);
                let cu = dev_info_u32(&f, d, CL_DEVICE_MAX_COMPUTE_UNITS);
                let mhz = dev_info_u32(&f, d, CL_DEVICE_MAX_CLOCK_FREQUENCY);
                let mem = dev_info_u64(&f, d, CL_DEVICE_GLOBAL_MEM_SIZE);
                devices.push(ClDevice {
                    name,
                    vendor,
                    version,
                    compute_units: cu,
                    clock_mhz: mhz,
                    global_mem: mem,
                    is_gpu: true,
                    fp16: ext.contains("cl_khr_fp16"),
                });
                if chosen.is_none() {
                    chosen = Some((p, d));
                }
            }
        }
        let (platform, device) = chosen?;

        let mut err = 0i32;
        let context = unsafe {
            (f.clCreateContext)(std::ptr::null(), 1, &device, None, std::ptr::null_mut(), &mut err)
        };
        if err != 0 || context.is_null() {
            return None;
        }
        let queue = unsafe { (f.clCreateCommandQueue)(context, device, 0, &mut err) };
        if err != 0 || queue.is_null() {
            return None;
        }

        let src_ptr = KERNEL_SRC.as_ptr() as *const i8;
        let src_len = KERNEL_SRC.len();
        let program =
            unsafe { (f.clCreateProgramWithSource)(context, 1, &src_ptr, &src_len, &mut err) };
        let mut compiled = false;
        let mut build_log = String::new();
        let mut k_gemv_f32 = std::ptr::null_mut();
        let mut k_gemv_q4_0 = std::ptr::null_mut();
        if err == 0 && !program.is_null() {
            let rc = unsafe {
                (f.clBuildProgram)(program, 1, &device, std::ptr::null(), None, std::ptr::null_mut())
            };
            if rc == 0 {
                compiled = true;
                // `.cast()` rather than `as`: c_char is i8 on Windows and u8 on
                // some other targets, while the fn pointer takes *const i8.
                k_gemv_f32 = unsafe { (f.clCreateKernel)(program, c"gemv_f32".as_ptr().cast(), &mut err) };
                k_gemv_q4_0 =
                    unsafe { (f.clCreateKernel)(program, c"gemv_q4_0".as_ptr().cast(), &mut err) };
            } else {
                let mut len = 0usize;
                unsafe {
                    (f.clGetProgramBuildInfo)(
                        program,
                        device,
                        0x1183,
                        0,
                        std::ptr::null_mut(),
                        &mut len,
                    )
                };
                if len > 0 {
                    let mut buf = vec![0u8; len];
                    unsafe {
                        (f.clGetProgramBuildInfo)(
                            program,
                            device,
                            0x1183,
                            len,
                            buf.as_mut_ptr() as *mut c_void,
                            &mut len,
                        )
                    };
                    build_log = String::from_utf8_lossy(&buf).trim().to_string();
                }
            }
        }

        Some(OpenCl {
            f,
            devices,
            platform,
            device,
            context,
            queue,
            program,
            k_gemv_f32,
            k_gemv_q4_0,
            cache: HashMap::new(),
            compiled,
            build_log,
        })
    }

    pub fn devices(&self) -> &[ClDevice] {
        &self.devices
    }

    // platform handle, for a future per-platform device/context query
    #[allow(dead_code)]
    pub fn platform(&self) -> *mut c_void {
        self.platform
    }

    pub fn build_log(&self) -> &str {
        &self.build_log
    }

    fn buffer(&mut self, data: *mut c_void, bytes: usize, flags: u64) -> *mut c_void {
        let mut err = 0i32;
        let b = unsafe {
            (self.f.clCreateBuffer)(self.context, flags | CL_MEM_COPY_HOST_PTR, bytes, data, &mut err)
        };
        assert!(err == 0 && !b.is_null(), "clCreateBuffer failed ({err})");
        b
    }

    /// Upload weights, reusing a device buffer when the same host weights are seen
    /// again (the benchmark calls the same GEMV many times).
    ///
    /// The key is the host address, its length **and a content fingerprint**. The
    /// address alone is not enough: a caller that frees a weight tensor and
    /// allocates another of the same size can be handed the same address by the
    /// allocator, and a cache keyed on address alone would then serve the old
    /// weights while reporting nothing wrong - a silent wrong answer, not an error.
    /// The fingerprint is sampled rather than complete, so it cannot make a stale
    /// hit impossible; it turns the realistic case (different content, same size)
    /// into a miss for a few microseconds of scanning.
    fn weight_buffer(
        &mut self,
        ptr: *mut c_void,
        bytes: usize,
        content: &[u8],
    ) -> *mut c_void {
        debug_assert_eq!(content.len(), bytes);
        let key = (ptr as usize, bytes, fingerprint(content));
        if let Some((b, stored)) = self.cache.get(&key) {
            if *stored == bytes {
                return *b;
            }
        }
        let b = self.buffer(ptr, bytes, CL_MEM_READ_ONLY);
        self.cache.insert(key, (b, bytes));
        b
    }

    /// y = W * x on the iGPU with f32 weights.
    // f32 GEMV is wired for Goose's schedule; the CLI path only uses gemv_q4_0.
    #[allow(dead_code)]
    pub fn gemv_f32(&mut self, w: &[f32], x: &[f32], y: &mut [f32]) {
        assert!(self.compiled, "OpenCL program not built");
        let n_out = y.len();
        let k = x.len();
        assert_eq!(w.len(), n_out * k);
        let wbytes: &[u8] = unsafe {
            std::slice::from_raw_parts(w.as_ptr() as *const u8, std::mem::size_of_val(w))
        };
        let wb = self.weight_buffer(w.as_ptr() as *mut c_void, wbytes.len(), wbytes);
        let xb = self.buffer(x.as_ptr() as *mut c_void, x.len() * 4, CL_MEM_READ_ONLY);
        let mut err = 0i32;
        let yb = unsafe { (self.f.clCreateBuffer)(self.context, CL_MEM_WRITE_ONLY, n_out * 4, std::ptr::null_mut(), &mut err) };
        let n_out_i = n_out as i32;
        let k_i = k as i32;
        unsafe {
            (self.f.clSetKernelArg)(self.k_gemv_f32, 0, 8, &wb as *const _ as *const c_void);
            (self.f.clSetKernelArg)(self.k_gemv_f32, 1, 8, &xb as *const _ as *const c_void);
            (self.f.clSetKernelArg)(self.k_gemv_f32, 2, 8, &yb as *const _ as *const c_void);
            (self.f.clSetKernelArg)(self.k_gemv_f32, 3, 4, &n_out_i as *const _ as *const c_void);
            (self.f.clSetKernelArg)(self.k_gemv_f32, 4, 4, &k_i as *const _ as *const c_void);
            let global = [n_out];
            let rc = (self.f.clEnqueueNDRangeKernel)(
                self.queue,
                self.k_gemv_f32,
                1,
                std::ptr::null(),
                global.as_ptr(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            assert_eq!(rc, 0, "clEnqueueNDRangeKernel failed");
            let rc = (self.f.clEnqueueReadBuffer)(
                self.queue,
                yb,
                1,
                0,
                n_out * 4,
                y.as_mut_ptr() as *mut c_void,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            assert_eq!(rc, 0, "clEnqueueReadBuffer failed");
            (self.f.clFinish)(self.queue);
            (self.f.clReleaseMemObject)(xb);
            (self.f.clReleaseMemObject)(yb);
        }
    }

    /// y = W * x with Q4_0 blocks, and x already quantized to Q8_0 blocks.
    pub fn gemv_q4_0(&mut self, w: &[u8], xq: &[u8], y: &mut [f32], nb: usize) {
        assert!(self.compiled, "OpenCL program not built");
        let n_out = y.len();
        let wb = self.weight_buffer(w.as_ptr() as *mut c_void, w.len(), w);
        let xb = self.buffer(xq.as_ptr() as *mut c_void, xq.len(), CL_MEM_READ_ONLY);
        let mut err = 0i32;
        let yb = unsafe { (self.f.clCreateBuffer)(self.context, CL_MEM_WRITE_ONLY, n_out * 4, std::ptr::null_mut(), &mut err) };
        let n_out_i = n_out as i32;
        let nb_i = nb as i32;
        unsafe {
            (self.f.clSetKernelArg)(self.k_gemv_q4_0, 0, 8, &wb as *const _ as *const c_void);
            (self.f.clSetKernelArg)(self.k_gemv_q4_0, 1, 8, &xb as *const _ as *const c_void);
            (self.f.clSetKernelArg)(self.k_gemv_q4_0, 2, 8, &yb as *const _ as *const c_void);
            (self.f.clSetKernelArg)(self.k_gemv_q4_0, 3, 4, &n_out_i as *const _ as *const c_void);
            (self.f.clSetKernelArg)(self.k_gemv_q4_0, 4, 4, &nb_i as *const _ as *const c_void);
            let global = [n_out];
            let rc = (self.f.clEnqueueNDRangeKernel)(
                self.queue,
                self.k_gemv_q4_0,
                1,
                std::ptr::null(),
                global.as_ptr(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            assert_eq!(rc, 0, "clEnqueueNDRangeKernel(q4_0) failed");
            let rc = (self.f.clEnqueueReadBuffer)(
                self.queue,
                yb,
                1,
                0,
                n_out * 4,
                y.as_mut_ptr() as *mut c_void,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            );
            assert_eq!(rc, 0, "clEnqueueReadBuffer(q4_0) failed");
            (self.f.clFinish)(self.queue);
            (self.f.clReleaseMemObject)(xb);
            (self.f.clReleaseMemObject)(yb);
        }
    }
}

/// Sampled content hash: length, the first and last 4 KiB, and eight chunks at
/// even strides. Enough to tell two different weight tensors apart, cheap enough
/// to run on every GEMV (8 KiB of a 36 MiB tensor).
pub fn fingerprint(bytes: &[u8]) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x100_0000_01b3;
    let mut h = FNV_OFFSET;
    let eat = |h: &mut u64, chunk: &[u8]| {
        for &b in chunk {
            *h ^= b as u64;
            *h = h.wrapping_mul(FNV_PRIME);
        }
    };
    let len = bytes.len() as u64;
    eat(&mut h, &len.to_le_bytes());
    let head = bytes.len().min(4096);
    eat(&mut h, &bytes[..head]);
    if bytes.len() > head {
        let tail = &bytes[bytes.len().saturating_sub(4096)..];
        eat(&mut h, tail);
        let step = (bytes.len() / 8).max(1);
        for i in 0..8 {
            let at = (i * step).min(bytes.len().saturating_sub(64));
            eat(&mut h, &bytes[at..(at + 64).min(bytes.len())]);
        }
    }
    h
}

impl Drop for OpenCl {
    fn drop(&mut self) {
        unsafe {
            for (_, (b, _)) in self.cache.drain() {
                (self.f.clReleaseMemObject)(b);
            }
            if !self.k_gemv_f32.is_null() {
                (self.f.clReleaseKernel)(self.k_gemv_f32);
            }
            if !self.k_gemv_q4_0.is_null() {
                (self.f.clReleaseKernel)(self.k_gemv_q4_0);
            }
            if !self.program.is_null() {
                (self.f.clReleaseProgram)(self.program);
            }
            if !self.queue.is_null() {
                (self.f.clReleaseCommandQueue)(self.queue);
            }
            if !self.context.is_null() {
                (self.f.clReleaseContext)(self.context);
            }
        }
        let _ = self.device;
    }
}

fn dev_info_raw(f: &Fns, dev: *mut c_void, param: u32) -> Vec<u8> {
    let mut len = 0usize;
    let rc = unsafe { (f.clGetDeviceInfo)(dev, param, 0, std::ptr::null_mut(), &mut len) };
    if rc != 0 || len == 0 {
        return Vec::new();
    }
    let mut buf = vec![0u8; len];
    unsafe { (f.clGetDeviceInfo)(dev, param, len, buf.as_mut_ptr() as *mut c_void, &mut len) };
    buf.truncate(len);
    buf
}

fn dev_info_string(f: &Fns, dev: *mut c_void, param: u32) -> String {
    let buf = dev_info_raw(f, dev, param);
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).trim().to_string()
}

fn dev_info_u32(f: &Fns, dev: *mut c_void, param: u32) -> u32 {
    let buf = dev_info_raw(f, dev, param);
    if buf.len() >= 4 {
        u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]])
    } else {
        0
    }
}

fn dev_info_u64(f: &Fns, dev: *mut c_void, param: u32) -> u64 {
    let buf = dev_info_raw(f, dev, param);
    if buf.len() >= 8 {
        u64::from_le_bytes([buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7]])
    } else {
        0
    }
}
