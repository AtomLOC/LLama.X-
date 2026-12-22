//! Intel device discovery through Level Zero (`ze_loader.dll` on Windows).
//!
//! One API covers both accelerators this port targets: the Xe iGPU/dGPU and
//! the NPU, which Level Zero reports as `ZE_DEVICE_TYPE_VPU` (5). Everything
//! is loaded at runtime, so the binary runs on machines without the driver.

#![allow(non_snake_case)]

use std::ffi::c_void;

pub const ZE_DEVICE_TYPE_GPU: u32 = 1;
pub const ZE_DEVICE_TYPE_CPU: u32 = 2;
pub const ZE_DEVICE_TYPE_FPGA: u32 = 3;
pub const ZE_DEVICE_TYPE_MCA: u32 = 4;
pub const ZE_DEVICE_TYPE_VPU: u32 = 5;

#[derive(Debug, Clone)]
pub struct L0Device {
    pub name: String,
    pub kind: &'static str,
    pub vendor_id: u32,
    pub device_id: u32,
    pub integrated: bool,
    // which driver exposed the device; reported for diagnostics, not yet read
    #[allow(dead_code)]
    pub driver: String,
}

// ------------------------------------------------------------------ dlopen

#[cfg(windows)]
const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;

#[cfg(windows)]
mod dynlib {
    use std::ffi::c_void;
    extern "system" {
        pub fn LoadLibraryExA(name: *const u8, file: *mut c_void, flags: u32) -> *mut c_void;
        pub fn GetProcAddress(h: *mut c_void, name: *const u8) -> *mut c_void;
        #[allow(dead_code)]
        pub fn FreeLibrary(h: *mut c_void) -> i32;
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

// ---------------------------------------------------------------- typedefs

type ZeInitFn = unsafe extern "system" fn(u32) -> u32;
type ZeDriverGetFn = unsafe extern "system" fn(*mut u32, *mut *mut c_void) -> u32;
type ZeDeviceGetFn = unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut c_void) -> u32;
type ZeDeviceGetPropertiesFn =
    unsafe extern "system" fn(*mut c_void, *mut ZeDeviceProperties) -> u32;

/// Layout of `ze_device_properties_t` from ze_api.h. Only the leading fields
/// are read; `name` sits after the UUID at the documented offset.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZeDeviceProperties {
    pub stype: u32,
    pub _pad0: u32,
    pub p_next: *mut c_void,
    pub device_type: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub flags: u32,
    pub subdevice_id: u32,
    pub core_clock_rate: u32,
    pub max_mem_alloc_size: u64,
    pub max_hardware_contexts: u32,
    pub max_command_queue_priority: u32,
    pub num_threads_per_eu: u32,
    pub physical_eu_simd_width: u32,
    pub num_eus_per_subslice: u32,
    pub num_subslices_per_slice: u32,
    pub num_slices: u32,
    pub timer_resolution: u64,
    pub timestamp_valid_bits: u32,
    pub kernel_timestamp_valid_bits: u32,
    pub uuid: [u8; 16],
    pub name: [u8; 256],
}

impl Default for ZeDeviceProperties {
    fn default() -> Self {
        ZeDeviceProperties {
            stype: 0,
            _pad0: 0,
            p_next: std::ptr::null_mut(),
            device_type: 0,
            vendor_id: 0,
            device_id: 0,
            flags: 0,
            subdevice_id: 0,
            core_clock_rate: 0,
            max_mem_alloc_size: 0,
            max_hardware_contexts: 0,
            max_command_queue_priority: 0,
            num_threads_per_eu: 0,
            physical_eu_simd_width: 0,
            num_eus_per_subslice: 0,
            num_subslices_per_slice: 0,
            num_slices: 0,
            timer_resolution: 0,
            timestamp_valid_bits: 0,
            kernel_timestamp_valid_bits: 0,
            uuid: [0; 16],
            name: [0; 256],
        }
    }
}

const ZE_DEVICE_PROPERTY_FLAG_INTEGRATED: u32 = 1 << 0;

/// Driver-reported counts are trusted one level less than the driver itself:
/// `zeDriverGet`/`zeDeviceGet` hand back a number the caller must allocate for,
/// and a broken or hostile loader can name anything. 64 drivers and 1024
/// devices per driver are far past real hardware; a count past the clamp is
/// treated as a lie about the part that matters and the discovery stops.
const MAX_DRIVERS: u32 = 64;
const MAX_DEVICES_PER_DRIVER: u32 = 1024;

pub struct LevelZero {
    devices: Vec<L0Device>,
    pub loader: &'static str,
}

impl LevelZero {
    pub fn open() -> LevelZero {
        for name in ["ze_loader.dll", "libze_loader.so.1"] {
            let Some(h) = load_lib(name) else { continue };
            let Some(init) = sym(h, "zeInit") else { continue };
            let init: ZeInitFn = unsafe { std::mem::transmute(init) };
            // zeInit(0): load every driver the loader can see.
            let rc = unsafe { init(0) };
            if rc != 0 {
                continue;
            }
            let Some(drivers_fn) = sym(h, "zeDriverGet") else { continue };
            let Some(devices_fn) = sym(h, "zeDeviceGet") else { continue };
            let Some(props_fn) = sym(h, "zeDeviceGetProperties") else { continue };
            let drivers_fn: ZeDriverGetFn = unsafe { std::mem::transmute(drivers_fn) };
            let devices_fn: ZeDeviceGetFn = unsafe { std::mem::transmute(devices_fn) };
            let props_fn: ZeDeviceGetPropertiesFn = unsafe { std::mem::transmute(props_fn) };

            let mut ndrv = 0u32;
            if unsafe { drivers_fn(&mut ndrv, std::ptr::null_mut()) } != 0 || ndrv == 0 {
                continue;
            }
            if ndrv > MAX_DRIVERS {
                continue;
            }
            let mut drivers = vec![std::ptr::null_mut::<c_void>(); ndrv as usize];
            if unsafe { drivers_fn(&mut ndrv, drivers.as_mut_ptr()) } != 0 {
                continue;
            }
            let mut out = Vec::new();
            for (di, &drv) in drivers.iter().enumerate() {
                let mut ndev = 0u32;
                if unsafe { devices_fn(drv, &mut ndev, std::ptr::null_mut()) } != 0 || ndev == 0 {
                    continue;
                }
                if ndev > MAX_DEVICES_PER_DRIVER {
                    continue;
                }
                let mut devs = vec![std::ptr::null_mut::<c_void>(); ndev as usize];
                if unsafe { devices_fn(drv, &mut ndev, devs.as_mut_ptr()) } != 0 {
                    continue;
                }
                for &dev in devs.iter().take(MAX_DEVICES_PER_DRIVER as usize) {
                    // ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2
                    let mut p = ZeDeviceProperties { stype: 0x0002_0006, ..Default::default() };
                    if unsafe { props_fn(dev, &mut p) } != 0 {
                        continue;
                    }
                    // The driver wrote into a struct we sized for 1_2. A reply
                    // claiming any other structure type means the layout on the
                    // driver's side differs from ours, so every field read below
                    // would be fiction - drop the device rather than report it.
                    if p.stype != 0x0002_0006 {
                        continue;
                    }
                    let name = {
                        let end = p.name.iter().position(|&b| b == 0).unwrap_or(p.name.len());
                        String::from_utf8_lossy(&p.name[..end]).trim().to_string()
                    };
                    out.push(L0Device {
                        name: if name.is_empty() { format!("Level Zero device {di}") } else { name },
                        kind: match p.device_type {
                            ZE_DEVICE_TYPE_GPU => "GPU",
                            ZE_DEVICE_TYPE_CPU => "CPU",
                            ZE_DEVICE_TYPE_FPGA => "FPGA",
                            ZE_DEVICE_TYPE_MCA => "MCA",
                            ZE_DEVICE_TYPE_VPU => "NPU",
                            _ => "unknown",
                        },
                        vendor_id: p.vendor_id,
                        device_id: p.device_id,
                        integrated: p.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED != 0,
                        driver: format!("driver#{di}"),
                    });
                }
            }
            return LevelZero { devices: out, loader: name };
        }
        LevelZero { devices: Vec::new(), loader: "not found" }
    }

    pub fn devices(&self) -> &[L0Device] {
        &self.devices
    }

    // accelerator filters used by the Goose device selection
    #[allow(dead_code)]
    pub fn gpus(&self) -> impl Iterator<Item = &L0Device> {
        self.devices.iter().filter(|d| d.kind == "GPU")
    }

    #[allow(dead_code)]
    pub fn npus(&self) -> impl Iterator<Item = &L0Device> {
        self.devices.iter().filter(|d| d.kind == "NPU")
    }
}
