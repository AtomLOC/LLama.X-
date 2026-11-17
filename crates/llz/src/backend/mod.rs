//! Device enumeration and the execution plan the backends share.

pub mod cpu;
pub mod level0;
pub mod opencl;

use crate::gguf::Gguf;
use std::process::Command;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Cpu,
    Igpu,
    Npu,
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub kind: DeviceKind,
    pub name: String,
    pub detail: String,
    pub usable: bool,
}

pub fn cpu_info() -> DeviceInfo {
    let mut flags: Vec<String> = Vec::new();
    if std::arch::is_x86_feature_detected!("avx2") {
        flags.push("avx2".into());
    }
    if std::arch::is_x86_feature_detected!("fma") {
        flags.push("fma".into());
    }
    if std::arch::is_x86_feature_detected!("avx512f") {
        flags.push("avx512f".into());
    }
    // No `avxvnni` entry: this CPU reports the bit as 0 and a VEX-encoded
    // `vpdpbusd` faults with SIGILL here, while Rust's
    // `is_x86_feature_detected!("avxvnni")` answers true. Nothing in the build
    // emits VNNI, so the flag was advertising a feature no kernel uses and the
    // CPU cannot run. See docs/QUF.md.
    if std::arch::is_x86_feature_detected!("f16c") {
        flags.push("f16c".into());
    }
    let n = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1);
    let brand = cpu_brand().unwrap_or_else(|| "x86-64".to_string());
    DeviceInfo {
        kind: DeviceKind::Cpu,
        name: brand,
        detail: format!("{n} threads | kernels v{} | {}", cpu::kernel_version(), flags.join(" ")),
        usable: std::arch::is_x86_feature_detected!("avx2"),
    }
}

fn cpu_brand() -> Option<String> {
    #[cfg(windows)]
    {
        let out = Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor).Name",
            ])
            .output()
            .ok()?;
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    }
    #[cfg(not(windows))]
    {
        std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|t| {
            t.lines()
                .find(|l| l.starts_with("model name"))
                .map(|l| l.split(':').nth(1).unwrap_or("").trim().to_string())
        })
    }
}

pub struct Devices {
    pub cpu: DeviceInfo,
    pub igpu: Vec<DeviceInfo>,
    pub npu: Vec<DeviceInfo>,
    pub level0_loader: String,
    pub opencl_log: String,
    pub opencl_ok: bool,
}

impl Devices {
    pub fn detect() -> Devices {
        let cpu = cpu_info();
        let mut igpu = Vec::new();
        let mut npu = Vec::new();
        let l0 = level0::LevelZero::open();
        for d in l0.devices() {
            let info = DeviceInfo {
                kind: if d.kind == "NPU" {
                    DeviceKind::Npu
                } else {
                    DeviceKind::Igpu
                },
                name: d.name.clone(),
                detail: format!(
                    "Level Zero {}{} vendor 0x{:04x} device 0x{:04x}",
                    d.kind,
                    if d.integrated { " (integrated)" } else { "" },
                    d.vendor_id,
                    d.device_id
                ),
                usable: d.kind == "GPU" || d.kind == "NPU",
            };
            if d.kind == "NPU" {
                npu.push(info);
            } else if d.kind == "GPU" {
                igpu.push(info);
            }
        }

        let mut opencl_log = String::new();
        let mut opencl_ok = false;
        match opencl::OpenCl::open() {
            Some(cl) => {
                opencl_ok = cl.compiled;
                if !cl.compiled {
                    opencl_log = format!("kernel build failed: {}", cl.build_log());
                }
                for d in cl.devices() {
                    igpu.push(DeviceInfo {
                        kind: DeviceKind::Igpu,
                        name: d.name.clone(),
                        detail: format!(
                            "OpenCL {} | {} CUs @ {} MHz | {:.1} GiB{}",
                            d.version,
                            d.compute_units,
                            d.clock_mhz,
                            d.global_mem as f64 / (1024.0 * 1024.0 * 1024.0),
                            if cl.compiled { " | kernels built" } else { "" }
                        ),
                        usable: cl.compiled,
                    });
                }
            }
            None => opencl_log = "OpenCL runtime not usable".to_string(),
        }

        Devices {
            cpu,
            igpu,
            npu,
            level0_loader: l0.loader.to_string(),
            opencl_log,
            opencl_ok,
        }
    }

    pub fn all(&self) -> Vec<&DeviceInfo> {
        let mut v = vec![&self.cpu];
        v.extend(self.igpu.iter());
        v.extend(self.npu.iter());
        v
    }
}

/// Execution plan produced by the Goose plan compiler (see goose/plan.goose).
#[derive(Clone)]
pub struct Plan {
    pub device: String,
    pub threads: usize,
    pub fused_qkv: bool,
    pub fused_swiglu: bool,
    // plan field the Goose compiler emits; the current runner prefetches
    // unconditionally, so it is parsed and carried but not read yet.
    #[allow(dead_code)]
    pub prefetch: bool,
    pub ops: usize,
    pub source: String,
}

impl Plan {
    pub fn fallback(threads: usize, device: &str) -> Plan {
        Plan {
            device: device.to_string(),
            threads,
            fused_qkv: true,
            fused_swiglu: true,
            prefetch: false,
            ops: 0,
            source: "builtin".into(),
        }
    }

    pub fn from_json(text: &str, path: &str) -> Result<Plan, String> {
        let j = crate::json::Json::parse(text)?;
        let threads = j.get("threads").and_then(|v| v.as_usize()).unwrap_or(0);
        let device = j
            .get("device")
            .and_then(|v| v.as_str())
            .unwrap_or("cpu")
            .to_string();
        let fused_qkv = j.get("fused_qkv").and_then(|v| v.as_bool()).unwrap_or(true);
        let fused_swiglu = j.get("fused_swiglu").and_then(|v| v.as_bool()).unwrap_or(true);
        let prefetch = j.get("prefetch").and_then(|v| v.as_bool()).unwrap_or(false);
        let ops = j
            .get("schedule")
            .and_then(|v| v.as_arr())
            .map(|a| a.len())
            .unwrap_or(0);
        Ok(Plan {
            device,
            threads,
            fused_qkv,
            fused_swiglu,
            prefetch,
            ops,
            source: path.to_string(),
        })
    }
}

/// Which backend actually computes a layer.
// Names the two compute legs the plan schedules between; the runner still
// takes the CPU path only, so the enum is kept for the Goose schedule.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    Cpu,
    Gpu,
}

// one-line architecture summary for plan/log headers, bound by name in Goose
#[allow(dead_code)]
pub fn describe_gguf_arch(g: &Gguf) -> String {
    format!("{} ({})", g.arch(), g.str("general.name").unwrap_or("unnamed"))
}
