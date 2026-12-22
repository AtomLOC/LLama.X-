//! `llz unpack`: write every tensor of a GGUF or QUF file to its own raw file,
//! plus a `manifest.json` that says what each file holds.
//!
//! The output is a directory, not a model. Decoded mode (`f16`, the default, or
//! `f32`) writes the dequantized rows, row-major, little endian, so a numpy
//! reader can open one with `np.fromfile(p, "<f4").reshape(shape)`. Native
//! mode writes the packed bytes exactly as stored. It works for any type the
//! file can hold, including the K-quants this runtime cannot run yet.

use std::collections::HashSet;
use std::path::Path;

use crate::gguf::{DType, Gguf};
use crate::json::{arr, num, obj, s};
use crate::quf::{gather_tensors, DecompileDtype, OutTensor};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Dequantized values as f16 or f32.
    Decoded(DecompileDtype),
    /// Packed bytes exactly as stored in the file.
    Native,
}

impl Mode {
    pub fn parse(v: &str) -> Option<Mode> {
        if v.eq_ignore_ascii_case("native") {
            return Some(Mode::Native);
        }
        DecompileDtype::parse(v).map(Mode::Decoded)
    }

    pub fn label(self) -> &'static str {
        match self {
            Mode::Decoded(dt) => dt.name(),
            Mode::Native => "native",
        }
    }

    fn extension(self) -> &'static str {
        match self {
            Mode::Decoded(dt) => dt.name(),
            Mode::Native => "bin",
        }
    }
}

pub struct UnpackReport {
    pub tensors: usize,
    pub bytes: usize,
}

/// Unpack `src_path` into `out_dir` (created if missing). Writes one file per
/// tensor named `<tensor name>.<f16|f32|bin>` and a `manifest.json` beside them.
pub fn unpack(src_path: &str, out_dir: &str, mode: Mode) -> Result<UnpackReport, String> {
    let g = Gguf::open(src_path).map_err(|e| format!("{src_path}: {e}"))?;
    let tensors = match mode {
        Mode::Decoded(dt) => gather_tensors(&g, dt.dtype())?,
        Mode::Native => native_tensors(&g)?,
    };

    let dir = Path::new(out_dir);
    std::fs::create_dir_all(dir).map_err(|e| format!("{out_dir}: {e}"))?;

    let mut used = HashSet::new();
    let mut entries = Vec::with_capacity(tensors.len());
    let mut total = 0usize;
    for (name, _, dims, data) in &tensors {
        let file = file_name(name, mode.extension());
        if !used.insert(file.clone()) {
            return Err(format!("two tensors map to the same file `{file}`"));
        }
        std::fs::write(dir.join(&file), data).map_err(|e| format!("{out_dir}/{file}: {e}"))?;
        total += data.len();
        entries.push(obj(vec![
            ("name", s(name)),
            ("file", s(&file)),
            ("type", s(source_type(&g, name))),
            ("dims", arr(dims.iter().map(|d| num(*d as f64)).collect())),
            ("shape", arr(dims.iter().rev().map(|d| num(*d as f64)).collect())),
            ("bytes", num(data.len() as f64)),
        ]));
    }

    let manifest = obj(vec![
        ("format", s("llz-unpack-1")),
        ("architecture", s(g.arch())),
        ("output", s(mode.label())),
        ("tensors", arr(entries)),
    ]);
    let text = manifest.stringify(2)?;
    std::fs::write(dir.join("manifest.json"), text + "\n")
        .map_err(|e| format!("{out_dir}/manifest.json: {e}"))?;

    Ok(UnpackReport { tensors: tensors.len(), bytes: total })
}

/// Every tensor as its packed bytes. A QUF pair has no single packed form, so
/// it is refused here and the caller must pick a decoded dtype.
fn native_tensors(g: &Gguf) -> Result<Vec<OutTensor>, String> {
    if g.quf.is_some() {
        return Err(
            "a QUF file stores each weight as two streams, so it has no native per-tensor form; \
             use --dtype f16 or f32"
                .to_string(),
        );
    }
    let mut out = Vec::with_capacity(g.tensors.len());
    for info in &g.tensors {
        if let DType::Other(id) = info.dtype {
            return Err(format!("tensor `{}` has unknown ggml type {id}", info.name));
        }
        out.push((info.name.clone(), info.dtype, info.dims.clone(), g.tensor_bytes(info).to_vec()));
    }
    Ok(out)
}

/// The packed type recorded for a tensor. A merged QUF pair has no single
/// GGUF type, so it is labelled `quf`.
fn source_type(g: &Gguf, name: &str) -> &'static str {
    match g.tensor(name) {
        Some(info) => info.dtype.name(),
        None => "quf",
    }
}

/// Names Windows resolves to a device whatever follows them. Windows reads the
/// part of a file name before its first dot, so `nul.weight.f16` is the null
/// device too.
const WINDOWS_DEVICES: &[&str] = &[
    "CON", "PRN", "AUX", "NUL", "COM0", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7",
    "COM8", "COM9", "LPT0", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

/// `name` with every byte outside `[A-Za-z0-9._-]` replaced by `_`, plus the
/// extension. Slashes never survive, so a tensor name cannot escape `out_dir`,
/// and a device name is prefixed so the write lands in a file.
fn file_name(name: &str, ext: &str) -> String {
    let mut safe: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' })
        .collect();
    let stem = safe.split('.').next().unwrap_or_default();
    if WINDOWS_DEVICES.iter().any(|d| d.eq_ignore_ascii_case(stem)) {
        safe.insert(0, '_');
    }
    format!("{safe}.{ext}")
}

#[cfg(test)]
mod tests {
    use super::file_name;

    #[test]
    fn a_tensor_name_never_names_a_windows_device() {
        // `NUL.f16` is the null device on Windows, so a tensor called `nul` used
        // to report success while its bytes went nowhere.
        // The device is the part before the first dot, so `nul.weight` counts too.
        for name in ["NUL", "nul.weight", "con", "Com1", "lpt9", "AUX", "prn"] {
            let file = file_name(name, "f16");
            let stem = file.split('.').next().unwrap_or_default();
            let bare = name.split('.').next().unwrap_or_default();
            assert!(
                !stem.eq_ignore_ascii_case(bare),
                "`{name}` became `{file}`, which Windows reads as a device"
            );
        }
        assert_eq!(file_name("blk.0.attn_q.weight", "f16"), "blk.0.attn_q.weight.f16");
        assert_eq!(file_name("nullable.weight", "f16"), "nullable.weight.f16", "only whole device names change");
    }
}
