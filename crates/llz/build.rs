//! Builds the Zig CPU kernel library and links it into the Rust binary.
//! Set `LLZ_ZIG` to choose the zig executable, `LLZ_SKIP_KERNEL_BUILD=1` to
//! reuse an already built `kernels/zig-out/lib`.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let kernels = manifest.join("../../kernels");
    let zig = std::env::var("LLZ_ZIG").unwrap_or_else(|_| "zig".to_string());
    let lib_dir = kernels.join("zig-out/lib");
    let lib = lib_dir.join("llz_kernels.lib");
    let archive = lib_dir.join("libllz_kernels.a");

    // Absolute paths, not `../../kernels/...`. A relative path looks identical
    // before and after the checkout moves, so moving the repository left cargo
    // replaying a cached `link-search` line that pointed at the old absolute
    // location: the link then failed with "cannot open input file
    // llz_kernels.lib" and nothing in the build said why. Recording the resolved
    // path puts the real location in the fingerprint, so a move reruns this
    // script instead of reusing a stale answer.
    println!("cargo:rerun-if-changed={}", kernels.join("src").display());
    println!("cargo:rerun-if-changed={}", kernels.join("build.zig").display());
    println!("cargo:rerun-if-env-changed=LLZ_ZIG");
    println!("cargo:rerun-if-env-changed=LLZ_SKIP_KERNEL_BUILD");

    let skip = std::env::var("LLZ_SKIP_KERNEL_BUILD").ok().as_deref() == Some("1");
    if !skip {
        let status = Command::new(&zig)
            .arg("build")
            .arg("-Drelease=true")
            .current_dir(&kernels)
            .status()
            .unwrap_or_else(|e| {
                panic!(
                    "failed to run `{zig} build` in {}: {e}\n\
                     Install Zig 0.14+ and put it on PATH, or set LLZ_ZIG to its full path.",
                    kernels.display()
                )
            });
        assert!(status.success(), "zig build failed for the kernel library");
    }

    assert!(
        lib.exists() || archive.exists(),
        "kernel library not found at {} - run `zig build -Drelease=true` in kernels/",
        lib_dir.display()
    );
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=llz_kernels");
}
