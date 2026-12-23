use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn copy_if_stale(src: &Path, dst: &Path) {
    if !src.is_file() {
        return;
    }
    let needs_copy = match (fs::metadata(src), fs::metadata(dst)) {
        (Ok(sm), Ok(dm)) => {
            sm.len() != dm.len()
                || match (sm.modified(), dm.modified()) {
                    (Ok(st), Ok(dt)) => st > dt,
                    _ => true,
                }
        }
        (Ok(_), Err(_)) => true,
        _ => false,
    };
    if needs_copy {
        if let Some(parent) = dst.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::copy(src, dst);
    }
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .join("../../..")
        .canonicalize()
        .unwrap_or_else(|_| manifest_dir.join("../../.."));
    let bridge_dir = workspace_root.join("target").join("jolt_bridge");
    let header_path = workspace_root
        .join("native")
        .join("jolt_bridge")
        .join("sai_jolt.h");
    let implib_path = bridge_dir.join("libsai_jolt.dll.a");
    let dll_path = bridge_dir.join("sai_jolt.dll");

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={}", header_path.display());
    println!("cargo:rerun-if-changed={}", implib_path.display());
    println!("cargo:rerun-if-changed={}", dll_path.display());

    if !implib_path.is_file() || !dll_path.is_file() {
        panic!(
            "Missing Jolt bridge artifacts in {} — run: python \"{}\" --run-tests",
            bridge_dir.display(),
            workspace_root
                .join("scripts")
                .join("build_jolt_bridge.py")
                .display()
        );
    }

    println!("cargo:rustc-link-search=native={}", bridge_dir.display());
    println!("cargo:rustc-link-lib=dylib=sai_jolt");

    // Stage sai_jolt.dll next to compiled test/binary outputs so execution works without manual PATH edits.
    if let Ok(out_dir) = env::var("OUT_DIR") {
        // OUT_DIR = <target>/<profile>/build/<pkg>-<hash>/out
        let out_path = PathBuf::from(out_dir);
        if let Some(profile_dir) = out_path.ancestors().nth(3) {
            copy_if_stale(&dll_path, &profile_dir.join("sai_jolt.dll"));
            copy_if_stale(&dll_path, &profile_dir.join("deps").join("sai_jolt.dll"));
        }
    }
}
