"""Parallel MinGW (w64devkit g++ 16.2.0) build script for Sai_Labs C++ Jolt 5.6.0 bridge.

Produces:
  - Bevy_Sim2Sim/target/jolt_bridge/sai_jolt.dll
  - Bevy_Sim2Sim/target/jolt_bridge/libsai_jolt.dll.a
  - Bevy_Sim2Sim/target/jolt_bridge/sai_jolt_tests.exe  (unless --dll-only)

Note: Uses S:/SteamLibrary/steamworks/dirtTown/.tools/w64devkit/bin/g++.exe READ-ONLY.
Never writes or modifies any file inside dirtTown.

Usage (from Bevy_Sim2Sim or repo root):
  python scripts/build_jolt_bridge.py              # build DLL + tests
  python scripts/build_jolt_bridge.py --run-tests  # build DLL + tests and run sai_jolt_tests.exe
  python scripts/build_jolt_bridge.py --dll-only   # build DLL + import lib only
  python scripts/build_jolt_bridge.py --clean      # wipe object cache and rebuild
"""

import argparse
import concurrent.futures
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_MINGW_BIN = Path(r"S:\SteamLibrary\steamworks\dirtTown\.tools\w64devkit\bin")
EXCLUDED_JOLT_DIRS = {"CPU", "VK", "DX12", "Shaders", "MTL"}


def find_gxx() -> Path:
    env_bin = os.environ.get("SAI_JOLT_MINGW_BIN")
    candidates = []
    if env_bin:
        candidates.append(Path(env_bin) / "g++.exe")
    candidates.append(DEFAULT_MINGW_BIN / "g++.exe")
    which_gxx = shutil.which("g++")
    if which_gxx:
        candidates.append(Path(which_gxx))
    for c in candidates:
        if c.exists():
            return c.resolve()
    raise FileNotFoundError(
        f"g++.exe not found. Checked: {[str(c) for c in candidates]}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Sai_Labs C++ Jolt 5.6.0 bridge DLL and self-tests.")
    parser.add_argument("--dll-only", action="store_true", help="Only build sai_jolt.dll and libsai_jolt.dll.a")
    parser.add_argument("--run-tests", action="store_true", help="Run sai_jolt_tests.exe after building")
    parser.add_argument("--clean", action="store_true", help="Clean target/jolt_bridge before building")
    parser.add_argument("--jobs", type=int, default=min(16, max(4, (os.cpu_count() or 8))), help="Parallel compile workers")
    parser.add_argument(
        "--extra-define",
        action="append",
        default=[],
        help="Additional -D macro (e.g. SAI_JOLT_PATCH_MOTOR_ARMATURE=0 to test upstream toggle)",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    bridge_dir = project_root / "native" / "jolt_bridge"
    jolt_root = bridge_dir / "upstream" / "Jolt"
    out_dir = project_root / "target" / "jolt_bridge"
    obj_dir = out_dir / "obj"

    if not (jolt_root / "Jolt.h").exists():
        print(f"ERROR: Jolt 5.6.0 headers not found at {jolt_root}", file=sys.stderr)
        return 1

    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    gxx = find_gxx()
    env = os.environ.copy()
    env["PATH"] = str(gxx.parent) + ";" + env.get("PATH", "")

    base_flags = [
        str(gxx),
        "-std=c++17",
        "-O2",
        "-DNDEBUG",
        "-DJPH_DOUBLE_PRECISION",
        f"-I{bridge_dir / 'upstream'}",
        f"-I{bridge_dir}",
        "-fno-strict-aliasing",
        "-msse4.2",
        "-Wall",
        "-Wno-attributes",
        "-Wno-unknown-pragmas",
        "-Wa,-mbig-obj",
    ]
    for d in args.extra_define:
        base_flags.append(f"-D{d}")

    jolt_cpp_files = sorted(
        f
        for f in jolt_root.rglob("*.cpp")
        if not any(part in EXCLUDED_JOLT_DIRS for part in f.parts)
    )
    bridge_cpp = bridge_dir / "sai_jolt.cpp"
    all_dll_sources = jolt_cpp_files + [bridge_cpp]

    # Compute header mtime stamp for safe incremental builds
    header_files = list(jolt_root.rglob("*.h")) + list(jolt_root.rglob("*.inl")) + [bridge_dir / "sai_jolt.h", Path(__file__)]
    header_stamp = max(p.stat().st_mtime for p in header_files if p.exists())
    # If extra defines are passed, force recompile into a clean pass
    force_rebuild = bool(args.extra_define)

    t0 = time.perf_counter()
    print(f"[build_jolt_bridge] Compiler: {gxx}")
    print(f"[build_jolt_bridge] Compiling {len(all_dll_sources)} TUs with {args.jobs} workers (-DJPH_DOUBLE_PRECISION)...")

    def compile_one(src: Path) -> Path | None:
        rel = src.relative_to(bridge_dir)
        obj = obj_dir / (str(rel).replace("\\", "_").replace("/", "_") + ".o")
        if not force_rebuild and obj.exists() and obj.stat().st_mtime >= max(src.stat().st_mtime, header_stamp):
            return obj
        cmd = base_flags + ["-c", str(src), "-o", str(obj)]
        res = subprocess.run(cmd, env=env, capture_output=True)
        if res.returncode != 0:
            err = res.stderr.decode(errors="replace")
            print(f"[FAIL] {rel}\n{err[:3000]}", file=sys.stderr, flush=True)
            return None
        return obj

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        objects = list(pool.map(compile_one, all_dll_sources))

    if any(o is None for o in objects):
        print("[build_jolt_bridge] Compilation failed.", file=sys.stderr)
        return 1

    t_compile = time.perf_counter() - t0
    print(f"[build_jolt_bridge] Compile done in {t_compile:.2f}s. Linking sai_jolt.dll...")

    dll_path = out_dir / "sai_jolt.dll"
    implib_path = out_dir / "libsai_jolt.dll.a"
    rsp_path = obj_dir / "dll_link.rsp"
    rsp_path.write_text("\n".join(o.as_posix() for o in objects if o is not None), encoding="utf-8")

    link_cmd = [
        str(gxx),
        "-static",
        "-shared",
        "-s",
        "-o",
        str(dll_path),
        "@" + str(rsp_path),
        f"-Wl,--out-implib,{implib_path.as_posix()}",
        "-lwinpthread",
    ]
    res = subprocess.run(link_cmd, env=env, capture_output=True)
    if res.returncode != 0:
        print(res.stderr.decode(errors="replace"), file=sys.stderr)
        return res.returncode

    print(f"[build_jolt_bridge] Built {dll_path} ({dll_path.stat().st_size / (1024*1024):.2f} MiB) + {implib_path.name}")

    tests_cpp = bridge_dir / "sai_jolt_tests.cpp"
    tests_exe = out_dir / "sai_jolt_tests.exe"
    if not args.dll_only and tests_cpp.exists():
        print(f"[build_jolt_bridge] Building {tests_exe.name}...")
        test_cmd = [
            str(gxx),
            "-std=c++17",
            "-O2",
            "-DNDEBUG",
            "-DJPH_DOUBLE_PRECISION",
            f"-I{bridge_dir}",
            str(tests_cpp),
            str(implib_path),
            "-static-libgcc",
            "-static-libstdc++",
            "-lwinpthread",
            "-o",
            str(tests_exe),
        ]
        res = subprocess.run(test_cmd, env=env, capture_output=True)
        if res.returncode != 0:
            print(res.stderr.decode(errors="replace"), file=sys.stderr)
            return res.returncode
        print(f"[build_jolt_bridge] Built {tests_exe}")

        if args.run_tests:
            print("[build_jolt_bridge] Running sai_jolt_tests.exe...")
            run_env = env.copy()
            run_env["PATH"] = str(out_dir) + ";" + run_env["PATH"]
            r = subprocess.run([str(tests_exe)], env=run_env, cwd=str(project_root))
            return r.returncode

    print(f"[build_jolt_bridge] Total elapsed: {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
