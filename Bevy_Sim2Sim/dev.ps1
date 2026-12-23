<#
.SYNOPSIS
    Deterministic Win11 Cargo wrapper for Bevy_Sim2Sim (Rust 1.98.0 GNU + w64devkit + ORT 1.26).
.EXAMPLE
    .\dev.ps1 check --workspace
    .\dev.ps1 test -p robot_minigame
    .\dev.ps1 run --release -- --scene science_station_preview
#>
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$CargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
$W64DevKitBin = "S:\SteamLibrary\steamworks\dirtTown\.tools\w64devkit\bin"
$OrtDylibCandidates = @(
    $env:ORT_DYLIB_PATH,
    (Join-Path $ScriptDir "third_party\onnxruntime\onnxruntime.dll"),
    "C:\Users\sgyli\DGX-Restore-20261213\.venvs\sailab-sim312\Lib\site-packages\onnxruntime\capi\onnxruntime.dll"
)

if (-not (Test-Path (Join-Path $CargoBin "cargo.exe"))) {
    throw "cargo.exe not found at $CargoBin. Install Rust 1.98.0 (x86_64-pc-windows-gnu) first."
}

$PathParts = @($CargoBin)
if (Test-Path $W64DevKitBin) {
    $PathParts += $W64DevKitBin
}
if ($env:PATH) {
    $PathParts += $env:PATH
}
$env:PATH = ($PathParts -join ";")

foreach ($Candidate in $OrtDylibCandidates) {
    if ($Candidate -and (Test-Path $Candidate)) {
        $env:ORT_DYLIB_PATH = $Candidate
        break
    }
}

$JoltDllDir = Join-Path $ScriptDir "target\jolt_bridge"
if (Test-Path $JoltDllDir) {
    $env:PATH = "$JoltDllDir;$env:PATH"
}

if (-not $env:RUSTUP_TOOLCHAIN) {
    $env:RUSTUP_TOOLCHAIN = "1.98.0-x86_64-pc-windows-gnu"
}

# Use Rust's self-contained MinGW linker/libs so w64devkit GCC 16.2.0 on PATH
# (needed for C/C++ build scripts & sai_jolt.dll runtime) never shadows -lgcc_eh.
if (-not $env:RUSTFLAGS) {
    $env:RUSTFLAGS = "-C link-self-contained=yes"
} elseif ($env:RUSTFLAGS -notmatch "link-self-contained") {
    $env:RUSTFLAGS = "$($env:RUSTFLAGS) -C link-self-contained=yes"
}

# Avoid broken/hanging proxy env inherited by some shells when accessing crates.io directly
if (-not $env:CARGO_HTTP_CHECK_REVOKE) {
    $env:CARGO_HTTP_CHECK_REVOKE = "false"
}

Push-Location $ScriptDir
try {
    & (Join-Path $CargoBin "cargo.exe") @args
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
