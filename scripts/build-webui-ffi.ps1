$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$source = Join-Path $root ".webui-src"
$native = Join-Path $root "backend\native"

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    throw "Rust/Cargo is required. Install it from https://rustup.rs/"
}

if (-not (Test-Path $source)) {
    git clone --depth 1 --branch v0.0.25 https://github.com/microsoft/webui.git $source
}

cargo build --manifest-path (Join-Path $source "Cargo.toml") --package microsoft-webui-ffi --release
New-Item -ItemType Directory -Force $native | Out-Null

if ($IsWindows -or $env:OS -eq "Windows_NT") {
    Copy-Item (Join-Path $source "target\release\webui_ffi.dll") $native -Force
} elseif ($IsMacOS) {
    Copy-Item (Join-Path $source "target/release/libwebui_ffi.dylib") $native -Force
} else {
    Copy-Item (Join-Path $source "target/release/libwebui_ffi.so") $native -Force
}

Write-Host "WebUI FFI library copied to $native"
