#!/usr/bin/env sh
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
SOURCE="$ROOT/.webui-src"
NATIVE="$ROOT/backend/native"

command -v cargo >/dev/null 2>&1 || {
  echo "Rust/Cargo is required. Install it from https://rustup.rs/" >&2
  exit 1
}

if [ ! -d "$SOURCE" ]; then
  git clone --depth 1 --branch v0.0.25 https://github.com/microsoft/webui.git "$SOURCE"
fi

cargo build --manifest-path "$SOURCE/Cargo.toml" --package microsoft-webui-ffi --release
mkdir -p "$NATIVE"

case "$(uname -s)" in
  Darwin) cp "$SOURCE/target/release/libwebui_ffi.dylib" "$NATIVE/" ;;
  Linux) cp "$SOURCE/target/release/libwebui_ffi.so" "$NATIVE/" ;;
  *) echo "Unsupported platform" >&2; exit 1 ;;
esac

echo "WebUI FFI library copied to $NATIVE"
