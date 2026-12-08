#!/usr/bin/env bash
# Build the Linux aarch64 ``libscro.so`` that the ScroGraphQL Lambda bundle ships.
#
# AWS Lambda runs Linux/arm64, so the macOS ``libscro.dylib`` checked into the repo
# cannot be loaded there. serverless.yml sets ``SCRO_LIB=/var/task/libscro.so``.
#
# Requires rustc plus the aarch64 cross target:
#     rustup target add aarch64-unknown-linux-gnu
# and (macOS only) an aarch64 Linux cross linker, e.g. via
#     brew install messense/macos-cross-toolchains/aarch64-unknown-linux-gnu
#
# Usage:  ./build_libscro_linux.sh [path/to/scro.rs]   (default: ../scro.rs)
#
# The Rust engine source is not vendored in this repository, so you must supply
# the path explicitly. ``server/scro_harness_core.py`` documents the exported ABI.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${1:-$HERE/../scro.rs}"
OUT="$HERE/libscro.so"
TARGET=aarch64-unknown-linux-gnu

[[ -f "$SRC" ]] || { echo "error: cannot find $SRC (pass the path to scro.rs)" >&2; exit 1; }
command -v rustc >/dev/null || { echo "error: rustc not on PATH" >&2; exit 1; }

# On macOS the default cross linker rarely resolves; allow an override.
LINKER="${CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER:-aarch64-linux-gnu-gcc}"

echo "[build] rustc --target $TARGET (cdylib) $SRC -> $OUT"
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="$LINKER" \
  rustc --edition 2021 -O --crate-type cdylib \
        --target "$TARGET" "$SRC" -o "$OUT"

# A native macOS build silently succeeds when the cross target is missing, so
# assert the artifact really is Linux aarch64 before it can reach a commit or zip.
if ! file "$OUT" | grep -q 'ELF 64-bit.*aarch64'; then
  echo "error: $OUT is not a Linux aarch64 ELF:" >&2
  file "$OUT" >&2
  exit 1
fi

file "$OUT"
echo "[build] sha256: $(shasum -a 256 "$OUT" | cut -d' ' -f1)"
echo "[build] ok - deploy with: serverless deploy"
