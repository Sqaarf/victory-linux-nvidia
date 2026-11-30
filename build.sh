#!/bin/bash
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/env.sh"
sdk=$root/deps/msvc
if [ ! -d "$sdk/VC" ]; then echo "no sdk: run $root/setup.sh sdk"; exit 1; fi
# rustc and the cc crate split these flags on whitespace: reach the sdk through a path without spaces
if [[ $sdk == *[[:space:]]* ]]; then
  link=${XDG_CACHE_HOME:-$HOME/.cache}/victory-xmem-msvc
  mkdir -p "$(dirname "$link")"
  ln -sfn "$sdk" "$link"
  sdk=$link
fi
export CARGO_BUILD_TARGET=x86_64-pc-windows-msvc
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$root/target}
export CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER=lld-link
export CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUNNER="${WINE_BIN:-wine}"
export CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS="-C target-cpu=x86-64-v3 -Clink-arg=/winsysroot:$sdk"
export CC_x86_64_pc_windows_msvc=clang-cl CXX_x86_64_pc_windows_msvc=clang-cl AR_x86_64_pc_windows_msvc=llvm-lib
export CFLAGS_x86_64_pc_windows_msvc="--target=x86_64-pc-windows-msvc -Wno-unused-command-line-argument -fuse-ld=lld-link /winsysroot$sdk"
export CXXFLAGS_x86_64_pc_windows_msvc="$CFLAGS_x86_64_pc_windows_msvc"
ram=$(awk '/MemTotal/{print int($2/1024)}' /proc/meminfo)
if [ "${PROFILE:-release}" = diag ]; then
  profile_args=(--profile diag --features diagnostics)
else
  profile_args=(--release)
fi
cd "$root"
exec systemd-run --user --scope --collect -q -p "MemoryHigh=${MEM_HIGH:-$((ram*2/5))M}" -p "MemoryMax=${MEM_MAX:-$((ram*9/20))M}" -p MemorySwapMax=4G -- \
  nice -n 12 timeout -k 8s "${BUILD_TIMEOUT:-1800}s" cargo "${@:-build}" --locked "${profile_args[@]}" -j "${JOBS:-$(nproc)}" -p "${PKG:-victory}"
