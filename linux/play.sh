#!/usr/bin/env bash
# Runs victory.exe under Wine on Linux: the Linux counterpart of Play-VIctory.cmd.
# See linux/README.md for the one-time setup (prefix, vkd3d-proton, DXVK's dxgi,
# d3dcompiler_47, the patched wineserver).
#
#   DUMP=/path/to/your/dump linux/play.sh            run the title
#   DUMP=... linux/play.sh warm                      build every known pipeline ahead
#   DUMP=... linux/play.sh shaders <shaders.rpf>     translate every shader ahead
#
# Everything the run writes (prefix, caches, saves, logs, profiles) goes to WORK,
# outside the repository (docs/asset-policy.md): by default the repository's parent.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${VICTORY_LINUX_WORK:-$(dirname "$REPO")}"
: "${DUMP:?set DUMP to your own dump folder (the one holding game_scarlett_master.exe)}"

export WINEPREFIX="${WINEPREFIX:-$WORK/.wineprefix}"
export WINEDEBUG="${WINEDEBUG:--all}"
# vkd3d-proton (D3D12), DXVK's dxgi, and Microsoft's d3dcompiler_47 (Wine's own
# D3DCompile, vkd3d-shader's, lacks RWByteAddressBuffer Load*/Interlocked* and
# SM 5.1 resource arrays, which twelve of the runtime's own shaders use).
export WINEDLLOVERRIDES="d3d12,d3d12core,dxgi,d3dcompiler_47=n"
# DXVK reports NVIDIA cards as AMD by default; the runtime then takes AMD-only
# paths (2^20 indirect dispatch groups) that NVIDIA cannot run.
export DXVK_CONFIG="${DXVK_CONFIG:-dxgi.hideNvidiaGpu = False}"
# Pipelines whose creation crashes a driver's compiler can be left out by shader
# hash, one per line in $WORK/skip-pipelines.txt (linux/tools/auto-skip.sh fills it).
if [[ -z "${VICTORY_SKIP_PIPELINES:-}" && -f "$WORK/skip-pipelines.txt" ]]; then
  VICTORY_SKIP_PIPELINES="$(grep -oE '^[0-9a-f]{16}' "$WORK/skip-pipelines.txt" | paste -sd,)"
fi
# Shaders left out by default (VICTORY_LEAVE_OUT; set it empty to run them all), as VIctory-NVIDIA
# does: the decal heap's defrag (02384a60fda6f2d0, 13.7 ms of the card a frame in run 112, smears),
# heat haze (731a39171b568298), and the water's tiled light (5dc3b25986622949, 6f225b641c5b0708:
# dark blocks on open water and ~15 ms near it on 32-lane GPUs). Run 113: GPU 92 -> 68% busy.
VICTORY_LEAVE_OUT="${VICTORY_LEAVE_OUT-02384a60fda6f2d0,731a39171b568298,5dc3b25986622949,6f225b641c5b0708}"
if [[ -n "$VICTORY_LEAVE_OUT" ]]; then
  VICTORY_SKIP_PIPELINES="${VICTORY_SKIP_PIPELINES:+$VICTORY_SKIP_PIPELINES,}$VICTORY_LEAVE_OUT"
fi
export VICTORY_SKIP_PIPELINES="${VICTORY_SKIP_PIPELINES:-}"
# NVIDIA's on-disk shader cache: large and never trimmed, so pipelines built ahead
# by `play.sh warm` are still there when the title asks for them.
export __GL_SHADER_DISK_CACHE=1
export __GL_SHADER_DISK_CACHE_SIZE="${__GL_SHADER_DISK_CACHE_SIZE:-17179869184}"
export __GL_SHADER_DISK_CACHE_SKIP_CLEANUP=1

winpath() { echo "Z:${1//\//\\}"; }
export VICTORY_GAME_DIR="$(winpath "$DUMP")"
export VICTORY_CACHE_DIR="$(winpath "$WORK/victory-cache")"
export VICTORY_DATA_DIR="$(winpath "$WORK/victory-data")"

# Defaults from Play-VIctory.cmd (its NVIDIA-safe set); export one to override it.
: "${VICTORY_AMBIENT_AIR:=1.0}" "${VICTORY_TEXTURE_NO_WAIT:=1}" "${VICTORY_RELAY:=2}"
: "${VICTORY_WIDE_BACK:=1}" "${VICTORY_CARD_REHASH_RUNS:=1}" "${VICTORY_JOIN_COPIES:=1}"
: "${VICTORY_INDIRECT_WINDOW:=1}" "${VICTORY_RELAY_COPY:=1}" "${VICTORY_CARD_STEPS:=2}"
: "${VICTORY_INDIRECT_BATCH:=2}" "${VICTORY_MAP_THREADS:=1}" "${VICTORY_CARD_AWAKE:=0}"
# VICTORY_CARD_AWAKE=0: the keep-awake queue (500 sends a second to hold the clocks up) cost ~3 ms a frame
# under Wine + vkd3d on NVIDIA (A/B 2026-11-28: 35.6 -> 32.8 and 38.8 -> 35.8 ms; from VIctory-xmem's launcher).
: "${VICTORY_SHOW_AFTER:=1}" "${VICTORY_AMBIENT:=0.8}" "${VICTORY_TEXTURE_GUARD:=1}"
: "${VICTORY_JOIN_PARTS:=0}" "${VICTORY_PORT_CONSTANTS:=1}" "${VICTORY_INPLACE:=1}"
: "${VICTORY_PORT_CBV:=1}" "${VICTORY_UPLOAD_AHEAD:=1}" "${VICTORY_LEVELS_ON_DEMAND:=0}"
: "${VICTORY_CARD_BUFFERS_MIN_KB:=64}" "${VICTORY_LOG:=warn}"
# Tiled textures with levels on demand read zeros where a level has no memory under
# vkd3d-proton on NVIDIA: rooms, walls, clothes and heads drew black. Off: they show,
# at no frame cost.
# Small fills the title itself wrote go on without waiting for every flight in the air
# (the drain was ~65 ms a frame). Kelvaroq's mesh launch (patch 0041) stays off here.
: "${VICTORY_FILL_TITLE:=1}" "${VICTORY_MESH_LAUNCH:=0}"
# A slot rewritten with another texture of the same dimension keeps showing the old one until
# the new one has uploaded (default 1: only the same kind). Without it faces in the diner
# cutscene showed coloured dots ("confetti") while their textures were mid-upload (runs 94/95).
: "${VICTORY_KEEP_SHOWN:=2}"
# Write watches asked in one call per range (upstream asks Wine in 8 MB pieces): ~1 ms a frame
# less here (run 114 against 113).
: "${VICTORY_WATCH_CHUNK_MB:=0}"
# The heaps' records thread makes a round of its own after 1 ms without a submission (default 4),
# so less is left for the submission to wait for: run 115, 44.6 -> 43.3 ms a frame.
: "${VICTORY_HEAP_SYNC_EARLY:=1}"
# Threads that translate the title's lists: 3 on CPUs of up to 12 threads, 6 above (TRIDENT's
# advice). Fewer than the runtime's 8 leave cores to the submitting thread's helpers: run 127,
# 43.4 -> 42.7 ms on a 6-core Ryzen 5 7600X (6 threads measured worse there).
: "${VICTORY_THIN_THREADS:=$(( $(nproc) <= 12 ? 3 : 6 ))}"
# Textures are guarded (a write faults once and is noted) instead of hashed whole at every
# check: ~10 ms less preparing a frame (run 106: textures 138 -> 15 MB, 8 -> 2 ms). The diner
# confetti comes and goes with it on or off (run 110 had it off), so it is not the guard's.
# Vice-Tay's memory profile for 10-14 GB NVIDIA cards: more title buffers and windows in
# the card's memory (110-120 -> 58 ms a frame steady; copy-back 38 -> 15 ms).
: "${VICTORY_CARD_BUFFERS_MB:=1536}" "${VICTORY_CARD_WINDOWS_MB:=1024}"
# Six helper threads for refreshes and copies (the CPU rule gives 3 on 12 threads).
: "${VICTORY_WIDE_WORKERS:=6}"
# The pipelines each run creates are recorded, for `play.sh warm`.
: "${VICTORY_PIPELINE_BOOK:=1}"
# Output size: RESOLUTION=720p, 1080p (the default), 1440p or 4k (or VICTORY_OUTPUT=<w>x<h>, one of
# 1280x720, 1664x936, 1920x1080, 2560x1440, 3840x2160). 1080p instead of the Series X's native 4K
# leaves VRAM for textures on 12 GB cards.
case "${RESOLUTION:-}" in
  720p) : "${VICTORY_OUTPUT:=1280x720}" ;;
  1080p) : "${VICTORY_OUTPUT:=1920x1080}" ;;
  1440p) : "${VICTORY_OUTPUT:=2560x1440}" ;;
  4k|4K|2160p) : "${VICTORY_OUTPUT:=3840x2160}" ;;
esac
: "${VICTORY_OUTPUT:=1920x1080}"
# Frame rate: FPS=30 (the game's own cap, the default: the steadiest pacing), 60, or unlimited
# (VICTORY_FRAME_INTERVAL_MS=33.333 / 16.667 / 0). Game time follows real time when uncapped.
case "${FPS:-}" in
  60) : "${VICTORY_FRAME_INTERVAL_MS:=16.667}" ;;
  unlimited|0|off) : "${VICTORY_FRAME_INTERVAL_MS:=0}" ;;
esac
# Render size: the title renders at 2/3 of the output and upscales it (1280x720 for 1080p).
# RENDER=native renders at the output size itself (VICTORY_RENDER_SCALE=1.0; 0.5 to 1.0 accepted).
[[ "${RENDER:-}" == native ]] && : "${VICTORY_RENDER_SCALE:=1.0}"
# The title's ray-traced light (structure builder and the programs that walk it).
# Without it shadowed areas are black and the stand-in ambient washes out the rest.
: "${VICTORY_RAYS:=1}"
# The structure builder off and the ambient light estimated from the frame (VICTORY_AMBIENT=1):
# interiors lit far better than the title's own traced light with the builder on, and faster.
# Ray walks end at the root without structures (VICTORY_BVH_MISS, part of the translation:
# warm with it), and reflections that miss take the estimate, not the sky's light (blue eyes).
: "${VICTORY_BVH_BUILDER:=0}" "${VICTORY_BVH_MISS:=1}" "${VICTORY_AMBIENT_SPECULAR:=0.8,0.0}"
# Interiors (from polynux's fork, ports of coastingVI): reflection history, glass sky probes and the
# named indoor resolves clamped against the light around them, and garbage probe colours dropped;
# with the softer ambient above (AIR 1.0, AMBIENT 0.8, MOST 2.2). Cleanest indoor light so far
# (A/B 2026-11-28: 34.3 ms against 35.3).
: "${VICTORY_AMBIENT_MOST:=2.2}" "${VICTORY_AMBIENT_REFLECT:=1}" "${VICTORY_REFLECT_SEE_THROUGH:=1}"
: "${VICTORY_AMBIENT_REFLECT_IN:=CS_TemporalResolve2_Opaque,CS_TemporalResolve1_Alpha}"
# Hair and skinning passes: upstream skips them by name, and its list holds passes
# characters need (CS_PreSkinSim and others). Stray strand lines remain.
# List calls only written down on the title's threads and translated by ours
# (45,000-60,000 a frame): 541 -> 305 ms a frame in the opening (runs 18, 19).
# Upstream turned it off on NVIDIA for faces drawn without skin in play; the
# opening's faces are whole here. VICTORY_THIN=0 translates inside the calls.
: "${VICTORY_THIN:=1}"
: "${VICTORY_HAIR:=1}"
# (the runtime only asks whether VICTORY_HAIR is set: 0 means unset here)
[[ "$VICTORY_HAIR" == 0 ]] && unset VICTORY_HAIR
export ${!VICTORY_@}

# AUTO_A=1: Enter (A on the stand-in pad) every 10 s from 20 s to 150 s, for runs
# nobody is at: the start screen waits for A.
if [[ "${AUTO_A:-0}" == 1 && -z "${VICTORY_KEYS:-}" ]]; then
  export VICTORY_KEYS="$(seq -s, -f "%g:Enter" 20 10 150)"
fi
# BUILD=release (default) or diag (cargo xwin build --profile diag --features diagnostics).
EXE="$REPO/target/x86_64-pc-windows-msvc/${BUILD:-release}/victory.exe"
# A release download keeps victory.exe next to linux/ instead of under target/.
if [[ ! -f "$EXE" && -f "$REPO/victory.exe" ]]; then EXE="$REPO/victory.exe"; fi
EXE="${VICTORY_EXE:-$EXE}"
mkdir -p "$WORK"; cd "$WORK"   # vkd3d-proton keeps vkd3d-proton.cache in the working folder

# A wineserver whose per-process views are in a tree rather than a list
# (linux/wine/0001-*.patch, built into $WORK/wine-build): the title maps and unmaps
# physical pages thousands of times a second over ~25,000 views, and the stock
# server searched the whole list for each (40% of all CPU). Started first, it
# serves the prefix: Wine connects to a running server rather than starting its own.
# PATCHED_SERVER=0: the system's.
SERVER="${PATCHED_SERVER_PATH:-$WORK/wine-build/build64/server/wineserver}"
if [[ -x "$SERVER" && -f "$WORK/wine-build/wine-version.txt" \
      && "$(cat "$WORK/wine-build/wine-version.txt")" != "$(wine --version)" ]]; then
  echo "warning: the patched wineserver was built for $(cat "$WORK/wine-build/wine-version.txt"), not $(wine --version): using the stock one (run linux/build-wineserver.sh again)" >&2
  PATCHED_SERVER=0
fi
if [[ "${PATCHED_SERVER:-1}" != 0 && -x "$SERVER" ]]; then
  wineserver -k 2>/dev/null || true
  "$SERVER" -k 2>/dev/null || true
  sleep 1
  "$SERVER" -p5
fi

if [[ "${1:-}" == warm || "${1:-}" == shaders ]]; then
  exec wine "$EXE" "$@"
fi
TITLE="$VICTORY_GAME_DIR\\game_scarlett_master.exe"
echo "Output ${VICTORY_OUTPUT}, render scale ${VICTORY_RENDER_SCALE:-2/3, the game default}, frame interval ${VICTORY_FRAME_INTERVAL_MS:-30 fps, the game default} (${CONSOLE:-series-x}); change with RESOLUTION=720p|1080p|1440p|4k, RENDER=native and FPS=30|60|unlimited." >&2
echo "If the game still runs at 4K, look for 'resolution: ... Differs' below: another build of the game than 1.0.2.1." >&2
# PERF=1: under `perf record` (user space with call chains) into $WORK/perf-<time>.data;
# with kernel.yama.ptrace_scope=1 perf profiles only what it starts itself.
if [[ "${PERF:-0}" == 1 ]]; then
  exec perf record -e "${PERF_EVENT:-task-clock:u}" -F "${PERF_FREQ:-499}" -g --user-callchains \
    -o "$WORK/perf-$(date +%H%M%S).data" -- wine "$EXE" run "$TITLE" --console "${CONSOLE:-series-x}" --execute "$@"
fi
exec wine "$EXE" run "$TITLE" --console "${CONSOLE:-series-x}" --execute "$@"
