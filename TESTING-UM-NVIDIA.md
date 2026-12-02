# Unified memory on NVIDIA: testing branch

This branch is [CrumblePaste/VIctory-xmem-nvidia](https://github.com/CrumblePaste/VIctory-xmem-nvidia) (the NVIDIA
route of [lobomfz/VIctory-xmem](https://github.com/lobomfz/VIctory-xmem)'s unified memory) with opt-in diagnostics
from [victory-linux-nvidia](https://github.com/dfmbrollins/victory-linux-nvidia). It is **experimental**: it is here
so people with other NVIDIA cards can tell us what they see. For playing, use the `linux` branch.

Build and run it as the upstream README says: `./setup.sh`, `./run.sh shaders`, then `./run.sh play`. Switches go
after the mode (`run.sh` clears `VICTORY_*` from the environment), e.g.
`./run.sh play VICTORY_OUTPUT=1920x1080 VICTORY_UM_LOG=1 VICTORY_UM_RESIDENCY_LOG=2000`.

## Update (2026-12-01, evening): shaders stop compiling during play (branch `Kowalski`)

This branch was `um-nvidia-testing`; it is now `Kowalski` (GitHub redirects the old name). What changed:

- **Shader compiles during play are fixed.** NVIDIA's driver gives each embedded (static) sampler of vkd3d-proton's
  descriptor heaps a place in a table of the device in the order pipelines first name it, and that place is part of
  the compiled code and of the key of its pipeline caches. vkd3d makes pipelines on several threads, so the order
  changed every run: about 800 pipelines with static samplers (0.1-8 s each) were compiled again at every start and
  their draws were skipped until they were ready. The layer (`nvidia/um-layer`) now keeps every embedded sampler it
  sees in `local/um-samplers.bin` and names them in that order on every device before vkd3d makes a pipeline.
  On our RTX 5070 (city save, 1080p): 45.4 -> 42.6 ms a frame, NVIDIA's compiler 34 % -> 11 % of the CPU, no draws
  waiting for a pipeline, the card 93 % busy (it was 68 %).
- **Mesh shaders:** output stores are made where their values are made (from victory-linux-nvidia; ~10 % less card
  time in our measurements).
- **Reverted from upstream on this branch:** `hw rt` and two residency follow-ups (they cost ~8.5 ms a frame on our
  NVIDIA card); the layer's paged memory is in but unused here.

**Updating:** `./setup.sh` (rebuilds the layer), `./run.sh shaders` (the mesh change translates shaders anew), then
`./run.sh warm` once (pipelines made before this fix were compiled with another sampler order and are not reused;
on our machine the full warm took ~40 minutes). Pipelines met for the first time still compile once, then come from
the cache.

## Update (2026-12-01): the slow mode is gone on our card

A translator fix (commit 2e7e77b, the same as victory-linux-nvidia 500b13a3d) frees ~2.5 GB of VRAM that NVIDIA's
driver kept for six city compute shaders. With it the card no longer fills up: 3 of 3 long city runs stayed in the
fast mode (46-50 ms), and against the copying build 47.3 vs 50.9 ms with ~3.8 GB less system RAM. Peak VRAM still
reached 11.6 GB in one run, so cards with less memory may still switch. **Updating:** run `./run.sh shaders` again
after pulling (the shaders are translated anew; the old translations are ignored). Reports on the fixed build are the
ones we need now. The notes below describe the build before the fix.

## What we knew before the fix (RTX 5070 12 GB, driver 620.73, resizable BAR on, 1080p, city save)

- The title's memory is shared with the card instead of copied: about **4 GB less system RAM** than the copying
  build (~20.5 GB in use against ~25 GB).
- Frame time is **bimodal**. A *fast mode* runs at **~50 ms a frame** (about as fast as the copying build). A *slow
  mode* runs at **~200-350 ms**, with the GPU "100 % busy" at low power and almost no traffic to its own memory
  (it is waiting on PCIe). Most runs start fast and switch to slow after seconds to minutes; some start slow.
- At the switch, ~0.75-1.3 GB of the game's memory leaves VRAM (nvidia-smi) while Vulkan's own counters do not
  change: the driver moves memory to system RAM by itself when the card is full, and it does not come back.
- Did **not** stop it: memory priority on the title's pools (1.0 or 0.0), a smaller VRAM share for the title
  (`VICTORY_UM_CARD_KEEP_MB`), hiding pageable device memory (`VICTORY_UM_NO_PAGEABLE=1`).
  `VKD3D_CONFIG=no_descriptor_heap,no_upload_hvv` made every run slow from the start.

## What to report

1. GPU, VRAM size, driver version, resizable BAR on/off, output resolution, console profile.
2. Whether you see the fast mode, and **how long it lasts** before the switch (the log's `um-frame:` lines, one a
   second, give fps and ms per frame).
3. `nvidia-smi --query-gpu=memory.used,memory.total --format=csv -l 2` running beside the game: the used VRAM just
   before and after the switch.
4. If you can, a run with `VICTORY_UM_LOG=1 VICTORY_UM_RESIDENCY_LOG=2000` (adds a line every 2 s: where the title's
   pages live and the driver's budget) and the log.

Cards with more VRAM (16 GB and up) are especially interesting: does the fast mode last there?

## Switches on this branch (all off unless set)

| Switch | What it does |
|---|---|
| `VICTORY_UM_RESIDENCY_LOG=<ms>` | Where the title's bound pages live, pool sizes and the driver's per-heap budget, every `<ms>` |
| `VICTORY_UM_NO_PAGEABLE=1` | Hides `VK_EXT_pageable_device_local_memory` from vkd3d-proton |
| `VICTORY_UM_POOL_PRIORITY=<0..1>` | Memory priority on the title's pools and their imports |
| `VICTORY_UM_STATIC_PROMOTE_MS` / `_MB` | A one-shot, deliberately stale VRAM copy of GPU-visible RAM pages: a measurement only, the picture goes wrong |

## Credits and license

The build and its unified-memory design are CrumblePaste's and lobomfz's (and VIctory's); see the upstream README.
GPL-3 (see `LICENSE`); the Vulkan layer in `nvidia/um-layer` is MIT.
