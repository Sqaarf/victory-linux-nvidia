# VIctory xmem on NVIDIA

On AMD, xmem's unified memory is a patch to RADV (`patches/mesa.patch`): the
card driver shows its memory at the title's own addresses, to the processor
and to the card at once, through `VkMemoryAliasInfoRADV`. NVIDIA's driver
cannot be patched, so `um-layer/` is a Vulkan layer that gives `crate::um`
the same calls with what the driver already has. Nothing in Mesa is built.

## How the layer does it

| RADV patch | NVIDIA layer |
|---|---|
| A pool is a BO, exported as a dma-buf | A pool is a `VkDeviceMemory` of victory's own device, exported as a dma-buf |
| `mmap` of the dma-buf at the title's address | RAM pools: NVIDIA maps a dma-buf whole only (offset 0), so the buffer is mapped and the piece moved to the title's address with `mremap`. Card (VRAM) pools: a second handle on the memory (opaque fd), mapped by the driver over just that piece and the piece moved; the handle stays while the place does, and is reused after |
| A GPU VA arena kept equal to the title's space with `AMDGPU_VA_OP_REPLACE` | The buffer vkd3d-proton makes for `OpenExistingHeapFromAddress1` is made sparse; its 64 KiB pages are bound to the pools (imported into vkd3d's device from the same dma-buf) |
| Page tables written before each submission | Binds go out on a queue of the layer's own before vkd3d's next submission, which waits for them on a timeline semaphore |
| `keep`: unmaps leave the card's view as it was; `HIDDEN` maps are shown when revealed | The same |

What was measured on an RTX 4070, drivers 580 and 615 (`nvidia/um-layer/test_layer.c`
checks all of it):

- A dma-buf of any memory type maps more than once and stays one memory with
  the card's writes; a piece of a mapping moves elsewhere with `mremap`.
- RAM (`HOST_CACHED`) mapped this way is cached (18 GB/s reads, as `malloc`);
  the card's BAR is write-combined (8 GB/s writes), as on AMD.
- Sparse buffers report only device-local memory as bindable, but the driver
  binds RAM (allocated or host-imported) into them and the card reads and
  writes it. The layer relies on that.
- A bind costs ~25–40 µs; contiguous pages go in one bind.
- With resizable BAR on (615), a dma-buf mapping of card memory shows the wrong
  pages past the first physically contiguous run (from ~1.4 MiB into a 16 MiB
  allocation); `vkMapMemory`'s mapping is right, and a piece moved out of it stays
  right while that mapping stands (it is revoked at `vkUnmapMemory`). Hence the
  per-place handles. Making one costs ~2.7 ms; RAM is unaffected.
- The card's own view (sparse binds of dma-buf or opaque-fd imports) is right
  for both kinds of memory.
- NVIDIA's descriptor heaps hold 2^20 descriptors (`maxResourceHeapSize` 32 MiB
  of 32-byte descriptors): host view heaps get 1,041,451 views instead of 2^21,
  and `crate::records` sizes its views-by-record slots to what is left.
- Ubuntu 24.04's Vulkan loader (1.3.275) gives a layer no `vkMapMemory2`; the
  layer maps with `vkMapMemory` then (Wine called the missing pointer and
  crashed in `vkMapMemory`).

- Wine's winevulkan takes the host-allocation handle type off the buffer
  vkd3d-proton makes for `OpenExistingHeapFromAddress1`, so the layer makes
  every buffer of 1 GiB or more on that device sparse (the windows are 3.75 GiB);
  one bound to real memory is bound whole.

In the game (RTX 4070, driver 615, resizable BAR, ~2.5 minutes from start into
the first scenes, pipelines made at first use):

- 3,053 MB of title memory in the card's memory, 8,986 MB in RAM, 30 pools shown
  at ~50,000 places; 1,694 title buffers and windows read and written in place.
- Binds: 247,000 pages in 840 calls, 0.9 s in all, most of it the first flush
  (79,100 pages, 232 ms). 2,358 of 63,883 submissions (3.7 %) found binds not yet
  done and waited for them.
- No page split between two pools and none unaligned, at 65,000 places.
- Frame times were not measured: pipelines made at first use dominate them.

The card's view is kept in 64 KiB pages where RADV keeps 4 KiB ones: a page the
title fills from two pools at offsets that do not line up shows the larger
part (counted as `split`/`unaligned` in the layer's log line).

## What it needs

- The NVIDIA driver with `VK_EXT_descriptor_heap` (590 or later; 615 tested):
  without it vkd3d-proton gives view heaps of exactly 1,000,000.
- Resizable BAR on (BIOS: Above 4G Decoding and Re-Size BAR), for title memory
  in the card's own memory. Without it, title memory stays in RAM and the card
  reads it over PCIe.

## Shaders and pipelines

NVIDIA runs waves of 32 lanes. Of 25,761 console programs, 6 do not translate
for that (a lane mask exchanged, or a wave sum of 16-bit floats, where not every
lane runs) and are left; 60 of 2,743 known pipelines are refused by the host
(those, and programs that need waves of 64) and are kept with the bad ones so
that `play` does not stop on them. NVIDIA makes pipelines far more slowly than
RADV (median 0.4 s, p90 10 s): the first `play` that knows the title's ~60,000
pipelines prepares them for hours. `VICTORY_PREPARE=0` starts without preparing
(stalls at first use).

## Settings

They go after the mode (`./run.sh play VICTORY_UM_LOG=2`) or in `run.conf`:
`run.sh` clears `VICTORY_*` from the environment.

| Setting | Effect |
|---|---|
| `VICTORY_GPU=nvidia` | Force the NVIDIA path (picked from the PCI devices otherwise) |
| `VICTORY_UM_CARD_KEEP_MB=6144` | Card memory left to the host's own resources (default: half the card on NVIDIA, 12 GiB on AMD) |
| `VICTORY_UM_LOG=2` | The layer says more (`0` quiet, `1` a line every 10 s: binds, submissions that waited for them, the longest flush, split and unaligned pages, card memory handles) |
| `VICTORY_UM_LAYER_DISABLE=1` | Load without the layer |
| `VICTORY_PREPARE=0` | Start without preparing the known pipelines |

## Testing the layer alone

```sh
./setup.sh layer
cc -I deps/vkd3d/khronos/Vulkan-Headers/include nvidia/um-layer/test_layer.c -lvulkan -o /tmp/test_layer
VK_LAYER_PATH=deps/um-layer VK_INSTANCE_LAYERS=VK_LAYER_VICTORY_unified_memory /tmp/test_layer
```
