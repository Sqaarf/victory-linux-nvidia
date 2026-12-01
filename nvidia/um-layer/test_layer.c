/*
 * SPDX-License-Identifier: MIT
 *
 * Exercises the layer as crate::um and vkd3d-proton use it, natively:
 *   cc -I<vulkan headers> test_layer.c -lvulkan -o test_layer
 *   VK_LAYER_PATH=<dir of the manifest> VK_INSTANCE_LAYERS=VK_LAYER_VICTORY_unified_memory ./test_layer
 */
#define _GNU_SOURCE
#include <vulkan/vulkan.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define STYPE_ALIAS ((VkStructureType)1000999001)
#define SPACE_BIT 0x80000000u
#define HIDDEN 0x40000000u
#define REVEAL 0x20000000u

typedef struct {
   VkStructureType sType;
   const void *pNext;
   void *pAddress;
   VkDeviceSize size;
   uint32_t protection;
} Alias;

static int failures;
#define CHECK(what, cond)                                                                                             \
   do {                                                                                                               \
      int ok_ = (cond);                                                                                               \
      printf("%s %s\n", ok_ ? "ok  " : "FAIL", what);                                                                 \
      failures += !ok_;                                                                                               \
   } while (0)

static VkInstance
instance(const char *app, const char *engine)
{
   VkApplicationInfo ai = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, app, 0, engine, 0, VK_API_VERSION_1_3};
   VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &ai};
   VkInstance i;
   if (vkCreateInstance(&ii, 0, &i)) {
      puts("no instance");
      exit(1);
   }
   return i;
}

static VkPhysicalDevice
physical(VkInstance i)
{
   uint32_t n = 1;
   VkPhysicalDevice p;
   vkEnumeratePhysicalDevices(i, &n, &p);
   return p;
}

static uint32_t
type_with(VkPhysicalDevice p, VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties m;
   vkGetPhysicalDeviceMemoryProperties(p, &m);
   for (uint32_t t = 0; t < m.memoryTypeCount; t++)
      if (m.memoryTypes[t].propertyFlags == flags)
         return t;
   return UINT32_MAX;
}

static PFN_vkMapMemory2KHR map2;
static PFN_vkUnmapMemory2KHR unmap2;

static VkResult
alias(VkDevice d, VkDeviceMemory m, uint64_t offset, uint64_t size, void *at, uint32_t prot)
{
   Alias a = {STYPE_ALIAS, 0, at, 0, prot};
   VkMemoryMapInfoKHR info = {VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR, &a, 0, m, offset, size};
   void *out = NULL;
   VkResult r = map2(d, &info, &out);
   return r ? r : (out == at || (prot & (SPACE_BIT | REVEAL)) ? VK_SUCCESS : VK_ERROR_UNKNOWN);
}

static VkResult
hide(VkDevice d, VkDeviceMemory anchor, void *at, uint64_t size)
{
   Alias a = {STYPE_ALIAS, 0, at, size, 0};
   VkMemoryUnmapInfoKHR info = {VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR, &a, 0, anchor};
   return unmap2(d, &info);
}

/* crate::um's paged pools (`paged`, `place`, `usage`, `paged_gone`, `show_as` in um.rs). usage: [0] the card's
 * memory (budget), [1] of it in use, [2] bytes of paged pools on the card, [3] moves. */
#define PAGED_BIT 0x08000000u
#define PLACE_BIT 0x04000000u
#define ON_CARD_BIT 0x02000000u
#define USAGE_BIT 0x01000000u

static VkResult
paged(VkDevice d, VkDeviceMemory anchor, uint64_t bytes, bool card, void **out)
{
   Alias a = {STYPE_ALIAS, 0, NULL, 0, PAGED_BIT | (card ? ON_CARD_BIT : 0)};
   VkMemoryMapInfoKHR info = {VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR, &a, 0, anchor, 64 << 10, bytes};
   *out = NULL;
   return map2(d, &info, out);
}

static VkResult
place_pages(VkDevice d, VkDeviceMemory anchor, void *window, uint64_t offset, uint64_t len, bool card, bool later)
{
   Alias a = {STYPE_ALIAS, 0, NULL, (uint64_t)(uintptr_t)window,
              PLACE_BIT | (card ? ON_CARD_BIT : 0) | (later ? HIDDEN : 0)};
   VkMemoryMapInfoKHR info = {VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR, &a, 0, anchor, offset, len};
   void *out = NULL;
   return map2(d, &info, &out);
}

static VkResult
usage(VkDevice d, VkDeviceMemory anchor, uint64_t out[4])
{
   Alias a = {STYPE_ALIAS, 0, out, 0, USAGE_BIT};
   VkMemoryMapInfoKHR info = {VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR, &a, 0, anchor, 0, 0};
   void *o = NULL;
   return map2(d, &info, &o);
}

static VkResult
show_paged(VkDevice d, VkDeviceMemory anchor, void *window, uint64_t offset, uint64_t len, void *at, uint32_t prot)
{
   Alias a = {STYPE_ALIAS, 0, at, (uint64_t)(uintptr_t)window, prot};
   VkMemoryMapInfoKHR info = {VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR, &a, 0, anchor, offset, len};
   void *out = NULL;
   VkResult r = map2(d, &info, &out);
   return r ? r : (out == at ? VK_SUCCESS : VK_ERROR_UNKNOWN);
}

static VkResult
paged_gone(VkDevice d, VkDeviceMemory anchor, void *window)
{
   Alias a = {STYPE_ALIAS, 0, window, 0, PAGED_BIT};
   VkMemoryUnmapInfoKHR info = {VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR, &a, 0, anchor};
   return unmap2(d, &info);
}

/* Writes a counter into every word of the first 64 KiB, round after round, and keeps what it last wrote. */
struct writer {
   volatile uint32_t *at;
   volatile int stop;
   uint32_t rounds;
   uint32_t last[16384];
};
static void *
writer(void *arg)
{
   /* Each word written once, a few at a time with pauses, so the one pass spans the movers' moves: a write the
    * moves lose stays lost (rewriting the words round after round would hide it). */
   struct writer *w = arg;
   for (uint32_t i = 0; i < 16384 && !w->stop; i++) {
      const uint32_t v = 0xa5000000u ^ (i * 2654435761u);
      w->at[i] = v;
      w->last[i] = v;
      w->rounds = i + 1;
      if ((i & 15) == 15)
         usleep(300);
   }
   return NULL;
}

/* The card's device, as vkd3d-proton makes it. */
static VkDevice card;
static VkQueue queue;
static VkCommandPool pool;
static VkBuffer readback;
static volatile uint32_t *readback_cpu;

static void
gpu(void (*record)(VkCommandBuffer, void *), void *arg)
{
   VkCommandBufferAllocateInfo ca = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, pool, 0, 1};
   VkCommandBuffer cb;
   vkAllocateCommandBuffers(card, &ca, &cb);
   VkCommandBufferBeginInfo be = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   vkBeginCommandBuffer(cb, &be);
   record(cb, arg);
   VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, 0, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                          VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT};
   VkDependencyInfo dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, 0, 0, 1, &mb};
   vkCmdPipelineBarrier2(cb, &dep);
   vkEndCommandBuffer(cb);
   VkCommandBufferSubmitInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, 0, cb};
   VkSubmitInfo2 si = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, 0, 0, 0, 0, 1, &cbi};
   vkQueueSubmit2(queue, 1, &si, VK_NULL_HANDLE);
   vkQueueWaitIdle(queue);
   vkFreeCommandBuffers(card, pool, 1, &cb);
}

struct copy {
   VkBuffer from;
   uint64_t at;
};
static void
rec_copy(VkCommandBuffer cb, void *arg)
{
   struct copy *c = arg;
   VkBufferCopy r = {c->at, 0, 256};
   vkCmdCopyBuffer(cb, c->from, readback, 1, &r);
}
struct fill {
   VkBuffer to;
   uint64_t at;
   uint32_t value;
};
static void
rec_fill(VkCommandBuffer cb, void *arg)
{
   struct fill *f = arg;
   vkCmdFillBuffer(cb, f->to, f->at, 4, f->value);
}

static uint32_t
read_mirror(VkBuffer mirror, uint64_t at)
{
   struct copy c = {mirror, at};
   gpu(rec_copy, &c);
   return readback_cpu[0];
}

int
main(void)
{
   const int static_test = getenv("VICTORY_UM_TEST_STATIC") != NULL;
   /* VICTORY_UM_TEST_STATIC_MB=N: an N MiB RAM pool shown whole, so the snapshot really is N MiB. */
   const uint64_t static_mb =
      static_test && getenv("VICTORY_UM_TEST_STATIC_MB") ? strtoull(getenv("VICTORY_UM_TEST_STATIC_MB"), NULL, 0) : 0;
   if (static_test) {
      char cap[32];
      snprintf(cap, sizeof(cap), "%llu", (unsigned long long)(static_mb ? static_mb : 64));
      setenv("VICTORY_UM_STATIC_PROMOTE_MS", "10000", 1);
      setenv("VICTORY_UM_STATIC_PROMOTE_MB", cap, 1);
   }
   /* crate::um's own device */
   VkInstance ui = instance("victory", "victory");
   VkPhysicalDevice up = physical(ui);
   float one = 1;
   VkDeviceQueueCreateInfo uq = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, 0, 1, &one};
   const char *uext[] = {"VK_KHR_external_memory_fd"};
   VkDeviceCreateInfo udi = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, 0, 0, 1, &uq, 0, 0, 1, uext, 0};
   VkDevice ud;
   CHECK("victory's device", vkCreateDevice(up, &udi, 0, &ud) == VK_SUCCESS);
   map2 = (PFN_vkMapMemory2KHR)vkGetDeviceProcAddr(ud, "vkMapMemory2KHR");
   unmap2 = (PFN_vkUnmapMemory2KHR)vkGetDeviceProcAddr(ud, "vkUnmapMemory2KHR");
   if (!map2)
      map2 = (PFN_vkMapMemory2KHR)vkGetDeviceProcAddr(ud, "vkMapMemory2");
   if (!unmap2)
      unmap2 = (PFN_vkUnmapMemory2KHR)vkGetDeviceProcAddr(ud, "vkUnmapMemory2");
   const uint32_t ram = type_with(up, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
   const uint32_t vram = type_with(up, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

   VkExportMemoryAllocateInfo ex = {VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, 0,
                                    VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};
   VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &ex, 64 << 10, ram};
   VkDeviceMemory anchor, ram_pool, vram_pool = VK_NULL_HANDLE;
   CHECK("anchor", vkAllocateMemory(ud, &ai, 0, &anchor) == VK_SUCCESS);
   ai.allocationSize = 64 << 20;
   CHECK("RAM pool", vkAllocateMemory(ud, &ai, 0, &ram_pool) == VK_SUCCESS);
   uint32_t *ram_window;
   CHECK("RAM window", vkMapMemory(ud, ram_pool, 0, VK_WHOLE_SIZE, 0, (void **)&ram_window) == VK_SUCCESS);
   uint32_t *vram_window = NULL;
   if (vram != UINT32_MAX) {
      /* Large: NVIDIA's dma-buf mapping of card memory goes wrong past its first
       * contiguous run (~1.4 MiB into a 16 MiB allocation, driver 615, resizable BAR). */
      ai.allocationSize = 256 << 20;
      ai.memoryTypeIndex = vram;
      CHECK("VRAM pool", vkAllocateMemory(ud, &ai, 0, &vram_pool) == VK_SUCCESS);
      CHECK("VRAM window", vkMapMemory(ud, vram_pool, 0, VK_WHOLE_SIZE, 0, (void **)&vram_window) == VK_SUCCESS);
   }

   /* The title's address space: 8 GiB reserved, declared. */
   const uint64_t space_size = 8ull << 30;
   char *space = mmap((void *)0x200000000ull, space_size, PROT_NONE,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
   CHECK("space reserved", space != MAP_FAILED);
   CHECK("space declared", alias(ud, anchor, 0, space_size, space, SPACE_BIT) == VK_SUCCESS);

   /* Shown to the processor: the window and the title's address are one memory. */
   char *at1 = space + (16 << 20);
   CHECK("RAM pool shown at a title address", alias(ud, ram_pool, 1 << 20, 256 << 10, at1, 3) == VK_SUCCESS);
   ram_window[(1 << 20) / 4] = 0x11111111;
   CHECK("title address sees the window", ((volatile uint32_t *)at1)[0] == 0x11111111);
   ((volatile uint32_t *)at1)[1] = 0x22222222;
   CHECK("window sees the title address", ram_window[(1 << 20) / 4 + 1] == 0x22222222);
   char *at1b = space + (32 << 20);
   CHECK("same pages shown twice", alias(ud, ram_pool, 1 << 20, 64 << 10, at1b, 3) == VK_SUCCESS);
   CHECK("both places one memory", ((volatile uint32_t *)at1b)[0] == 0x11111111);

   /* Shown to the card only: the processor's page keeps what it had. */
   char *plain = mmap(NULL, 64 << 10, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
   plain[0] = 42;
   CHECK("card-only mapping", alias(ud, anchor, 0, 64 << 10, plain, 0) == VK_SUCCESS);
   CHECK("processor page untouched", plain[0] == 42);
   CHECK("hidden mapping", alias(ud, anchor, 0, 64 << 10, plain, HIDDEN) == VK_SUCCESS);
   CHECK("reveal", alias(ud, anchor, 0, 64 << 10, plain, REVEAL) == VK_SUCCESS);
   CHECK("hide", hide(ud, anchor, plain, 64 << 10) == VK_SUCCESS);

   /* vkd3d-proton's device */
   VkInstance ci = instance("victory.exe", "vkd3d");
   VkPhysicalDevice cp = physical(ci);
   VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
   f13.synchronization2 = 1;
   VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
   f12.timelineSemaphore = 1;
   f12.bufferDeviceAddress = 1;
   VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
   const char *cext[] = {"VK_EXT_external_memory_host"};
   VkDeviceCreateInfo cdi = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &uq, 0, 0, 1, cext, 0};
   CHECK("card device", vkCreateDevice(cp, &cdi, 0, &card) == VK_SUCCESS);
   vkGetDeviceQueue(card, 0, 0, &queue);
   VkCommandPoolCreateInfo pci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, 0, 0};
   vkCreateCommandPool(card, &pci, 0, &pool);
   {
      VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 0, 0, 4096, VK_BUFFER_USAGE_TRANSFER_DST_BIT};
      vkCreateBuffer(card, &bi, 0, &readback);
      VkMemoryAllocateInfo ri = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, 1 << 16, type_with(cp, 0xe)};
      VkDeviceMemory rm;
      vkAllocateMemory(card, &ri, 0, &rm);
      vkBindBufferMemory(card, readback, rm, 0);
      vkMapMemory(card, rm, 0, VK_WHOLE_SIZE, 0, (void **)&readback_cpu);
   }

   /* OpenExistingHeapFromAddress1 over the first 3.75 GiB of the space */
   PFN_vkGetMemoryHostPointerPropertiesEXT host_props =
      (PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(card, "vkGetMemoryHostPointerPropertiesEXT");
   VkMemoryHostPointerPropertiesEXT hp = {VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
   CHECK("host pointer properties in the space",
         host_props(card, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, space, &hp) == VK_SUCCESS &&
            hp.memoryTypeBits);
   const uint64_t chunk = 0xf0000000ull;
   VkExternalMemoryBufferCreateInfo ext = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, 0,
                                           VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT};
   VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &ext, 0, chunk,
                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT};
   VkBuffer mirror;
   CHECK("heap buffer", vkCreateBuffer(card, &bi, 0, &mirror) == VK_SUCCESS);
   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(card, mirror, &mr);
   CHECK("heap buffer takes host memory", (mr.memoryTypeBits & hp.memoryTypeBits) != 0);
   VkImportMemoryHostPointerInfoEXT imp = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, 0,
                                           VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, space};
   VkMemoryAllocateFlagsInfo flags = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, &imp,
                                      VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
   VkMemoryAllocateInfo mi = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags, chunk,
                              __builtin_ctz(mr.memoryTypeBits & hp.memoryTypeBits)};
   VkDeviceMemory mirror_memory;
   CHECK("title memory opened", vkAllocateMemory(card, &mi, 0, &mirror_memory) == VK_SUCCESS);
   CHECK("bound", vkBindBufferMemory(card, mirror, mirror_memory, 0) == VK_SUCCESS);
   VkBufferDeviceAddressInfo bda = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, 0, mirror};
   CHECK("device address", vkGetBufferDeviceAddress(card, &bda) != 0);

   CHECK("card reads what was shown before the window", read_mirror(mirror, 16 << 20) == 0x11111111);
   CHECK("and the same pages at their second place", read_mirror(mirror, 32 << 20) == 0x11111111);
   ram_window[(1 << 20) / 4] = 0x33333333;
   CHECK("card reads the processor's later write", read_mirror(mirror, 16 << 20) == 0x33333333);
   struct fill f = {mirror, (16 << 20) + 8, 0x44444444};
   gpu(rec_fill, &f);
   CHECK("processor reads the card's write", ((volatile uint32_t *)at1)[2] == 0x44444444);

   /* Shown after the window: the next submission sees it */
   char *at2 = space + (48 << 20);
   ram_window[(4 << 20) / 4] = 0x55555555;
   CHECK("shown later", alias(ud, ram_pool, 4 << 20, 1 << 20, at2, 3) == VK_SUCCESS);
   CHECK("card sees the later mapping", read_mirror(mirror, 48 << 20) == 0x55555555);

   /* Lazily: hidden from the card until revealed */
   char *at3 = space + (64 << 20);
   ram_window[(8 << 20) / 4] = 0x66666666;
   CHECK("hidden", alias(ud, ram_pool, 8 << 20, 64 << 10, at3, 3 | HIDDEN) == VK_SUCCESS);
   CHECK("card does not see the hidden mapping", read_mirror(mirror, 64 << 20) == 0);
   CHECK("reveal", alias(ud, anchor, 0, 64 << 10, at3, REVEAL) == VK_SUCCESS);
   CHECK("card sees it once revealed", read_mirror(mirror, 64 << 20) == 0x66666666);

   if (vram_pool) {
      char *at4 = space + (80 << 20);
      CHECK("VRAM pool shown", alias(ud, vram_pool, 2 << 20, 1 << 20, at4, 3) == VK_SUCCESS);
      ((volatile uint32_t *)at4)[0] = 0x77777777;
      CHECK("VRAM: window sees the title's write", vram_window[(2 << 20) / 4] == 0x77777777);
      CHECK("VRAM: card sees it", read_mirror(mirror, 80 << 20) == 0x77777777);

      /* Every page of 8 MiB far into the pool, shown at a title address. */
      for (uint64_t o = 0; o < (8 << 20); o += 4096)
         vram_window[((200ull << 20) + o) / 4] = 0x70000000u + (uint32_t)(o >> 12);
      char *at6 = space + (96 << 20);
      CHECK("VRAM far into the pool shown", alias(ud, vram_pool, 200ull << 20, 8 << 20, at6, 3) == VK_SUCCESS);
      int wrong = 0;
      for (uint64_t o = 0; o < (8 << 20); o += 4096)
         wrong += ((volatile uint32_t *)(at6 + o))[0] != 0x70000000u + (uint32_t)(o >> 12);
      CHECK("VRAM: every page far into the pool is the pool's", wrong == 0);
      CHECK("VRAM: card sees a page far into it", read_mirror(mirror, (96 << 20) + (5 << 20)) == 0x70000500u);

      /* Its place let go and another shown: the handle is reused, the old place gone. */
      CHECK("VRAM unmapped", hide(ud, anchor, at4, 1 << 20) == VK_SUCCESS);
      char *at7 = space + (112 << 20);
      CHECK("VRAM shown again elsewhere", alias(ud, vram_pool, 2 << 20, 1 << 20, at7, 3) == VK_SUCCESS);
      CHECK("VRAM: the new place is the pool's", ((volatile uint32_t *)at7)[0] == 0x77777777);
      CHECK("VRAM: the far place still is", ((volatile uint32_t *)(at6 + (3 << 20)))[0] == 0x70000300u);
   }

   /* A second, overlapping window, as at the next 2 GiB stride, made as Wine
    * passes it on: without the host-allocation structure. */
   VkBuffer mirror2;
   VkBufferCreateInfo as_wine = bi;
   as_wine.pNext = NULL;
   vkCreateBuffer(card, &as_wine, 0, &mirror2);
   VkDeviceMemory mirror2_memory;
   imp.pHostPointer = space + (2ull << 30);
   vkAllocateMemory(card, &mi, 0, &mirror2_memory);
   vkBindBufferMemory(card, mirror2, mirror2_memory, 0);
   char *at5 = space + (2ull << 30) + (4 << 20);
   ram_window[(12 << 20) / 4] = 0x88888888;
   alias(ud, ram_pool, 12 << 20, 64 << 10, at5, 3);
   CHECK("first window sees a mapping past 2 GiB", read_mirror(mirror, (2ull << 30) + (4 << 20)) == 0x88888888);
   CHECK("second window sees it at its own offset", read_mirror(mirror2, 4 << 20) == 0x88888888);

   /* The large snapshot's source: every 64 KiB page marked with its index, shown at +256 MiB. */
   VkDeviceMemory big_pool = VK_NULL_HANDLE;
   uint32_t *big_window = NULL;
   const uint64_t big_pages = static_mb << 4;
   char *const big_at = space + (256ull << 20);
   if (static_mb) {
      ai.allocationSize = static_mb << 20;
      ai.memoryTypeIndex = ram;
      CHECK("large RAM pool", vkAllocateMemory(ud, &ai, 0, &big_pool) == VK_SUCCESS);
      CHECK("large RAM window",
            vkMapMemory(ud, big_pool, 0, VK_WHOLE_SIZE, 0, (void **)&big_window) == VK_SUCCESS);
      for (uint64_t i = 0; i < big_pages; i++)
         big_window[i << 14] = 0xb0000000u | (uint32_t)i;
      CHECK("large RAM pool shown whole", alias(ud, big_pool, 0, static_mb << 20, big_at, 3) == VK_SUCCESS);
      CHECK("card sees the large pool's last page",
            read_mirror(mirror, (256ull << 20) + ((big_pages - 1) << 16)) == (0xb0000000u | (uint32_t)(big_pages - 1)));
   }

   /* VICTORY_UM_TEST_HOG_MB: card memory taken first, as a full card in the city leaves it. */
   VkDeviceMemory hogs[256];
   uint32_t hog_count = 0;
   const uint64_t hog_mb = static_mb && getenv("VICTORY_UM_TEST_HOG_MB") ? strtoull(getenv("VICTORY_UM_TEST_HOG_MB"), NULL, 0) : 0;
   if (hog_mb) {
      const uint32_t local = type_with(cp, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      VkMemoryAllocateInfo hi = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, 64ull << 20, local};
      while (hog_count < 256 && (uint64_t)hog_count * 64 < hog_mb &&
             vkAllocateMemory(card, &hi, 0, &hogs[hog_count]) == VK_SUCCESS)
         hog_count++;
      printf("card memory taken first: %u MiB\n", hog_count * 64);
   }

   /* Paged pools (crate::um's PAGED/PLACE/USAGE, residency): pages that move between RAM and the card with
    * their contents, where they are shown. VICTORY_UM_TEST_NO_PAGED=1 leaves this out. */
   if (!getenv("VICTORY_UM_TEST_NO_PAGED")) {
      const uint32_t MARK = 0x70616765u;
      void *pw = NULL;
      CHECK("paged: a pool of pages in RAM", paged(ud, anchor, 1 << 20, false, &pw) == VK_SUCCESS && pw);
      if (pw) {
         volatile uint32_t *w = pw;
         w[0] = MARK;
         w[(64 << 10) / 4] = MARK + 1;
         char *at8 = space + (128 << 20);
         CHECK("paged: shown at a title address", show_paged(ud, anchor, pw, 0, 256 << 10, at8, 3) == VK_SUCCESS);
         CHECK("paged: the title address sees its pages", ((volatile uint32_t *)at8)[0] == MARK);
         CHECK("paged: the card sees its pages", read_mirror(mirror, 128 << 20) == MARK);
         CHECK("paged: first page to the card", place_pages(ud, anchor, pw, 0, 64 << 10, true, false) == VK_SUCCESS);
         CHECK("paged: moved, the window keeps its contents", w[0] == MARK);
         CHECK("paged: moved, the title address keeps them", ((volatile uint32_t *)at8)[0] == MARK);
         CHECK("paged: moved, the card reads them", read_mirror(mirror, 128 << 20) == MARK);
         CHECK("paged: the page not moved is as it was", read_mirror(mirror, (128 << 20) + (64 << 10)) == MARK + 1);
         uint64_t use[4] = {0};
         CHECK("paged: usage answers, the page on the card counted",
               usage(ud, anchor, use) == VK_SUCCESS && use[0] > 0 && use[1] <= use[0] && use[2] >= (64 << 10));
         ((volatile uint32_t *)at8)[1] = 0x5a5a5a5a;
         CHECK("paged: a write after the move reaches the window", w[1] == 0x5a5a5a5a);
         CHECK("paged: and the card", read_mirror(mirror, 128 << 20) == MARK);
         struct fill pf = {mirror, (128 << 20) + 8, 0x1234abcd};
         gpu(rec_fill, &pf);
         CHECK("paged: the card's write reaches the processor", w[2] == 0x1234abcd);
         CHECK("paged: back to RAM, queued", place_pages(ud, anchor, pw, 0, 64 << 10, false, true) == VK_SUCCESS);
         CHECK("paged: queued moves done", place_pages(ud, anchor, NULL, 0, 0, false, false) == VK_SUCCESS);
         CHECK("paged: back in RAM, contents kept", w[0] == MARK && w[1] == 0x5a5a5a5a && w[2] == 0x1234abcd);
         CHECK("paged: the card reads them from RAM", read_mirror(mirror, (128 << 20) + 8) == 0x1234abcd);
         uint64_t after[4] = {0};
         CHECK("paged: usage drops", usage(ud, anchor, after) == VK_SUCCESS && after[2] + (64 << 10) <= use[2]);
         printf("     usage: card %llu MiB, in use %llu MiB, paged on the card %llu -> %llu KiB, moves %llu -> %llu\n",
                (unsigned long long)(use[0] >> 20), (unsigned long long)(use[1] >> 20), (unsigned long long)(use[2] >> 10),
                (unsigned long long)(after[2] >> 10), (unsigned long long)use[3], (unsigned long long)after[3]);
         /* Moves while the title writes: every write lands, in whichever place the page is. A writer thread
          * counts up words of the first page through the title address, a mover sends the page back and forth. */
         {
            struct writer w_arg = {(volatile uint32_t *)at8, 0, 0};
            pthread_t t;
            pthread_create(&t, NULL, writer, &w_arg);
            int moves_ok = 0;
            int m = 0;
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            while (w_arg.rounds < 16384 && m < 100000) {
               moves_ok += place_pages(ud, anchor, pw, 0, 64 << 10, m % 2 == 0, false) == VK_SUCCESS;
               m++;
            }
            clock_gettime(CLOCK_MONOTONIC, &t1);
            printf("     a page's move: %.2f ms on average\n",
                   ((t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6) / (m ? m : 1));
            pthread_join(t, NULL);
            int lost = 0;
            for (uint32_t i = 0; i < w_arg.rounds; i++)
               lost += ((volatile uint32_t *)at8)[i] != w_arg.last[i];
            printf("     moves under writes: %d of %d moves while %u words were written once each, %d words lost\n",
                   moves_ok, m, w_arg.rounds, lost);
            CHECK("paged: moves while the title writes, no write lost", moves_ok == m && m >= 10 && lost == 0);
            CHECK("paged: and the card reads the last writes",
                  read_mirror(mirror, 128 << 20) == ((volatile uint32_t *)at8)[0]);
         }
         /* A large pool asked for on the card, shown whole, as xmem's combined pools are in the city (per-page
          * handles ran the driver out of them there: one handle per run now). */
         {
            void *big = NULL;
            struct timespec b0, b1;
            clock_gettime(CLOCK_MONOTONIC, &b0);
            const VkResult made = paged(ud, anchor, 512ull << 20, true, &big);
            char *at9 = space + (1ull << 30);
            const VkResult shown = big ? show_paged(ud, anchor, big, 0, 512ull << 20, at9, 3) : VK_ERROR_UNKNOWN;
            clock_gettime(CLOCK_MONOTONIC, &b1);
            CHECK("paged: 512 MiB on the card, shown whole", made == VK_SUCCESS && shown == VK_SUCCESS);
            if (big && shown == VK_SUCCESS) {
               int wrong = 0;
               for (uint64_t pg = 0; pg < 8192; pg += 97) {
                  ((volatile uint32_t *)((char *)big + (pg << 16)))[0] = 0xc0de0000u + (uint32_t)pg;
                  wrong += ((volatile uint32_t *)(at9 + (pg << 16)))[0] != 0xc0de0000u + (uint32_t)pg;
               }
               uint64_t u[4] = {0};
               usage(ud, anchor, u);
               printf("     512 MiB pool on the card: made and shown in %.1f ms, %llu MiB paged on the card\n",
                      (b1.tv_sec - b0.tv_sec) * 1e3 + (b1.tv_nsec - b0.tv_nsec) / 1e6, (unsigned long long)(u[2] >> 20));
               CHECK("paged: its pages one memory at the window and the title address", wrong == 0);
               CHECK("paged: the card reads a page far into it",
                     read_mirror(mirror, (1ull << 30) + (970ull << 16)) == 0xc0de0000u + 970);
               CHECK("paged: one page of it down to RAM and back",
                     place_pages(ud, anchor, big, 970ull << 16, 64 << 10, false, false) == VK_SUCCESS &&
                        ((volatile uint32_t *)(at9 + (970ull << 16)))[0] == 0xc0de0000u + 970 &&
                        place_pages(ud, anchor, big, 970ull << 16, 64 << 10, true, false) == VK_SUCCESS &&
                        read_mirror(mirror, (1ull << 30) + (970ull << 16)) == 0xc0de0000u + 970);
               CHECK("paged: its title address let go", hide(ud, anchor, at9, 512ull << 20) == VK_SUCCESS);
            }
            if (big)
               CHECK("paged: the large pool gone", paged_gone(ud, anchor, big) == VK_SUCCESS);
         }
         CHECK("paged: the title address let go", hide(ud, anchor, at8, 256 << 10) == VK_SUCCESS);
         CHECK("paged: pool gone", paged_gone(ud, anchor, pw) == VK_SUCCESS);
      }
   }

   /* Unmapped: the processor loses it, the card keeps its old view (RADV's keep) */
   CHECK("unmap", hide(ud, anchor, at2, 1 << 20) == VK_SUCCESS);
   CHECK("card keeps the old view", read_mirror(mirror, 48 << 20) == 0x55555555);

   if (static_test) {
      sleep(11);
      ram_window[(1 << 20) / 4] = 0x99999999;
      CHECK("static snapshot copies the GPU-visible RAM page", read_mirror(mirror, 16 << 20) == 0x99999999);
      ram_window[(1 << 20) / 4] = 0xaaaaaaaa;
      CHECK("static snapshot is intentionally stale", read_mirror(mirror, 16 << 20) == 0x99999999);
   }
   if (static_mb) {
      /* Below the cap less the ~23 smaller pages selected first: promoted, then stale. */
      const uint64_t promoted_below = hog_mb ? (64ull << 4) - 64 : big_pages - 64, step = promoted_below / 256 ? promoted_below / 256 : 1;
      int copied_wrong = 0, stale_wrong = 0, sampled = 0;
      for (uint64_t i = 0; i < promoted_below; i += step) {
         const uint64_t at = (256ull << 20) + (i << 16);
         copied_wrong += read_mirror(mirror, at) != (0xb0000000u | (uint32_t)i);
         big_window[i << 14] = 0xc0000000u | (uint32_t)i;
         stale_wrong += read_mirror(mirror, at) != (0xb0000000u | (uint32_t)i);
         sampled++;
      }
      printf("large snapshot: %llu MiB, %d pages sampled, %d wrong copies, %d not stale\n",
             (unsigned long long)static_mb, sampled, copied_wrong, stale_wrong);
      CHECK("large snapshot: sampled pages copied to VRAM", copied_wrong == 0);
      CHECK("large snapshot: sampled pages intentionally stale", stale_wrong == 0);
      big_window[(big_pages - 1) << 14] = 0xd0000000u;
      CHECK("large snapshot: the last page, past the cap, stays live",
            read_mirror(mirror, (256ull << 20) + ((big_pages - 1) << 16)) == 0xd0000000u);
   }

   /* A pool goes: nothing the card sees refers to it any more */
   vkFreeMemory(ud, ram_pool, 0);
   CHECK("card no longer sees a freed pool",
         read_mirror(mirror, 16 << 20) == (static_test ? 0x99999999 : 0));
   if (vram_pool)
      vkFreeMemory(ud, vram_pool, 0);
   if (big_pool)
      vkFreeMemory(ud, big_pool, 0);
   for (uint32_t i = 0; i < hog_count; i++)
      vkFreeMemory(card, hogs[i], 0);

   vkDestroyBuffer(card, mirror, 0);
   vkFreeMemory(card, mirror_memory, 0);
   vkDestroyBuffer(card, mirror2, 0);
   vkFreeMemory(card, mirror2_memory, 0);
   vkDeviceWaitIdle(card);
   vkDestroyDevice(card, 0);
   vkDestroyDevice(ud, 0);
   printf("%d failures\n", failures);
   return failures != 0;
}
