/*
 * SPDX-License-Identifier: MIT
 *
 * The layer under load: threads that show and hide title memory as the title
 * does, while another submits work that reads it through the window and checks
 * what it reads. Built and run as test_layer.c is.
 */
#define _GNU_SOURCE
#include <vulkan/vulkan.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#define STYPE_ALIAS ((VkStructureType)1000999001)
#define SPACE_BIT 0x80000000u

typedef struct {
   VkStructureType sType;
   const void *pNext;
   void *pAddress;
   VkDeviceSize size;
   uint32_t protection;
} Alias;

static VkDevice ud, card;
static VkDeviceMemory anchor, pool;
static uint32_t *window;
static char *space;
static PFN_vkMapMemory2KHR map2;
static PFN_vkUnmapMemory2KHR unmap2;
static atomic_int stop;
static atomic_long maps, failures;

#define POOL (64ull << 20)
#define SLOTS 256 /* 64 KiB places per thread */

static VkPhysicalDevice
first(VkInstance i)
{
   uint32_t n = 1;
   VkPhysicalDevice p;
   vkEnumeratePhysicalDevices(i, &n, &p);
   return p;
}

static VkInstance
instance(const char *app, const char *engine)
{
   VkApplicationInfo ai = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, app, 0, engine, 0, VK_API_VERSION_1_3};
   VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &ai};
   VkInstance i;
   vkCreateInstance(&ii, 0, &i);
   return i;
}

static int
alias(VkDeviceMemory m, uint64_t offset, uint64_t size, void *at, uint32_t prot)
{
   Alias a = {STYPE_ALIAS, 0, at, 0, prot};
   VkMemoryMapInfoKHR info = {VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR, &a, 0, m, offset, size};
   void *out;
   return map2(ud, &info, &out) == VK_SUCCESS;
}

static void
hide(void *at, uint64_t size)
{
   Alias a = {STYPE_ALIAS, 0, at, size, 0};
   VkMemoryUnmapInfoKHR info = {VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR, &a, 0, anchor};
   unmap2(ud, &info);
}

/* Each thread owns 256 places; it shows pool pages there, checks the
 * processor sees them, and hides them again. */
static void *
title(void *arg)
{
   const int t = (int)(intptr_t)arg;
   unsigned seed = t * 7919 + 1;
   char *base = space + (uint64_t)(t + 1) * SLOTS * (64 << 10);
   while (!atomic_load(&stop)) {
      const int slot = rand_r(&seed) % SLOTS;
      const uint64_t page = rand_r(&seed) % (POOL >> 16);
      char *at = base + (uint64_t)slot * (64 << 10);
      if (!alias(pool, page << 16, 64 << 10, at, 3)) {
         atomic_fetch_add(&failures, 1);
         continue;
      }
      if (((volatile uint32_t *)at)[0] != 0x40000000u + (uint32_t)page)
         atomic_fetch_add(&failures, 1);
      atomic_fetch_add(&maps, 1);
      if (rand_r(&seed) % 4 == 0)
         hide(at, 64 << 10);
   }
   return NULL;
}

int
main(int argc, char **argv)
{
   const int seconds = argc > 1 ? atoi(argv[1]) : 5;
   VkInstance ui = instance("victory", "victory");
   VkPhysicalDevice up = first(ui);
   float one = 1;
   VkDeviceQueueCreateInfo q = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, 0, 1, &one};
   VkDeviceCreateInfo udi = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, 0, 0, 1, &q};
   vkCreateDevice(up, &udi, 0, &ud);
   map2 = (PFN_vkMapMemory2KHR)vkGetDeviceProcAddr(ud, "vkMapMemory2KHR");
   unmap2 = (PFN_vkUnmapMemory2KHR)vkGetDeviceProcAddr(ud, "vkUnmapMemory2KHR");
   VkExportMemoryAllocateInfo ex = {VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, 0,
                                    VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};
   VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &ex, 64 << 10, 3};
   vkAllocateMemory(ud, &ai, 0, &anchor);
   ai.allocationSize = POOL;
   vkAllocateMemory(ud, &ai, 0, &pool);
   vkMapMemory(ud, pool, 0, VK_WHOLE_SIZE, 0, (void **)&window);
   for (uint64_t p = 0; p < (POOL >> 16); p++)
      window[(p << 16) / 4] = 0x40000000u + (uint32_t)p;
   space = mmap((void *)0x200000000ull, 4ull << 30, PROT_NONE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
   alias(anchor, 0, 4ull << 30, space, SPACE_BIT);

   VkInstance ci = instance("victory.exe", "vkd3d");
   VkPhysicalDevice cp = first(ci);
   VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
   f13.synchronization2 = 1;
   VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
   f12.timelineSemaphore = 1;
   VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
   const char *ext[] = {"VK_EXT_external_memory_host"};
   VkDeviceCreateInfo cdi = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &q, 0, 0, 1, ext};
   vkCreateDevice(cp, &cdi, 0, &card);
   VkQueue queue;
   vkGetDeviceQueue(card, 0, 0, &queue);
   VkCommandPoolCreateInfo pci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0,
                                  VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, 0};
   VkCommandPool cpool;
   vkCreateCommandPool(card, &pci, 0, &cpool);
   /* The window over the first 3.75 GiB, as Wine passes it on. */
   VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 0, 0, 0xf0000000ull,
                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
   VkBuffer mirror;
   vkCreateBuffer(card, &bi, 0, &mirror);
   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(card, mirror, &mr);
   VkImportMemoryHostPointerInfoEXT imp = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, 0,
                                           VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, space};
   VkMemoryAllocateInfo mi = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp, 0xf0000000ull, 3};
   VkDeviceMemory mm;
   vkAllocateMemory(card, &mi, 0, &mm);
   vkBindBufferMemory(card, mirror, mm, 0);
   VkBufferCreateInfo ri = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 0, 0, 4096, VK_BUFFER_USAGE_TRANSFER_DST_BIT};
   VkBuffer rb;
   vkCreateBuffer(card, &ri, 0, &rb);
   VkMemoryAllocateInfo ra = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, 1 << 16, 3};
   VkDeviceMemory rm;
   vkAllocateMemory(card, &ra, 0, &rm);
   vkBindBufferMemory(card, rb, rm, 0);
   volatile uint32_t *readback;
   vkMapMemory(card, rm, 0, VK_WHOLE_SIZE, 0, (void **)&readback);
   VkCommandBufferAllocateInfo ca = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, cpool, 0, 1};
   VkCommandBuffer cb;
   vkAllocateCommandBuffers(card, &ca, &cb);

   /* A place the card reads all along, never hidden: page 7 at the start. */
   alias(pool, 7 << 16, 64 << 10, space, 3);

   pthread_t threads[4];
   for (int t = 0; t < 4; t++)
      pthread_create(&threads[t], NULL, title, (void *)(intptr_t)t);
   long submits = 0, wrong = 0;
   const time_t end = time(NULL) + seconds;
   while (time(NULL) < end) {
      VkCommandBufferBeginInfo be = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
      vkBeginCommandBuffer(cb, &be);
      VkBufferCopy r = {0, 0, 16};
      vkCmdCopyBuffer(cb, mirror, rb, 1, &r);
      VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, 0, 0, 0);
      vkEndCommandBuffer(cb);
      VkCommandBufferSubmitInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, 0, cb};
      VkSubmitInfo2 si = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, 0, 0, 0, 0, 1, &cbi};
      if (vkQueueSubmit2(queue, 1, &si, VK_NULL_HANDLE) || vkQueueWaitIdle(queue)) {
         puts("FAIL submission");
         wrong++;
         break;
      }
      wrong += readback[0] != 0x40000007u;
      submits++;
   }
   atomic_store(&stop, 1);
   for (int t = 0; t < 4; t++)
      pthread_join(threads[t], NULL);
   printf("%ld maps, %ld submissions; %ld wrong reads by the card, %ld failed or wrong maps\n", atomic_load(&maps),
          submits, wrong, atomic_load(&failures));
   const int bad = wrong || atomic_load(&failures) || !submits;
   puts(bad ? "FAIL" : "ok");
   return bad;
}
