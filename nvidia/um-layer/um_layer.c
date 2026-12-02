/*
 * SPDX-License-Identifier: MIT
 *
 * Unified title memory on NVIDIA's own Vulkan driver.
 *
 * The AMD build patches RADV (patches/mesa.patch) so that the card driver
 * shows its memory at the title's own addresses, to the processor and to the
 * card at once, through VkMemoryAliasInfoRADV. NVIDIA's driver cannot be
 * patched, so this implicit layer, which sits between Wine's winevulkan and
 * the driver, gives the same ABI with what the driver already has:
 *
 *  - The processor's side: every allocation of victory's own device is
 *    exported as a dma-buf. NVIDIA maps a dma-buf whole only (offset 0), so a
 *    piece of it is placed at a title address by mapping the buffer and moving
 *    the piece there with mremap.
 *  - The card's side: a host-pointer import inside the title's address space
 *    (vkd3d-proton's OpenExistingHeapFromAddress1) gets no memory; the buffer
 *    vkd3d binds to it is made sparse instead, and its 64 KiB pages are bound
 *    to the pools' memory (imported into that device from the same dma-buf)
 *    wherever the title shows them. The binds of everything the title changed
 *    go out on a queue of the layer's own before vkd3d's next submission, which
 *    waits for them, as RADV writes its page tables before a submission.
 *
 * What the card sees is kept in 64 KiB pages (NVIDIA's sparse page) where RADV
 * keeps 4 KiB ones: a page the title fills from two places at offsets that do
 * not line up is shown from the larger one, and counted.
 */

#define _GNU_SOURCE
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define EXPORT __attribute__((visibility("default")))

/* The ABI of patches/mesa.patch (src/amd/vulkan/radv_um.h). */
#define STYPE_MEMORY_ALIAS_INFO ((VkStructureType)1000999001)
#define ALIAS_SPACE 0x80000000u
#define ALIAS_HIDDEN 0x40000000u
#define ALIAS_REVEAL 0x20000000u

typedef struct {
   VkStructureType sType;
   const void *pNext;
   void *pAddress;
   VkDeviceSize size;
   uint32_t protection;
} AliasInfo;

#define PAGE (64ull << 10)
#define SPARSE_AT_LEAST (1ull << 30)
#define SMALL 4096ull

/* ------------------------------------------------------------------------ */
/* Logging                                                                  */

static int log_level = -1;

static int
level(void)
{
   if (log_level < 0) {
      const char *e = getenv("VICTORY_UM_LOG");
      log_level = e ? atoi(e) : 1;
   }
   return log_level;
}

static void
say(int at, const char *fmt, ...)
{
   if (level() < at)
      return;
   va_list ap;
   va_start(ap, fmt);
   fprintf(stderr, "um-layer: ");
   vfprintf(stderr, fmt, ap);
   fputc('\n', stderr);
   va_end(ap);
}

static int64_t
now_ns(void)
{
   struct timespec t;
   clock_gettime(CLOCK_MONOTONIC, &t);
   return (int64_t)t.tv_sec * 1000000000ll + t.tv_nsec;
}

/* ------------------------------------------------------------------------ */
/* A map of 64-bit keys                                                     */

typedef struct {
   uint64_t *keys;
   void **values;
   size_t cap, len, dead;
} Map;

#define EMPTY 0
#define TOMB UINT64_MAX

static size_t
map_slot(uint64_t k, size_t cap)
{
   k ^= k >> 33;
   k *= 0xff51afd7ed558ccdull;
   k ^= k >> 33;
   return (size_t)k & (cap - 1);
}

static void map_put(Map *m, uint64_t k, void *v);

static void
map_grow(Map *m)
{
   Map old = *m;
   m->cap = old.cap ? old.cap * 2 : 64;
   while (old.len * 2 >= m->cap)
      m->cap *= 2;
   m->keys = calloc(m->cap, sizeof(*m->keys));
   m->values = calloc(m->cap, sizeof(*m->values));
   m->len = m->dead = 0;
   for (size_t i = 0; i < old.cap; i++)
      if (old.keys[i] != EMPTY && old.keys[i] != TOMB)
         map_put(m, old.keys[i], old.values[i]);
   free(old.keys);
   free(old.values);
}

static void
map_put(Map *m, uint64_t k, void *v)
{
   if ((m->len + m->dead + 1) * 2 > m->cap)
      map_grow(m);
   size_t i = map_slot(k, m->cap);
   size_t tomb = SIZE_MAX;
   while (m->keys[i] != EMPTY) {
      if (m->keys[i] == k) {
         m->values[i] = v;
         return;
      }
      if (m->keys[i] == TOMB && tomb == SIZE_MAX)
         tomb = i;
      i = (i + 1) & (m->cap - 1);
   }
   if (tomb != SIZE_MAX) {
      i = tomb;
      m->dead--;
   }
   m->keys[i] = k;
   m->values[i] = v;
   m->len++;
}

static void *
map_get(const Map *m, uint64_t k)
{
   if (!m->cap || k == EMPTY || k == TOMB)
      return NULL;
   size_t i = map_slot(k, m->cap);
   while (m->keys[i] != EMPTY) {
      if (m->keys[i] == k)
         return m->values[i];
      i = (i + 1) & (m->cap - 1);
   }
   return NULL;
}

static void *
map_take(Map *m, uint64_t k)
{
   if (!m->cap || k == EMPTY || k == TOMB)
      return NULL;
   size_t i = map_slot(k, m->cap);
   while (m->keys[i] != EMPTY) {
      if (m->keys[i] == k) {
         void *v = m->values[i];
         m->keys[i] = TOMB;
         m->values[i] = NULL;
         m->len--;
         m->dead++;
         return v;
      }
      i = (i + 1) & (m->cap - 1);
   }
   return NULL;
}

/* ------------------------------------------------------------------------ */
/* Instances and devices                                                    */

typedef struct Instance {
   VkInstance instance;
   PFN_vkGetInstanceProcAddr gipa;
   PFN_vkDestroyInstance DestroyInstance;
   PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties;
   PFN_vkGetPhysicalDeviceMemoryProperties2 GetPhysicalDeviceMemoryProperties2;
   PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties;
   PFN_vkGetPhysicalDeviceFeatures GetPhysicalDeviceFeatures;
   PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties;
   bool victory; /* victory's own instance (crate::um), not vkd3d-proton's */
} Instance;

typedef struct Queue {
   VkQueue queue;
   VkSemaphore done;  /* signalled by every submission of this queue */
   uint64_t value;    /* the last value a submission signals */
} Queue;

typedef struct Free {
   VkDeviceMemory memory;
   uint64_t *values; /* per queue, what must be reached first */
   uint32_t queues;
} Free;

typedef struct Range {
   uint64_t start, end;
} Range;

typedef struct Window {
   VkBuffer buffer;
   uint64_t start, size;
} Window;

typedef struct Device {
   VkDevice device;
   Instance *instance;
   VkPhysicalDevice physical;
   VkPhysicalDeviceMemoryProperties memory;
   bool um; /* victory's own device: its memory is title memory */
   bool priority; /* VK_EXT_memory_priority enabled with its feature */
   PFN_vkGetDeviceProcAddr gdpa;
   PFN_vkSetDeviceLoaderData set_loader_data;

#define F(name) PFN_vk##name name
   F(DestroyDevice);
   F(GetDeviceQueue);
   F(AllocateMemory);
   F(FreeMemory);
   F(MapMemory);
   F(UnmapMemory);
   F(MapMemory2);
   F(UnmapMemory2);
   F(GetMemoryFdKHR);
   F(GetMemoryFdPropertiesKHR);
   F(GetMemoryHostPointerPropertiesEXT);
   F(CreateBuffer);
   F(DestroyBuffer);
   F(GetBufferMemoryRequirements);
   F(GetBufferMemoryRequirements2);
   F(BindBufferMemory);
   F(BindBufferMemory2);
   F(QueueSubmit);
   F(QueueSubmit2);
   F(QueueBindSparse);
   F(QueueWaitIdle);
   F(CreateSemaphore);
   F(DestroySemaphore);
   F(GetSemaphoreCounterValue);
   F(WaitSemaphores);
   F(GetDeviceMemoryCommitment);
   F(CreateComputePipelines);
   F(CreateGraphicsPipelines);
   F(CreateShaderModule);
   F(DestroyShaderModule);
   F(DestroyPipeline);
#undef F
   bool heap;                 /* VK_EXT_descriptor_heap enabled: embedded samplers kept in order */
   VkPipeline *sampler_pipes; /* the empty pipelines that named them */
   uint32_t sampler_pipe_count;

   /* The card's side, on a device that opens title memory. */
   VkQueue bind_queue;
   uint32_t bind_family;
   VkSemaphore bound;   /* timeline: binds of the layer's queue */
   uint64_t bound_value;
   pthread_mutex_t bind_lock; /* the layer's queue */
   Queue *queues;
   uint32_t queue_count, queue_cap;
   Window *windows;
   uint32_t window_count, window_cap;
   Range *dirty;
   uint32_t dirty_count, dirty_cap;
   uint64_t *table; /* per 64 KiB page of the title's space: pool id << 32 | page + 1 */
   Free *frees;
   uint32_t free_count, free_cap;
   Map buffers; /* sparse buffers made of host-memory buffers: VkBuffer -> size + 1 */
} Device;

static pthread_mutex_t objects_lock = PTHREAD_MUTEX_INITIALIZER;
static Map instances; /* dispatch key -> Instance */
static Map devices;   /* dispatch key -> Device */

static void *
key(const void *dispatchable)
{
   return *(void **)dispatchable;
}

static Instance *
instance_of(const void *dispatchable)
{
   pthread_mutex_lock(&objects_lock);
   Instance *i = map_get(&instances, (uint64_t)(uintptr_t)key(dispatchable));
   pthread_mutex_unlock(&objects_lock);
   return i;
}

static Device *
device_of(const void *dispatchable)
{
   pthread_mutex_lock(&objects_lock);
   Device *d = map_get(&devices, (uint64_t)(uintptr_t)key(dispatchable));
   pthread_mutex_unlock(&objects_lock);
   return d;
}

/* ------------------------------------------------------------------------ */
/* Unified memory state                                                     */

typedef struct Import {
   Device *device;
   VkDeviceMemory memory;
} Import;

/* A second handle on a pool's card memory, mapped by the driver and its piece
 * moved to a title address. NVIDIA's dma-buf mapping of card memory (BAR, with
 * resizable BAR on, driver 615) shows the wrong pages past the first physically
 * contiguous run, while vkMapMemory's is right; a moved piece of a driver
 * mapping stays right only while that mapping stands, so every place card
 * memory is shown at holds a handle of its own until it goes. A handle is not
 * mapped a second time: the driver hands back the address of its first mapping
 * then, where the layer keeps only a reservation. */
typedef struct Slot {
   VkDeviceMemory memory;
   uint32_t refs;
} Slot;

typedef struct Pool {
   uint32_t id;
   Device *owner;
   VkDeviceMemory memory;
   uint64_t size;
   int fd;
   uint32_t type;
   bool card; /* device-local: shown to the processor through slots */
   uint32_t aliases;
   Import *imports;
   uint32_t import_count;
   Slot **slots; /* all live ones, to free them with the pool */
   uint32_t slot_count;
} Pool;

typedef struct Alias {
   uint64_t start, size, offset;
   Pool *pool;
   Slot *slot;
   bool cpu, card;
} Alias;

typedef struct Mirror {
   uint64_t magic;
   uint64_t start, size;
   Device *device;
} Mirror;
#define MIRROR_MAGIC 0x6d6972726f72756dull

static struct {
   pthread_mutex_t lock;
   uint64_t space_start, space_end;
   Alias *aliases; /* sorted by start, not overlapping */
   size_t alias_count, alias_cap;
   Map pools;   /* VkDeviceMemory of victory's device -> Pool */
   Map ids;     /* pool id -> Pool */
   Map mirrors; /* fake VkDeviceMemory -> Mirror */
   uint32_t next_id;
   Device *users[16]; /* devices with windows */
   uint32_t user_count;
   uint64_t counts[32];
   int64_t said;
   int64_t space_declared;
   uint64_t *static_pages; /* title page -> snapshot pool id << 32 | page + 1 */
   uint64_t static_delay_ns, static_cap;
   bool static_configured, static_enabled, static_attempted;
   uint64_t pool_bytes[2];  /* live title pools: [0] RAM, [1] card */
   float pool_priority;     /* VICTORY_UM_POOL_PRIORITY (0..1); < 0 unset */
   bool pool_priority_read;
   int64_t residency_every_ns, residency_said; /* VICTORY_UM_RESIDENCY_LOG=<ms>; 0 off, -1 unread */
   pthread_cond_t wake;  /* something for the card to be shown */
   bool pending, flusher;
} um = {.lock = PTHREAD_MUTEX_INITIALIZER, .next_id = 1, .wake = PTHREAD_COND_INITIALIZER, .residency_every_ns = -1};

enum {
   C_MAPS,
   C_UNMAPS,
   C_REVEALS,
   C_PLACE_FAILS,
   C_BINDS,
   C_BIND_CALLS,
   C_SPLIT,
   C_UNALIGNED,
   C_UNBINDS,
   C_FLUSH_NS,
   C_IMPORTS,
   C_FREES,
   C_SUBMITS,      /* submissions of a device that opens title memory */
   C_WAITED,       /* of them, ones that found the layer's binds not yet done */
   C_FLUSH_MAX_NS, /* the longest flush */
   C_SLOTS,        /* handles made for card memory shown to the processor */
   C_SLOT_NS,      /* time making them */
};

static void
stats(void)
{
   if (level() < 1)
      return;
   int64_t t = now_ns();
   if (t - um.said < 10000000000ll)
      return;
   um.said = t;
   say(1,
       "%llu maps, %llu unmaps, %llu reveals (%llu not placed); card: %llu pages bound in %llu calls (%.1f ms), "
       "%llu unbound, %llu shared pages split, %llu unaligned; %llu imports, %llu pools freed; %zu aliases; "
       "%llu of %llu submissions waited for binds not done, longest flush %.2f ms; "
       "%llu card memory handles (%.1f ms)",
       (unsigned long long)um.counts[C_MAPS], (unsigned long long)um.counts[C_UNMAPS],
       (unsigned long long)um.counts[C_REVEALS], (unsigned long long)um.counts[C_PLACE_FAILS],
       (unsigned long long)um.counts[C_BINDS], (unsigned long long)um.counts[C_BIND_CALLS],
       um.counts[C_FLUSH_NS] / 1e6, (unsigned long long)um.counts[C_UNBINDS],
       (unsigned long long)um.counts[C_SPLIT], (unsigned long long)um.counts[C_UNALIGNED],
       (unsigned long long)um.counts[C_IMPORTS], (unsigned long long)um.counts[C_FREES], um.alias_count,
       (unsigned long long)um.counts[C_WAITED], (unsigned long long)um.counts[C_SUBMITS],
       um.counts[C_FLUSH_MAX_NS] / 1e6, (unsigned long long)um.counts[C_SLOTS], um.counts[C_SLOT_NS] / 1e6);
}

/* First alias whose end is past `start`. */
static size_t
alias_first(uint64_t start)
{
   size_t lo = 0, hi = um.alias_count;
   while (lo < hi) {
      size_t mid = (lo + hi) / 2;
      if (um.aliases[mid].start + um.aliases[mid].size <= start)
         lo = mid + 1;
      else
         hi = mid;
   }
   return lo;
}

static void
alias_insert_at(size_t i, Alias a)
{
   if (um.alias_count == um.alias_cap) {
      um.alias_cap = um.alias_cap ? um.alias_cap * 2 : 1024;
      um.aliases = realloc(um.aliases, um.alias_cap * sizeof(*um.aliases));
   }
   memmove(&um.aliases[i + 1], &um.aliases[i], (um.alias_count - i) * sizeof(*um.aliases));
   um.aliases[i] = a;
   um.alias_count++;
   a.pool->aliases++;
   if (a.slot)
      a.slot->refs++;
}

/* Handles let go under um.lock, freed after it is let go (graves_free): freeing an imported handle takes the
 * driver ~2.5 ms, and every alias call and page move waited on it. */
static struct Grave {
   Device *device;
   VkDeviceMemory memory;
} *graves;
static uint32_t grave_count, grave_cap;

static void
slot_release(Pool *pool, Slot *slot)
{
   if (!slot || --slot->refs)
      return;
   for (uint32_t i = 0; i < pool->slot_count; i++)
      if (pool->slots[i] == slot) {
         pool->slots[i] = pool->slots[--pool->slot_count];
         break;
      }
   /* The driver unmaps the reservation left where it mapped the handle, when it is freed. */
   if (grave_count == grave_cap) {
      grave_cap = grave_cap ? grave_cap * 2 : 64;
      graves = realloc(graves, grave_cap * sizeof(*graves));
   }
   graves[grave_count++] = (struct Grave){pool->owner, slot->memory};
   free(slot);
}

/* Frees the handles slot_release let go; without um.lock held. */
static void
graves_free(void)
{
   pthread_mutex_lock(&um.lock);
   struct Grave *list = graves;
   const uint32_t n = grave_count;
   graves = NULL;
   grave_count = grave_cap = 0;
   pthread_mutex_unlock(&um.lock);
   for (uint32_t i = 0; i < n; i++)
      list[i].device->FreeMemory(list[i].device->device, list[i].memory, NULL);
   free(list);
}

static void
alias_remove_at(size_t i)
{
   um.aliases[i].pool->aliases--;
   slot_release(um.aliases[i].pool, um.aliases[i].slot);
   memmove(&um.aliases[i], &um.aliases[i + 1], (um.alias_count - i - 1) * sizeof(*um.aliases));
   um.alias_count--;
}

/* Takes [start, end) out of the aliases; with `reserve`, what the processor
 * saw there becomes an inaccessible reservation again. */
static void
alias_drop(uint64_t start, uint64_t end, bool reserve)
{
   size_t i = alias_first(start);
   while (i < um.alias_count && um.aliases[i].start < end) {
      Alias *a = &um.aliases[i];
      const uint64_t a_end = a->start + a->size;
      const uint64_t from = a->start > start ? a->start : start;
      const uint64_t to = a_end < end ? a_end : end;
      if (reserve && a->cpu)
         mmap((void *)(uintptr_t)from, to - from, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE,
              -1, 0);
      if (a->start < start && a_end > end) {
         Alias tail = *a;
         tail.start = end;
         tail.size = a_end - end;
         tail.offset = a->offset + (end - a->start);
         a->size = start - a->start;
         alias_insert_at(i + 1, tail);
         return;
      }
      if (a->start < start) {
         a->size = start - a->start;
         i++;
      } else if (a_end > end) {
         a->offset += end - a->start;
         a->size = a_end - end;
         a->start = end;
         i++;
      } else {
         alias_remove_at(i);
      }
   }
}

static void
dirty(uint64_t start, uint64_t end)
{
   for (uint32_t u = 0; u < um.user_count; u++) {
      Device *d = um.users[u];
      if (d->dirty_count) {
         Range *last = &d->dirty[d->dirty_count - 1];
         if (start <= last->end && end >= last->start) {
            last->start = start < last->start ? start : last->start;
            last->end = end > last->end ? end : last->end;
            continue;
         }
      }
      if (d->dirty_count == d->dirty_cap) {
         d->dirty_cap = d->dirty_cap ? d->dirty_cap * 2 : 256;
         d->dirty = realloc(d->dirty, d->dirty_cap * sizeof(*d->dirty));
      }
      d->dirty[d->dirty_count++] = (Range){start, end};
   }
   if (um.flusher && !um.pending) {
      um.pending = true;
      pthread_cond_signal(&um.wake);
   }
}

static Slot *
slot_take(Pool *pool)
{
   Device *d = pool->owner;
   const int64_t t0 = now_ns();
   VkMemoryGetFdInfoKHR get = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
      .memory = pool->memory,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
   };
   int fd = -1;
   if (d->GetMemoryFdKHR(d->device, &get, &fd))
      return NULL;
   VkImportMemoryFdInfoKHR import = {
      .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
      .fd = fd,
   };
   VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &import,
      .allocationSize = pool->size,
      .memoryTypeIndex = pool->type,
   };
   VkDeviceMemory memory;
   if (d->AllocateMemory(d->device, &info, NULL, &memory)) {
      close(fd);
      return NULL;
   }
   Slot *slot = calloc(1, sizeof(*slot));
   slot->memory = memory;
   pool->slots = realloc(pool->slots, (pool->slot_count + 1) * sizeof(*pool->slots));
   pool->slots[pool->slot_count++] = slot;
   um.counts[C_SLOTS]++;
   um.counts[C_SLOT_NS] += now_ns() - t0;
   return slot;
}

/* Card memory: a driver mapping of a handle of its own, the piece moved. */
static Slot *
place_card(Pool *pool, uint64_t offset, uint64_t size, uint64_t at)
{
   Device *d = pool->owner;
   Slot *slot = slot_take(pool);
   if (!slot) {
      say(1, "pool %u: no second handle on its card memory", pool->id);
      return NULL;
   }
   void *mapped = NULL;
   if (d->MapMemory(d->device, slot->memory, offset, size, 0, &mapped) || !mapped ||
       ((uintptr_t)mapped & (SMALL - 1))) {
      slot->refs = 1;
      slot_release(pool, slot);
      return NULL;
   }
   if (mremap(mapped, size, size, MREMAP_MAYMOVE | MREMAP_FIXED, (void *)(uintptr_t)at) == MAP_FAILED) {
      say(1, "a piece of card memory not moved to %#llx (%s)", (unsigned long long)at, strerror(errno));
      slot->refs = 1;
      slot_release(pool, slot);
      return NULL;
   }
   /* Keeps the driver's address taken until it unmaps it itself. */
   mmap(mapped, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
   return slot;
}

/* The processor sees `size` bytes of `pool` from `offset` at `at`. */
static bool
place(Pool *pool, uint64_t offset, uint64_t size, uint64_t at, int prot)
{
   void *whole = mmap(NULL, offset + size, prot, MAP_SHARED, pool->fd, 0);
   if (whole == MAP_FAILED) {
      say(1, "the pool's memory not mapped (%s)", strerror(errno));
      return false;
   }
   void *moved = mremap((char *)whole + offset, size, size, MREMAP_MAYMOVE | MREMAP_FIXED, (void *)(uintptr_t)at);
   if (offset)
      munmap(whole, offset);
   if (moved == MAP_FAILED) {
      say(1, "a piece of the pool not moved to %#llx (%s)", (unsigned long long)at, strerror(errno));
      munmap((char *)whole + offset, size);
      return false;
   }
   return true;
}

static VkResult
alias_map(Device *d, Pool *pool, uint64_t offset, uint64_t size, uint64_t at, uint32_t prot)
{
   if (!size || ((offset | size | at) & (SMALL - 1)) || offset + size > pool->size)
      return VK_ERROR_MEMORY_MAP_FAILED;
   const int cpu = prot & (PROT_READ | PROT_WRITE);
   Slot *slot = NULL;
   if (cpu && pool->card) {
      if (!(slot = place_card(pool, offset, size, at))) {
         um.counts[C_PLACE_FAILS]++;
         return VK_ERROR_MEMORY_MAP_FAILED;
      }
   } else if (cpu && !place(pool, offset, size, at, cpu)) {
      um.counts[C_PLACE_FAILS]++;
      return VK_ERROR_MEMORY_MAP_FAILED;
   }
   if (slot)
      slot->refs++; /* held across the drop below, which may free the slot's old place */
   alias_drop(at, at + size, false);
   Alias a = {
      .start = at,
      .size = size,
      .offset = offset,
      .pool = pool,
      .slot = slot,
      .cpu = cpu != 0,
      .card = !(prot & ALIAS_HIDDEN),
   };
   alias_insert_at(alias_first(at), a);
   if (slot)
      slot->refs--;
   if (a.card)
      dirty(at, at + size);
   um.counts[C_MAPS]++;
   (void)d;
   return VK_SUCCESS;
}

static VkResult
alias_reveal(uint64_t at, uint64_t size)
{
   if (!size || ((at | size) & (SMALL - 1)))
      return VK_ERROR_MEMORY_MAP_FAILED;
   const uint64_t end = at + size;
   for (size_t i = alias_first(at); i < um.alias_count && um.aliases[i].start < end; i++) {
      Alias *a = &um.aliases[i];
      if (a->card)
         continue;
      a->card = true;
      dirty(a->start, a->start + a->size);
      um.counts[C_REVEALS]++;
   }
   return VK_SUCCESS;
}

static VkResult
alias_unmap(uint64_t at, uint64_t size)
{
   if (!size || ((at | size) & (SMALL - 1)))
      return VK_ERROR_MEMORY_MAP_FAILED;
   /* As RADV keeps them: what the card was shown stays until something else is. */
   alias_drop(at, at + size, true);
   um.counts[C_UNMAPS]++;
   return VK_SUCCESS;
}

/* ------------------------------------------------------------------------ */
/* The card's side                                                          */

static void *flusher(void *);

static void
user_add(Device *d)
{
   for (uint32_t u = 0; u < um.user_count; u++)
      if (um.users[u] == d)
         return;
   if (um.user_count < 16)
      um.users[um.user_count++] = d;
   /* VICTORY_UM_FLUSH_THREAD=1: binds go out from a thread of the layer's as the
    * title maps, so that a submission rarely has them to make or to wait for.
    * Off: under stress_layer.c (four threads mapping ~50,000 times a second) it
    * stalls; the game maps ~650 times a second. */
   const char *e = getenv("VICTORY_UM_FLUSH_THREAD");
   if (!um.flusher && e && !strcmp(e, "1")) {
      pthread_t t;
      if (!pthread_create(&t, NULL, flusher, NULL)) {
         pthread_detach(t);
         um.flusher = true;
      }
   }
}

static void
user_remove(Device *d)
{
   for (uint32_t u = 0; u < um.user_count; u++)
      if (um.users[u] == d) {
         um.users[u] = um.users[--um.user_count];
         return;
      }
}

static const void *find(const void *chain, VkStructureType type);

/* VICTORY_UM_POOL_PRIORITY: the memory priority given to title pools and their imports; < 0 when unset. */
static float
pool_priority(void)
{
   if (!um.pool_priority_read) {
      um.pool_priority_read = true;
      const char *v = getenv("VICTORY_UM_POOL_PRIORITY");
      um.pool_priority = v ? strtof(v, NULL) : -1.0f;
      if (v && (um.pool_priority < 0.0f || um.pool_priority > 1.0f))
         um.pool_priority = -1.0f;
   }
   return um.pool_priority;
}

static VkDeviceMemory
import_into(Device *d, Pool *pool)
{
   for (uint32_t i = 0; i < pool->import_count; i++)
      if (pool->imports[i].device == d)
         return pool->imports[i].memory;
   int fd = dup(pool->fd);
   if (fd < 0)
      return VK_NULL_HANDLE;
   VkMemoryFdPropertiesKHR props = {.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
   if (d->GetMemoryFdPropertiesKHR(d->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &props) ||
       !props.memoryTypeBits) {
      close(fd);
      say(1, "pool %u: the card's device does not take its memory", pool->id);
      return VK_NULL_HANDLE;
   }
   /* The same kind of memory as the pool's, if this device has it. */
   const VkMemoryPropertyFlags want = pool->owner->memory.memoryTypes[pool->type].propertyFlags;
   uint32_t type = __builtin_ctz(props.memoryTypeBits);
   for (uint32_t t = 0; t < d->memory.memoryTypeCount; t++)
      if ((props.memoryTypeBits & (1u << t)) && d->memory.memoryTypes[t].propertyFlags == want) {
         type = t;
         break;
      }
   VkImportMemoryFdInfoKHR import = {
      .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      .fd = fd,
   };
   VkMemoryPriorityAllocateInfoEXT import_priority = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT,
      .pNext = &import,
      .priority = pool_priority(),
   };
   VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = d->priority && import_priority.priority >= 0.0f ? (const void *)&import_priority : (const void *)&import,
      .allocationSize = pool->size,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory memory = VK_NULL_HANDLE;
   VkResult r = d->AllocateMemory(d->device, &info, NULL, &memory);
   if (r) {
      close(fd);
      say(1, "pool %u: not imported into the card's device (%d)", pool->id, r);
      return VK_NULL_HANDLE;
   }
   pool->imports = realloc(pool->imports, (pool->import_count + 1) * sizeof(*pool->imports));
   pool->imports[pool->import_count++] = (Import){d, memory};
   um.counts[C_IMPORTS]++;
   return memory;
}

static uint64_t
page_entry(Pool *pool, uint64_t pool_page)
{
   return (uint64_t)pool->id << 32 | (pool_page + 1);
}

/* What the card should see at the 64 KiB page at `at`: 0 to leave it as it is. */
static uint64_t
page_wanted(uint64_t at)
{
   if (um.static_pages && at >= um.space_start && at + PAGE <= um.space_end) {
      const uint64_t snapshot = um.static_pages[(at - um.space_start) / PAGE];
      if (snapshot)
         return snapshot;
   }
   const uint64_t end = at + PAGE;
   Alias *best = NULL;
   uint64_t best_bytes = 0;
   int64_t best_base = 0;
   bool split = false;
   for (size_t i = alias_first(at); i < um.alias_count && um.aliases[i].start < end; i++) {
      Alias *a = &um.aliases[i];
      if (!a->card)
         continue;
      const uint64_t from = a->start > at ? a->start : at;
      const uint64_t to = a->start + a->size < end ? a->start + a->size : end;
      const int64_t base = (int64_t)a->offset - (int64_t)(a->start - at);
      if (best && (best->pool != a->pool || best_base != base))
         split = true;
      if (to - from > best_bytes) {
         best = a;
         best_bytes = to - from;
         best_base = base;
      }
   }
   if (!best)
      return 0;
   if (split)
      um.counts[C_SPLIT]++;
   if (best_base < 0 || (best_base & (PAGE - 1)) || (uint64_t)best_base + PAGE > best->pool->size) {
      um.counts[C_UNALIGNED]++;
      return 0;
   }
   return page_entry(best->pool, (uint64_t)best_base / PAGE);
}

typedef struct Bind {
   uint64_t at, size; /* title addresses */
   VkDeviceMemory memory;
   uint64_t offset;
} Bind;

typedef struct Binds {
   Bind *v;
   size_t count, cap;
} Binds;

static void
binds_add(Binds *b, uint64_t at, VkDeviceMemory memory, uint64_t offset)
{
   if (b->count) {
      Bind *last = &b->v[b->count - 1];
      if (last->at + last->size == at && last->memory == memory &&
          (memory == VK_NULL_HANDLE || last->offset + last->size == offset)) {
         last->size += PAGE;
         return;
      }
   }
   if (b->count == b->cap) {
      b->cap = b->cap ? b->cap * 2 : 256;
      b->v = realloc(b->v, b->cap * sizeof(*b->v));
   }
   b->v[b->count++] = (Bind){at, PAGE, memory, offset};
}

static int
range_order(const void *a, const void *b)
{
   const Range *x = a, *y = b;
   return x->start < y->start ? -1 : x->start > y->start;
}

static void
frees_collect(Device *d)
{
   uint32_t kept = 0;
   for (uint32_t i = 0; i < d->free_count; i++) {
      Free *f = &d->frees[i];
      bool done = true;
      for (uint32_t q = 0; q < f->queues && q < d->queue_count && done; q++) {
         uint64_t value = 0;
         d->GetSemaphoreCounterValue(d->device, d->queues[q].done, &value);
         done = value >= f->values[q];
      }
      if (done) {
         d->FreeMemory(d->device, f->memory, NULL);
         free(f->values);
      } else {
         d->frees[kept++] = *f;
      }
   }
   d->free_count = kept;
}

static void
send_binds_to(Device *d, const Window *windows, uint32_t window_count, Binds *b)
{
   if (!b->count || !window_count)
      return;
   VkSparseBufferMemoryBindInfo *infos = calloc(window_count, sizeof(*infos));
   VkSparseMemoryBind *all = calloc(b->count * window_count, sizeof(*all));
   uint32_t info_count = 0;
   size_t n = 0;
   for (uint32_t w = 0; w < window_count; w++) {
      const Window *win = &windows[w];
      VkSparseMemoryBind *first = &all[n];
      uint32_t count = 0;
      for (size_t i = 0; i < b->count; i++) {
         const Bind *bind = &b->v[i];
         const uint64_t from = bind->at > win->start ? bind->at : win->start;
         const uint64_t to =
            bind->at + bind->size < win->start + win->size ? bind->at + bind->size : win->start + win->size;
         if (from >= to)
            continue;
         all[n++] = (VkSparseMemoryBind){
            .resourceOffset = from - win->start,
            .size = to - from,
            .memory = bind->memory,
            .memoryOffset = bind->memory ? bind->offset + (from - bind->at) : 0,
         };
         count++;
      }
      if (count)
         infos[info_count++] = (VkSparseBufferMemoryBindInfo){win->buffer, count, first};
   }
   if (info_count) {
      /* The binds leave in the order they were worked out (the queue's lock is
       * taken before um.lock is let go), and nothing waits on um.lock while the
       * driver takes them. */
      pthread_mutex_lock(&d->bind_lock);
      pthread_mutex_unlock(&um.lock);
      const uint64_t value = d->bound_value + 1;
      VkTimelineSemaphoreSubmitInfo timeline = {
         .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
         .signalSemaphoreValueCount = 1,
         .pSignalSemaphoreValues = &value,
      };
      VkBindSparseInfo info = {
         .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
         .pNext = &timeline,
         .bufferBindCount = info_count,
         .pBufferBinds = infos,
         .signalSemaphoreCount = 1,
         .pSignalSemaphores = &d->bound,
      };
      VkResult r = d->QueueBindSparse(d->bind_queue, 1, &info, VK_NULL_HANDLE);
      if (!r)
         d->bound_value = value;
      pthread_mutex_unlock(&d->bind_lock);
      pthread_mutex_lock(&um.lock);
      if (r)
         say(0, "the card's view of title memory not changed (%d)", r);
      um.counts[C_BIND_CALLS]++;
   }
   free(all);
   free(infos);
}

/* Under um.lock, which it lets go while the driver takes the binds. */
static void
send_binds(Device *d, Binds *b)
{
   send_binds_to(d, d->windows, d->window_count, b);
}

/* The last bind value sent, once any send under way has gone. */
static uint64_t
bound_now(Device *d)
{
   pthread_mutex_lock(&d->bind_lock);
   const uint64_t v = d->bound_value;
   pthread_mutex_unlock(&d->bind_lock);
   return v;
}

/* A one-shot locality ceiling: later CPU writes deliberately do not update these snapshots. */
static void
static_promote(Device *d)
{
   if (!um.static_configured) {
      um.static_configured = true;
      const char *ms = getenv("VICTORY_UM_STATIC_PROMOTE_MS");
      const char *mb = getenv("VICTORY_UM_STATIC_PROMOTE_MB");
      um.static_enabled = ms != NULL;
      if (um.static_enabled) {
         um.static_delay_ns = strtoull(ms, NULL, 0) * 1000000ull;
         um.static_cap = (mb ? strtoull(mb, NULL, 0) : 512) << 20;
      }
   }
   if (!um.static_enabled || um.static_attempted || !d->table || !um.space_declared ||
       now_ns() - um.space_declared < (int64_t)um.static_delay_ns)
      return;
   um.static_attempted = true;
   const int64_t t0 = now_ns();
   const uint64_t pages = (um.space_end - um.space_start) / PAGE;
   const uint64_t limit = um.static_cap / PAGE;
   uint64_t eligible = 0, selected = 0;
   uint64_t *title_pages = calloc(limit ? limit : 1, sizeof(*title_pages));
   uint64_t *sources = calloc(limit ? limit : 1, sizeof(*sources));
   Device *owner = NULL;
   for (uint64_t p = 0; p < pages; p++) {
      const uint64_t source = d->table[p];
      Pool *pool = source ? map_get(&um.ids, source >> 32) : NULL;
      if (!pool || pool->card)
         continue;
      eligible++;
      if (selected < limit) {
         title_pages[selected] = p;
         sources[selected] = source;
         selected++;
         owner = pool->owner;
      }
   }
   say(1, "static VRAM snapshot census: eligible %llu MiB (%llu pages), selected %llu MiB, skipped %llu MiB",
       (unsigned long long)(eligible * PAGE >> 20), (unsigned long long)eligible,
       (unsigned long long)(selected * PAGE >> 20), (unsigned long long)((eligible - selected) * PAGE >> 20));
   if (!selected || !owner) {
      say(1, "static VRAM snapshot result: no RAM pages promoted");
      free(title_pages);
      free(sources);
      return;
   }
   um.static_pages = mmap(NULL, pages * sizeof(*um.static_pages), PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
   if (um.static_pages == MAP_FAILED) {
      um.static_pages = NULL;
      say(1, "static VRAM snapshot result: title-page table allocation failed");
      free(title_pages);
      free(sources);
      return;
   }
   const VkMemoryPropertyFlags want =
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t type = UINT32_MAX;
   for (uint32_t t = 0; t < owner->memory.memoryTypeCount; t++)
      if (owner->memory.memoryTypes[t].propertyFlags == want) {
         type = t;
         break;
      }
   if (type == UINT32_MAX) {
      say(1, "static VRAM snapshot result: no exportable VRAM memory type candidate");
      free(title_pages);
      free(sources);
      return;
   }
   VkExportMemoryAllocateInfo export = {
      .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
      .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT | VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
   };
   VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &export,
      .allocationSize = selected * PAGE,
      .memoryTypeIndex = type,
   };
   Pool *snapshot = calloc(1, sizeof(*snapshot));
   snapshot->owner = owner;
   snapshot->type = type;
   snapshot->card = true;
   /* A full card refuses the cap: halve it down to 64 MiB, the first `selected` pages in title order. */
   VkResult allocated;
   for (;;) {
      allocated = owner->AllocateMemory(owner->device, &info, NULL, &snapshot->memory);
      if (allocated == VK_SUCCESS)
         break;
      say(1, "static VRAM snapshot: %llu MiB VRAM allocation failed (VkResult %d, type %u)",
          (unsigned long long)(info.allocationSize >> 20), allocated, type);
      if (selected / 2 < (64ull << 20) / PAGE)
         break;
      selected /= 2;
      info.allocationSize = selected * PAGE;
   }
   snapshot->size = info.allocationSize;
   if (allocated) {
      say(1, "static VRAM snapshot result: no VRAM allocation succeeded down to %llu MiB",
          (unsigned long long)(snapshot->size >> 20));
      free(snapshot);
      free(title_pages);
      free(sources);
      return;
   }
   VkMemoryGetFdInfoKHR get = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
      .memory = snapshot->memory,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };
   void *destination = NULL;
   if (owner->GetMemoryFdKHR(owner->device, &get, &snapshot->fd) ||
       owner->MapMemory(owner->device, snapshot->memory, 0, snapshot->size, 0, &destination) || !destination) {
      say(1, "static VRAM snapshot result: VRAM export or mapping failed");
      owner->FreeMemory(owner->device, snapshot->memory, NULL);
      free(snapshot);
      free(title_pages);
      free(sources);
      return;
   }
   snapshot->id = um.next_id++;
   map_put(&um.ids, snapshot->id, snapshot);
   const int64_t t_copy = now_ns();
   uint64_t copied = 0, failed = 0;
   for (uint64_t i = 0; i < selected; i++) {
      Pool *source = map_get(&um.ids, sources[i] >> 32);
      const uint64_t offset = ((sources[i] & 0xffffffffu) - 1) * PAGE;
      const uint64_t map_size = offset + PAGE;
      void *read = source ? mmap(NULL, map_size, PROT_READ, MAP_SHARED, source->fd, 0) : MAP_FAILED;
      if (read == MAP_FAILED) {
         failed++;
         continue;
      }
      memcpy((char *)destination + i * PAGE, (char *)read + offset, PAGE);
      munmap(read, map_size);
      const uint64_t at = um.space_start + title_pages[i] * PAGE;
      um.static_pages[title_pages[i]] = page_entry(snapshot, i);
      dirty(at, at + PAGE);
      copied++;
   }
   say(1,
       "static VRAM snapshot result: promoted %llu MiB (%llu pages), copy failures %llu, skipped %llu MiB, %.1f ms "
       "(census+allocation %.1f ms, copy %.1f ms); later CPU writes are intentionally stale",
       (unsigned long long)(copied * PAGE >> 20), (unsigned long long)copied, (unsigned long long)failed,
       (unsigned long long)((eligible - copied) * PAGE >> 20), (now_ns() - t0) / 1e6, (t_copy - t0) / 1e6,
       (now_ns() - t_copy) / 1e6);
   free(title_pages);
   free(sources);
}

/* Where the title's bound pages live, and the driver's own view of each heap (diagnostic only). */
static void
residency_log(Device *d)
{
   if (um.residency_every_ns < 0) {
      const char *ms = getenv("VICTORY_UM_RESIDENCY_LOG");
      um.residency_every_ns = ms ? (int64_t)strtoull(ms, NULL, 0) * 1000000ll : 0;
   }
   const int64_t t0 = now_ns();
   if (!um.residency_every_ns || !d->table || t0 - um.residency_said < um.residency_every_ns)
      return;
   um.residency_said = t0;
   const uint64_t pages = (um.space_end - um.space_start) / PAGE;
   uint64_t bound[2] = {0, 0}, unknown = 0;
   uint32_t last_id = 0;
   Pool *last = NULL;
   for (uint64_t p = 0; p < pages; p++) {
      const uint64_t entry = d->table[p];
      if (!entry)
         continue;
      const uint32_t id = (uint32_t)(entry >> 32);
      if (id != last_id) {
         last = map_get(&um.ids, id);
         last_id = id;
      }
      if (last)
         bound[last->card]++;
      else
         unknown++;
   }
   const double scan_ms = (now_ns() - t0) / 1e6;
   char heaps[512] = "";
   Instance *inst = d->instance;
   if (inst && inst->GetPhysicalDeviceMemoryProperties2) {
      VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
      VkPhysicalDeviceMemoryProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
                                                 .pNext = &budget};
      inst->GetPhysicalDeviceMemoryProperties2(d->physical, &props);
      size_t n = 0;
      for (uint32_t h = 0; h < props.memoryProperties.memoryHeapCount && n < sizeof(heaps) - 64; h++)
         n += snprintf(heaps + n, sizeof(heaps) - n, "%sheap %u%s %llu/%llu MiB", h ? ", " : "", h,
                       (props.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? " (card)" : "",
                       (unsigned long long)(budget.heapUsage[h] >> 20), (unsigned long long)(budget.heapBudget[h] >> 20));
   }
   const time_t wall = time(NULL);
   struct tm utc;
   gmtime_r(&wall, &utc);
   say(1,
       "residency %02d:%02d:%02dZ: bound title pages in card pools %llu MiB, in RAM pools %llu MiB, unknown %llu; "
       "live title pools card %llu MiB, RAM %llu MiB; driver usage/budget: %s; scan %.1f ms",
       utc.tm_hour, utc.tm_min, utc.tm_sec, (unsigned long long)(bound[1] * PAGE >> 20),
       (unsigned long long)(bound[0] * PAGE >> 20), (unsigned long long)unknown,
       (unsigned long long)(um.pool_bytes[1] >> 20), (unsigned long long)(um.pool_bytes[0] >> 20), heaps, scan_ms);
}

/* Shows the card what changed since the last submission: under um.lock. */
static void
flush(Device *d)
{
   static_promote(d);
   residency_log(d);
   if (d->free_count)
      frees_collect(d);
   if (!d->dirty_count || !d->window_count || !d->table)
      return;
   const int64_t t0 = now_ns();
   qsort(d->dirty, d->dirty_count, sizeof(*d->dirty), range_order);
   Binds binds = {0};
   uint64_t done = 0;
   for (uint32_t i = 0; i < d->dirty_count; i++) {
      uint64_t start = d->dirty[i].start & ~(PAGE - 1);
      uint64_t end = (d->dirty[i].end + PAGE - 1) & ~(PAGE - 1);
      if (start < done)
         start = done;
      if (start < um.space_start)
         start = um.space_start;
      if (end > um.space_end)
         end = um.space_end;
      for (uint64_t at = start; at < end; at += PAGE) {
         const uint64_t want = page_wanted(at);
         uint64_t *slot = &d->table[(at - um.space_start) / PAGE];
         if (!want || want == *slot)
            continue;
         Pool *pool = map_get(&um.ids, want >> 32);
         VkDeviceMemory memory = pool ? import_into(d, pool) : VK_NULL_HANDLE;
         if (!memory)
            continue;
         *slot = want;
         binds_add(&binds, at, memory, ((want & 0xffffffffu) - 1) * PAGE);
         um.counts[C_BINDS]++;
      }
      if (end > done)
         done = end;
   }
   d->dirty_count = 0;
   send_binds(d, &binds);
   free(binds.v);
   const uint64_t took = now_ns() - t0;
   um.counts[C_FLUSH_NS] += took;
   if (took > um.counts[C_FLUSH_MAX_NS])
      um.counts[C_FLUSH_MAX_NS] = took;
   stats();
}

static void *
flusher(void *unused)
{
   (void)unused;
   pthread_mutex_lock(&um.lock);
   for (;;) {
      while (!um.pending)
         pthread_cond_wait(&um.wake, &um.lock);
      /* A moment for the maps around this one, to bind them in one call. */
      pthread_mutex_unlock(&um.lock);
      usleep(300);
      pthread_mutex_lock(&um.lock);
      um.pending = false;
      for (uint32_t u = 0; u < um.user_count; u++)
         flush(um.users[u]);
      if (grave_count) {
         pthread_mutex_unlock(&um.lock);
         graves_free();
         pthread_mutex_lock(&um.lock);
      }
   }
   return NULL;
}

/* The card stops seeing `pool` anywhere; its imports go once the card is done with them. */
static void
pool_unbind(Pool *pool)
{
   for (uint32_t u = 0; u < um.user_count; u++) {
      Device *d = um.users[u];
      if (!d->table)
         continue;
      Binds binds = {0};
      const uint64_t pages = (um.space_end - um.space_start) / PAGE;
      for (uint64_t p = 0; p < pages; p++) {
         if ((d->table[p] >> 32) == pool->id) {
            d->table[p] = 0;
            binds_add(&binds, um.space_start + p * PAGE, VK_NULL_HANDLE, 0);
            um.counts[C_UNBINDS]++;
         }
      }
      send_binds(d, &binds);
      free(binds.v);
   }
   for (uint32_t i = 0; i < pool->import_count; i++) {
      Device *d = pool->imports[i].device;
      if (d->free_count == d->free_cap) {
         d->free_cap = d->free_cap ? d->free_cap * 2 : 16;
         d->frees = realloc(d->frees, d->free_cap * sizeof(*d->frees));
      }
      Free f = {.memory = pool->imports[i].memory, .queues = d->queue_count};
      f.values = calloc(d->queue_count ? d->queue_count : 1, sizeof(uint64_t));
      for (uint32_t q = 0; q < d->queue_count; q++)
         f.values[q] = d->queues[q].value;
      d->frees[d->free_count++] = f;
   }
   free(pool->imports);
   pool->imports = NULL;
   pool->import_count = 0;
}

static void
window_add(Device *d, VkBuffer buffer, uint64_t start, uint64_t size)
{
   if (!d->table) {
      const uint64_t pages = (um.space_end - um.space_start) / PAGE;
      d->table = mmap(NULL, pages * sizeof(uint64_t), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                      -1, 0);
      if (d->table == MAP_FAILED) {
         d->table = NULL;
         return;
      }
   }
   if (d->window_count == d->window_cap) {
      d->window_cap = d->window_cap ? d->window_cap * 2 : 16;
      d->windows = realloc(d->windows, d->window_cap * sizeof(*d->windows));
   }
   d->windows[d->window_count++] = (Window){buffer, start, size};
   user_add(d);
   /* What the card already sees elsewhere goes into the new window too. */
   Binds binds = {0};
   const uint64_t first = (start - um.space_start) / PAGE;
   const uint64_t last = (start + size - um.space_start) / PAGE;
   for (uint64_t p = first; p < last; p++) {
      const uint64_t entry = d->table[p];
      if (!entry)
         continue;
      Pool *pool = map_get(&um.ids, entry >> 32);
      VkDeviceMemory memory = pool ? import_into(d, pool) : VK_NULL_HANDLE;
      if (memory)
         binds_add(&binds, um.space_start + p * PAGE, memory, ((entry & 0xffffffffu) - 1) * PAGE);
   }
   /* Only this window: the others already show these. */
   const Window added = d->windows[d->window_count - 1];
   send_binds_to(d, &added, 1, &binds);
   free(binds.v);
   dirty(start, start + size);
   say(2, "a window on title memory %#llx+%#llx", (unsigned long long)start, (unsigned long long)size);
}

static void
window_remove(Device *d, VkBuffer buffer)
{
   for (uint32_t w = 0; w < d->window_count; w++)
      if (d->windows[w].buffer == buffer) {
         d->windows[w] = d->windows[--d->window_count];
         return;
      }
}

/* ------------------------------------------------------------------------ */
/* Pageable memory (VICTORY_UM_NO_PAGEABLE=1)                               */

/* With VK_EXT_pageable_device_local_memory, NVIDIA may move vkd3d-proton's
 * device-local memory out to system memory by itself when the card is
 * pressed, telling no one; hidden from vkd3d-proton's devices, the card's
 * memory stays where it was made and a full card refuses instead. */
static bool
no_pageable(void)
{
   static int on = -1;
   if (on < 0) {
      const char *v = getenv("VICTORY_UM_NO_PAGEABLE");
      on = v && !strcmp(v, "1");
   }
   return on;
}

#define PAGEABLE_EXT "VK_EXT_pageable_device_local_memory"

static VKAPI_ATTR VkResult VKAPI_CALL
layer_EnumerateDeviceExtensionProperties(VkPhysicalDevice physical, const char *layer, uint32_t *count,
                                         VkExtensionProperties *props)
{
   Instance *inst = instance_of(physical);
   if (layer || !no_pageable() || inst->victory)
      return inst->EnumerateDeviceExtensionProperties(physical, layer, count, props);
   uint32_t n = 0;
   VkResult r = inst->EnumerateDeviceExtensionProperties(physical, NULL, &n, NULL);
   if (r)
      return r;
   VkExtensionProperties *all = calloc(n ? n : 1, sizeof(*all));
   r = inst->EnumerateDeviceExtensionProperties(physical, NULL, &n, all);
   if (r < 0) {
      free(all);
      return r;
   }
   uint32_t kept = 0;
   for (uint32_t e = 0; e < n; e++)
      if (strcmp(all[e].extensionName, PAGEABLE_EXT))
         all[kept++] = all[e];
   if (!props) {
      *count = kept;
      free(all);
      return VK_SUCCESS;
   }
   const uint32_t out = *count < kept ? *count : kept;
   memcpy(props, all, out * sizeof(*props));
   *count = out;
   free(all);
   return out < kept ? VK_INCOMPLETE : VK_SUCCESS;
}

/* ------------------------------------------------------------------------ */
/* Instance                                                                 */

static VkLayerInstanceCreateInfo *
instance_chain(const VkInstanceCreateInfo *info, VkLayerFunction func)
{
   for (VkLayerInstanceCreateInfo *c = (VkLayerInstanceCreateInfo *)info->pNext; c;
        c = (VkLayerInstanceCreateInfo *)c->pNext)
      if (c->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && c->function == func)
         return c;
   return NULL;
}

static VkLayerDeviceCreateInfo *
device_chain(const VkDeviceCreateInfo *info, VkLayerFunction func)
{
   for (VkLayerDeviceCreateInfo *c = (VkLayerDeviceCreateInfo *)info->pNext; c; c = (VkLayerDeviceCreateInfo *)c->pNext)
      if (c->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && c->function == func)
         return c;
   return NULL;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateInstance(const VkInstanceCreateInfo *info, const VkAllocationCallbacks *alloc, VkInstance *out)
{
   VkLayerInstanceCreateInfo *chain = instance_chain(info, VK_LAYER_LINK_INFO);
   if (!chain)
      return VK_ERROR_INITIALIZATION_FAILED;
   PFN_vkGetInstanceProcAddr gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
   PFN_vkCreateInstance create = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
   chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;
   VkResult r = create(info, alloc, out);
   if (r)
      return r;
   Instance *i = calloc(1, sizeof(*i));
   i->instance = *out;
   i->gipa = gipa;
   i->DestroyInstance = (PFN_vkDestroyInstance)gipa(*out, "vkDestroyInstance");
   i->GetPhysicalDeviceMemoryProperties =
      (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(*out, "vkGetPhysicalDeviceMemoryProperties");
   i->GetPhysicalDeviceMemoryProperties2 =
      (PFN_vkGetPhysicalDeviceMemoryProperties2)gipa(*out, "vkGetPhysicalDeviceMemoryProperties2");
   i->GetPhysicalDeviceQueueFamilyProperties =
      (PFN_vkGetPhysicalDeviceQueueFamilyProperties)gipa(*out, "vkGetPhysicalDeviceQueueFamilyProperties");
   i->GetPhysicalDeviceFeatures = (PFN_vkGetPhysicalDeviceFeatures)gipa(*out, "vkGetPhysicalDeviceFeatures");
   i->EnumerateDeviceExtensionProperties =
      (PFN_vkEnumerateDeviceExtensionProperties)gipa(*out, "vkEnumerateDeviceExtensionProperties");
   const VkApplicationInfo *app = info->pApplicationInfo;
   i->victory = app && app->pEngineName && !strcmp(app->pEngineName, "victory") && app->pApplicationName &&
                !strcmp(app->pApplicationName, "victory");
   say(2, "instance %p: app %s, engine %s%s", (void *)*out, app && app->pApplicationName ? app->pApplicationName : "-",
       app && app->pEngineName ? app->pEngineName : "-", i->victory ? " (title memory)" : "");
   pthread_mutex_lock(&objects_lock);
   map_put(&instances, (uint64_t)(uintptr_t)key(*out), i);
   pthread_mutex_unlock(&objects_lock);
   /* Physical devices are learnt as devices are made (their dispatch is the instance's). */
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
layer_DestroyInstance(VkInstance instance, const VkAllocationCallbacks *alloc)
{
   pthread_mutex_lock(&objects_lock);
   Instance *i = map_take(&instances, (uint64_t)(uintptr_t)key(instance));
   pthread_mutex_unlock(&objects_lock);
   if (!i)
      return;
   i->DestroyInstance(instance, alloc);
   free(i);
}

/* ------------------------------------------------------------------------ */
/* Device                                                                   */

static bool
has_extension(const char *const *names, uint32_t count, const char *name)
{
   for (uint32_t i = 0; i < count; i++)
      if (!strcmp(names[i], name))
         return true;
   return false;
}

static bool
supports_extension(Instance *i, VkPhysicalDevice physical, const char *name)
{
   uint32_t count = 0;
   i->EnumerateDeviceExtensionProperties(physical, NULL, &count, NULL);
   VkExtensionProperties *props = calloc(count, sizeof(*props));
   i->EnumerateDeviceExtensionProperties(physical, NULL, &count, props);
   bool found = false;
   for (uint32_t e = 0; e < count && !found; e++)
      found = !strcmp(props[e].extensionName, name);
   free(props);
   return found;
}

/* ------------------------------------------------------------------------ */
/* Embedded samplers in a fixed order                                       */
/*
 * With VK_EXT_descriptor_heap, NVIDIA's driver puts every distinct embedded sampler (vkd3d-proton's static
 * samplers) in a table of the device in the order pipelines first name it, and the compiled code holds those
 * places - and so does the key of the driver's pipeline caches (the application's VkPipelineCache and the disk
 * cache alike). Pipelines made on several threads name them in another order every run, so a pipeline with
 * static samplers almost never found itself in a cache another process made: ~800 pipelines (0.1-8 s each) were
 * compiled again at every start. The layer keeps every embedded sampler it has seen in a file
 * (VICTORY_UM_SAMPLER_LIST, append-only, shared by every process) and, when a device with descriptor heaps is
 * made, names them all in the file's order through empty pipelines before anything else makes one, so every
 * process gives them the same places. (Identical samplers share one place; one named once keeps it.)
 */

#define SAMPLER_BYTES 160

typedef struct SamplerBuild {
   VkSamplerCreateInfo info;
   VkSamplerReductionModeCreateInfo reduction;
   VkSamplerCustomBorderColorCreateInfoEXT border;
   VkSamplerBorderColorComponentMappingCreateInfoEXT mapping;
} SamplerBuild;

static pthread_mutex_t samplers_lock = PTHREAD_MUTEX_INITIALIZER;
static uint64_t *samplers_known;
static size_t samplers_known_count, samplers_known_cap;
static int samplers_fd = -2; /* -2: not opened yet, -1: no list */

static uint64_t
fnv64(const void *data, size_t n)
{
   uint64_t h = 1469598103934665603ull;
   for (size_t i = 0; i < n; i++)
      h = (h ^ ((const uint8_t *)data)[i]) * 1099511628211ull;
   return h;
}

/* The sampler as bytes: its fields, then the parts of its chain that change it. 0 when the chain holds anything
 * else (such a sampler is left to the driver's order). */
static size_t
sampler_bytes(const VkSamplerCreateInfo *si, uint8_t *out)
{
   size_t n = sizeof(*si) - offsetof(VkSamplerCreateInfo, flags);
   memcpy(out, &si->flags, n);
   for (const VkBaseInStructure *p = si->pNext; p; p = p->pNext) {
      uint32_t type = (uint32_t)p->sType;
      size_t body;
      const void *from;
      switch (p->sType) {
      case VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO:
         from = &((const VkSamplerReductionModeCreateInfo *)p)->reductionMode;
         body = sizeof(VkSamplerReductionMode);
         break;
      case VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT:
         from = &((const VkSamplerCustomBorderColorCreateInfoEXT *)p)->customBorderColor;
         body = sizeof(VkSamplerCustomBorderColorCreateInfoEXT) -
                offsetof(VkSamplerCustomBorderColorCreateInfoEXT, customBorderColor);
         break;
      case VK_STRUCTURE_TYPE_SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT:
         from = &((const VkSamplerBorderColorComponentMappingCreateInfoEXT *)p)->components;
         body = sizeof(VkSamplerBorderColorComponentMappingCreateInfoEXT) -
                offsetof(VkSamplerBorderColorComponentMappingCreateInfoEXT, components);
         break;
      default:
         return 0;
      }
      if (n + 4 + body > SAMPLER_BYTES)
         return 0;
      memcpy(out + n, &type, 4);
      memcpy(out + n + 4, from, body);
      n += 4 + body;
   }
   return n;
}

static bool
sampler_build(const uint8_t *in, size_t len, SamplerBuild *b)
{
   memset(b, 0, sizeof(*b));
   size_t n = sizeof(b->info) - offsetof(VkSamplerCreateInfo, flags);
   if (len < n)
      return false;
   b->info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
   memcpy(&b->info.flags, in, n);
   const void **tail = &b->info.pNext;
   while (n + 4 <= len) {
      uint32_t type;
      memcpy(&type, in + n, 4);
      n += 4;
      void *to;
      size_t body;
      VkBaseOutStructure *head;
      switch (type) {
      case VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO:
         head = (VkBaseOutStructure *)&b->reduction;
         to = &b->reduction.reductionMode;
         body = sizeof(VkSamplerReductionMode);
         break;
      case VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT:
         head = (VkBaseOutStructure *)&b->border;
         to = &b->border.customBorderColor;
         body = sizeof(b->border) - offsetof(VkSamplerCustomBorderColorCreateInfoEXT, customBorderColor);
         break;
      case VK_STRUCTURE_TYPE_SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT:
         head = (VkBaseOutStructure *)&b->mapping;
         to = &b->mapping.components;
         body = sizeof(b->mapping) - offsetof(VkSamplerBorderColorComponentMappingCreateInfoEXT, components);
         break;
      default:
         return false;
      }
      if (n + body > len)
         return false;
      head->sType = (VkStructureType)type;
      memcpy(to, in + n, body);
      n += body;
      *tail = head;
      tail = (const void **)&head->pNext;
   }
   return n == len;
}

/* Under samplers_lock. */
static bool
samplers_add_known(uint64_t h)
{
   for (size_t i = 0; i < samplers_known_count; i++)
      if (samplers_known[i] == h)
         return false;
   if (samplers_known_count == samplers_known_cap) {
      samplers_known_cap = samplers_known_cap ? samplers_known_cap * 2 : 256;
      samplers_known = realloc(samplers_known, samplers_known_cap * sizeof(*samplers_known));
   }
   samplers_known[samplers_known_count++] = h;
   return true;
}

/* The list's samplers in its order (each once); opens the list for appending. Under samplers_lock. */
static SamplerBuild *
samplers_load(size_t *count)
{
   *count = 0;
   if (samplers_fd == -2) {
      const char *path = getenv("VICTORY_UM_SAMPLER_LIST");
      samplers_fd = path && *path ? open(path, O_RDWR | O_CREAT | O_APPEND | O_CLOEXEC, 0644) : -1;
   }
   if (samplers_fd < 0)
      return NULL;
   off_t size = lseek(samplers_fd, 0, SEEK_END);
   if (size <= 0)
      return NULL;
   uint8_t *all = malloc(size);
   if (pread(samplers_fd, all, size, 0) != size) {
      free(all);
      return NULL;
   }
   SamplerBuild *out = calloc(size / 68 + 1, sizeof(*out));
   for (off_t at = 0; at + 4 <= size;) {
      uint32_t len;
      memcpy(&len, all + at, 4);
      if (len == 0 || len > SAMPLER_BYTES || at + 4 + (off_t)len > size)
         break; /* a record cut short by a process that died while writing it */
      if (samplers_add_known(fnv64(all + at + 4, len)) && sampler_build(all + at + 4, len, &out[*count]))
         (*count)++;
      at += 4 + len;
   }
   free(all);
   return out;
}

/* Puts the embedded samplers of `stages` that the list does not have yet at its end. */
static void
samplers_note(const VkPipelineShaderStageCreateInfo *stages, uint32_t stage_count)
{
   for (uint32_t s = 0; s < stage_count; s++) {
      const VkShaderDescriptorSetAndBindingMappingInfoEXT *mi =
         find(stages[s].pNext, VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT);
      for (uint32_t m = 0; mi && m < mi->mappingCount; m++) {
         const VkDescriptorSetAndBindingMappingEXT *map = &mi->pMappings[m];
         const VkSamplerCreateInfo *si = NULL;
         switch (map->source) {
         case VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT:
            si = map->sourceData.constantOffset.pEmbeddedSampler;
            break;
         case VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT:
            si = map->sourceData.pushIndex.pEmbeddedSampler;
            break;
         case VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_INDIRECT_INDEX_EXT:
            si = map->sourceData.indirectIndex.pEmbeddedSampler;
            break;
         case VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_INDIRECT_INDEX_ARRAY_EXT:
            si = map->sourceData.indirectIndexArray.pEmbeddedSampler;
            break;
         case VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_SHADER_RECORD_INDEX_EXT:
            si = map->sourceData.shaderRecordIndex.pEmbeddedSampler;
            break;
         default:
            break;
         }
         if (!si)
            continue;
         uint8_t rec[4 + SAMPLER_BYTES];
         uint32_t len = (uint32_t)sampler_bytes(si, rec + 4);
         if (!len)
            continue;
         memcpy(rec, &len, 4);
         pthread_mutex_lock(&samplers_lock);
         if (samplers_fd >= 0 && samplers_add_known(fnv64(rec + 4, len))) {
            /* One write: O_APPEND keeps a record whole among several processes. */
            if (write(samplers_fd, rec, 4 + len) != (ssize_t)(4 + len))
               say(1, "embedded sampler list: write failed (%s)", strerror(errno));
         }
         pthread_mutex_unlock(&samplers_lock);
      }
   }
}

/* Names the list's samplers on a new device in the list's order, through empty compute pipelines. */
static void
samplers_name(Device *d)
{
   static const uint32_t empty[] = {
      0x07230203, 0x00010300, 0x00000000, 0x00000005, 0x00000000, 0x00020011, 0x00000001, 0x0003000e, 0x00000000,
      0x00000001, 0x0005000f, 0x00000005, 0x00000001, 0x6e69616d, 0x00000000, 0x00060010, 0x00000001, 0x00000011,
      0x00000001, 0x00000001, 0x00000001, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00050036,
      0x00000002, 0x00000001, 0x00000000, 0x00000003, 0x000200f8, 0x00000004, 0x000100fd, 0x00010038};
   struct timespec t0, t1;
   clock_gettime(CLOCK_MONOTONIC, &t0);
   pthread_mutex_lock(&samplers_lock);
   size_t count;
   SamplerBuild *list = samplers_load(&count);
   const bool listed = samplers_fd >= 0;
   pthread_mutex_unlock(&samplers_lock);
   if (!listed) {
      say(1, "embedded samplers: no list (VICTORY_UM_SAMPLER_LIST unset or not writable): the driver's order");
      free(list);
      return;
   }
   if (!count) {
      say(1, "embedded samplers: the list is empty; this run starts it");
      free(list);
      return;
   }
   VkShaderModuleCreateInfo smi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof(empty), empty};
   VkShaderModule module;
   if (d->CreateShaderModule(d->device, &smi, NULL, &module)) {
      free(list);
      return;
   }
   enum { PER = 32 };
   d->sampler_pipes = calloc((count + PER - 1) / PER, sizeof(VkPipeline));
   VkDescriptorSetAndBindingMappingEXT maps[PER];
   size_t named = 0;
   for (size_t at = 0; at < count; at += PER) {
      uint32_t n = (uint32_t)(count - at < PER ? count - at : PER);
      for (uint32_t i = 0; i < n; i++)
         maps[i] = (VkDescriptorSetAndBindingMappingEXT){
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT,
            .descriptorSet = 0,
            .firstBinding = i,
            .bindingCount = 1,
            .resourceMask = VK_SPIRV_RESOURCE_TYPE_SAMPLER_BIT_EXT,
            .source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT,
            .sourceData.constantOffset = {.pEmbeddedSampler = &list[at + i].info},
         };
      VkShaderDescriptorSetAndBindingMappingInfoEXT mi = {
         VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT, NULL, n, maps};
      VkPipelineCreateFlags2CreateInfo flags = {VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO, NULL,
                                                VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT};
      VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, &flags, 0,
                                        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &mi, 0,
                                         VK_SHADER_STAGE_COMPUTE_BIT, module, "main", NULL},
                                        VK_NULL_HANDLE, VK_NULL_HANDLE, -1};
      VkPipeline pipe;
      VkResult r = d->CreateComputePipelines(d->device, VK_NULL_HANDLE, 1, &ci, NULL, &pipe);
      if (r) {
         say(1, "embedded samplers: naming %u of them failed (%d); the rest keep the driver's order", n, r);
         break;
      }
      d->sampler_pipes[d->sampler_pipe_count++] = pipe;
      named += n;
   }
   d->DestroyShaderModule(d->device, module, NULL);
   free(list);
   clock_gettime(CLOCK_MONOTONIC, &t1);
   say(1, "embedded samplers: %zu named in the list's order (%.1f ms)", named,
       (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6);
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateComputePipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                             const VkComputePipelineCreateInfo *infos, const VkAllocationCallbacks *alloc,
                             VkPipeline *out)
{
   Device *d = device_of(device);
   if (d->heap)
      for (uint32_t i = 0; i < count; i++)
         samplers_note(&infos[i].stage, 1);
   return d->CreateComputePipelines(device, cache, count, infos, alloc, out);
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateGraphicsPipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                              const VkGraphicsPipelineCreateInfo *infos, const VkAllocationCallbacks *alloc,
                              VkPipeline *out)
{
   Device *d = device_of(device);
   if (d->heap)
      for (uint32_t i = 0; i < count; i++)
         if (infos[i].pStages)
            samplers_note(infos[i].pStages, infos[i].stageCount);
   return d->CreateGraphicsPipelines(device, cache, count, infos, alloc, out);
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateDevice(VkPhysicalDevice physical, const VkDeviceCreateInfo *info, const VkAllocationCallbacks *alloc,
                   VkDevice *out)
{
   Instance *inst = instance_of(physical);
   VkLayerDeviceCreateInfo *chain = device_chain(info, VK_LAYER_LINK_INFO);
   VkLayerDeviceCreateInfo *loader = device_chain(info, VK_LOADER_DATA_CALLBACK);
   if (!inst || !chain)
      return VK_ERROR_INITIALIZATION_FAILED;
   PFN_vkGetInstanceProcAddr gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
   PFN_vkGetDeviceProcAddr gdpa = chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
   PFN_vkCreateDevice create = (PFN_vkCreateDevice)gipa(inst->instance, "vkCreateDevice");
   chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

   VkPhysicalDeviceProperties props;
   PFN_vkGetPhysicalDeviceProperties get_props =
      (PFN_vkGetPhysicalDeviceProperties)gipa(inst->instance, "vkGetPhysicalDeviceProperties");
   get_props(physical, &props);
   const bool nvidia = props.vendorID == 0x10de;
   const bool um_device = inst->victory;

   /* What the layer needs of the device: dma-buf memory on both; on a card
    * device, sparse buffers, timeline semaphores and a queue of its own. */
   VkDeviceCreateInfo patched = *info;
   const char **names = calloc(info->enabledExtensionCount + 3, sizeof(char *));
   memcpy(names, info->ppEnabledExtensionNames, info->enabledExtensionCount * sizeof(char *));
   uint32_t name_count = info->enabledExtensionCount;
   const char *wanted[] = {"VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf"};
   bool dma_buf = nvidia;
   for (int e = 0; e < 2; e++) {
      if (has_extension(names, name_count, wanted[e]))
         continue;
      if (supports_extension(inst, physical, wanted[e]))
         names[name_count++] = wanted[e];
      else
         dma_buf = false;
   }
   /* Memory priority: asked for on victory's device when VICTORY_UM_POOL_PRIORITY is set; on vkd3d-proton's
    * device only noted (its imports use it when vkd3d enabled the feature itself). */
   VkPhysicalDeviceMemoryPriorityFeaturesEXT priority_feature = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT};
   bool priority = false;
   {
      const VkPhysicalDeviceMemoryPriorityFeaturesEXT *asked =
         find(info->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT);
      const bool enabled = has_extension(names, name_count, "VK_EXT_memory_priority");
      if (enabled && asked && asked->memoryPriority)
         priority = true;
      else if (um_device && !enabled && !asked && pool_priority() >= 0.0f &&
               supports_extension(inst, physical, "VK_EXT_memory_priority")) {
         names[name_count++] = "VK_EXT_memory_priority";
         priority_feature.memoryPriority = VK_TRUE;
         priority_feature.pNext = (void *)patched.pNext;
         patched.pNext = &priority_feature;
         priority = true;
      }
   }
   bool pageable_stripped = false;
   if (no_pageable() && !um_device) {
      for (uint32_t e = 0; e < name_count; e++)
         if (!strcmp(names[e], PAGEABLE_EXT)) {
            names[e] = names[--name_count];
            pageable_stripped = true;
            break;
         }
      VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT *pf = (VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT *)find(
         info->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT);
      if (pf && pf->pageableDeviceLocalMemory) {
         pf->pageableDeviceLocalMemory = VK_FALSE;
         pageable_stripped = true;
      }
   }
   patched.enabledExtensionCount = name_count;
   patched.ppEnabledExtensionNames = names;

   bool card = nvidia && dma_buf && !um_device;
   uint32_t family = UINT32_MAX, index = 0;
   VkDeviceQueueCreateInfo *queues = NULL;
   float *priorities = NULL;
   VkPhysicalDeviceFeatures2 *features2 = NULL;
   VkPhysicalDeviceFeatures saved_features = {0}, *features = NULL;
   VkPhysicalDeviceVulkan12Features *v12 = NULL;
   VkPhysicalDeviceTimelineSemaphoreFeatures *timeline = NULL;
   VkBool32 saved_timeline = VK_FALSE;
   if (card) {
      VkPhysicalDeviceFeatures supported;
      inst->GetPhysicalDeviceFeatures(physical, &supported);
      uint32_t family_count = 0;
      inst->GetPhysicalDeviceQueueFamilyProperties(physical, &family_count, NULL);
      VkQueueFamilyProperties *families = calloc(family_count, sizeof(*families));
      inst->GetPhysicalDeviceQueueFamilyProperties(physical, &family_count, families);
      for (uint32_t f = 0; f < family_count && family == UINT32_MAX; f++)
         if (families[f].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT)
            family = f;
      card = family != UINT32_MAX && supported.sparseBinding && supported.sparseResidencyBuffer &&
             supported.sparseResidencyAliased;
      if (card) {
         queues = calloc(info->queueCreateInfoCount + 1, sizeof(*queues));
         memcpy(queues, info->pQueueCreateInfos, info->queueCreateInfoCount * sizeof(*queues));
         uint32_t count = info->queueCreateInfoCount;
         uint32_t q;
         for (q = 0; q < count; q++)
            if (queues[q].queueFamilyIndex == family)
               break;
         if (q < count) {
            if (queues[q].queueCount < families[family].queueCount) {
               index = queues[q].queueCount;
               priorities = calloc(index + 1, sizeof(float));
               memcpy(priorities, queues[q].pQueuePriorities, index * sizeof(float));
               priorities[index] = 1.0f;
               queues[q].queueCount = index + 1;
               queues[q].pQueuePriorities = priorities;
            } else {
               card = false;
            }
         } else {
            static const float one = 1.0f;
            queues[count++] = (VkDeviceQueueCreateInfo){
               .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
               .queueFamilyIndex = family,
               .queueCount = 1,
               .pQueuePriorities = &one,
            };
            index = 0;
         }
         patched.queueCreateInfoCount = count;
         patched.pQueueCreateInfos = queues;
      }
      free(families);
      if (card) {
         /* Turned on for the call and put back after: the structures are the caller's. */
         for (VkBaseOutStructure *s = (VkBaseOutStructure *)info->pNext; s; s = s->pNext) {
            if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2)
               features2 = (VkPhysicalDeviceFeatures2 *)s;
            else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
               v12 = (VkPhysicalDeviceVulkan12Features *)s;
            else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES)
               timeline = (VkPhysicalDeviceTimelineSemaphoreFeatures *)s;
         }
         features = features2 ? &features2->features : (VkPhysicalDeviceFeatures *)info->pEnabledFeatures;
         if (features) {
            saved_features = *features;
            features->sparseBinding = features->sparseResidencyBuffer = features->sparseResidencyAliased = VK_TRUE;
         } else {
            static VkPhysicalDeviceFeatures sparse;
            sparse.sparseBinding = sparse.sparseResidencyBuffer = sparse.sparseResidencyAliased = VK_TRUE;
            patched.pEnabledFeatures = &sparse;
         }
         if (v12) {
            saved_timeline = v12->timelineSemaphore;
            v12->timelineSemaphore = VK_TRUE;
         } else if (timeline) {
            saved_timeline = timeline->timelineSemaphore;
            timeline->timelineSemaphore = VK_TRUE;
         } else {
            card = false; /* vkd3d-proton always asks for timeline semaphores */
         }
      }
   }

   VkResult r = create(physical, &patched, alloc, out);
   if (features)
      *features = saved_features;
   if (v12)
      v12->timelineSemaphore = saved_timeline;
   else if (timeline)
      timeline->timelineSemaphore = saved_timeline;
   free(names);
   free(queues);
   free(priorities);
   if (r)
      return r;

   Device *d = calloc(1, sizeof(*d));
   d->device = *out;
   d->instance = inst;
   d->physical = physical;
   d->um = um_device && nvidia && dma_buf;
   d->priority = priority;
   if (no_pageable() && !um_device)
      say(1, "pageable device-local memory hidden from this device (VICTORY_UM_NO_PAGEABLE)%s",
          pageable_stripped ? "; it had asked for it anyway: taken out" : "");
   if (pool_priority() >= 0.0f)
      say(1, "pool priority %.2f: %s device %s", pool_priority(), um_device ? "victory's" : "the card's",
          priority ? "uses it" : "cannot (no VK_EXT_memory_priority feature)");
   d->gdpa = gdpa;
   d->set_loader_data = loader ? loader->u.pfnSetDeviceLoaderData : NULL;
   inst->GetPhysicalDeviceMemoryProperties(physical, &d->memory);
   pthread_mutex_init(&d->bind_lock, NULL);
#define F(name) d->name = (PFN_vk##name)gdpa(*out, "vk" #name)
   F(DestroyDevice);
   F(GetDeviceQueue);
   F(AllocateMemory);
   F(FreeMemory);
   F(MapMemory);
   F(UnmapMemory);
   F(MapMemory2);
   F(UnmapMemory2);
   F(GetMemoryFdKHR);
   F(GetMemoryFdPropertiesKHR);
   F(GetMemoryHostPointerPropertiesEXT);
   F(CreateBuffer);
   F(DestroyBuffer);
   F(GetBufferMemoryRequirements);
   F(GetBufferMemoryRequirements2);
   F(BindBufferMemory);
   F(BindBufferMemory2);
   F(QueueSubmit);
   F(QueueSubmit2);
   F(QueueBindSparse);
   F(QueueWaitIdle);
   F(CreateSemaphore);
   F(DestroySemaphore);
   F(GetSemaphoreCounterValue);
   F(WaitSemaphores);
   F(GetDeviceMemoryCommitment);
   F(CreateComputePipelines);
   F(CreateGraphicsPipelines);
   F(CreateShaderModule);
   F(DestroyShaderModule);
   F(DestroyPipeline);
#undef F
   if (!d->MapMemory2)
      d->MapMemory2 = (PFN_vkMapMemory2)gdpa(*out, "vkMapMemory2KHR");
   if (!d->UnmapMemory2)
      d->UnmapMemory2 = (PFN_vkUnmapMemory2)gdpa(*out, "vkUnmapMemory2KHR");
   if (!d->QueueSubmit2)
      d->QueueSubmit2 = (PFN_vkQueueSubmit2)gdpa(*out, "vkQueueSubmit2KHR");
   if (!d->GetBufferMemoryRequirements2)
      d->GetBufferMemoryRequirements2 =
         (PFN_vkGetBufferMemoryRequirements2)gdpa(*out, "vkGetBufferMemoryRequirements2KHR");
   if (!d->BindBufferMemory2)
      d->BindBufferMemory2 = (PFN_vkBindBufferMemory2)gdpa(*out, "vkBindBufferMemory2KHR");
   if (!d->GetSemaphoreCounterValue)
      d->GetSemaphoreCounterValue = (PFN_vkGetSemaphoreCounterValue)gdpa(*out, "vkGetSemaphoreCounterValueKHR");
   say(2, "device %p: below the layer MapMemory2 %s, QueueSubmit2 %s, BindBufferMemory2 %s, "
       "GetBufferMemoryRequirements2 %s, GetSemaphoreCounterValue %s",
       (void *)*out, d->MapMemory2 ? "yes" : "NO", d->QueueSubmit2 ? "yes" : "NO", d->BindBufferMemory2 ? "yes" : "NO",
       d->GetBufferMemoryRequirements2 ? "yes" : "NO", d->GetSemaphoreCounterValue ? "yes" : "NO");

   if (card) {
      d->bind_family = family;
      d->GetDeviceQueue(*out, family, index, &d->bind_queue);
      if (d->set_loader_data)
         d->set_loader_data(*out, d->bind_queue);
      VkSemaphoreTypeCreateInfo type = {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
         .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
      };
      VkSemaphoreCreateInfo sem = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &type};
      if (d->CreateSemaphore(*out, &sem, NULL, &d->bound))
         d->bind_queue = VK_NULL_HANDLE;
   }
   say(2, "device %p: %s%s", (void *)*out, d->um ? "title memory pools" : "",
       d->bind_queue ? "opens title memory (queue of its own)" : "");
   {
      const VkPhysicalDeviceDescriptorHeapFeaturesEXT *hf =
         find(info->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT);
      d->heap = hf && hf->descriptorHeap &&
                has_extension(info->ppEnabledExtensionNames, info->enabledExtensionCount, "VK_EXT_descriptor_heap") &&
                d->CreateComputePipelines && d->CreateGraphicsPipelines && d->CreateShaderModule;
      if (d->heap)
         samplers_name(d);
   }
   pthread_mutex_lock(&objects_lock);
   map_put(&devices, (uint64_t)(uintptr_t)key(*out), d);
   pthread_mutex_unlock(&objects_lock);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
layer_DestroyDevice(VkDevice device, const VkAllocationCallbacks *alloc)
{
   pthread_mutex_lock(&objects_lock);
   Device *d = map_take(&devices, (uint64_t)(uintptr_t)key(device));
   pthread_mutex_unlock(&objects_lock);
   if (!d)
      return;
   pthread_mutex_lock(&um.lock);
   user_remove(d);
   if (d->bind_queue)
      d->QueueWaitIdle(d->bind_queue);
   for (uint32_t i = 0; i < d->free_count; i++) {
      d->FreeMemory(device, d->frees[i].memory, NULL);
      free(d->frees[i].values);
   }
   /* Imports of pools into this device go with it. */
   for (size_t s = 0; s < um.pools.cap; s++) {
      if (um.pools.keys[s] == EMPTY || um.pools.keys[s] == TOMB)
         continue;
      Pool *p = um.pools.values[s];
      for (uint32_t i = 0; i < p->import_count; i++)
         if (p->imports[i].device == d) {
            d->FreeMemory(device, p->imports[i].memory, NULL);
            p->imports[i] = p->imports[--p->import_count];
            break;
         }
   }
   pthread_mutex_unlock(&um.lock);
   for (uint32_t q = 0; q < d->queue_count; q++)
      d->DestroySemaphore(device, d->queues[q].done, NULL);
   if (d->bound)
      d->DestroySemaphore(device, d->bound, NULL);
   for (uint32_t i = 0; i < d->sampler_pipe_count; i++)
      d->DestroyPipeline(device, d->sampler_pipes[i], NULL);
   free(d->sampler_pipes);
   d->DestroyDevice(device, alloc);
   if (d->table)
      munmap(d->table, (um.space_end - um.space_start) / PAGE * sizeof(uint64_t));
   free(d->queues);
   free(d->windows);
   free(d->dirty);
   free(d->frees);
   free(d->buffers.keys);
   free(d->buffers.values);
   free(d);
}

/* ------------------------------------------------------------------------ */
/* Memory                                                                   */

static const void *
find(const void *chain, VkStructureType type)
{
   for (const VkBaseInStructure *s = chain; s; s = s->pNext)
      if (s->sType == type)
         return s;
   return NULL;
}

static bool
in_space(uint64_t at, uint64_t size)
{
   return um.space_end && at >= um.space_start && at + size <= um.space_end && at + size > at;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_AllocateMemory(VkDevice device, const VkMemoryAllocateInfo *info, const VkAllocationCallbacks *alloc,
                     VkDeviceMemory *out)
{
   Device *d = device_of(device);
   const VkImportMemoryHostPointerInfoEXT *host = find(info->pNext, VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT);

   if (host && d->bind_queue) {
      pthread_mutex_lock(&um.lock);
      const bool mirror = in_space((uintptr_t)host->pHostPointer, info->allocationSize);
      pthread_mutex_unlock(&um.lock);
      if (mirror) {
         /* The title's addresses opened on the card: no memory, a window. */
         Mirror *m = calloc(1, sizeof(*m));
         m->magic = MIRROR_MAGIC;
         m->start = (uintptr_t)host->pHostPointer;
         m->size = info->allocationSize;
         m->device = d;
         pthread_mutex_lock(&um.lock);
         map_put(&um.mirrors, (uint64_t)(uintptr_t)m, m);
         pthread_mutex_unlock(&um.lock);
         *out = (VkDeviceMemory)(uintptr_t)m;
         say(2, "title memory %#llx+%#llx opened on the card", (unsigned long long)m->start,
             (unsigned long long)m->size);
         return VK_SUCCESS;
      }
   }

   if (!d->um)
      return d->AllocateMemory(device, info, alloc, out);

   /* A pool of title memory: exportable as a dma-buf. */
   VkMemoryAllocateInfo patched = *info;
   VkExportMemoryAllocateInfo export = {
      .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
      .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT | VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
   };
   VkExportMemoryAllocateInfo *existing =
      (VkExportMemoryAllocateInfo *)find(info->pNext, VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO);
   VkExternalMemoryHandleTypeFlags saved = 0;
   if (existing) {
      /* Wine may export it too (a win32 handle is an opaque fd underneath). */
      saved = existing->handleTypes;
      existing->handleTypes |=
         VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT | VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
   } else {
      export.pNext = info->pNext;
      patched.pNext = &export;
   }
   VkMemoryPriorityAllocateInfoEXT pool_prio = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT,
      .priority = pool_priority(),
   };
   if (d->priority && pool_prio.priority >= 0.0f &&
       !find(info->pNext, VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT)) {
      pool_prio.pNext = patched.pNext;
      patched.pNext = &pool_prio;
   }
   VkResult r = d->AllocateMemory(device, &patched, alloc, out);
   if (existing)
      existing->handleTypes = saved;
   if (r)
      return r;
   VkMemoryGetFdInfoKHR get = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
      .memory = *out,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };
   int fd = -1;
   if (d->GetMemoryFdKHR(device, &get, &fd)) {
      say(0, "a pool of title memory is not exportable");
      return VK_SUCCESS;
   }
   Pool *p = calloc(1, sizeof(*p));
   p->owner = d;
   p->memory = *out;
   p->size = info->allocationSize;
   p->fd = fd;
   p->type = info->memoryTypeIndex;
   p->card = (d->memory.memoryTypes[p->type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
   pthread_mutex_lock(&um.lock);
   um.pool_bytes[p->card] += p->size;
   p->id = um.next_id++;
   map_put(&um.pools, (uint64_t)*out, p);
   map_put(&um.ids, p->id, p);
   pthread_mutex_unlock(&um.lock);
   say(3, "pool %u: %llu KiB of type %u", p->id, (unsigned long long)(p->size >> 10), p->type);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
layer_FreeMemory(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks *alloc)
{
   Device *d = device_of(device);
   if (!memory)
      return;
   pthread_mutex_lock(&um.lock);
   Mirror *m = map_take(&um.mirrors, (uint64_t)memory);
   if (m) {
      pthread_mutex_unlock(&um.lock);
      free(m);
      return;
   }
   Pool *p = map_take(&um.pools, (uint64_t)memory);
   if (p) {
      um.pool_bytes[p->card] -= p->size;
      map_take(&um.ids, p->id);
      /* As RADV does when a BO goes: its aliases go, and the card stops seeing it. */
      for (size_t i = 0; i < um.alias_count;) {
         if (um.aliases[i].pool == p) {
            const uint64_t start = um.aliases[i].start, end = start + um.aliases[i].size;
            alias_drop(start, end, true);
            i = alias_first(start);
         } else {
            i++;
         }
      }
      pool_unbind(p);
      um.counts[C_FREES]++;
   }
   pthread_mutex_unlock(&um.lock);
   if (p) {
      /* (Its aliases went above, and their slots with them.) */
      for (uint32_t i = 0; i < p->slot_count; i++) {
         d->FreeMemory(device, p->slots[i]->memory, NULL);
         free(p->slots[i]);
      }
      free(p->slots);
      close(p->fd);
      free(p);
   }
   d->FreeMemory(device, memory, alloc);
}

/* ------------------------------------------------------------------------ */
/* Paged pools: crate::um's PAGED / PLACE / USAGE, as RADV's um patch has them  */
/*
 * A paged pool is a window of 64 KiB pages, each in RAM or on the card, that
 * moves with its contents where it is shown: at the window itself and at every
 * title address crate::um showed it at (`show_as`: anchor memory, the window's
 * address in the alias's size). xmem's residency moves the pages the card reads
 * most onto it and the cold ones off, within the card's budget (`usage`).
 *
 * RAM: the whole window has a RAM pool of its own (as an ordinary pool has),
 * and the layer keeps a mapping of it for copies. Card: pieces of chunks of card
 * memory the layer allocates, a page each. A move copies the page into its new
 * place through a mapping the title cannot see, puts every view of the page
 * there (the window's by place()/place_card(), the title addresses' through
 * alias_map(), which also has the card rebind them), then writes into the new
 * place what the title wrote into the old one meanwhile. A card piece let go
 * is reused only some seconds later: work the card was given may still read it.
 */
#define PAGED_BIT 0x08000000u
#define PLACE_BIT 0x04000000u
#define ON_CARD_BIT 0x02000000u
#define USAGE_BIT 0x01000000u
#define CARD_CHUNK (64ull << 20)
#define CHUNK_PAGES ((uint32_t)(CARD_CHUNK / PAGE))
#define RUN_PAGES 256u /* the most pages a move takes at once (one handle shows them at a place) */
#define REUSE_AFTER_NS (3ll * 1000000000ll)

typedef struct Chunk {
   Pool *pool;
   Slot *slot; /* a handle of the layer's own, mapped whole at `view`, for copies */
   char *view;
   int64_t free_at[CHUNK_PAGES]; /* 0: taken; else when the piece may be taken again */
   uint32_t free_count;
} Chunk;

typedef struct Show {
   uint64_t at, offset, size; /* title address, pages of the window from `offset` */
   uint32_t prot;
} Show;

typedef struct Paged {
   uint64_t window, size;
   uint32_t pages;
   Device *device;
   Pool *ram;
   char *ram_view;
   Chunk **chunk;   /* per page: its card piece's chunk, NULL in RAM */
   uint32_t *piece; /* per page: the piece in that chunk */
   Slot **slot;     /* per page on the card: the window's own view of it */
   Show *shows;
   uint32_t show_count, show_cap;
} Paged;

static struct {
   Map windows; /* window address -> Paged */
   Chunk **chunks;
   uint32_t chunk_count;
   uint64_t card_bytes, moves, repaired;
   struct Queued {
      Paged *p;
      uint32_t page;
      bool card;
   } *queue;
   uint32_t queue_count, queue_cap;
} paging;

static uint32_t
card_type(const Device *d)
{
   const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   for (uint32_t t = 0; t < d->memory.memoryTypeCount; t++)
      if ((d->memory.memoryTypes[t].propertyFlags & want) == want)
         return t;
   return UINT32_MAX;
}

static VKAPI_ATTR VkResult VKAPI_CALL layer_AllocateMemory(VkDevice, const VkMemoryAllocateInfo *,
                                                           const VkAllocationCallbacks *, VkDeviceMemory *);
static VKAPI_ATTR void VKAPI_CALL layer_FreeMemory(VkDevice, VkDeviceMemory, const VkAllocationCallbacks *);

/* A pool of the layer's own on victory's device, made as crate::um's are. Without um.lock held. */
static Pool *
pool_make(Device *d, uint64_t size, uint32_t type)
{
   VkMemoryAllocateInfo info = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = size,
                                .memoryTypeIndex = type};
   VkDeviceMemory memory;
   if (layer_AllocateMemory(d->device, &info, NULL, &memory))
      return NULL;
   pthread_mutex_lock(&um.lock);
   Pool *p = map_get(&um.pools, (uint64_t)memory);
   pthread_mutex_unlock(&um.lock);
   if (!p)
      layer_FreeMemory(d->device, memory, NULL);
   return p;
}

static uint32_t
pieces_free(void)
{
   const int64_t now = now_ns();
   uint32_t n = 0;
   for (uint32_t c = 0; c < paging.chunk_count; c++)
      for (uint32_t i = 0; i < CHUNK_PAGES; i++)
         n += paging.chunks[c]->free_at[i] && paging.chunks[c]->free_at[i] <= now;
   return n;
}

/* Card chunks enough for `pages` more pieces. Without um.lock held. */
static bool
pieces_ensure(Device *d, uint32_t pages)
{
   pthread_mutex_lock(&um.lock);
   uint32_t have = pieces_free();
   pthread_mutex_unlock(&um.lock);
   const uint32_t type = card_type(d);
   while (have < pages) {
      if (type == UINT32_MAX)
         return false;
      Pool *pool = pool_make(d, CARD_CHUNK, type);
      if (!pool) {
         say(1, "paged: no chunk of card memory (%u pieces wanted)", pages - have);
         return false;
      }
      Chunk *c = calloc(1, sizeof(*c));
      c->pool = pool;
      for (uint32_t i = 0; i < CHUNK_PAGES; i++)
         c->free_at[i] = 1;
      c->free_count = CHUNK_PAGES;
      pthread_mutex_lock(&um.lock);
      c->slot = slot_take(pool);
      void *view = NULL;
      if (!c->slot || d->MapMemory(d->device, c->slot->memory, 0, CARD_CHUNK, 0, &view) || !view) {
         pthread_mutex_unlock(&um.lock);
         say(1, "paged: a chunk of card memory not mapped for copies");
         free(c);
         return false;
      }
      c->slot->refs = 1;
      c->view = view;
      paging.chunks = realloc(paging.chunks, (paging.chunk_count + 1) * sizeof(*paging.chunks));
      paging.chunks[paging.chunk_count++] = c;
      pthread_mutex_unlock(&um.lock);
      have += CHUNK_PAGES;
   }
   return true;
}

static void
piece_give(Chunk *k, uint32_t piece)
{
   k->free_at[piece] = now_ns() + REUSE_AFTER_NS;
   k->free_count++;
}

static Paged *
paged_at(uint64_t window)
{
   return window ? map_get(&paging.windows, window) : NULL;
}

/* Where page `page` of `p` is now: its pool and offset in it. */
static void
page_place(const Paged *p, uint32_t page, Pool **pool, uint64_t *offset)
{
   if (p->chunk[page]) {
      *pool = p->chunk[page]->pool;
      *offset = (uint64_t)p->piece[page] * PAGE;
   } else {
      *pool = p->ram;
      *offset = (uint64_t)page * PAGE;
   }
}

/* The alias at `at`, if it shows `pool` from `offset`. */
static Alias *
alias_showing(uint64_t at, const Pool *pool, uint64_t offset)
{
   const size_t i = alias_first(at);
   if (i >= um.alias_count)
      return NULL;
   Alias *a = &um.aliases[i];
   if (a->start > at || a->pool != pool || a->offset + (at - a->start) != offset)
      return NULL;
   return a;
}

/* A run of at most `want` free pieces next to one another in one chunk (the longest there is, up to `want`). */
static uint32_t
pieces_take_run(uint32_t want, Chunk **chunk, uint32_t *first)
{
   const int64_t now = now_ns();
   uint32_t best = 0;
   for (uint32_t c = 0; c < paging.chunk_count && best < want; c++) {
      Chunk *k = paging.chunks[c];
      if (!k->free_count)
         continue;
      for (uint32_t i = 0; i < CHUNK_PAGES && best < want;) {
         if (!(k->free_at[i] && k->free_at[i] <= now)) {
            i++;
            continue;
         }
         uint32_t n = 0;
         while (i + n < CHUNK_PAGES && n < want && k->free_at[i + n] && k->free_at[i + n] <= now)
            n++;
         if (n > best) {
            best = n;
            *chunk = k;
            *first = i;
         }
         i += n;
      }
   }
   for (uint32_t i = 0; i < best; i++)
      (*chunk)->free_at[*first + i] = 0;
   if (best)
      (*chunk)->free_count -= best;
   return best;
}

/* Whether the title address `at` shows pages [first, first + count) of `p` where they are now. */
static bool
run_shown(const Paged *p, uint32_t first, uint32_t count, uint64_t at)
{
   for (uint32_t i = 0; i < count; i++) {
      Pool *pool;
      uint64_t off;
      page_place(p, first + i, &pool, &off);
      if (!alias_showing(at + (uint64_t)i * PAGE, pool, off))
         return false;
   }
   return true;
}

/* Every title address showing pages [first, first + count) shown `to_pool` from `to_offset` instead (the
 * pages' new place, contiguous there), one alias per show; a place shown something else since is left. */
static void
shows_follow(Paged *p, uint32_t first, uint32_t count, Pool *to_pool, uint64_t to_offset)
{
   const uint64_t lo = (uint64_t)first * PAGE, hi = lo + (uint64_t)count * PAGE;
   for (uint32_t s = 0; s < p->show_count; s++) {
      const Show *sh = &p->shows[s];
      const uint64_t from = lo > sh->offset ? lo : sh->offset, to = hi < sh->offset + sh->size ? hi : sh->offset + sh->size;
      if (from >= to)
         continue;
      const uint32_t f = (uint32_t)(from / PAGE), n = (uint32_t)((to - from) / PAGE);
      const uint64_t at = sh->at + (from - sh->offset);
      if (!run_shown(p, f, n, at)) {
         /* (Some of it shown something else since: page by page, the ones still ours.) */
         for (uint32_t i = 0; i < n; i++)
            if (run_shown(p, f + i, 1, at + (uint64_t)i * PAGE)) {
               const Alias *a = &um.aliases[alias_first(at + (uint64_t)i * PAGE)];
               const uint32_t prot = (sh->prot & (PROT_READ | PROT_WRITE)) | (a->card ? 0 : ALIAS_HIDDEN);
               alias_map(p->device, to_pool, to_offset + (uint64_t)(f + i - first) * PAGE, PAGE,
                         at + (uint64_t)i * PAGE, prot);
            }
         continue;
      }
      const Alias *a = &um.aliases[alias_first(at)];
      const uint32_t prot = (sh->prot & (PROT_READ | PROT_WRITE)) | (a->card ? 0 : ALIAS_HIDDEN);
      if (alias_map(p->device, to_pool, to_offset + (uint64_t)(f - first) * PAGE, (uint64_t)n * PAGE, at, prot) !=
          VK_SUCCESS)
         say(1, "paged: title addresses of moved pages not shown again at %#llx", (unsigned long long)at);
   }
}

/* Pages [first, first + count) of `p`, all of them now in RAM, to `count` pieces next to one another in `k`
 * from `piece`; um.lock held. One handle shows the whole run at the window (each page holds a reference to it),
 * one alias per title address showing them: per-page handles ran the driver out of them in the city. */
static bool
run_up(Paged *p, uint32_t first, uint32_t count, Chunk *k, uint32_t piece)
{
   static uint8_t snapshot[RUN_PAGES * PAGE];
   const uint64_t bytes = (uint64_t)count * PAGE, lo = (uint64_t)first * PAGE;
   char *ram = p->ram_view + lo, *into = k->view + (uint64_t)piece * PAGE;
   memcpy(snapshot, ram, bytes);
   memcpy(into, snapshot, bytes);
   Slot *slot = place_card(k->pool, (uint64_t)piece * PAGE, bytes, p->window + lo);
   if (!slot)
      return false;
   slot->refs = count;
   shows_follow(p, first, count, k->pool, (uint64_t)piece * PAGE);
   /* What the title wrote into RAM while the views moved. */
   const uint64_t *was = (const uint64_t *)snapshot, *old = (const uint64_t *)ram;
   uint64_t *now = (uint64_t *)(uintptr_t)(p->window + lo);
   for (uint64_t w = 0; w < bytes / 8; w++)
      if (old[w] != was[w]) {
         now[w] = old[w];
         paging.repaired++;
      }
   for (uint32_t i = 0; i < count; i++) {
      p->chunk[first + i] = k;
      p->piece[first + i] = piece + i;
      p->slot[first + i] = slot;
   }
   paging.card_bytes += bytes;
   paging.moves += count;
   return true;
}

/* Pages [first, first + count) of `p`, all on the card, back to RAM; um.lock held. */
static bool
run_down(Paged *p, uint32_t first, uint32_t count)
{
   static uint8_t snapshot[RUN_PAGES * PAGE], again[RUN_PAGES * PAGE];
   const uint64_t bytes = (uint64_t)count * PAGE, lo = (uint64_t)first * PAGE;
   char *ram = p->ram_view + lo;
   /* (The card's pieces read once with wide copies: word by word through their uncached mapping took ~4 ms.) */
   for (uint32_t i = 0; i < count; i++)
      memcpy(snapshot + (uint64_t)i * PAGE, p->chunk[first + i]->view + (uint64_t)p->piece[first + i] * PAGE, PAGE);
   memcpy(ram, snapshot, bytes);
   if (!place(p->ram, lo, bytes, p->window + lo, PROT_READ | PROT_WRITE))
      return false;
   shows_follow(p, first, count, p->ram, lo);
   for (uint32_t i = 0; i < count; i++)
      memcpy(again + (uint64_t)i * PAGE, p->chunk[first + i]->view + (uint64_t)p->piece[first + i] * PAGE, PAGE);
   const uint64_t *was = (const uint64_t *)snapshot, *old = (const uint64_t *)again;
   uint64_t *now = (uint64_t *)ram;
   for (uint64_t w = 0; w < bytes / 8; w++)
      if (old[w] != was[w]) {
         now[w] = old[w];
         paging.repaired++;
      }
   for (uint32_t i = 0; i < count; i++) {
      Chunk *k = p->chunk[first + i];
      if (p->slot[first + i])
         slot_release(k->pool, p->slot[first + i]);
      piece_give(k, p->piece[first + i]);
      p->chunk[first + i] = NULL;
      p->slot[first + i] = NULL;
   }
   paging.card_bytes -= bytes;
   paging.moves += count;
   return true;
}

/* Pages [first, first + count) of `p` to the card (`card`) or to RAM, in runs; um.lock held. Pages already
 * there stay. A run up takes the longest run of pieces next to one another there is, and the rest after it. */
static bool
pages_move(Paged *p, uint32_t first, uint32_t count, bool card)
{
   const int64_t t0 = now_ns();
   uint32_t moved = 0;
   for (uint32_t i = 0; i < count;) {
      if (!!p->chunk[first + i] == card) {
         i++;
         continue;
      }
      uint32_t n = 1;
      while (i + n < count && n < RUN_PAGES && !!p->chunk[first + i + n] != card)
         n++;
      if (card) {
         Chunk *k = NULL;
         uint32_t piece = 0, got = pieces_take_run(n, &k, &piece);
         if (!got)
            return false;
         if (!run_up(p, first + i, got, k, piece)) {
            for (uint32_t g = 0; g < got; g++)
               piece_give(k, piece + g);
            return false;
         }
         n = got;
      } else if (!run_down(p, first + i, n)) {
         return false;
      }
      moved += n;
      i += n;
   }
   if (moved)
      say(3, "paged: %u pages %s in %.2f ms", moved, card ? "up" : "down", (now_ns() - t0) / 1e6);
   return true;
}

/* PAGED: a pool of `bytes` of pages, in RAM or on the card. Without um.lock held. */
static VkResult
paged_make(Device *d, Pool *anchor, uint64_t bytes, bool card, void **data)
{
   bytes = (bytes + PAGE - 1) & ~(PAGE - 1);
   if (!bytes)
      return VK_ERROR_MEMORY_MAP_FAILED;
   const uint32_t pages = (uint32_t)(bytes / PAGE);
   if (card && !pieces_ensure(d, pages))
      card = false; /* no room on the card: it starts in RAM, as RADV's falls back */
   Pool *ram = pool_make(d, bytes, anchor->type);
   if (!ram)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   char *view = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, ram->fd, 0);
   char *window = mmap(NULL, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
   if (view == MAP_FAILED || window == MAP_FAILED || !place(ram, 0, bytes, (uintptr_t)window, PROT_READ | PROT_WRITE)) {
      if (view != MAP_FAILED)
         munmap(view, bytes);
      if (window != MAP_FAILED)
         munmap(window, bytes);
      layer_FreeMemory(d->device, ram->memory, NULL);
      return VK_ERROR_MEMORY_MAP_FAILED;
   }
   Paged *p = calloc(1, sizeof(*p));
   p->window = (uintptr_t)window;
   p->size = bytes;
   p->pages = pages;
   p->device = d;
   p->ram = ram;
   p->ram_view = view;
   p->chunk = calloc(pages, sizeof(*p->chunk));
   p->piece = calloc(pages, sizeof(*p->piece));
   p->slot = calloc(pages, sizeof(*p->slot));
   pthread_mutex_lock(&um.lock);
   map_put(&paging.windows, p->window, p);
   if (card && !pages_move(p, 0, pages, true))
      say(1, "paged: a pool asked for on the card starts in RAM, in part");
   pthread_mutex_unlock(&um.lock);
   say(2, "paged: %llu KiB at %p%s", (unsigned long long)(bytes >> 10), window, card ? ", on the card" : "");
   *data = window;
   return VK_SUCCESS;
}

/* show_as: pages of a paged pool shown at a title address; um.lock held. */
static VkResult
paged_show(Paged *p, uint64_t offset, uint64_t size, uint64_t at, uint32_t prot)
{
   if (size == VK_WHOLE_SIZE)
      size = p->size - offset;
   if (!size || ((offset | size) & (PAGE - 1)) || (at & (SMALL - 1)) || offset + size > p->size)
      return VK_ERROR_MEMORY_MAP_FAILED;
   /* One alias per run of pages next to one another where they are (RAM: the whole show at once). */
   for (uint64_t o = 0; o < size;) {
      Pool *pool;
      uint64_t off;
      page_place(p, (uint32_t)((offset + o) / PAGE), &pool, &off);
      uint64_t n = PAGE;
      while (o + n < size) {
         Pool *next_pool;
         uint64_t next_off;
         page_place(p, (uint32_t)((offset + o + n) / PAGE), &next_pool, &next_off);
         if (next_pool != pool || next_off != off + n)
            break;
         n += PAGE;
      }
      VkResult r = alias_map(p->device, pool, off, n, at + o, prot);
      if (r)
         return r;
      o += n;
   }
   if (p->show_count == p->show_cap) {
      p->show_cap = p->show_cap ? p->show_cap * 2 : 16;
      p->shows = realloc(p->shows, p->show_cap * sizeof(*p->shows));
   }
   p->shows[p->show_count++] = (Show){at, offset, size, prot};
   return VK_SUCCESS;
}

/* PLACE: pages of `p` to the card or to RAM, now or with the next commit; `p` NULL commits. */
static VkResult
paged_place(Device *d, uint64_t window, uint64_t offset, uint64_t size, uint32_t prot)
{
   const bool card = prot & ON_CARD_BIT, later = prot & ALIAS_HIDDEN;
   if (!window) {
      /* Commit: the queued moves, card ones after room was made for them. */
      pthread_mutex_lock(&um.lock);
      uint32_t up = 0;
      for (uint32_t i = 0; i < paging.queue_count; i++)
         up += paging.queue[i].card;
      pthread_mutex_unlock(&um.lock);
      if (up)
         pieces_ensure(d, up);
      /* um.lock taken for one page at a time: the title's maps go on between (a wave of 128 moves held it
       * ~140 ms in one piece). */
      pthread_mutex_lock(&um.lock);
      struct Queued *queue = paging.queue;
      const uint32_t n = paging.queue_count;
      paging.queue = NULL;
      paging.queue_count = paging.queue_cap = 0;
      pthread_mutex_unlock(&um.lock);
      bool all = true;
      for (uint32_t i = 0; i < n; i++) {
         pthread_mutex_lock(&um.lock);
         Paged *p = queue[i].p;
         /* (A pool gone since: paged_gone took its entries out of the queue it saw, not out of this copy.) */
         bool live = false;
         for (size_t w = 0; !live && w < paging.windows.cap; w++)
            live = paging.windows.values && paging.windows.values[w] == p;
         if (live)
            all &= pages_move(p, queue[i].page, 1, queue[i].card);
         pthread_mutex_unlock(&um.lock);
      }
      free(queue);
      return all ? VK_SUCCESS : VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }
   pthread_mutex_lock(&um.lock);
   Paged *p = paged_at(window);
   if (size == VK_WHOLE_SIZE && p)
      size = p->size - offset;
   if (!p || ((offset | size) & (PAGE - 1)) || offset + size > p->size) {
      pthread_mutex_unlock(&um.lock);
      return VK_ERROR_MEMORY_MAP_FAILED;
   }
   const uint32_t first = (uint32_t)(offset / PAGE), count = (uint32_t)(size / PAGE);
   if (later) {
      for (uint32_t i = 0; i < count; i++) {
         if (paging.queue_count == paging.queue_cap) {
            paging.queue_cap = paging.queue_cap ? paging.queue_cap * 2 : 256;
            paging.queue = realloc(paging.queue, paging.queue_cap * sizeof(*paging.queue));
         }
         paging.queue[paging.queue_count++] = (struct Queued){p, first + i, card};
      }
      pthread_mutex_unlock(&um.lock);
      return VK_SUCCESS;
   }
   uint32_t up = 0;
   for (uint32_t i = 0; card && i < count; i++)
      up += !p->chunk[first + i];
   pthread_mutex_unlock(&um.lock);
   if (up && !pieces_ensure(d, up))
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   /* In runs of at most 128 pages (8 MiB), um.lock let go between them. */
   bool all = true;
   for (uint32_t i = 0; all && i < count; i += 128) {
      pthread_mutex_lock(&um.lock);
      all = paged_at(window) == p && pages_move(p, first + i, count - i < 128 ? count - i : 128, card);
      pthread_mutex_unlock(&um.lock);
   }
   return all ? VK_SUCCESS : VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

/* USAGE: [0] the card's memory (budget), [1] of it in use, [2] paged bytes on the card, [3] moves. */
static VkResult
paged_usage(Device *d, uint64_t *out)
{
   if (!out)
      return VK_ERROR_MEMORY_MAP_FAILED;
   VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
   VkPhysicalDeviceMemoryProperties2 props = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &budget};
   if (!d->instance->GetPhysicalDeviceMemoryProperties2)
      return VK_ERROR_FEATURE_NOT_PRESENT;
   d->instance->GetPhysicalDeviceMemoryProperties2(d->physical, &props);
   uint64_t total = 0, used = 0;
   for (uint32_t h = 0; h < props.memoryProperties.memoryHeapCount; h++)
      if (props.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
         total += budget.heapBudget[h] ? budget.heapBudget[h] : props.memoryProperties.memoryHeaps[h].size;
         used += budget.heapUsage[h];
      }
   pthread_mutex_lock(&um.lock);
   out[0] = total;
   out[1] = used < total ? used : total;
   out[2] = paging.card_bytes;
   out[3] = paging.moves;
   pthread_mutex_unlock(&um.lock);
   return total ? VK_SUCCESS : VK_ERROR_FEATURE_NOT_PRESENT;
}

/* vkUnmapMemory2 with PAGED: the pool goes, its pages from every place. */
static VkResult
paged_gone(Device *d, uint64_t window)
{
   pthread_mutex_lock(&um.lock);
   Paged *p = map_take(&paging.windows, window);
   if (!p) {
      pthread_mutex_unlock(&um.lock);
      return VK_ERROR_MEMORY_MAP_FAILED;
   }
   for (uint32_t i = 0; i < paging.queue_count;)
      if (paging.queue[i].p == p)
         paging.queue[i] = paging.queue[--paging.queue_count];
      else
         i++;
   for (uint32_t page = 0; page < p->pages; page++) {
      Pool *pool;
      uint64_t off;
      page_place(p, page, &pool, &off);
      for (uint32_t s = 0; s < p->show_count; s++) {
         const Show *sh = &p->shows[s];
         const uint64_t po = (uint64_t)page * PAGE;
         if (po < sh->offset || po >= sh->offset + sh->size)
            continue;
         const uint64_t at = sh->at + (po - sh->offset);
         if (alias_showing(at, pool, off))
            alias_drop(at, at + PAGE, true);
      }
      if (p->chunk[page]) {
         if (p->slot[page])
            slot_release(p->chunk[page]->pool, p->slot[page]);
         piece_give(p->chunk[page], p->piece[page]);
         paging.card_bytes -= PAGE;
      }
   }
   pthread_mutex_unlock(&um.lock);
   munmap((void *)(uintptr_t)p->window, p->size);
   munmap(p->ram_view, p->size);
   layer_FreeMemory(d->device, p->ram->memory, NULL);
   free(p->chunk);
   free(p->piece);
   free(p->slot);
   free(p->shows);
   free(p);
   return VK_SUCCESS;
}

static VkResult alias_call_locked(Device *d, VkDeviceMemory memory, uint64_t offset, uint64_t size,
                                  const AliasInfo *alias, void **data);

static VkResult
alias_call(Device *d, VkDeviceMemory memory, uint64_t offset, uint64_t size, const AliasInfo *alias, void **data)
{
   VkResult r = alias_call_locked(d, memory, offset, size, alias, data);
   graves_free();
   return r;
}

static VkResult
alias_call_locked(Device *d, VkDeviceMemory memory, uint64_t offset, uint64_t size, const AliasInfo *alias, void **data)
{
   /* Paged pools first: some of their calls allocate, which takes um.lock itself. */
   if (alias->protection & PAGED_BIT) {
      pthread_mutex_lock(&um.lock);
      Pool *anchor = map_get(&um.pools, (uint64_t)memory);
      pthread_mutex_unlock(&um.lock);
      return anchor ? paged_make(d, anchor, size, alias->protection & ON_CARD_BIT, data) : VK_ERROR_MEMORY_MAP_FAILED;
   }
   if (alias->protection & PLACE_BIT)
      return paged_place(d, alias->size, offset, size, alias->protection);
   if (alias->protection & USAGE_BIT)
      return paged_usage(d, (uint64_t *)alias->pAddress);
   if (alias->size && !(alias->protection & (ALIAS_SPACE | ALIAS_REVEAL))) {
      pthread_mutex_lock(&um.lock);
      Paged *p = paged_at(alias->size);
      VkResult r = p ? paged_show(p, offset, size, (uintptr_t)alias->pAddress, alias->protection)
                     : VK_ERROR_MEMORY_MAP_FAILED;
      pthread_mutex_unlock(&um.lock);
      if (data && r == VK_SUCCESS)
         *data = alias->pAddress;
      return r;
   }
   const uint64_t at = (uintptr_t)alias->pAddress;
   VkResult r;
   pthread_mutex_lock(&um.lock);
   if (alias->protection & ALIAS_SPACE) {
      if (!size || ((size | at) & (SMALL - 1)) || (um.space_end && (um.space_start != at || um.space_end != at + size)))
         r = VK_ERROR_MEMORY_MAP_FAILED;
      else {
         um.space_start = at;
         um.space_end = at + size;
         um.space_declared = now_ns();
         r = VK_SUCCESS;
         say(1, "title space %#llx-%#llx", (unsigned long long)at, (unsigned long long)(at + size));
      }
   } else if (alias->protection & ALIAS_REVEAL) {
      r = alias_reveal(at, size);
   } else {
      Pool *p = map_get(&um.pools, (uint64_t)memory);
      if (!p) {
         r = VK_ERROR_MEMORY_MAP_FAILED;
      } else {
         if (size == VK_WHOLE_SIZE)
            size = p->size - offset;
         r = alias_map(d, p, offset, size, at, alias->protection);
      }
   }
   pthread_mutex_unlock(&um.lock);
   if (data && r == VK_SUCCESS)
      *data = alias->pAddress;
   return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_MapMemory2(VkDevice device, const VkMemoryMapInfo *info, void **data)
{
   Device *d = device_of(device);
   const AliasInfo *alias = find(info->pNext, STYPE_MEMORY_ALIAS_INFO);
   if (alias && d->um)
      return alias_call(d, info->memory, info->offset, info->size, alias, data);
   pthread_mutex_lock(&um.lock);
   Mirror *m = map_get(&um.mirrors, (uint64_t)info->memory);
   pthread_mutex_unlock(&um.lock);
   if (m) {
      *data = (void *)(uintptr_t)(m->start + info->offset);
      return VK_SUCCESS;
   }
   if (d->MapMemory2)
      return d->MapMemory2(device, info, data);
   /* A loader older than Vulkan 1.4 may give the layer below no vkMapMemory2. */
   if (info->flags)
      return VK_ERROR_MEMORY_MAP_FAILED;
   return d->MapMemory(device, info->memory, info->offset, info->size, 0, data);
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_UnmapMemory2(VkDevice device, const VkMemoryUnmapInfo *info)
{
   Device *d = device_of(device);
   const AliasInfo *alias = find(info->pNext, STYPE_MEMORY_ALIAS_INFO);
   if (alias && d->um && (alias->protection & PAGED_BIT)) {
      VkResult r = paged_gone(d, (uintptr_t)alias->pAddress);
      graves_free();
      return r;
   }
   if (alias && d->um) {
      pthread_mutex_lock(&um.lock);
      VkResult r = alias_unmap((uintptr_t)alias->pAddress, alias->size);
      pthread_mutex_unlock(&um.lock);
      graves_free();
      return r;
   }
   pthread_mutex_lock(&um.lock);
   Mirror *m = map_get(&um.mirrors, (uint64_t)info->memory);
   pthread_mutex_unlock(&um.lock);
   if (m)
      return VK_SUCCESS;
   if (d->UnmapMemory2)
      return d->UnmapMemory2(device, info);
   d->UnmapMemory(device, info->memory);
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_MapMemory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size,
                VkMemoryMapFlags flags, void **data)
{
   Device *d = device_of(device);
   pthread_mutex_lock(&um.lock);
   Mirror *m = map_get(&um.mirrors, (uint64_t)memory);
   pthread_mutex_unlock(&um.lock);
   if (m) {
      *data = (void *)(uintptr_t)(m->start + offset);
      return VK_SUCCESS;
   }
   return d->MapMemory(device, memory, offset, size, flags, data);
}

static VKAPI_ATTR void VKAPI_CALL
layer_UnmapMemory(VkDevice device, VkDeviceMemory memory)
{
   Device *d = device_of(device);
   pthread_mutex_lock(&um.lock);
   Mirror *m = map_get(&um.mirrors, (uint64_t)memory);
   pthread_mutex_unlock(&um.lock);
   if (!m)
      d->UnmapMemory(device, memory);
}

static VKAPI_ATTR void VKAPI_CALL
layer_GetDeviceMemoryCommitment(VkDevice device, VkDeviceMemory memory, VkDeviceSize *committed)
{
   Device *d = device_of(device);
   pthread_mutex_lock(&um.lock);
   Mirror *m = map_get(&um.mirrors, (uint64_t)memory);
   pthread_mutex_unlock(&um.lock);
   if (m)
      *committed = 0;
   else
      d->GetDeviceMemoryCommitment(device, memory, committed);
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_GetMemoryHostPointerPropertiesEXT(VkDevice device, VkExternalMemoryHandleTypeFlagBits type, const void *pointer,
                                        VkMemoryHostPointerPropertiesEXT *props)
{
   Device *d = device_of(device);
   pthread_mutex_lock(&um.lock);
   const bool mirror = d->bind_queue && in_space((uintptr_t)pointer, 1);
   pthread_mutex_unlock(&um.lock);
   if (mirror) {
      props->memoryTypeBits = 0;
      for (uint32_t t = 0; t < d->memory.memoryTypeCount; t++)
         if (d->memory.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
            props->memoryTypeBits |= 1u << t;
      return VK_SUCCESS;
   }
   return d->GetMemoryHostPointerPropertiesEXT(device, type, pointer, props);
}

/* ------------------------------------------------------------------------ */
/* Buffers over host memory become sparse                                   */

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateBuffer(VkDevice device, const VkBufferCreateInfo *info, const VkAllocationCallbacks *alloc,
                   VkBuffer *out)
{
   Device *d = device_of(device);
   const VkExternalMemoryBufferCreateInfo *external =
      find(info->pNext, VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO);
   if (d->bind_queue && (external || info->size >= (1ull << 30)))
      say(3, "buffer of %#llx bytes, flags %#x, external %#x", (unsigned long long)info->size, info->flags,
          external ? external->handleTypes : 0);
   /* Wine's winevulkan takes the host-allocation handle type off the buffer
    * vkd3d-proton makes for a heap opened on an address, so the windows on title
    * memory (crate::um opens 3.75 GiB at a time) are known by their size. Any
    * buffer this large is made sparse; one bound to real memory is bound whole. */
   const bool host = external && (external->handleTypes & VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT);
   if (!d->bind_queue || !(host || info->size >= SPARSE_AT_LEAST) ||
       (info->flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) || (info->size & (PAGE - 1)))
      return d->CreateBuffer(device, info, alloc, out);
   /* Its memory may be title memory: a buffer whose pages the layer binds. The
    * external-memory structure goes, the rest of the chain stays. */
   VkBufferCreateInfo patched = *info;
   patched.flags |=
      VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT | VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
   const VkBaseInStructure *rest[16];
   uint32_t n = 0;
   for (const VkBaseInStructure *s = info->pNext; s && n < 16; s = s->pNext)
      if (s->sType != VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO)
         rest[n++] = s;
   /* Relinked through copies of the structures we know the size of. */
   VkBufferUsageFlags2CreateInfo usage2;
   VkBufferDeviceAddressCreateInfoEXT address;
   VkBufferOpaqueCaptureAddressCreateInfo capture;
   const VkBaseInStructure *head = NULL;
   VkBaseInStructure *tail = NULL;
   bool unknown = false;
   for (uint32_t i = 0; i < n; i++) {
      VkBaseInStructure *copy;
      switch (rest[i]->sType) {
      case VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO:
         usage2 = *(const VkBufferUsageFlags2CreateInfo *)rest[i];
         copy = (VkBaseInStructure *)&usage2;
         break;
      case VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_CREATE_INFO_EXT:
         address = *(const VkBufferDeviceAddressCreateInfoEXT *)rest[i];
         copy = (VkBaseInStructure *)&address;
         break;
      case VK_STRUCTURE_TYPE_BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO:
         capture = *(const VkBufferOpaqueCaptureAddressCreateInfo *)rest[i];
         copy = (VkBaseInStructure *)&capture;
         break;
      default:
         unknown = true;
         copy = NULL;
      }
      if (!copy)
         continue;
      copy->pNext = NULL;
      if (tail)
         tail->pNext = copy;
      else
         head = copy;
      tail = copy;
   }
   if (unknown)
      say(1, "a buffer over host memory carries a structure the layer drops");
   patched.pNext = head;
   VkResult r = d->CreateBuffer(device, &patched, alloc, out);
   if (r) {
      say(1, "a sparse buffer over host memory not made (%d); the plain one is", r);
      return d->CreateBuffer(device, info, alloc, out);
   }
   pthread_mutex_lock(&um.lock);
   map_put(&d->buffers, (uint64_t)*out, (void *)(uintptr_t)(info->size + 1));
   pthread_mutex_unlock(&um.lock);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
layer_DestroyBuffer(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks *alloc)
{
   Device *d = device_of(device);
   if (buffer && d->bind_queue) {
      pthread_mutex_lock(&um.lock);
      if (map_take(&d->buffers, (uint64_t)buffer))
         window_remove(d, buffer);
      pthread_mutex_unlock(&um.lock);
   }
   d->DestroyBuffer(device, buffer, alloc);
}

static bool
converted(Device *d, VkBuffer buffer)
{
   if (!d->bind_queue)
      return false;
   pthread_mutex_lock(&um.lock);
   bool found = map_get(&d->buffers, (uint64_t)buffer) != NULL;
   pthread_mutex_unlock(&um.lock);
   return found;
}

static uint32_t
all_types(Device *d)
{
   return (1u << d->memory.memoryTypeCount) - 1;
}

static VKAPI_ATTR void VKAPI_CALL
layer_GetBufferMemoryRequirements(VkDevice device, VkBuffer buffer, VkMemoryRequirements *req)
{
   Device *d = device_of(device);
   d->GetBufferMemoryRequirements(device, buffer, req);
   if (converted(d, buffer))
      req->memoryTypeBits = all_types(d);
}

static VKAPI_ATTR void VKAPI_CALL
layer_GetBufferMemoryRequirements2(VkDevice device, const VkBufferMemoryRequirementsInfo2 *info,
                                   VkMemoryRequirements2 *req)
{
   Device *d = device_of(device);
   d->GetBufferMemoryRequirements2(device, info, req);
   if (converted(d, info->buffer))
      req->memoryRequirements.memoryTypeBits = all_types(d);
}

/* Binds a converted buffer whole to real memory, as vkBindBufferMemory would. */
static VkResult
bind_whole(Device *d, VkBuffer buffer, uint64_t size, VkDeviceMemory memory, uint64_t offset)
{
   VkSparseMemoryBind bind = {.resourceOffset = 0, .size = size, .memory = memory, .memoryOffset = offset};
   VkSparseBufferMemoryBindInfo buffer_bind = {buffer, 1, &bind};
   pthread_mutex_lock(&d->bind_lock);
   const uint64_t value = d->bound_value + 1;
   VkTimelineSemaphoreSubmitInfo timeline = {
      .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
      .signalSemaphoreValueCount = 1,
      .pSignalSemaphoreValues = &value,
   };
   VkBindSparseInfo info = {
      .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
      .pNext = &timeline,
      .bufferBindCount = 1,
      .pBufferBinds = &buffer_bind,
      .signalSemaphoreCount = 1,
      .pSignalSemaphores = &d->bound,
   };
   VkResult r = d->QueueBindSparse(d->bind_queue, 1, &info, VK_NULL_HANDLE);
   if (!r)
      d->bound_value = value;
   pthread_mutex_unlock(&d->bind_lock);
   return r;
}

static VkResult
bind_one(Device *d, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset)
{
   pthread_mutex_lock(&um.lock);
   uintptr_t size = (uintptr_t)map_get(&d->buffers, (uint64_t)buffer);
   Mirror *m = size ? map_get(&um.mirrors, (uint64_t)memory) : NULL;
   VkResult r = VK_SUCCESS;
   if (m) {
      window_add(d, buffer, m->start + offset, size - 1);
   } else if (size) {
      r = bind_whole(d, buffer, (size - 1 + PAGE - 1) & ~(PAGE - 1), memory, offset);
   }
   pthread_mutex_unlock(&um.lock);
   return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_BindBufferMemory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset)
{
   Device *d = device_of(device);
   if (converted(d, buffer))
      return bind_one(d, buffer, memory, offset);
   return d->BindBufferMemory(device, buffer, memory, offset);
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_BindBufferMemory2(VkDevice device, uint32_t count, const VkBindBufferMemoryInfo *infos)
{
   Device *d = device_of(device);
   bool any = false;
   for (uint32_t i = 0; i < count && !any; i++)
      any = converted(d, infos[i].buffer);
   if (!any)
      return d->BindBufferMemory2(device, count, infos);
   VkResult result = VK_SUCCESS;
   for (uint32_t i = 0; i < count; i++) {
      VkResult r = converted(d, infos[i].buffer) ? bind_one(d, infos[i].buffer, infos[i].memory, infos[i].memoryOffset)
                                                 : d->BindBufferMemory2(device, 1, &infos[i]);
      VkBindMemoryStatus *status = (VkBindMemoryStatus *)find(infos[i].pNext, VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS);
      if (status && status->pResult)
         *status->pResult = r;
      if (r)
         result = r;
   }
   return result;
}

/* ------------------------------------------------------------------------ */
/* Submissions wait for the layer's binds                                   */

static Queue *
queue_of(Device *d, VkQueue queue)
{
   for (uint32_t q = 0; q < d->queue_count; q++)
      if (d->queues[q].queue == queue)
         return &d->queues[q];
   VkSemaphoreTypeCreateInfo type = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
   };
   VkSemaphoreCreateInfo sem = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &type};
   VkSemaphore done;
   if (d->CreateSemaphore(d->device, &sem, NULL, &done))
      return NULL;
   if (d->queue_count == d->queue_cap) {
      d->queue_cap = d->queue_cap ? d->queue_cap * 2 : 8;
      d->queues = realloc(d->queues, d->queue_cap * sizeof(*d->queues));
   }
   d->queues[d->queue_count] = (Queue){queue, done, 0};
   return &d->queues[d->queue_count++];
}

/* Whether this submission will wait for binds the card has not done yet. */
static void
count_wait(Device *d, uint64_t bound)
{
   um.counts[C_SUBMITS]++;
   uint64_t reached = 0;
   if (bound && !d->GetSemaphoreCounterValue(d->device, d->bound, &reached) && reached < bound)
      um.counts[C_WAITED]++;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_QueueSubmit2(VkQueue queue, uint32_t count, const VkSubmitInfo2 *submits, VkFence fence)
{
   Device *d = device_of(queue);
   if (!d->bind_queue)
      return d->QueueSubmit2(queue, count, submits, fence);
   pthread_mutex_lock(&um.lock);
   flush(d);
   Queue *q = queue_of(d, queue);
   const uint64_t bound = bound_now(d);
   const uint64_t done = q ? ++q->value : 0;
   count_wait(d, bound);
   pthread_mutex_unlock(&um.lock);
   if (!q)
      return d->QueueSubmit2(queue, count, submits, fence);

   VkSubmitInfo2 *copy = calloc(count ? count : 1, sizeof(*copy));
   memcpy(copy, submits, count * sizeof(*copy));
   uint32_t n = count;
   if (!n) {
      copy[0] = (VkSubmitInfo2){.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
      n = 1;
   }
   VkSemaphoreSubmitInfo *waits = NULL, *signals = NULL;
   if (bound) {
      waits = calloc(copy[0].waitSemaphoreInfoCount + 1, sizeof(*waits));
      memcpy(waits, copy[0].pWaitSemaphoreInfos, copy[0].waitSemaphoreInfoCount * sizeof(*waits));
      waits[copy[0].waitSemaphoreInfoCount] = (VkSemaphoreSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = d->bound,
         .value = bound,
         .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      };
      copy[0].pWaitSemaphoreInfos = waits;
      copy[0].waitSemaphoreInfoCount++;
   }
   VkSubmitInfo2 *last = &copy[n - 1];
   signals = calloc(last->signalSemaphoreInfoCount + 1, sizeof(*signals));
   memcpy(signals, last->pSignalSemaphoreInfos, last->signalSemaphoreInfoCount * sizeof(*signals));
   signals[last->signalSemaphoreInfoCount] = (VkSemaphoreSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = q->done,
      .value = done,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   last->pSignalSemaphoreInfos = signals;
   last->signalSemaphoreInfoCount++;
   VkResult r = d->QueueSubmit2(queue, n, copy, fence);
   free(waits);
   free(signals);
   free(copy);
   return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_QueueSubmit(VkQueue queue, uint32_t count, const VkSubmitInfo *submits, VkFence fence)
{
   Device *d = device_of(queue);
   if (!d->bind_queue)
      return d->QueueSubmit(queue, count, submits, fence);
   pthread_mutex_lock(&um.lock);
   flush(d);
   Queue *q = queue_of(d, queue);
   const uint64_t bound = bound_now(d);
   const uint64_t done = q ? ++q->value : 0;
   count_wait(d, bound);
   pthread_mutex_unlock(&um.lock);
   if (!q)
      return d->QueueSubmit(queue, count, submits, fence);
   /* One submission of its own before and after, around the caller's. */
   VkResult r;
   if (bound) {
      const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
      VkTimelineSemaphoreSubmitInfo timeline = {
         .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
         .waitSemaphoreValueCount = 1,
         .pWaitSemaphoreValues = &bound,
      };
      VkSubmitInfo wait = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .pNext = &timeline,
         .waitSemaphoreCount = 1,
         .pWaitSemaphores = &d->bound,
         .pWaitDstStageMask = &stage,
      };
      if ((r = d->QueueSubmit(queue, 1, &wait, VK_NULL_HANDLE)))
         return r;
   }
   if ((r = d->QueueSubmit(queue, count, submits, VK_NULL_HANDLE)))
      return r;
   VkTimelineSemaphoreSubmitInfo timeline = {
      .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
      .signalSemaphoreValueCount = 1,
      .pSignalSemaphoreValues = &done,
   };
   VkSubmitInfo signal = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .pNext = &timeline,
      .signalSemaphoreCount = 1,
      .pSignalSemaphores = &q->done,
   };
   return d->QueueSubmit(queue, 1, &signal, fence);
}

/* ------------------------------------------------------------------------ */
/* Dispatch                                                                 */

static PFN_vkVoidFunction device_function(const char *name);

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
layer_GetDeviceProcAddr(VkDevice device, const char *name)
{
   PFN_vkVoidFunction f = device_function(name);
   if (f)
      return f;
   Device *d = device_of(device);
   return d ? d->gdpa(device, name) : NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL layer_GetInstanceProcAddr(VkInstance instance, const char *name);

static PFN_vkVoidFunction
device_function(const char *name)
{
#define D(api, fn)                                                                                                    \
   if (!strcmp(name, api))                                                                                            \
      return (PFN_vkVoidFunction)fn;
   D("vkGetDeviceProcAddr", layer_GetDeviceProcAddr)
   D("vkDestroyDevice", layer_DestroyDevice)
   D("vkAllocateMemory", layer_AllocateMemory)
   D("vkFreeMemory", layer_FreeMemory)
   D("vkMapMemory", layer_MapMemory)
   D("vkUnmapMemory", layer_UnmapMemory)
   D("vkMapMemory2", layer_MapMemory2)
   D("vkMapMemory2KHR", layer_MapMemory2)
   D("vkUnmapMemory2", layer_UnmapMemory2)
   D("vkUnmapMemory2KHR", layer_UnmapMemory2)
   D("vkGetDeviceMemoryCommitment", layer_GetDeviceMemoryCommitment)
   D("vkGetMemoryHostPointerPropertiesEXT", layer_GetMemoryHostPointerPropertiesEXT)
   D("vkCreateBuffer", layer_CreateBuffer)
   D("vkDestroyBuffer", layer_DestroyBuffer)
   D("vkGetBufferMemoryRequirements", layer_GetBufferMemoryRequirements)
   D("vkGetBufferMemoryRequirements2", layer_GetBufferMemoryRequirements2)
   D("vkGetBufferMemoryRequirements2KHR", layer_GetBufferMemoryRequirements2)
   D("vkBindBufferMemory", layer_BindBufferMemory)
   D("vkBindBufferMemory2", layer_BindBufferMemory2)
   D("vkBindBufferMemory2KHR", layer_BindBufferMemory2)
   D("vkQueueSubmit", layer_QueueSubmit)
   D("vkQueueSubmit2", layer_QueueSubmit2)
   D("vkQueueSubmit2KHR", layer_QueueSubmit2)
   D("vkCreateComputePipelines", layer_CreateComputePipelines)
   D("vkCreateGraphicsPipelines", layer_CreateGraphicsPipelines)
#undef D
   return NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
layer_GetInstanceProcAddr(VkInstance instance, const char *name)
{
   if (!strcmp(name, "vkGetInstanceProcAddr"))
      return (PFN_vkVoidFunction)layer_GetInstanceProcAddr;
   if (!strcmp(name, "vkCreateInstance"))
      return (PFN_vkVoidFunction)layer_CreateInstance;
   if (!strcmp(name, "vkDestroyInstance"))
      return (PFN_vkVoidFunction)layer_DestroyInstance;
   if (!strcmp(name, "vkCreateDevice"))
      return (PFN_vkVoidFunction)layer_CreateDevice;
   if (!strcmp(name, "vkEnumerateDeviceExtensionProperties"))
      return (PFN_vkVoidFunction)layer_EnumerateDeviceExtensionProperties;
   PFN_vkVoidFunction f = device_function(name);
   if (f)
      return f;
   Instance *i = instance ? instance_of(instance) : NULL;
   return i ? i->gipa(instance, name) : NULL;
}

EXPORT VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *v)
{
   if (v->loaderLayerInterfaceVersion > 2)
      v->loaderLayerInterfaceVersion = 2;
   v->pfnGetInstanceProcAddr = layer_GetInstanceProcAddr;
   v->pfnGetDeviceProcAddr = layer_GetDeviceProcAddr;
   v->pfnGetPhysicalDeviceProcAddr = NULL;
   return VK_SUCCESS;
}

EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
victory_um_GetInstanceProcAddr(VkInstance instance, const char *name)
{
   return layer_GetInstanceProcAddr(instance, name);
}

EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
victory_um_GetDeviceProcAddr(VkDevice device, const char *name)
{
   return layer_GetDeviceProcAddr(device, name);
}
