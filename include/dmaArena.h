#ifndef DMA_ARENA_H
#define DMA_ARENA_H

#include "vkCtx.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int                   memFd;
    int                   dmaBufFd;
    void                 *hostPtr;
    size_t                logicalBytes;
    size_t                backingBytes;
    VkBuffer              buf;
    VkDeviceMemory        mem;
    uint32_t              memTypeIdx;
    VkMemoryPropertyFlags memFlags;
    bool                  dedicated;
    bool                  initialized;
} DmaArena;

#define DMA_ARENA_INIT { .memFd = -1, .dmaBufFd = -1 }

/* Create shrink-sealed memfd -> /dev/udmabuf -> RADV DMA-BUF imported buffer. */
int dmaArenaInit(const VkCtx *ctx, size_t bytes, VkBufferUsageFlags usage, DmaArena *out);

/* Bracket CPU access on DMA-BUF with DMA_BUF_IOCTL_SYNC flags (bounded EINTR/EAGAIN retry). */
int dmaArenaSync(const DmaArena *arena, uint64_t syncFlags);

/* Release Vulkan objects, munmap memfd mapping, and close memFd/dmaBufFd. */
void dmaArenaDestroy(const VkCtx *ctx, DmaArena *arena);

#endif
