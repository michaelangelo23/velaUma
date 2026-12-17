#ifndef DMA_ARENA_H
#define DMA_ARENA_H

#include "vkCtx.h"
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int            memFd;
    int            dmaBufFd;
    void          *hostPtr;
    size_t         bytes;
    VkBuffer       buf;
    VkDeviceMemory mem;
    uint32_t       memTypeIdx;
    VkMemoryPropertyFlags memFlags;
    bool           dedicated;
} DmaArena;

/* Create sealed memfd -> /dev/udmabuf -> RADV DMA-BUF imported buffer (WB CPU + snooped GTT). */
int dmaArenaInit(const VkCtx *ctx, size_t bytes, VkBufferUsageFlags usage, DmaArena *out);

/* Bracket CPU reads/writes on DMA-BUF with DMA_BUF_IOCTL_SYNC flags (retries EINTR/EAGAIN). */
int dmaArenaSync(const DmaArena *arena, uint64_t syncFlags);

/* Release Vulkan buffer/memory, munmap memfd mapping, and close memFd/dmaBufFd. */
void dmaArenaDestroy(const VkCtx *ctx, DmaArena *arena);

#endif
