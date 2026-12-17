#define _GNU_SOURCE
#include "dmaArena.h"
#include "velaTypes.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/dma-buf.h>
#include <linux/memfd.h>
#include <linux/udmabuf.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

enum {
    DMA_IOCTL_MAX_RETRIES = 64
};

static int xioctl(int fd, unsigned long req, void *arg) {
    int rc;
    for (int i = 0; i < DMA_IOCTL_MAX_RETRIES; i++) {
        rc = ioctl(fd, req, arg);
        if (rc >= 0 || (errno != EINTR && errno != EAGAIN)) {
            return rc;
        }
    }
    return -1;
}

static size_t runtimePageSize(void) {
    long ps = sysconf(_SC_PAGESIZE);
    return (ps > 0) ? (size_t)ps : (size_t)VELA_PAGE_BYTES;
}

static void resetArenaStruct(DmaArena *a) {
    memset(a, 0, sizeof(*a));
    a->memFd = -1;
    a->dmaBufFd = -1;
}

static int queryExtBufSupport(const VkCtx *ctx, VkBufferUsageFlags usage) {
    VkPhysicalDeviceExternalBufferInfo extInfo = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
        .usage = usage,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
    };
    VkExternalBufferProperties extProps = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES
    };
    vkGetPhysicalDeviceExternalBufferProperties(ctx->physDev, &extInfo, &extProps);

    VkExternalMemoryFeatureFlags feat = extProps.externalMemoryProperties.externalMemoryFeatures;
    if ((feat & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) == 0) {
        fprintf(stderr, "[FAIL] DMA-BUF buffer import not supported for usage=0x%x\n", usage);
        return -1;
    }
    return 0;
}

int dmaArenaInit(const VkCtx *ctx, size_t bytes, VkBufferUsageFlags usage, DmaArena *out) {
    if (!out) return -1;
    resetArenaStruct(out);

    size_t pageSz = runtimePageSize();
    if (!ctx || !ctx->dev || bytes == 0 || (bytes % pageSz) != 0) {
        return -1;
    }
    if (queryExtBufSupport(ctx, usage) != 0) {
        return -1;
    }

    VkExternalMemoryBufferCreateInfo extBufCi = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
    };
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &extBufCi,
        .size = bytes,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    if (vkCreateBuffer(ctx->dev, &bci, NULL, &out->buf) != VK_SUCCESS) {
        fprintf(stderr, "[FAIL] vkCreateBuffer (DMA-BUF) failed\n");
        return -1;
    }
    out->initialized = true;
    out->logicalBytes = bytes;

    VkMemoryDedicatedRequirements dedReq = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS
    };
    VkMemoryRequirements2 mr2 = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
        .pNext = &dedReq
    };
    VkBufferMemoryRequirementsInfo2 bmri2 = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2,
        .buffer = out->buf
    };
    vkGetBufferMemoryRequirements2(ctx->dev, &bmri2, &mr2);
    VkMemoryRequirements mr = mr2.memoryRequirements;
    bool useDedicated = (dedReq.requiresDedicatedAllocation != VK_FALSE) ||
                        (dedReq.prefersDedicatedAllocation != VK_FALSE);

    /* Checked size calculation: cover max(bytes, mr.size) rounded up to pageSz within off_t. */
    uint64_t reqU64 = (mr.size > (VkDeviceSize)bytes) ? (uint64_t)mr.size : (uint64_t)bytes;
    if (reqU64 > (uint64_t)SIZE_MAX - pageSz || reqU64 > (uint64_t)INT64_MAX - pageSz) {
        fprintf(stderr, "[FAIL] Arena size overflow\n");
        dmaArenaDestroy(ctx, out);
        return -1;
    }
    size_t backingBytes = (size_t)(((reqU64 + pageSz - 1) / pageSz) * pageSz);

    int mfd = memfd_create("velaArena", MFD_ALLOW_SEALING | MFD_CLOEXEC);
    if (mfd < 0) {
        perror("[FAIL] memfd_create");
        dmaArenaDestroy(ctx, out);
        return -1;
    }
    out->memFd = mfd;

    if (ftruncate(mfd, (off_t)backingBytes) != 0 ||
        fcntl(mfd, F_ADD_SEALS, F_SEAL_SHRINK) != 0) {
        perror("[FAIL] ftruncate/F_SEAL_SHRINK");
        dmaArenaDestroy(ctx, out);
        return -1;
    }

    void *ptr = mmap(NULL, backingBytes, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
    if (ptr == MAP_FAILED) {
        perror("[FAIL] mmap memfd");
        dmaArenaDestroy(ctx, out);
        return -1;
    }
    out->hostPtr = ptr;
    out->backingBytes = backingBytes;

    int udev = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
    if (udev < 0) {
        perror("[FAIL] open /dev/udmabuf");
        dmaArenaDestroy(ctx, out);
        return -1;
    }
    struct udmabuf_create ucreate = {
        .memfd  = (uint32_t)mfd,
        .flags  = UDMABUF_FLAGS_CLOEXEC,
        .offset = 0,
        .size   = (uint64_t)backingBytes
    };
    int dmabuf = xioctl(udev, UDMABUF_CREATE, &ucreate);
    int savedErr = errno;
    close(udev);
    if (dmabuf < 0) {
        errno = savedErr;
        perror("[FAIL] UDMABUF_CREATE");
        dmaArenaDestroy(ctx, out);
        return -1;
    }
    out->dmaBufFd = dmabuf;

    PFN_vkGetMemoryFdPropertiesKHR pfnGetFdProps =
        (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(ctx->dev, "vkGetMemoryFdPropertiesKHR");
    if (!pfnGetFdProps) {
        fprintf(stderr, "[FAIL] vkGetMemoryFdPropertiesKHR unavailable\n");
        dmaArenaDestroy(ctx, out);
        return -1;
    }

    VkMemoryFdPropertiesKHR fdProps = { .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR };
    if (pfnGetFdProps(ctx->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                      dmabuf, &fdProps) != VK_SUCCESS) {
        fprintf(stderr, "[FAIL] vkGetMemoryFdPropertiesKHR failed\n");
        dmaArenaDestroy(ctx, out);
        return -1;
    }

    uint32_t compatBits = mr.memoryTypeBits & fdProps.memoryTypeBits;
    if (compatBits == 0) {
        fprintf(stderr, "[FAIL] Empty memoryTypeBits intersection (buf=0x%x fd=0x%x)\n",
                mr.memoryTypeBits, fdProps.memoryTypeBits);
        dmaArenaDestroy(ctx, out);
        return -1;
    }

    int mt = vkCtxFindMemType(ctx, compatBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
    if (mt < 0) {
        mt = vkCtxFindMemType(ctx, compatBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    }
    if (mt < 0) {
        mt = vkCtxFindMemType(ctx, compatBits, 0, 0);
    }
    if (mt < 0) {
        fprintf(stderr, "[FAIL] No compatible Vulkan memory type in mask 0x%x\n", compatBits);
        dmaArenaDestroy(ctx, out);
        return -1;
    }

    int importFd = fcntl(dmabuf, F_DUPFD_CLOEXEC, 0);
    if (importFd < 0) {
        perror("[FAIL] F_DUPFD_CLOEXEC");
        dmaArenaDestroy(ctx, out);
        return -1;
    }

    VkMemoryDedicatedAllocateInfo dedAi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .buffer = out->buf
    };
    VkImportMemoryFdInfoKHR impFd = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        .pNext = useDedicated ? (const void *)&dedAi : NULL,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        .fd = importFd
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &impFd,
        .allocationSize = backingBytes,
        .memoryTypeIndex = (uint32_t)mt
    };
    VkResult vr = vkAllocateMemory(ctx->dev, &mai, NULL, &out->mem);
    if (vr != VK_SUCCESS) {
        close(importFd);
        fprintf(stderr, "[FAIL] vkAllocateMemory (DMA-BUF import) failed: %d\n", vr);
        dmaArenaDestroy(ctx, out);
        return -1;
    }

    if (vkBindBufferMemory(ctx->dev, out->buf, out->mem, 0) != VK_SUCCESS) {
        fprintf(stderr, "[FAIL] vkBindBufferMemory failed\n");
        dmaArenaDestroy(ctx, out);
        return -1;
    }

    out->memTypeIdx = (uint32_t)mt;
    out->memFlags   = ctx->memProps.memoryTypes[mt].propertyFlags;
    out->dedicated  = useDedicated;
    return 0;
}

int dmaArenaSync(const DmaArena *arena, uint64_t syncFlags) {
    if (!arena || !arena->initialized || arena->dmaBufFd < 0) return -1;
    if ((syncFlags & ~DMA_BUF_SYNC_VALID_FLAGS_MASK) != 0) return -1;
    if ((syncFlags & DMA_BUF_SYNC_RW) == 0) return -1;

    struct dma_buf_sync s = { .flags = syncFlags };
    return xioctl(arena->dmaBufFd, DMA_BUF_IOCTL_SYNC, &s);
}

void dmaArenaDestroy(const VkCtx *ctx, DmaArena *arena) {
    if (!arena) return;
    if (!arena->initialized) {
        resetArenaStruct(arena);
        return;
    }
    if (ctx && ctx->dev) {
        if (arena->buf) vkDestroyBuffer(ctx->dev, arena->buf, NULL);
        if (arena->mem) vkFreeMemory(ctx->dev, arena->mem, NULL);
    }
    if (arena->hostPtr && arena->hostPtr != MAP_FAILED && arena->backingBytes > 0) {
        munmap(arena->hostPtr, arena->backingBytes);
    }
    if (arena->dmaBufFd >= 0) close(arena->dmaBufFd);
    if (arena->memFd >= 0)    close(arena->memFd);
    resetArenaStruct(arena);
}
