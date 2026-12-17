#define _GNU_SOURCE
#include "dmaArena.h"
#include "gateStats.h"
#include "velaTypes.h"
#include "vkCtx.h"
#include <errno.h>
#include <linux/dma-buf.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/utsname.h>
#include <unistd.h>

enum {
    G3_BUF_BYTES    = 64 * 1024 * 1024, /* 64 MiB >> L2/L3 cache */
    G3_WORKGROUPS   = 256,
    G3_WARMUP       = 5,
    G3_TRIALS       = 30,
    G3_PIPE_TRIALS  = 15
};

static const char *G3_SPV_PATH = "build/shaders/g3ReadBw.spv";

typedef struct {
    VkShaderModule        mod;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout      pipeLay;
    VkPipeline            pipe;
    VkDescriptorPool      dPool;
    VkDescriptorSet       dSets[4];
} G3Pipe;

static int loadSpv(const char *path, uint32_t **outWords, size_t *outBytes) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long sz = ftell(fp);
    rewind(fp);
    if (sz <= 0 || (sz % 4) != 0) { fclose(fp); return -1; }
    uint32_t *buf = malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return -1;
    }
    fclose(fp);
    *outWords = buf;
    *outBytes = (size_t)sz;
    return 0;
}

static int initG3Pipe(const VkCtx *ctx, const VkBuffer *inBufs, VkBuffer outSumBuf, G3Pipe *p) {
    memset(p, 0, sizeof(*p));
    uint32_t *spv = NULL;
    size_t spvBytes = 0;
    if (loadSpv(G3_SPV_PATH, &spv, &spvBytes) != 0) return -1;

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spvBytes,
        .pCode = spv
    };
    VkResult vr = vkCreateShaderModule(ctx->dev, &smci, NULL, &p->mod);
    free(spv);
    if (vr != VK_SUCCESS) return -1;

    VkDescriptorSetLayoutBinding bindings[2] = {
        { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT }
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2,
        .pBindings = bindings
    };
    if (vkCreateDescriptorSetLayout(ctx->dev, &dslci, NULL, &p->dsl) != VK_SUCCESS) return -1;

    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 4 };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &p->dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr
    };
    if (vkCreatePipelineLayout(ctx->dev, &plci, NULL, &p->pipeLay) != VK_SUCCESS) return -1;

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = p->mod,
            .pName = "main"
        },
        .layout = p->pipeLay
    };
    if (vkCreateComputePipelines(ctx->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &p->pipe) != VK_SUCCESS) return -1;

    VkDescriptorPoolSize poolSz = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 8 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 4,
        .poolSizeCount = 1,
        .pPoolSizes = &poolSz
    };
    if (vkCreateDescriptorPool(ctx->dev, &dpci, NULL, &p->dPool) != VK_SUCCESS) return -1;

    VkDescriptorSetLayout lay4[4] = { p->dsl, p->dsl, p->dsl, p->dsl };
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = p->dPool,
        .descriptorSetCount = 4,
        .pSetLayouts = lay4
    };
    if (vkAllocateDescriptorSets(ctx->dev, &dsai, p->dSets) != VK_SUCCESS) return -1;

    for (int i = 0; i < 4; i++) {
        VkDescriptorBufferInfo dbis[2] = {
            { .buffer = inBufs[i], .offset = 0, .range = G3_BUF_BYTES },
            { .buffer = outSumBuf, .offset = 0, .range = G3_WORKGROUPS * sizeof(uint32_t) }
        };
        VkWriteDescriptorSet writes[2] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = p->dSets[i], .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbis[0] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = p->dSets[i], .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbis[1] }
        };
        vkUpdateDescriptorSets(ctx->dev, 2, writes, 0, NULL);
    }
    return 0;
}

static void destroyG3Pipe(const VkCtx *ctx, G3Pipe *p) {
    if (!ctx || !ctx->dev || !p) return;
    if (p->dPool)   vkDestroyDescriptorPool(ctx->dev, p->dPool, NULL);
    if (p->pipe)    vkDestroyPipeline(ctx->dev, p->pipe, NULL);
    if (p->pipeLay) vkDestroyPipelineLayout(ctx->dev, p->pipeLay, NULL);
    if (p->dsl)     vkDestroyDescriptorSetLayout(ctx->dev, p->dsl, NULL);
    if (p->mod)     vkDestroyShaderModule(ctx->dev, p->mod, NULL);
    memset(p, 0, sizeof(*p));
}

typedef struct {
    void                 *hostPtr;
    size_t                bytes;
    VkBuffer              buf;
    VkDeviceMemory        mem;
    uint32_t              memTypeIdx;
    VkMemoryPropertyFlags memFlags;
    bool                  mlocked;
    bool                  dedicated;
} HostPtrBuf;

static void destroyHostPtrBuf(const VkCtx *ctx, HostPtrBuf *h) {
    if (!h) return;
    if (ctx && ctx->dev) {
        if (h->buf) vkDestroyBuffer(ctx->dev, h->buf, NULL);
        if (h->mem) vkFreeMemory(ctx->dev, h->mem, NULL);
    }
    if (h->hostPtr && h->hostPtr != MAP_FAILED && h->bytes > 0) {
        if (h->mlocked) munlock(h->hostPtr, h->bytes);
        munmap(h->hostPtr, h->bytes);
    }
    memset(h, 0, sizeof(*h));
}

static int initHostPtrBuf(const VkCtx *ctx, size_t bytes, size_t minHostAlign,
                          VkBufferUsageFlags usage, HostPtrBuf *out) {
    memset(out, 0, sizeof(*out));
    if (minHostAlign == 0) minHostAlign = VELA_PAGE_BYTES;

    VkPhysicalDeviceExternalBufferInfo extInfo = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
        .usage = usage,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT
    };
    VkExternalBufferProperties extProps = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES
    };
    vkGetPhysicalDeviceExternalBufferProperties(ctx->physDev, &extInfo, &extProps);
    if ((extProps.externalMemoryProperties.externalMemoryFeatures &
         VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) == 0) {
        fprintf(stderr, "[FAIL] HOST_ALLOCATION import not supported\n");
        return -1;
    }

    PFN_vkGetMemoryHostPointerPropertiesEXT pfnGetHostProps =
        (PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(ctx->dev, "vkGetMemoryHostPointerPropertiesEXT");
    if (!pfnGetHostProps) return -1;

    VkExternalMemoryBufferCreateInfo extCi = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT
    };
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &extCi,
        .size = bytes,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    if (vkCreateBuffer(ctx->dev, &bci, NULL, &out->buf) != VK_SUCCESS) return -1;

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

    size_t align = (size_t)sysconf(_SC_PAGESIZE);
    if (align < minHostAlign) align = minHostAlign;
    if ((size_t)mr.alignment > align) align = (size_t)mr.alignment;

    size_t reqBytes = (mr.size > bytes) ? (size_t)mr.size : bytes;
    size_t allocBytes = ((reqBytes + align - 1) / align) * align;

    void *ptr = mmap(NULL, allocBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) { destroyHostPtrBuf(ctx, out); return -1; }
    out->hostPtr = ptr;
    out->bytes = allocBytes;

    if (((uintptr_t)ptr % minHostAlign) != 0 || ((uintptr_t)ptr % mr.alignment) != 0) {
        fprintf(stderr, "[FAIL] Host pointer alignment mismatch\n");
        destroyHostPtrBuf(ctx, out);
        return -1;
    }

    madvise(ptr, allocBytes, MADV_NOHUGEPAGE);
    madvise(ptr, allocBytes, MADV_DONTFORK);
    if (mlock(ptr, allocBytes) == 0) out->mlocked = true;
    memset(ptr, 0, allocBytes);

    VkMemoryHostPointerPropertiesEXT hpProps = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT
    };
    if (pfnGetHostProps(ctx->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                        ptr, &hpProps) != VK_SUCCESS) {
        destroyHostPtrBuf(ctx, out);
        return -1;
    }
    uint32_t compat = mr.memoryTypeBits & hpProps.memoryTypeBits;
    if (compat == 0) { destroyHostPtrBuf(ctx, out); return -1; }

    int mt = vkCtxFindMemType(ctx, compat,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
    if (mt < 0) {
        mt = vkCtxFindMemType(ctx, compat,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    }
    if (mt < 0) { destroyHostPtrBuf(ctx, out); return -1; }

    if (dedReq.requiresDedicatedAllocation != VK_FALSE) {
        fprintf(stderr, "[FAIL] Host pointer import cannot satisfy requiresDedicatedAllocation (VUID 02806)\n");
        destroyHostPtrBuf(ctx, out);
        return -1;
    }
    bool useDed = false;
    VkImportMemoryHostPointerInfoEXT impHost = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
        .pNext = NULL,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
        .pHostPointer = ptr
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &impHost,
        .allocationSize = allocBytes,
        .memoryTypeIndex = (uint32_t)mt
    };
    if (vkAllocateMemory(ctx->dev, &mai, NULL, &out->mem) != VK_SUCCESS ||
        vkBindBufferMemory(ctx->dev, out->buf, out->mem, 0) != VK_SUCCESS) {
        destroyHostPtrBuf(ctx, out);
        return -1;
    }
    out->memTypeIdx = (uint32_t)mt;
    out->memFlags = ctx->memProps.memoryTypes[mt].propertyFlags;
    out->dedicated = useDed;
    return 0;
}

/* Pure write-only fill: computes expected checksum in CPU registers (zero USWC reads!). */
static uint32_t fillWriteOnly(void *dst, size_t bytes, uint32_t seed) {
    uint32_t *w = (uint32_t *)dst;
    size_t n = bytes / sizeof(uint32_t);
    uint32_t sum = 0;
    uint32_t mult = (2654435761u ^ (seed * 0x9E3779B1u)) | 1u;
    for (size_t i = 0; i < n; i += 4) {
        uint32_t v0 = (uint32_t)((i + 0u) * mult + seed * 0x85EBCA6Bu);
        uint32_t v1 = (uint32_t)((i + 1u) * mult + seed * 0xC2B2AE35u);
        uint32_t v2 = (uint32_t)((i + 2u) * mult + seed * 0x27D4EB2Fu);
        uint32_t v3 = (uint32_t)((i + 3u) * mult + seed * 0x165667B1u);
        w[i + 0] = v0;
        w[i + 1] = v1;
        w[i + 2] = v2;
        w[i + 3] = v3;
        sum += (v0 ^ v1) + (v2 ^ v3);
    }
    return sum;
}

static uint32_t cpuReadChecksum(const void *src, size_t bytes) {
    const volatile uint32_t *w = (const volatile uint32_t *)src;
    size_t n = bytes / sizeof(uint32_t);
    uint32_t sum = 0;
    for (size_t i = 0; i < n; i += 4) {
        sum += (w[i] ^ w[i + 1]) + (w[i + 2] ^ w[i + 3]);
    }
    return sum;
}

static int runShaderBwOnce(const VkCtx *ctx, VkCommandBuffer cmd, VkQueryPool qPool,
                           VkFence fence, const G3Pipe *p, int setIdx,
                           VkBuffer inBuf, bool foreignSync,
                           const VkBufObj *outSumBuf, uint32_t expectedSum,
                           double *outGbS) {
    /* Clear outSum explicitly before each dispatch so stale outputs can never pass. */
    void *pSum = NULL;
    if (vkMapMemory(ctx->dev, outSumBuf->mem, 0, G3_WORKGROUPS * sizeof(uint32_t), 0, &pSum) != VK_SUCCESS) return -1;
    memset(pSum, 0, G3_WORKGROUPS * sizeof(uint32_t));
    VkMappedMemoryRange rng = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = outSumBuf->mem, .offset = 0, .size = VK_WHOLE_SIZE
    };
    if (vkFlushMappedMemoryRanges(ctx->dev, 1, &rng) != VK_SUCCESS) {
        vkUnmapMemory(ctx->dev, outSumBuf->mem);
        return -1;
    }
    vkUnmapMemory(ctx->dev, outSumBuf->mem);

    if (vkResetFences(ctx->dev, 1, &fence) != VK_SUCCESS) return -1;
    if (vkResetCommandBuffer(cmd, 0) != VK_SUCCESS) return -1;

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return -1;

    if (foreignSync) {
        VkBufferMemoryBarrier acq = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
            .dstQueueFamilyIndex = ctx->qFam,
            .buffer = inBuf,
            .offset = 0,
            .size = G3_BUF_BYTES
        };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, NULL, 1, &acq, 0, NULL);
    }

    vkCmdResetQueryPool(cmd, qPool, 0, 2);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qPool, 0);

    uint32_t nVec4 = (uint32_t)(G3_BUF_BYTES / 16u);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeLay, 0, 1, &p->dSets[setIdx], 0, NULL);
    vkCmdPushConstants(cmd, p->pipeLay, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &nVec4);
    vkCmdDispatch(cmd, G3_WORKGROUPS, 1, 1);

    /* End dispatch timestamp BEFORE output-visibility / foreign-release barriers. */
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qPool, 1);

    VkBufferMemoryBarrier rel = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .dstAccessMask = 0,
        .srcQueueFamilyIndex = ctx->qFam,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
        .buffer = inBuf,
        .offset = 0,
        .size = G3_BUF_BYTES
    };
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                         0, 1, &mb, foreignSync ? 1 : 0, foreignSync ? &rel : NULL, 0, NULL);

    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) return -1;

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    if (vkQueueSubmit(ctx->queue, 1, &si, fence) != VK_SUCCESS) return -1;
    if (vkWaitForFences(ctx->dev, 1, &fence, VK_TRUE, 10000000000ULL) != VK_SUCCESS) return -1;

    uint64_t ts[2] = {0, 0};
    if (vkGetQueryPoolResults(ctx->dev, qPool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
        return -1;
    }
    double deltaNs = vkCtxTsDeltaNs(ctx, ts[0], ts[1]);
    if (deltaNs <= 0.0) {
        fprintf(stderr, "[FAIL] Degenerate GPU timestamp delta (%.2f ns)\n", deltaNs);
        return -1;
    }

    if (vkMapMemory(ctx->dev, outSumBuf->mem, 0, G3_WORKGROUPS * sizeof(uint32_t), 0, &pSum) != VK_SUCCESS) return -1;
    if (vkInvalidateMappedMemoryRanges(ctx->dev, 1, &rng) != VK_SUCCESS) {
        vkUnmapMemory(ctx->dev, outSumBuf->mem);
        return -1;
    }
    uint32_t gotSum = 0;
    const uint32_t *ws = (const uint32_t *)pSum;
    for (int i = 0; i < G3_WORKGROUPS; i++) gotSum += ws[i];
    vkUnmapMemory(ctx->dev, outSumBuf->mem);

    if (gotSum != expectedSum) {
        fprintf(stderr, "[FAIL] Checksum mismatch on path %d: got=0x%08x exp=0x%08x\n",
                setIdx, gotSum, expectedSum);
        return -1;
    }

    *outGbS = (double)G3_BUF_BYTES / deltaNs; /* bytes / ns == GB/s */
    return 0;
}

int main(void) {
    int rcExit = 1;
    char gov[32], dpm[32];
    if (checkFixedClocks(gov, sizeof(gov), dpm, sizeof(dpm)) != 0) {
        fprintf(stderr, "[FAIL] Clocks not fixed (gov=%s, dpm=%s)\n", gov, dpm);
        return 1;
    }

    const char *exts[] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME,
        VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME
    };

    VkCtx ctx = {0};
    DmaArena arena = DMA_ARENA_INIT;
    HostPtrBuf hostBuf = {0};
    VkBufObj wcBuf = {0}, devBuf = {0}, outSum = {0};
    G3Pipe pipe = {0};
    VkQueryPool qPool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;

    struct utsname uts;
    uname(&uts);
    VkPhysicalDeviceVulkan12Properties vk12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES };
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT hostProps = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT };
    vk12.pNext = &hostProps;
    VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &vk12 };

    if (vkCtxInit(&ctx, exts, 4) != 0) goto cleanup;
    vkGetPhysicalDeviceProperties2(ctx.physDev, &p2);
    printf("[NOTE] Host: Linux %s | %s (%s) | hostPtrAlign=0x%llx\n",
           uts.release, ctx.devProps.deviceName, vk12.driverInfo,
           (unsigned long long)hostProps.minImportedHostPointerAlignment);

    const VkBufferUsageFlags srcUsage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const VkBufferUsageFlags wcUsage = srcUsage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

    if (dmaArenaInit(&ctx, G3_BUF_BYTES, srcUsage, &arena) != 0) goto cleanup;
    if (initHostPtrBuf(&ctx, G3_BUF_BYTES, (size_t)hostProps.minImportedHostPointerAlignment,
                       srcUsage, &hostBuf) != 0) {
        fprintf(stderr, "[FAIL] initHostPtrBuf failed\n");
        goto cleanup;
    }
    if (vkCtxAllocBuf(&ctx, G3_BUF_BYTES, wcUsage,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                      &wcBuf) != 0) {
        fprintf(stderr, "[FAIL] vkCtxAllocBuf(wcBuf) failed\n");
        goto cleanup;
    }
    if (vkCtxAllocBuf(&ctx, G3_BUF_BYTES, srcUsage,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                      &devBuf) != 0) {
        fprintf(stderr, "[FAIL] vkCtxAllocBuf(devBuf) failed\n");
        goto cleanup;
    }
    if (vkCtxAllocBuf(&ctx, G3_WORKGROUPS * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                      0, &outSum) != 0) {
        fprintf(stderr, "[FAIL] vkCtxAllocBuf(outSum) failed\n");
        goto cleanup;
    }

    uint32_t wcFlags  = ctx.memProps.memoryTypes[wcBuf.memTypeIdx].propertyFlags;
    uint32_t devFlags = ctx.memProps.memoryTypes[devBuf.memTypeIdx].propertyFlags;
    printf("[NOTE] Path 0 udmabuf  : memType=%u flags=0x%x\n", arena.memTypeIdx, arena.memFlags);
    printf("[NOTE] Path 1 hostPtr  : memType=%u flags=0x%x mlocked=%d dedicated=%d\n",
           hostBuf.memTypeIdx, hostBuf.memFlags, hostBuf.mlocked ? 1 : 0, hostBuf.dedicated ? 1 : 0);
    printf("[NOTE] Path 2 GTT_WC   : memType=%u flags=0x%x\n", wcBuf.memTypeIdx, wcFlags);
    printf("[NOTE] Path 3 DEV_LOCAL: memType=%u flags=0x%x\n", devBuf.memTypeIdx, devFlags);

    VkBuffer bufs[4] = { arena.buf, hostBuf.buf, wcBuf.buf, devBuf.buf };
    if (initG3Pipe(&ctx, bufs, outSum.buf, &pipe) != 0) goto cleanup;

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = ctx.cmdPool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1
    };
    VkQueryPoolCreateInfo qpci = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2
    };
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkAllocateCommandBuffers(ctx.dev, &cbai, &cmd) != VK_SUCCESS ||
        vkCreateQueryPool(ctx.dev, &qpci, NULL, &qPool) != VK_SUCCESS ||
        vkCreateFence(ctx.dev, &fci, NULL, &fence) != VK_SUCCESS) {
        fprintf(stderr, "[FAIL] command/query/fence creation failed\n");
        goto cleanup;
    }

    /* Distinct seed per path so buffer mixups or stale outputs fail immediately. */
    uint32_t pathExp[4] = {0};
    if (dmaArenaSync(&arena, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE) != 0) goto cleanup;
    pathExp[0] = fillWriteOnly(arena.hostPtr, G3_BUF_BYTES, 0x1111u);
    if (dmaArenaSync(&arena, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE) != 0) goto cleanup;

    pathExp[1] = fillWriteOnly(hostBuf.hostPtr, G3_BUF_BYTES, 0x2222u);

    void *pWc = NULL;
    if (vkMapMemory(ctx.dev, wcBuf.mem, 0, G3_BUF_BYTES, 0, &pWc) != VK_SUCCESS) goto cleanup;

    /* Populate Path 3 DEV_LOCAL with its own distinct seed (0x4444u) via wcBuf, then fill wcBuf with 0x3333u. */
    pathExp[3] = fillWriteOnly(pWc, G3_BUF_BYTES, 0x4444u);
    if (vkResetFences(ctx.dev, 1, &fence) != VK_SUCCESS ||
        vkResetCommandBuffer(cmd, 0) != VK_SUCCESS) {
        vkUnmapMemory(ctx.dev, wcBuf.mem);
        goto cleanup;
    }
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) { vkUnmapMemory(ctx.dev, wcBuf.mem); goto cleanup; }
    VkBufferCopy cpy = { .srcOffset = 0, .dstOffset = 0, .size = G3_BUF_BYTES };
    vkCmdCopyBuffer(cmd, wcBuf.buf, devBuf.buf, 1, &cpy);
    VkBufferMemoryBarrier copyVis = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = devBuf.buf,
        .offset = 0,
        .size = G3_BUF_BYTES
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, NULL, 1, &copyVis, 0, NULL);
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) { vkUnmapMemory(ctx.dev, wcBuf.mem); goto cleanup; }
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    if (vkQueueSubmit(ctx.queue, 1, &si, fence) != VK_SUCCESS ||
        vkWaitForFences(ctx.dev, 1, &fence, VK_TRUE, 10000000000ULL) != VK_SUCCESS) {
        vkUnmapMemory(ctx.dev, wcBuf.mem);
        goto cleanup;
    }
    pathExp[2] = fillWriteOnly(pWc, G3_BUF_BYTES, 0x3333u);
    vkUnmapMemory(ctx.dev, wcBuf.mem);

    /* Warmup all 4 paths. */
    for (int w = 0; w < G3_WARMUP; w++) {
        for (int s = 0; s < 4; s++) {
            double tmp;
            if (runShaderBwOnce(&ctx, cmd, qPool, fence, &pipe, s, bufs[s], (s == 0), &outSum, pathExp[s], &tmp) != 0) goto cleanup;
        }
    }

    /* 1. Balanced-order interleaved GPU-only effective dispatch BW across all 4 paths (N=30). */
    double bw[4][G3_TRIALS], ratioArr[G3_TRIALS];
    for (int t = 0; t < G3_TRIALS; t++) {
        for (int k = 0; k < 4; k++) {
            int s = (t + k) & 3;
            if (runShaderBwOnce(&ctx, cmd, qPool, fence, &pipe, s, bufs[s], (s == 0), &outSum, pathExp[s], &bw[s][t]) != 0) {
                goto cleanup;
            }
        }
        ratioArr[t] = bw[0][t] / bw[2][t];
    }

    /* 2. Dirty-line (write-only CPU fill -> immediate GPU read) + full pipeline + scalar CPU read-back (N=15). */
    double fillBw[3][G3_PIPE_TRIALS], dirtyGpuBw[3][G3_PIPE_TRIALS], dirtyRatio[G3_PIPE_TRIALS], pipeBw[3][G3_PIPE_TRIALS], cpuRdBw[2][G3_PIPE_TRIALS];
    if (vkMapMemory(ctx.dev, wcBuf.mem, 0, G3_BUF_BYTES, 0, &pWc) != VK_SUCCESS) goto cleanup;
    for (int t = 0; t < G3_PIPE_TRIALS; t++) {
        uint64_t t0, t1, t2;
        uint32_t seedBase = 0x20000u + (uint32_t)t * 16u;

        /* Path 0 dirty-line + pipeline */
        t0 = nowMonoNs();
        if (dmaArenaSync(&arena, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE) != 0) { vkUnmapMemory(ctx.dev, wcBuf.mem); goto cleanup; }
        uint32_t e0 = fillWriteOnly(arena.hostPtr, G3_BUF_BYTES, seedBase + 0u);
        if (dmaArenaSync(&arena, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE) != 0) { vkUnmapMemory(ctx.dev, wcBuf.mem); goto cleanup; }
        t1 = nowMonoNs();
        if (runShaderBwOnce(&ctx, cmd, qPool, fence, &pipe, 0, bufs[0], true, &outSum, e0, &dirtyGpuBw[0][t]) != 0) {
            vkUnmapMemory(ctx.dev, wcBuf.mem);
            goto cleanup;
        }
        t2 = nowMonoNs();
        fillBw[0][t] = (double)G3_BUF_BYTES / (double)(t1 - t0);
        pipeBw[0][t] = (double)G3_BUF_BYTES / (double)(t2 - t0);

        /* Path 1 dirty-line + pipeline */
        t0 = nowMonoNs();
        uint32_t e1 = fillWriteOnly(hostBuf.hostPtr, G3_BUF_BYTES, seedBase + 1u);
        t1 = nowMonoNs();
        if (runShaderBwOnce(&ctx, cmd, qPool, fence, &pipe, 1, bufs[1], false, &outSum, e1, &dirtyGpuBw[1][t]) != 0) {
            vkUnmapMemory(ctx.dev, wcBuf.mem);
            goto cleanup;
        }
        t2 = nowMonoNs();
        fillBw[1][t] = (double)G3_BUF_BYTES / (double)(t1 - t0);
        pipeBw[1][t] = (double)G3_BUF_BYTES / (double)(t2 - t0);

        /* Path 2 pure WC fill + pipeline */
        t0 = nowMonoNs();
        uint32_t e2 = fillWriteOnly(pWc, G3_BUF_BYTES, seedBase + 2u);
        t1 = nowMonoNs();
        if (runShaderBwOnce(&ctx, cmd, qPool, fence, &pipe, 2, bufs[2], false, &outSum, e2, &dirtyGpuBw[2][t]) != 0) {
            vkUnmapMemory(ctx.dev, wcBuf.mem);
            goto cleanup;
        }
        t2 = nowMonoNs();
        fillBw[2][t] = (double)G3_BUF_BYTES / (double)(t1 - t0);
        pipeBw[2][t] = (double)G3_BUF_BYTES / (double)(t2 - t0);

        /* Standalone scalar CPU read-back (udmabuf WB vs GTT_WC USWC). */
        t0 = nowMonoNs();
        if (dmaArenaSync(&arena, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ) != 0) { vkUnmapMemory(ctx.dev, wcBuf.mem); goto cleanup; }
        uint32_t c0 = cpuReadChecksum(arena.hostPtr, G3_BUF_BYTES);
        if (dmaArenaSync(&arena, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ) != 0) { vkUnmapMemory(ctx.dev, wcBuf.mem); goto cleanup; }
        t1 = nowMonoNs();
        if (c0 != e0) { fprintf(stderr, "[FAIL] CPU read mismatch Path 0\n"); vkUnmapMemory(ctx.dev, wcBuf.mem); goto cleanup; }
        cpuRdBw[0][t] = (double)G3_BUF_BYTES / (double)(t1 - t0);

        t0 = nowMonoNs();
        uint32_t c2 = cpuReadChecksum(pWc, G3_BUF_BYTES);
        t1 = nowMonoNs();
        if (c2 != e2) { fprintf(stderr, "[FAIL] CPU read mismatch Path 2\n"); vkUnmapMemory(ctx.dev, wcBuf.mem); goto cleanup; }
        cpuRdBw[1][t] = (double)G3_BUF_BYTES / (double)(t1 - t0);
        dirtyRatio[t] = dirtyGpuBw[0][t] / dirtyGpuBw[2][t];
    }
    vkUnmapMemory(ctx.dev, wcBuf.mem);

    StatSummary stGpu[4], stRatio, stDirtyRatio, stFill[3], stDirty[3], stPipe[3], stCpuRd[2];
    for (int i = 0; i < 4; i++) calcStats(bw[i], G3_TRIALS, &stGpu[i]);
    calcStats(ratioArr, G3_TRIALS, &stRatio);
    calcStats(dirtyRatio, G3_PIPE_TRIALS, &stDirtyRatio);
    for (int i = 0; i < 3; i++) {
        calcStats(fillBw[i], G3_PIPE_TRIALS, &stFill[i]);
        calcStats(dirtyGpuBw[i], G3_PIPE_TRIALS, &stDirty[i]);
        calcStats(pipeBw[i], G3_PIPE_TRIALS, &stPipe[i]);
    }
    for (int i = 0; i < 2; i++) calcStats(cpuRdBw[i], G3_PIPE_TRIALS, &stCpuRd[i]);

    const char *decision = (stRatio.ciLo >= 0.80) ? "GO" :
                           ((stRatio.ciHi <= 0.60 && stGpu[2].median >= 24.0) ? "PIVOT" : "GO_WITH_SNOOP_TAX");
    int passed = (strcmp(decision, "PIVOT") != 0);

    printf("\n=== Gate G3 Effective Dispatch BW (64 MiB Coalesced Compute Read, N=%d balanced) ===\n", G3_TRIALS);
    printf("Path 0 udmabuf  (ttm_cached): med=%.2f mean=%.2f GB/s | mean 95%% CI [%.2f, %.2f]\n", stGpu[0].median, stGpu[0].mean, stGpu[0].ciLo, stGpu[0].ciHi);
    printf("Path 1 hostPtr  (ext_host)  : med=%.2f mean=%.2f GB/s | mean 95%% CI [%.2f, %.2f]\n", stGpu[1].median, stGpu[1].mean, stGpu[1].ciLo, stGpu[1].ciHi);
    printf("Path 2 GTT_WC   (USWC)      : med=%.2f mean=%.2f GB/s | mean 95%% CI [%.2f, %.2f]\n", stGpu[2].median, stGpu[2].mean, stGpu[2].ciLo, stGpu[2].ciHi);
    printf("Path 3 DEV_LOCAL(UMA)       : med=%.2f mean=%.2f GB/s | mean 95%% CI [%.2f, %.2f]\n", stGpu[3].median, stGpu[3].mean, stGpu[3].ciLo, stGpu[3].ciHi);
    printf("Paired udmabuf/GTT_WC ratio : med=%.1f%% mean=%.1f%% | mean 95%% CI [%.1f%%, %.1f%%]\n",
           stRatio.median * 100.0, stRatio.mean * 100.0, stRatio.ciLo * 100.0, stRatio.ciHi * 100.0);

    printf("\n=== Write-Only Fill, Dirty-Line GPU Snoop, & Scalar CPU Read (N=%d) ===\n", G3_PIPE_TRIALS);
    printf("Write-only CPU fill : udmabuf=%.2f | hostPtr=%.2f | GTT_WC=%.2f GB/s\n",
           stFill[0].median, stFill[1].median, stFill[2].median);
    printf("Dirty-line GPU read : udmabuf=%.2f | hostPtr=%.2f | GTT_WC=%.2f GB/s (ratio med=%.1f%% CI [%.1f%%, %.1f%%])\n",
           stDirty[0].median, stDirty[1].median, stDirty[2].median, stDirtyRatio.median * 100.0, stDirtyRatio.ciLo * 100.0, stDirtyRatio.ciHi * 100.0);
    printf("End-to-end fill+GPU : udmabuf=%.2f | hostPtr=%.2f | GTT_WC=%.2f GB/s\n",
           stPipe[0].median, stPipe[1].median, stPipe[2].median);
    printf("Scalar CPU read-back: udmabuf WB=%.2f vs GTT_WC USWC=%.2f GB/s (%.1fx cliff)\n",
           stCpuRd[0].median, stCpuRd[1].median, stCpuRd[0].median / stCpuRd[1].median);

    printf("\n[%s] Gate G3 (%s, clean-snoop criterion): clean CI [%.1f%%, %.1f%%] | dirty-line CI [%.1f%%, %.1f%%]\n",
           passed ? "PASS" : "FAIL", decision, stRatio.ciLo * 100.0, stRatio.ciHi * 100.0, stDirtyRatio.ciLo * 100.0, stDirtyRatio.ciHi * 100.0);

    FILE *jf = fopen("results/gateG3SnoopBw.json", "w");
    if (!jf) {
        perror("[FAIL] fopen results/gateG3SnoopBw.json");
        goto cleanup;
    }
    fprintf(jf,
        "{\n"
        "  \"gate\": \"G3\",\n"
        "  \"kernel\": \"%s\",\n"
        "  \"device\": \"%s\",\n"
        "  \"driverInfo\": \"%s\",\n"
        "  \"bufMiB\": %d,\n"
        "  \"gpuTrials\": %d,\n"
        "  \"pipeTrials\": %d,\n"
        "  \"udmabufMemType\": %u, \"udmabufFlags\": \"0x%x\",\n"
        "  \"hostPtrMemType\": %u, \"hostPtrFlags\": \"0x%x\", \"hostPtrMlocked\": %s,\n"
        "  \"gttWcMemType\": %u, \"gttWcFlags\": \"0x%x\",\n"
        "  \"devLocalMemType\": %u, \"devLocalFlags\": \"0x%x\",\n"
        "  \"udmabufGpuMedGbS\": %.3f, \"udmabufGpuMeanGbS\": %.3f, \"udmabufGpuCiLo\": %.3f, \"udmabufGpuCiHi\": %.3f,\n"
        "  \"hostPtrGpuMedGbS\": %.3f, \"hostPtrGpuMeanGbS\": %.3f, \"hostPtrGpuCiLo\": %.3f, \"hostPtrGpuCiHi\": %.3f,\n"
        "  \"gttWcGpuMedGbS\": %.3f, \"gttWcGpuMeanGbS\": %.3f, \"gttWcGpuCiLo\": %.3f, \"gttWcGpuCiHi\": %.3f,\n"
        "  \"devLocalGpuMedGbS\": %.3f, \"devLocalGpuMeanGbS\": %.3f, \"devLocalGpuCiLo\": %.3f, \"devLocalGpuCiHi\": %.3f,\n"
        "  \"pairedRatioMed\": %.4f, \"pairedRatioMean\": %.4f, \"pairedRatioCiLo\": %.4f, \"pairedRatioCiHi\": %.4f,\n"
        "  \"writeOnlyFillUdmabufGbS\": %.3f, \"writeOnlyFillHostPtrGbS\": %.3f, \"writeOnlyFillGttWcGbS\": %.3f,\n"
        "  \"dirtyGpuUdmabufGbS\": %.3f, \"dirtyGpuHostPtrGbS\": %.3f, \"dirtyGpuGttWcGbS\": %.3f, \"dirtyRatioMed\": %.4f, \"dirtyRatioCiLo\": %.4f, \"dirtyRatioCiHi\": %.4f,\n"
        "  \"endToEndUdmabufGbS\": %.3f, \"endToEndHostPtrGbS\": %.3f, \"endToEndGttWcGbS\": %.3f,\n"
        "  \"scalarCpuReadUdmabufGbS\": %.3f, \"scalarCpuReadGttWcGbS\": %.3f,\n"
        "  \"decision\": \"%s\",\n"
        "  \"verdict\": \"%s\"\n"
        "}\n",
        uts.release, ctx.devProps.deviceName, vk12.driverInfo,
        G3_BUF_BYTES / (1024 * 1024), G3_TRIALS, G3_PIPE_TRIALS,
        arena.memTypeIdx, arena.memFlags,
        hostBuf.memTypeIdx, hostBuf.memFlags, hostBuf.mlocked ? "true" : "false",
        wcBuf.memTypeIdx, wcFlags,
        devBuf.memTypeIdx, devFlags,
        stGpu[0].median, stGpu[0].mean, stGpu[0].ciLo, stGpu[0].ciHi,
        stGpu[1].median, stGpu[1].mean, stGpu[1].ciLo, stGpu[1].ciHi,
        stGpu[2].median, stGpu[2].mean, stGpu[2].ciLo, stGpu[2].ciHi,
        stGpu[3].median, stGpu[3].mean, stGpu[3].ciLo, stGpu[3].ciHi,
        stRatio.median, stRatio.mean, stRatio.ciLo, stRatio.ciHi,
        stFill[0].median, stFill[1].median, stFill[2].median,
        stDirty[0].median, stDirty[1].median, stDirty[2].median, stDirtyRatio.median, stDirtyRatio.ciLo, stDirtyRatio.ciHi,
        stPipe[0].median, stPipe[1].median, stPipe[2].median,
        stCpuRd[0].median, stCpuRd[1].median,
        decision, passed ? "PASS" : "FAIL");
    fclose(jf);
    rcExit = passed ? 0 : 1;

cleanup:
    if (ctx.dev) vkDeviceWaitIdle(ctx.dev);
    if (fence) vkDestroyFence(ctx.dev, fence, NULL);
    if (qPool) vkDestroyQueryPool(ctx.dev, qPool, NULL);
    destroyG3Pipe(&ctx, &pipe);
    vkCtxFreeBuf(&ctx, &outSum);
    vkCtxFreeBuf(&ctx, &devBuf);
    vkCtxFreeBuf(&ctx, &wcBuf);
    destroyHostPtrBuf(&ctx, &hostBuf);
    dmaArenaDestroy(&ctx, &arena);
    vkCtxDestroy(&ctx);
    return rcExit;
}
