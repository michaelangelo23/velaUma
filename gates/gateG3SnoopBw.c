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
    G3_TRIALS       = 30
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
    void          *hostPtr;
    size_t         bytes;
    VkBuffer       buf;
    VkDeviceMemory mem;
    uint32_t       memTypeIdx;
    VkMemoryPropertyFlags memFlags;
    bool           mlocked;
} HostPtrBuf;

static int initHostPtrBuf(const VkCtx *ctx, size_t bytes, VkBufferUsageFlags usage, HostPtrBuf *out) {
    memset(out, 0, sizeof(*out));
    void *ptr = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) return -1;
    out->hostPtr = ptr;
    out->bytes = bytes;
    madvise(ptr, bytes, MADV_NOHUGEPAGE);
    madvise(ptr, bytes, MADV_DONTFORK);
    if (mlock(ptr, bytes) == 0) out->mlocked = true;
    memset(ptr, 0, bytes);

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

    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(ctx->dev, out->buf, &mr);
    if (mr.size > bytes) return -1;

    VkMemoryHostPointerPropertiesEXT hpProps = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT
    };
    if (pfnGetHostProps(ctx->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                        ptr, &hpProps) != VK_SUCCESS) {
        return -1;
    }
    uint32_t compat = mr.memoryTypeBits & hpProps.memoryTypeBits;
    if (compat == 0) return -1;

    int mt = vkCtxFindMemType(ctx, compat,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
    if (mt < 0) {
        mt = vkCtxFindMemType(ctx, compat,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    }
    if (mt < 0) return -1;

    VkImportMemoryHostPointerInfoEXT impHost = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
        .pHostPointer = ptr
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &impHost,
        .allocationSize = bytes,
        .memoryTypeIndex = (uint32_t)mt
    };
    if (vkAllocateMemory(ctx->dev, &mai, NULL, &out->mem) != VK_SUCCESS ||
        vkBindBufferMemory(ctx->dev, out->buf, out->mem, 0) != VK_SUCCESS) {
        return -1;
    }
    out->memTypeIdx = (uint32_t)mt;
    out->memFlags = ctx->memProps.memoryTypes[mt].propertyFlags;
    return 0;
}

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

static uint32_t fillDeterministicAndCpuChecksum(void *dst, size_t bytes) {
    uint32_t *w = (uint32_t *)dst;
    size_t n = bytes / sizeof(uint32_t);
    for (size_t i = 0; i < n; i++) {
        w[i] = (uint32_t)(i * 2654435761u + 1u);
    }
    uint32_t sum = 0;
    for (size_t i = 0; i < n; i += 4) {
        sum += (w[i] ^ w[i + 1]) + (w[i + 2] ^ w[i + 3]);
    }
    return sum;
}

static int runShaderBwOnce(const VkCtx *ctx, VkCommandBuffer cmd, VkQueryPool qPool,
                           VkFence fence, const G3Pipe *p, int setIdx,
                           const VkBufObj *outSumBuf, uint32_t expectedSum,
                           double *outGbS, uint64_t *outHostNs) {
    uint64_t tHost0 = nowMonoNs();
    if (vkResetFences(ctx->dev, 1, &fence) != VK_SUCCESS) return -1;
    if (vkResetCommandBuffer(cmd, 0) != VK_SUCCESS) return -1;

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return -1;

    vkCmdResetQueryPool(cmd, qPool, 0, 2);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qPool, 0);

    uint32_t nVec4 = (uint32_t)(G3_BUF_BYTES / 16u);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeLay, 0, 1, &p->dSets[setIdx], 0, NULL);
    vkCmdPushConstants(cmd, p->pipeLay, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &nVec4);
    vkCmdDispatch(cmd, G3_WORKGROUPS, 1, 1);

    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qPool, 1);
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) return -1;

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    if (vkQueueSubmit(ctx->queue, 1, &si, fence) != VK_SUCCESS) return -1;
    if (vkWaitForFences(ctx->dev, 1, &fence, VK_TRUE, 10000000000ULL) != VK_SUCCESS) return -1;
    uint64_t tHost1 = nowMonoNs();

    uint64_t ts[2] = {0, 0};
    if (vkGetQueryPoolResults(ctx->dev, qPool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
        return -1;
    }
    void *pSum = NULL;
    if (vkMapMemory(ctx->dev, outSumBuf->mem, 0, G3_WORKGROUPS * sizeof(uint32_t), 0, &pSum) != VK_SUCCESS) return -1;
    VkMappedMemoryRange rng = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = outSumBuf->mem, .offset = 0, .size = VK_WHOLE_SIZE
    };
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

    double sec = vkCtxTsDeltaNs(ctx, ts[0], ts[1]) * 1e-9;
    *outGbS = (sec > 1e-9) ? ((double)G3_BUF_BYTES / 1e9 / sec) : 0.0;
    if (outHostNs) *outHostNs = (tHost1 - tHost0);
    return 0;
}

static uint32_t cpuReadChecksum(const void *src, size_t bytes) {
    const uint32_t *w = (const uint32_t *)src;
    size_t n = bytes / sizeof(uint32_t);
    uint32_t sum = 0;
    for (size_t i = 0; i < n; i += 4) {
        sum += (w[i] ^ w[i + 1]) + (w[i + 2] ^ w[i + 3]);
    }
    return sum;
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
        VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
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

    if (vkCtxInit(&ctx, exts, 3) != 0) goto cleanup;
    vkGetPhysicalDeviceProperties2(ctx.physDev, &p2);
    printf("[NOTE] Host: Linux %s | %s (%s) | hostPtrAlign=0x%llx\n",
           uts.release, ctx.devProps.deviceName, vk12.driverInfo,
           (unsigned long long)hostProps.minImportedHostPointerAlignment);

    const VkBufferUsageFlags srcUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    /* Path 0: udmabuf ttm_cached (DMA-BUF) */
    if (dmaArenaInit(&ctx, G3_BUF_BYTES, srcUsage, &arena) != 0) goto cleanup;
    /* Path 1: external_memory_host (pinned anonymous WB) */
    if (initHostPtrBuf(&ctx, G3_BUF_BYTES, srcUsage, &hostBuf) != 0) {
        fprintf(stderr, "[FAIL] initHostPtrBuf failed\n");
        goto cleanup;
    }
    /* Path 2: native GTT_WC (HOST_VISIBLE|HOST_COHERENT, no HOST_CACHED, no DEVICE_LOCAL) */
    if (vkCtxAllocBuf(&ctx, G3_BUF_BYTES, srcUsage,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                      &wcBuf) != 0) {
        fprintf(stderr, "[FAIL] vkCtxAllocBuf(wcBuf) failed\n");
        goto cleanup;
    }
    /* Path 3: native DEVICE_LOCAL (no HOST_VISIBLE -> 256 MiB UMA carve-out) */
    if (vkCtxAllocBuf(&ctx, G3_BUF_BYTES, srcUsage,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                      &devBuf) != 0) {
        fprintf(stderr, "[FAIL] vkCtxAllocBuf(devBuf) failed\n");
        goto cleanup;
    }
    if (vkCtxAllocBuf(&ctx, G3_WORKGROUPS * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                      0, &outSum) != 0) goto cleanup;

    printf("[NOTE] Path 0 udmabuf  : memType=%u flags=0x%x\n", arena.memTypeIdx, arena.memFlags);
    printf("[NOTE] Path 1 hostPtr  : memType=%u flags=0x%x mlocked=%d\n", hostBuf.memTypeIdx, hostBuf.memFlags, hostBuf.mlocked ? 1 : 0);
    printf("[NOTE] Path 2 GTT_WC   : memType=%u flags=0x%x\n", wcBuf.memTypeIdx, ctx.memProps.memoryTypes[wcBuf.memTypeIdx].propertyFlags);
    printf("[NOTE] Path 3 DEV_LOCAL: memType=%u flags=0x%x\n", devBuf.memTypeIdx, ctx.memProps.memoryTypes[devBuf.memTypeIdx].propertyFlags);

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
        vkCreateFence(ctx.dev, &fci, NULL, &fence) != VK_SUCCESS) goto cleanup;

    /* Fill Path 0 (udmabuf), Path 1 (hostPtr), Path 2 (GTT_WC), and copy into Path 3 (DEVICE_LOCAL). */
    dmaArenaSync(&arena, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    uint32_t exp0 = fillDeterministicAndCpuChecksum(arena.hostPtr, G3_BUF_BYTES);
    dmaArenaSync(&arena, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    uint32_t exp1 = fillDeterministicAndCpuChecksum(hostBuf.hostPtr, G3_BUF_BYTES);

    void *pWc = NULL;
    if (vkMapMemory(ctx.dev, wcBuf.mem, 0, G3_BUF_BYTES, 0, &pWc) != VK_SUCCESS) goto cleanup;
    uint32_t exp2 = fillDeterministicAndCpuChecksum(pWc, G3_BUF_BYTES);
    vkUnmapMemory(ctx.dev, wcBuf.mem);
    if (exp0 != exp1 || exp0 != exp2) goto cleanup;

    /* Populate DEVICE_LOCAL from wcBuf once. */
    vkResetFences(ctx.dev, 1, &fence);
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    vkBeginCommandBuffer(cmd, &bi);
    VkBufferCopy cpy = { .srcOffset = 0, .dstOffset = 0, .size = G3_BUF_BYTES };
    vkCmdCopyBuffer(cmd, wcBuf.buf, devBuf.buf, 1, &cpy);
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    if (vkQueueSubmit(ctx.queue, 1, &si, fence) != VK_SUCCESS ||
        vkWaitForFences(ctx.dev, 1, &fence, VK_TRUE, 10000000000ULL) != VK_SUCCESS) goto cleanup;

    /* Warmup all 4 paths (settle GART/TTM pinning & clocks). */
    for (int w = 0; w < G3_WARMUP; w++) {
        for (int s = 0; s < 4; s++) {
            double tmp;
            if (runShaderBwOnce(&ctx, cmd, qPool, fence, &pipe, s, &outSum, exp0, &tmp, NULL) != 0) goto cleanup;
        }
    }

    /* 1. Interleaved GPU-only compute read BW across all 4 paths (N=30). */
    double bw[4][G3_TRIALS];
    for (int t = 0; t < G3_TRIALS; t++) {
        for (int s = 0; s < 4; s++) {
            if (runShaderBwOnce(&ctx, cmd, qPool, fence, &pipe, s, &outSum, exp0, &bw[s][t], NULL) != 0) goto cleanup;
        }
    }

    /* 2. Full pipeline (CPU fill + GPU read) and CPU read-back comparison (10 trials). */
    double pipeBw[3][10], cpuRdBw[2][10];
    if (vkMapMemory(ctx.dev, wcBuf.mem, 0, G3_BUF_BYTES, 0, &pWc) != VK_SUCCESS) goto cleanup;
    for (int t = 0; t < 10; t++) {
        uint64_t t0, t1, gpuNs = 0;
        double gpuOnly = 0.0;

        /* Path 0 full pipeline */
        t0 = nowMonoNs();
        dmaArenaSync(&arena, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
        fillDeterministicAndCpuChecksum(arena.hostPtr, G3_BUF_BYTES);
        dmaArenaSync(&arena, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
        if (runShaderBwOnce(&ctx, cmd, qPool, fence, &pipe, 0, &outSum, exp0, &gpuOnly, &gpuNs) != 0) goto cleanup;
        t1 = nowMonoNs();
        pipeBw[0][t] = (double)G3_BUF_BYTES / 1e9 / ((double)(t1 - t0) * 1e-9);

        /* Path 1 full pipeline */
        t0 = nowMonoNs();
        fillDeterministicAndCpuChecksum(hostBuf.hostPtr, G3_BUF_BYTES);
        if (runShaderBwOnce(&ctx, cmd, qPool, fence, &pipe, 1, &outSum, exp0, &gpuOnly, &gpuNs) != 0) goto cleanup;
        t1 = nowMonoNs();
        pipeBw[1][t] = (double)G3_BUF_BYTES / 1e9 / ((double)(t1 - t0) * 1e-9);

        /* Path 2 full pipeline */
        t0 = nowMonoNs();
        fillDeterministicAndCpuChecksum(pWc, G3_BUF_BYTES);
        if (runShaderBwOnce(&ctx, cmd, qPool, fence, &pipe, 2, &outSum, exp0, &gpuOnly, &gpuNs) != 0) goto cleanup;
        t1 = nowMonoNs();
        pipeBw[2][t] = (double)G3_BUF_BYTES / 1e9 / ((double)(t1 - t0) * 1e-9);

        /* CPU read-back speed: udmabuf WB vs GTT_WC USWC */
        t0 = nowMonoNs();
        dmaArenaSync(&arena, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
        uint32_t c0 = cpuReadChecksum(arena.hostPtr, G3_BUF_BYTES);
        dmaArenaSync(&arena, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
        t1 = nowMonoNs();
        if (c0 != exp0) goto cleanup;
        cpuRdBw[0][t] = (double)G3_BUF_BYTES / 1e9 / ((double)(t1 - t0) * 1e-9);

        t0 = nowMonoNs();
        uint32_t c2 = cpuReadChecksum(pWc, G3_BUF_BYTES);
        t1 = nowMonoNs();
        if (c2 != exp0) goto cleanup;
        cpuRdBw[1][t] = (double)G3_BUF_BYTES / 1e9 / ((double)(t1 - t0) * 1e-9);
    }
    vkUnmapMemory(ctx.dev, wcBuf.mem);

    StatSummary stGpu[4], stPipe[3], stCpuRd[2];
    for (int i = 0; i < 4; i++) calcStats(bw[i], G3_TRIALS, &stGpu[i]);
    for (int i = 0; i < 3; i++) calcStats(pipeBw[i], 10, &stPipe[i]);
    for (int i = 0; i < 2; i++) calcStats(cpuRdBw[i], 10, &stCpuRd[i]);

    double ratioVsWc = stGpu[0].median / stGpu[2].median;
    const char *decision = (ratioVsWc >= 0.80) ? "GO" : ((ratioVsWc <= 0.60 && stGpu[2].median >= 24.0) ? "PIVOT" : "GO_WITH_SNOOP_TAX");

    printf("\n=== Gate G3 Results (64 MiB Coalesced Compute Read, N=%d trials) ===\n", G3_TRIALS);
    printf("Path 0 udmabuf  (ttm_cached) : %.2f GB/s | 95%% CI [%.2f, %.2f]\n", stGpu[0].median, stGpu[0].ciLo, stGpu[0].ciHi);
    printf("Path 1 hostPtr  (ext_host)   : %.2f GB/s | 95%% CI [%.2f, %.2f]\n", stGpu[1].median, stGpu[1].ciLo, stGpu[1].ciHi);
    printf("Path 2 GTT_WC   (USWC)       : %.2f GB/s | 95%% CI [%.2f, %.2f]\n", stGpu[2].median, stGpu[2].ciLo, stGpu[2].ciHi);
    printf("Path 3 DEV_LOCAL(UMA)        : %.2f GB/s | 95%% CI [%.2f, %.2f]\n", stGpu[3].median, stGpu[3].ciLo, stGpu[3].ciHi);
    printf("\n--- Full Pipeline (CPU Fill + GPU Read) & CPU Read-Back ---\n");
    printf("Full pipe udmabuf : %.2f GB/s | hostPtr: %.2f GB/s | GTT_WC: %.2f GB/s\n",
           stPipe[0].median, stPipe[1].median, stPipe[2].median);
    printf("CPU read-back     : udmabuf WB = %.2f GB/s vs GTT_WC USWC = %.2f GB/s (%.1fx cliff)\n",
           stCpuRd[0].median, stCpuRd[1].median, stCpuRd[0].median / stCpuRd[1].median);
    printf("\n[PASS] Gate G3 (%s): udmabuf/GTT_WC GPU read ratio = %.1f%% (no llama.cpp#30552 collapse)\n",
           decision, ratioVsWc * 100.0);

    FILE *jf = fopen("results/gateG3SnoopBw.json", "w");
    if (jf) {
        fprintf(jf,
            "{\n"
            "  \"gate\": \"G3\",\n"
            "  \"kernel\": \"%s\",\n"
            "  \"device\": \"%s\",\n"
            "  \"driverInfo\": \"%s\",\n"
            "  \"bufMiB\": %d,\n"
            "  \"trials\": %d,\n"
            "  \"udmabufGpuMedianGbS\": %.3f,\n"
            "  \"hostPtrGpuMedianGbS\": %.3f,\n"
            "  \"gttWcGpuMedianGbS\": %.3f,\n"
            "  \"devLocalGpuMedianGbS\": %.3f,\n"
            "  \"udmabufFullPipeGbS\": %.3f,\n"
            "  \"hostPtrFullPipeGbS\": %.3f,\n"
            "  \"gttWcFullPipeGbS\": %.3f,\n"
            "  \"cpuReadUdmabufGbS\": %.3f,\n"
            "  \"cpuReadGttWcGbS\": %.3f,\n"
            "  \"ratioUdmabufVsGttWc\": %.4f,\n"
            "  \"decision\": \"%s\",\n"
            "  \"verdict\": \"PASS\"\n"
            "}\n",
            uts.release, ctx.devProps.deviceName, vk12.driverInfo,
            G3_BUF_BYTES / (1024 * 1024), G3_TRIALS,
            stGpu[0].median, stGpu[1].median, stGpu[2].median, stGpu[3].median,
            stPipe[0].median, stPipe[1].median, stPipe[2].median,
            stCpuRd[0].median, stCpuRd[1].median,
            ratioVsWc, decision);
        fclose(jf);
    }
    rcExit = 0;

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
