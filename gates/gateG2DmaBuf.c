#define _GNU_SOURCE
#include "dmaArena.h"
#include "gateStats.h"
#include "velaTypes.h"
#include "vkCtx.h"
#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
#include <linux/dma-buf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <unistd.h>

enum {
    G2_ARENA_BYTES  = 32 * 1024 * 1024, /* 32 MiB = 8,192 x 4 KiB pages */
    G2_HOT_L2_BYTES = 256 * 1024,       /* 256 KiB sub-L2 compute shader test region */
    G2_HOT_REPS     = 4,
    G2_IO_CHUNK     = 1 * 1024 * 1024,  /* 1 MiB per READ_FIXED SQE */
    G2_RING_QD      = 64
};

static const char *G2_PROBE_REL = "build/g2ProbeNvme.bin";
static const char *G2_SPV_PATH  = "build/shaders/g2ReadSum.spv";

static void fillPageGen(uint8_t *page, size_t pageSz, uint32_t pageIdx, uint32_t gen) {
    uint64_t seed = ((uint64_t)gen << 32) | (uint64_t)pageIdx;
    for (size_t off = 0; off < pageSz; off += sizeof(uint64_t)) {
        uint64_t i = off / sizeof(uint64_t);
        uint64_t x = seed ^ (i * 0x9E3779B97F4A7C15ULL);
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        memcpy(page + off, &x, sizeof(x));
    }
}

static int verifyBufferGen(const uint8_t *buf, size_t bytes, size_t pageSz, uint32_t gen,
                           size_t *outBadPage, size_t *outBadByte) {
    if ((bytes % pageSz) != 0) return -1;
    uint8_t expected[4096];
    if (pageSz > sizeof(expected)) return -1;

    size_t nPages = bytes / pageSz;
    for (size_t p = 0; p < nPages; p++) {
        fillPageGen(expected, pageSz, (uint32_t)p, gen);
        const uint8_t *got = buf + p * pageSz;
        if (memcmp(got, expected, pageSz) != 0) {
            *outBadPage = p;
            for (size_t b = 0; b < pageSz; b++) {
                if (got[b] != expected[b]) {
                    *outBadByte = b;
                    return -1;
                }
            }
            return -1;
        }
    }
    return 0;
}

static int writeDirectFileGen(int fd, size_t bytes, size_t pageSz, uint32_t gen) {
    if ((bytes % G2_IO_CHUNK) != 0) return -1;
    void *raw = NULL;
    if (posix_memalign(&raw, pageSz, G2_IO_CHUNK) != 0 || !raw) return -1;
    uint8_t *ioBuf = (uint8_t *)raw;

    size_t chunks = bytes / G2_IO_CHUNK;
    uint32_t pageIdx = 0;
    for (size_t c = 0; c < chunks; c++) {
        for (size_t off = 0; off < G2_IO_CHUNK; off += pageSz) {
            fillPageGen(ioBuf + off, pageSz, pageIdx++, gen);
        }
        size_t fileOff = c * G2_IO_CHUNK;
        ssize_t wr = pwrite(fd, ioBuf, G2_IO_CHUNK, (off_t)fileOff);
        if (wr != (ssize_t)G2_IO_CHUNK) {
            perror("[FAIL] pwrite O_DIRECT");
            free(raw);
            return -1;
        }
    }
    free(raw);
    return fdatasync(fd);
}

/* Sample mincore BEFORE any posix_fadvise so buffered-I/O fallbacks are detected. */
static int checkZeroPageCache(int fd, size_t bytes, size_t pageSz, size_t *outCachedPages) {
    if ((bytes % pageSz) != 0) return -1;
    void *m = mmap(NULL, bytes, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) {
        perror("[FAIL] mmap for mincore");
        return -1;
    }
    size_t nPages = bytes / pageSz;
    unsigned char *vec = malloc(nPages);
    if (!vec || mincore(m, bytes, vec) != 0) {
        perror("[FAIL] mincore");
        free(vec);
        munmap(m, bytes);
        return -1;
    }
    size_t cached = 0;
    for (size_t i = 0; i < nPages; i++) {
        if (vec[i] & 1u) cached++;
    }
    *outCachedPages = cached;
    free(vec);
    munmap(m, bytes);
    return (cached == 0) ? 0 : -1;
}

static int testRegPtrInRing(void *ptr, size_t len) {
    struct io_uring ring;
    if (io_uring_queue_init(8, &ring, 0) != 0) return -999;
    struct iovec iov = { .iov_base = ptr, .iov_len = len };
    int rc = io_uring_register_buffers(&ring, &iov, 1);
    if (rc == 0) io_uring_unregister_buffers(&ring);
    io_uring_queue_exit(&ring);
    return rc;
}

static int checkPfnmapVma(const void *ptr) {
    FILE *fp = fopen("/proc/self/smaps", "r");
    if (!fp) return 0;
    uintptr_t addr = (uintptr_t)ptr;
    char line[256];
    int inRange = 0, hasPfnmap = 0;
    while (fgets(line, sizeof(line), fp)) {
        uintptr_t lo = 0, hi = 0;
        if (sscanf(line, "%lx-%lx ", &lo, &hi) == 2) {
            inRange = (addr >= lo && addr < hi);
            continue;
        }
        if (inRange && strncmp(line, "VmFlags:", 8) == 0) {
            if (strstr(line, " pf") || strstr(line, " io")) hasPfnmap = 1;
            break;
        }
    }
    fclose(fp);
    return hasPfnmap;
}

static int runUringReadFixed(struct io_uring *ring, int fileFd, size_t bytes, void *arenaPtr) {
    if ((bytes % G2_IO_CHUNK) != 0) return -1;
    uint32_t nSqe = (uint32_t)(bytes / G2_IO_CHUNK);
    uint32_t submitted = 0;
    for (uint32_t i = 0; i < nSqe; i++) {
        struct io_uring_sqe *sqe = io_uring_get_sqe(ring);
        if (!sqe) break;
        off_t off = (off_t)i * (off_t)G2_IO_CHUNK;
        io_uring_prep_read_fixed(sqe, fileFd, (uint8_t *)arenaPtr + off, G2_IO_CHUNK, off, 0);
        sqe->user_data = (uint64_t)i + 1ULL;
        submitted++;
    }
    int sub = (submitted == nSqe) ? io_uring_submit(ring) : -1;
    if (sub < 0) sub = 0;

    int bad = (sub != (int)nSqe);
    for (int done = 0; done < sub; done++) {
        struct io_uring_cqe *cqe = NULL;
        if (io_uring_wait_cqe(ring, &cqe) < 0 || !cqe) {
            bad = 1;
            break;
        }
        if (cqe->res != G2_IO_CHUNK) bad = 1;
        io_uring_cqe_seen(ring, cqe);
    }
    return bad ? -1 : 0;
}

typedef struct {
    VkShaderModule        mod;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout      pipeLay;
    VkPipeline            pipe;
    VkDescriptorPool      dPool;
    VkDescriptorSet       dSet;
} G2ComputePipe;

static int loadSpvFile(const char *path, uint32_t **outWords, size_t *outBytes) {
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

static int initComputePipe(const VkCtx *ctx, VkBuffer srcBuf, VkDeviceSize srcBytes,
                           VkBuffer dstBuf, VkDeviceSize dstBytes, G2ComputePipe *p) {
    memset(p, 0, sizeof(*p));
    uint32_t *spv = NULL;
    size_t spvBytes = 0;
    if (loadSpvFile(G2_SPV_PATH, &spv, &spvBytes) != 0) {
        fprintf(stderr, "[FAIL] Failed to load SPIR-V: %s\n", G2_SPV_PATH);
        return -1;
    }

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

    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 8 };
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

    VkDescriptorPoolSize poolSz = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &poolSz
    };
    if (vkCreateDescriptorPool(ctx->dev, &dpci, NULL, &p->dPool) != VK_SUCCESS) return -1;

    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = p->dPool,
        .descriptorSetCount = 1,
        .pSetLayouts = &p->dsl
    };
    if (vkAllocateDescriptorSets(ctx->dev, &dsai, &p->dSet) != VK_SUCCESS) return -1;

    VkDescriptorBufferInfo dbis[2] = {
        { .buffer = srcBuf, .offset = 0, .range = srcBytes },
        { .buffer = dstBuf, .offset = 0, .range = dstBytes }
    };
    VkWriteDescriptorSet writes[2] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = p->dSet, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbis[0] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = p->dSet, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbis[1] }
    };
    vkUpdateDescriptorSets(ctx->dev, 2, writes, 0, NULL);
    return 0;
}

static void destroyComputePipe(const VkCtx *ctx, G2ComputePipe *p) {
    if (!ctx || !ctx->dev || !p) return;
    if (p->dPool)   vkDestroyDescriptorPool(ctx->dev, p->dPool, NULL);
    if (p->pipe)    vkDestroyPipeline(ctx->dev, p->pipe, NULL);
    if (p->pipeLay) vkDestroyPipelineLayout(ctx->dev, p->pipeLay, NULL);
    if (p->dsl)     vkDestroyDescriptorSetLayout(ctx->dev, p->dsl, NULL);
    if (p->mod)     vkDestroyShaderModule(ctx->dev, p->mod, NULL);
    memset(p, 0, sizeof(*p));
}

static int runHotComputeAndFullCopy(const VkCtx *ctx, VkCommandBuffer cmd, VkFence fence,
                                    const G2ComputePipe *p, VkBuffer arenaBuf,
                                    VkBuffer dstCopyBuf, VkDeviceSize fullBytes,
                                    VkDeviceSize hotBytes) {
    if (vkResetFences(ctx->dev, 1, &fence) != VK_SUCCESS) return -1;
    if (vkResetCommandBuffer(cmd, 0) != VK_SUCCESS) return -1;

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return -1;

    /* Acquire external DMA-BUF ownership into GPU queue + invalidate GPU L1/L2 caches. */
    VkBufferMemoryBarrier acq = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
        .dstQueueFamilyIndex = ctx->qFam,
        .buffer = arenaBuf,
        .offset = 0,
        .size = fullBytes
    };
    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 0, NULL, 1, &acq, 0, NULL);

    /* 1. Sub-L2 compute shader read (256 KiB x 4 reps) to stress GPU shader L1/L2 coherency. */
    uint32_t pc[2] = { (uint32_t)(hotBytes / sizeof(uint32_t)), G2_HOT_REPS };
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeLay, 0, 1, &p->dSet, 0, NULL);
    vkCmdPushConstants(cmd, p->pipeLay, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    uint32_t groups = (pc[0] + 63u) / 64u;
    vkCmdDispatch(cmd, groups, 1, 1);

    /* 2. Full 32 MiB copy verification path. */
    VkBufferCopy reg = { .srcOffset = 0, .dstOffset = 0, .size = fullBytes };
    vkCmdCopyBuffer(cmd, arenaBuf, dstCopyBuf, 1, &reg);

    /* Release external DMA-BUF back to FOREIGN + flush SHADER_WRITE & TRANSFER_WRITE to HOST_READ. */
    VkBufferMemoryBarrier rel = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
        .dstAccessMask = 0,
        .srcQueueFamilyIndex = ctx->qFam,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
        .buffer = arenaBuf,
        .offset = 0,
        .size = fullBytes
    };
    VkMemoryBarrier hostVis = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT
    };
    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
        0, 1, &hostVis, 1, &rel, 0, NULL);

    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) return -1;

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd
    };
    if (vkQueueSubmit(ctx->queue, 1, &si, fence) != VK_SUCCESS) return -1;
    if (vkWaitForFences(ctx->dev, 1, &fence, VK_TRUE, 10000000000ULL) != VK_SUCCESS) return -1;
    return 0;
}

static int verifyMappedBuf(const VkCtx *ctx, const VkBufObj *buf, size_t bytes,
                         size_t pageSz, uint32_t gen, size_t *badP, size_t *badB) {
    void *p = NULL;
    if (vkMapMemory(ctx->dev, buf->mem, 0, bytes, 0, &p) != VK_SUCCESS) return -1;
    VkMappedMemoryRange rng = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = buf->mem,
        .offset = 0,
        .size = VK_WHOLE_SIZE
    };
    if (vkInvalidateMappedMemoryRanges(ctx->dev, 1, &rng) != VK_SUCCESS) { vkUnmapMemory(ctx->dev, buf->mem); return -1; }
    int rc = verifyBufferGen((const uint8_t *)p, bytes, pageSz, gen, badP, badB);
    vkUnmapMemory(ctx->dev, buf->mem);
    return rc;
}

static const char *fmtErrno(int rc) {
    return (rc < 0 && rc > -4096) ? strerror(-rc) : "failed";
}

int main(void) {
    int rcExit = 1;
    size_t pageSz = (size_t)sysconf(_SC_PAGESIZE);
    if (pageSz == 0 || pageSz > 4096) pageSz = VELA_PAGE_BYTES;

    const char *exts[] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME
    };

    VkCtx ctx = {0};
    DmaArena arena = DMA_ARENA_INIT;
    VkBufObj dstCopy = {0}, dstHot = {0};
    G2ComputePipe pipe = {0};
    VkFence fence = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    struct io_uring ring = {0};
    bool ringInit = false, ringReg = false;
    int fileFd = -1;

    struct utsname uts;
    uname(&uts);
    VkPhysicalDeviceVulkan12Properties vk12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES };
    VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &vk12 };

    if (vkCtxInit(&ctx, exts, 3) != 0) goto cleanup;
    vkGetPhysicalDeviceProperties2(ctx.physDev, &p2);
    printf("[NOTE] Host: Linux %s | %s (%s)\n", uts.release, ctx.devProps.deviceName, vk12.driverInfo);

    const VkBufferUsageFlags arenaUsage =
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (dmaArenaInit(&ctx, G2_ARENA_BYTES, arenaUsage, &arena) != 0) goto cleanup;

    int isCached = (arena.memFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
    printf("[PASS] dmaArenaInit: %zu MiB, memType=%u (flags=0x%x, HOST_CACHED=%s, dedicated=%d)\n",
           arena.logicalBytes / (1024 * 1024), arena.memTypeIdx, arena.memFlags,
           isCached ? "YES" : "NO", arena.dedicated ? 1 : 0);

    fileFd = open(G2_PROBE_REL, O_RDWR | O_CREAT | O_TRUNC | O_DIRECT | O_CLOEXEC, 0644);
    if (fileFd < 0) { perror("[FAIL] open O_DIRECT probe"); goto cleanup; }

    struct statx stx = {0};
    long sxRc = syscall(SYS_statx, fileFd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx);
    if (sxRc != 0 || (stx.stx_mask & STATX_DIOALIGN) == 0 ||
        stx.stx_dio_mem_align == 0 || stx.stx_dio_offset_align == 0 ||
        (pageSz % stx.stx_dio_mem_align) != 0 || (pageSz % stx.stx_dio_offset_align) != 0) {
        fprintf(stderr, "[FAIL] STATX_DIOALIGN failed\n");
        goto cleanup;
    }
    printf("[PASS] STATX_DIOALIGN valid: mem_align=%u, offset_align=%u\n",
           stx.stx_dio_mem_align, stx.stx_dio_offset_align);

    if (writeDirectFileGen(fileFd, G2_ARENA_BYTES, pageSz, 1) != 0) goto cleanup;

    size_t cachedPages = 999999;
    int mincoreOk = (checkZeroPageCache(fileFd, G2_ARENA_BYTES, pageSz, &cachedPages) == 0);
    printf("[%s] O_DIRECT page-cache bypass (mincore BEFORE fadvise): %zu/%zu cached pages\n",
           mincoreOk ? "PASS" : "FAIL", cachedPages, G2_ARENA_BYTES / pageSz);

    /* Negative GUP / PFNMAP controls + positive memfd control. */
    VkBufObj probeVkBuf = {0};
    int vkRegRc = -999, vkPfn = 0;
    if (vkCtxAllocBuf(&ctx, 4 * 1024 * 1024, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      0, &probeVkBuf) == 0) {
        void *vkPtr = NULL;
        if (vkMapMemory(ctx.dev, probeVkBuf.mem, 0, 4 * 1024 * 1024, 0, &vkPtr) == VK_SUCCESS && vkPtr) {
            vkPfn = checkPfnmapVma(vkPtr);
            vkRegRc = testRegPtrInRing(vkPtr, 4 * 1024 * 1024);
            vkUnmapMemory(ctx.dev, probeVkBuf.mem);
        }
        vkCtxFreeBuf(&ctx, &probeVkBuf);
    }
    int dmaRegRc = -999, dmaPfn = 0;
    void *dmabufMap = mmap(NULL, 4 * 1024 * 1024, PROT_READ | PROT_WRITE, MAP_SHARED, arena.dmaBufFd, 0);
    if (dmabufMap != MAP_FAILED) {
        dmaPfn = checkPfnmapVma(dmabufMap);
        dmaRegRc = testRegPtrInRing(dmabufMap, 4 * 1024 * 1024);
        munmap(dmabufMap, 4 * 1024 * 1024);
    }
    int negOk = (vkRegRc == -EFAULT && dmaRegRc == -EFAULT && vkPfn && dmaPfn);
    printf("[%s] PFNMAP negative GUP: vkMapMemory=%d (%s, pfn=%d), udmabuf_mmap=%d (%s, pfn=%d)\n",
           negOk ? "PASS" : "FAIL", vkRegRc, fmtErrno(vkRegRc), vkPfn, dmaRegRc, fmtErrno(dmaRegRc), dmaPfn);

    if (io_uring_queue_init(G2_RING_QD, &ring, 0) != 0) { perror("[FAIL] io_uring_queue_init"); goto cleanup; }
    ringInit = true;
    struct iovec mainIov = { .iov_base = arena.hostPtr, .iov_len = arena.backingBytes };
    int posRc = io_uring_register_buffers(&ring, &mainIov, 1);
    if (posRc != 0) { fprintf(stderr, "[FAIL] register memfd=%d (%s)\n", posRc, fmtErrno(posRc)); goto cleanup; }
    ringReg = true;
    printf("[PASS] Positive control: io_uring_register_buffers(memfd) succeeded (0)\n");

    const VkMemoryPropertyFlags dstReq =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    if (vkCtxAllocBuf(&ctx, G2_ARENA_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, dstReq, 0, &dstCopy) != 0) goto cleanup;
    if (vkCtxAllocBuf(&ctx, G2_HOT_L2_BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dstReq, 0, &dstHot) != 0) goto cleanup;
    if (initComputePipe(&ctx, arena.buf, G2_HOT_L2_BYTES, dstHot.buf, G2_HOT_L2_BYTES, &pipe) != 0) goto cleanup;

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = ctx.cmdPool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1
    };
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkAllocateCommandBuffers(ctx.dev, &cbai, &cmd) != VK_SUCCESS ||
        vkCreateFence(ctx.dev, &fci, NULL, &fence) != VK_SUCCESS) goto cleanup;

    /* Gen-1: WRITE sync bracket around io_uring O_DIRECT -> post-read mincore -> READ bracket CPU check -> GPU. */
    size_t bp1 = 0, bb1 = 0, bp1Hot = 0, bb1Hot = 0, bp1Cpu = 0, bb1Cpu = 0, postReadCached1 = 999999;
    int gen1CpuOk = 0, gen1CopyOk = 0, gen1HotOk = 0;
    if (dmaArenaSync(&arena, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE) == 0) {
        int ioRc = runUringReadFixed(&ring, fileFd, G2_ARENA_BYTES, arena.hostPtr);
        int endWr = dmaArenaSync(&arena, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
        if (ioRc == 0 && endWr == 0 && checkZeroPageCache(fileFd, G2_ARENA_BYTES, pageSz, &postReadCached1) == 0) {
            if (dmaArenaSync(&arena, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ) == 0) {
                int cmpOk = (verifyBufferGen((const uint8_t *)arena.hostPtr, G2_ARENA_BYTES, pageSz, 1, &bp1Cpu, &bb1Cpu) == 0);
                int endRd = dmaArenaSync(&arena, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
                gen1CpuOk = (cmpOk && endRd == 0);
            }
            if (gen1CpuOk && runHotComputeAndFullCopy(&ctx, cmd, fence, &pipe, arena.buf, dstCopy.buf, G2_ARENA_BYTES, G2_HOT_L2_BYTES) == 0) {
                gen1CopyOk = (verifyMappedBuf(&ctx, &dstCopy, G2_ARENA_BYTES, pageSz, 1, &bp1, &bb1) == 0);
                gen1HotOk  = (verifyMappedBuf(&ctx, &dstHot, G2_HOT_L2_BYTES, pageSz, 1, &bp1Hot, &bb1Hot) == 0);
            }
        }
    }
    mincoreOk = (mincoreOk && postReadCached1 == 0);
    printf("[%s] Gen-1: cpu=%d copy32MiB=%d compute256KiB=%d\n",
           (gen1CpuOk && gen1CopyOk && gen1HotOk) ? "PASS" : "FAIL", gen1CpuOk, gen1CopyOk, gen1HotOk);

    /* Gen-2: In-place overwrite on NVMe -> same physical arena -> post-read mincore -> CPU check -> sub-L2 compute + copy. */
    size_t bp2 = 0, bb2 = 0, bp2Hot = 0, bb2Hot = 0, bp2Cpu = 0, bb2Cpu = 0;
    size_t cachedPages2 = 999999, postReadCached2 = 999999;
    int mincore2Ok = 0, gen2CpuOk = 0, gen2CopyOk = 0, gen2HotOk = 0;
    if (writeDirectFileGen(fileFd, G2_ARENA_BYTES, pageSz, 2) == 0 &&
        checkZeroPageCache(fileFd, G2_ARENA_BYTES, pageSz, &cachedPages2) == 0 &&
        dmaArenaSync(&arena, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE) == 0) {
        int ioRc = runUringReadFixed(&ring, fileFd, G2_ARENA_BYTES, arena.hostPtr);
        int endWr = dmaArenaSync(&arena, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
        if (ioRc == 0 && endWr == 0 && checkZeroPageCache(fileFd, G2_ARENA_BYTES, pageSz, &postReadCached2) == 0) {
            mincore2Ok = 1;
            if (dmaArenaSync(&arena, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ) == 0) {
                int cmpOk = (verifyBufferGen((const uint8_t *)arena.hostPtr, G2_ARENA_BYTES, pageSz, 2, &bp2Cpu, &bb2Cpu) == 0);
                int endRd = dmaArenaSync(&arena, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
                gen2CpuOk = (cmpOk && endRd == 0);
            }
            if (gen2CpuOk && runHotComputeAndFullCopy(&ctx, cmd, fence, &pipe, arena.buf, dstCopy.buf, G2_ARENA_BYTES, G2_HOT_L2_BYTES) == 0) {
                gen2CopyOk = (verifyMappedBuf(&ctx, &dstCopy, G2_ARENA_BYTES, pageSz, 2, &bp2, &bb2) == 0);
                gen2HotOk  = (verifyMappedBuf(&ctx, &dstHot, G2_HOT_L2_BYTES, pageSz, 2, &bp2Hot, &bb2Hot) == 0);
            }
        }
    }
    printf("[%s] Gen-2 reuse: mincore=%d cpu=%d copy32MiB=%d compute256KiB_L2=%d\n",
           (mincore2Ok && gen2CpuOk && gen2CopyOk && gen2HotOk) ? "PASS" : "FAIL",
           mincore2Ok, gen2CpuOk, gen2CopyOk, gen2HotOk);

    int allPass = (isCached && mincoreOk && mincore2Ok && negOk && posRc == 0 &&
                   gen1CpuOk && gen1CopyOk && gen1HotOk &&
                   gen2CpuOk && gen2CopyOk && gen2HotOk);
    rcExit = allPass ? 0 : 1;
    printf("\n[%s] Gate G2: %s\n", allPass ? "PASS" : "FAIL",
           allPass ? "Zero-copy memfd+udmabuf+io_uring+RADV DMA-BUF + sub-L2 compute coherence verified"
                   : "Gate G2 failed");

    FILE *jf = fopen("results/gateG2DmaBuf.json", "w");
    if (jf) {
        fprintf(jf,
            "{\n"
            "  \"gate\": \"G2\",\n"
            "  \"kernel\": \"%s\",\n"
            "  \"device\": \"%s\",\n"
            "  \"driverInfo\": \"%s\",\n"
            "  \"arenaMiB\": %d,\n"
            "  \"hotComputeKiB\": %d,\n"
            "  \"memTypeIdx\": %u,\n"
            "  \"memFlags\": \"0x%x\",\n"
            "  \"hostCached\": %s,\n"
            "  \"dedicated\": %s,\n"
            "  \"dioMemAlign\": %u,\n"
            "  \"dioOffAlign\": %u,\n"
            "  \"mincoreGen1Pages\": %zu,\n"
            "  \"mincoreGen2Pages\": %zu,\n"
            "  \"vkMapRegisterRc\": %d,\n"
            "  \"udmabufMmapRegisterRc\": %d,\n"
            "  \"memfdRegisterRc\": %d,\n"
            "  \"gen1Cpu\": %s,\n"
            "  \"gen1Copy32MiB\": %s,\n"
            "  \"gen1Compute256KiB\": %s,\n"
            "  \"gen2Cpu\": %s,\n"
            "  \"gen2Copy32MiB\": %s,\n"
            "  \"gen2Compute256KiB_L2\": %s,\n"
            "  \"verdict\": \"%s\"\n"
            "}\n",
            uts.release, ctx.devProps.deviceName, vk12.driverInfo,
            G2_ARENA_BYTES / (1024 * 1024), G2_HOT_L2_BYTES / 1024,
            arena.memTypeIdx, arena.memFlags,
            isCached ? "true" : "false", arena.dedicated ? "true" : "false",
            stx.stx_dio_mem_align, stx.stx_dio_offset_align, cachedPages, cachedPages2,
            vkRegRc, dmaRegRc, posRc,
            gen1CpuOk ? "true" : "false", gen1CopyOk ? "true" : "false", gen1HotOk ? "true" : "false",
            gen2CpuOk ? "true" : "false", gen2CopyOk ? "true" : "false", gen2HotOk ? "true" : "false",
            allPass ? "PASS" : "FAIL");
        fclose(jf);
    }

cleanup:
    if (ctx.dev) vkDeviceWaitIdle(ctx.dev);
    if (fence) vkDestroyFence(ctx.dev, fence, NULL);
    destroyComputePipe(&ctx, &pipe);
    vkCtxFreeBuf(&ctx, &dstHot);
    vkCtxFreeBuf(&ctx, &dstCopy);
    if (ringReg) io_uring_unregister_buffers(&ring);
    if (ringInit) io_uring_queue_exit(&ring);
    if (fileFd >= 0) { close(fileFd); unlink(G2_PROBE_REL); }
    dmaArenaDestroy(&ctx, &arena);
    vkCtxDestroy(&ctx);
    return rcExit;
}
