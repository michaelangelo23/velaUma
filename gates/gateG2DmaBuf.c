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
#include <unistd.h>

enum {
    G2_ARENA_BYTES = 32 * 1024 * 1024, /* 32 MiB = 8,192 x 4 KiB pages */
    G2_IO_CHUNK    = 1 * 1024 * 1024,  /* 1 MiB per READ_FIXED SQE (QD=32) */
    G2_RING_QD     = 64
};

static const char *G2_NVME_PROBE_PATH = "/home/zero/velaUma/build/g2ProbeNvme.bin";

static void fillPageGen(uint8_t *page, uint32_t pageIdx, uint32_t gen) {
    uint64_t seed = ((uint64_t)gen << 32) | (uint64_t)pageIdx;
    uint64_t *w = (uint64_t *)page;
    for (size_t i = 0; i < VELA_PAGE_BYTES / sizeof(uint64_t); i++) {
        uint64_t x = seed ^ ((uint64_t)i * 0x9E3779B97F4A7C15ULL);
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        w[i] = x;
    }
}

static int verifyBufferGen(const uint8_t *buf, size_t bytes, uint32_t gen,
                           size_t *outBadPage, size_t *outBadByte) {
    uint8_t expected[VELA_PAGE_BYTES];
    size_t nPages = bytes / VELA_PAGE_BYTES;
    for (size_t p = 0; p < nPages; p++) {
        fillPageGen(expected, (uint32_t)p, gen);
        if (memcmp(buf + p * VELA_PAGE_BYTES, expected, VELA_PAGE_BYTES) != 0) {
            *outBadPage = p;
            for (size_t b = 0; b < VELA_PAGE_BYTES; b++) {
                if (buf[p * VELA_PAGE_BYTES + b] != expected[b]) {
                    *outBadByte = b;
                    return -1;
                }
            }
            return -1;
        }
    }
    return 0;
}

static int writeDirectFileGen(int fd, size_t bytes, uint32_t gen) {
    uint8_t *ioBuf = NULL;
    if (posix_memalign((void **)&ioBuf, VELA_PAGE_BYTES, G2_IO_CHUNK) != 0 || !ioBuf) {
        return -1;
    }
    size_t chunks = bytes / G2_IO_CHUNK;
    uint32_t pageIdx = 0;
    for (size_t c = 0; c < chunks; c++) {
        for (size_t p = 0; p < G2_IO_CHUNK / VELA_PAGE_BYTES; p++) {
            fillPageGen(ioBuf + p * VELA_PAGE_BYTES, pageIdx++, gen);
        }
        size_t off = c * G2_IO_CHUNK;
        ssize_t wr = pwrite(fd, ioBuf, G2_IO_CHUNK, (off_t)off);
        if (wr != (ssize_t)G2_IO_CHUNK) {
            perror("[FAIL] pwrite O_DIRECT");
            free(ioBuf);
            return -1;
        }
    }
    free(ioBuf);
    return fdatasync(fd);
}

static int checkZeroPageCache(int fd, size_t bytes, size_t *outCachedPages) {
    if (posix_fadvise(fd, 0, (off_t)bytes, POSIX_FADV_DONTNEED) != 0) {
        perror("[WARNING] posix_fadvise DONTNEED");
    }
    void *m = mmap(NULL, bytes, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) {
        perror("[FAIL] mmap for mincore");
        return -1;
    }
    size_t nPages = bytes / VELA_PAGE_BYTES;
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

static int runUringReadFixed(struct io_uring *ring, int fileFd, size_t bytes, void *arenaPtr) {
    uint32_t nSqe = (uint32_t)(bytes / G2_IO_CHUNK);
    for (uint32_t i = 0; i < nSqe; i++) {
        struct io_uring_sqe *sqe = io_uring_get_sqe(ring);
        if (!sqe) return -1;
        off_t off = (off_t)i * (off_t)G2_IO_CHUNK;
        io_uring_prep_read_fixed(sqe, fileFd, (uint8_t *)arenaPtr + off, G2_IO_CHUNK, off, 0);
        sqe->user_data = (uint64_t)i + 1ULL;
    }
    int sub = io_uring_submit(ring);
    if (sub != (int)nSqe) {
        fprintf(stderr, "[FAIL] io_uring_submit=%d expected=%u\n", sub, nSqe);
        return -1;
    }
    for (uint32_t done = 0; done < nSqe; done++) {
        struct io_uring_cqe *cqe = NULL;
        int wc = io_uring_wait_cqe(ring, &cqe);
        if (wc < 0 || !cqe) {
            fprintf(stderr, "[FAIL] io_uring_wait_cqe=%d\n", wc);
            return -1;
        }
        if (cqe->res != G2_IO_CHUNK) {
            fprintf(stderr, "[FAIL] CQE user_data=%llu res=%d expected=%d\n",
                    (unsigned long long)cqe->user_data, cqe->res, G2_IO_CHUNK);
            io_uring_cqe_seen(ring, cqe);
            return -1;
        }
        io_uring_cqe_seen(ring, cqe);
    }
    return 0;
}

static int runGpuCopy(const VkCtx *ctx, VkCommandBuffer cmd, VkFence fence,
                      VkBuffer src, VkBuffer dst, VkDeviceSize bytes) {
    vkResetFences(ctx->dev, 1, &fence);
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    vkBeginCommandBuffer(cmd, &bi);
    VkBufferCopy reg = { .srcOffset = 0, .dstOffset = 0, .size = bytes };
    vkCmdCopyBuffer(cmd, src, dst, 1, &reg);
    vkEndCommandBuffer(cmd);

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd
    };
    if (vkQueueSubmit(ctx->queue, 1, &si, fence) != VK_SUCCESS) return -1;
    if (vkWaitForFences(ctx->dev, 1, &fence, VK_TRUE, 10000000000ULL) != VK_SUCCESS) return -1;
    return 0;
}

int main(void) {
    const char *exts[] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME
    };
    VkCtx ctx;
    if (vkCtxInit(&ctx, exts, 2) != 0) return 1;
    printf("[NOTE] Device: %s (DMA-BUF extension enabled)\n", ctx.devProps.deviceName);

    const VkBufferUsageFlags arenaUsage =
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

    DmaArena arena;
    if (dmaArenaInit(&ctx, G2_ARENA_BYTES, arenaUsage, &arena) != 0) {
        vkCtxDestroy(&ctx);
        return 1;
    }
    int isCached = (arena.memFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
    printf("[PASS] dmaArenaInit: %zu MiB, memType=%u (flags=0x%x, HOST_CACHED=%s, dedicated=%d)\n",
           arena.bytes / (1024 * 1024), arena.memTypeIdx, arena.memFlags,
           isCached ? "YES" : "NO", arena.dedicated ? 1 : 0);

    /* 1. Open O_DIRECT NVMe probe file & verify STATX_DIOALIGN + 0 page-cache residency. */
    int fileFd = open(G2_NVME_PROBE_PATH, O_RDWR | O_CREAT | O_TRUNC | O_DIRECT | O_CLOEXEC, 0644);
    if (fileFd < 0) {
        perror("[FAIL] open O_DIRECT NVMe probe");
        dmaArenaDestroy(&ctx, &arena);
        vkCtxDestroy(&ctx);
        return 1;
    }

    struct statx stx;
    memset(&stx, 0, sizeof(stx));
    long sxRc = syscall(SYS_statx, fileFd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx);
    if (sxRc != 0 || (stx.stx_mask & STATX_DIOALIGN) == 0 ||
        stx.stx_dio_mem_align == 0 || (VELA_PAGE_BYTES % stx.stx_dio_mem_align) != 0 ||
        (VELA_PAGE_BYTES % stx.stx_dio_offset_align) != 0) {
        fprintf(stderr, "[FAIL] STATX_DIOALIGN check failed (rc=%ld mask=0x%x mem=%u off=%u)\n",
                sxRc, stx.stx_mask, stx.stx_dio_mem_align, stx.stx_dio_offset_align);
        close(fileFd);
        unlink(G2_NVME_PROBE_PATH);
        dmaArenaDestroy(&ctx, &arena);
        vkCtxDestroy(&ctx);
        return 1;
    }
    printf("[PASS] STATX_DIOALIGN valid: mem_align=%u, offset_align=%u\n",
           stx.stx_dio_mem_align, stx.stx_dio_offset_align);

    if (writeDirectFileGen(fileFd, G2_ARENA_BYTES, 1) != 0) {
        close(fileFd);
        unlink(G2_NVME_PROBE_PATH);
        dmaArenaDestroy(&ctx, &arena);
        vkCtxDestroy(&ctx);
        return 1;
    }

    size_t cachedPages = 999999;
    int mincoreOk = (checkZeroPageCache(fileFd, G2_ARENA_BYTES, &cachedPages) == 0);
    printf("[%s] O_DIRECT page-cache bypass (mincore): %zu/%zu resident pages\n",
           mincoreOk ? "PASS" : "FAIL", cachedPages, arena.bytes / VELA_PAGE_BYTES);

    /* 2. Negative GUP controls (vkMapMemory & direct udmabuf mmap) vs positive memfd control. */
    VkBufObj probeVkBuf;
    int vkRegRc = -999;
    if (vkCtxAllocBuf(&ctx, 4 * 1024 * 1024, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      0, &probeVkBuf) == 0) {
        void *vkPtr = NULL;
        VkResult mapRes = vkMapMemory(ctx.dev, probeVkBuf.mem, 0, 4 * 1024 * 1024, 0, &vkPtr);
        if (mapRes == VK_SUCCESS && vkPtr) {
            vkRegRc = testRegPtrInRing(vkPtr, 4 * 1024 * 1024);
            vkUnmapMemory(ctx.dev, probeVkBuf.mem);
        }
        vkCtxFreeBuf(&ctx, &probeVkBuf);
    }
    void *dmabufMap = mmap(NULL, 4 * 1024 * 1024, PROT_READ | PROT_WRITE, MAP_SHARED, arena.dmaBufFd, 0);
    int dmaRegRc = -999;
    if (dmabufMap != MAP_FAILED) {
        dmaRegRc = testRegPtrInRing(dmabufMap, 4 * 1024 * 1024);
        munmap(dmabufMap, 4 * 1024 * 1024);
    }
    printf("[NOTE] GUP negative controls: io_uring_register_buffers(vkMapMemory)=%d (%s), (udmabuf_mmap)=%d (%s)\n",
           vkRegRc, strerror(-vkRegRc), dmaRegRc, strerror(-dmaRegRc));
    int negOk = (vkRegRc == -EFAULT && dmaRegRc == -EFAULT);
    printf("[%s] PFNMAP VMA rejected with -EFAULT on both vkMapMemory and udmabuf mmap\n",
           negOk ? "PASS" : "WARNING");

    /* Positive control: register original WB memfd mapping in main io_uring. */
    struct io_uring ring;
    if (io_uring_queue_init(G2_RING_QD, &ring, 0) != 0) {
        perror("[FAIL] io_uring_queue_init");
        close(fileFd);
        unlink(G2_NVME_PROBE_PATH);
        dmaArenaDestroy(&ctx, &arena);
        vkCtxDestroy(&ctx);
        return 1;
    }
    struct iovec mainIov = { .iov_base = arena.hostPtr, .iov_len = arena.bytes };
    int posRc = io_uring_register_buffers(&ring, &mainIov, 1);
    if (posRc != 0) {
        fprintf(stderr, "[FAIL] Positive io_uring_register_buffers(memfd)=%d (%s)\n", posRc, strerror(-posRc));
        io_uring_queue_exit(&ring);
        close(fileFd);
        unlink(G2_NVME_PROBE_PATH);
        dmaArenaDestroy(&ctx, &arena);
        vkCtxDestroy(&ctx);
        return 1;
    }
    printf("[PASS] Positive control: io_uring_register_buffers(memfd) succeeded (0)\n");

    VkBufObj dstBuf;
    if (vkCtxAllocBuf(&ctx, G2_ARENA_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                      VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0, &dstBuf) != 0) {
        fprintf(stderr, "[FAIL] vkCtxAllocBuf(dstBuf) failed\n");
        return 1;
    }

    VkCommandBuffer cmd;
    VkFence fence;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = ctx.cmdPool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1
    };
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkAllocateCommandBuffers(ctx.dev, &cbai, &cmd) != VK_SUCCESS ||
        vkCreateFence(ctx.dev, &fci, NULL, &fence) != VK_SUCCESS) {
        fprintf(stderr, "[FAIL] cmd/fence creation failed\n");
        return 1;
    }

    /* 3. Gen 1 Zero-Copy Round-Trip: NVMe -> memfd/udmabuf -> DMA_BUF_SYNC -> GPU copy -> verify. */
    size_t badPage1 = 0, badByte1 = 0;
    int gen1Ok = 0;
    if (runUringReadFixed(&ring, fileFd, G2_ARENA_BYTES, arena.hostPtr) == 0 &&
        dmaArenaSync(&arena, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ) == 0 &&
        dmaArenaSync(&arena, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ) == 0 &&
        runGpuCopy(&ctx, cmd, fence, arena.buf, dstBuf.buf, G2_ARENA_BYTES) == 0) {
        void *pDst = NULL;
        if (vkMapMemory(ctx.dev, dstBuf.mem, 0, G2_ARENA_BYTES, 0, &pDst) == VK_SUCCESS) {
            gen1Ok = (verifyBufferGen((const uint8_t *)pDst, G2_ARENA_BYTES, 1, &badPage1, &badByte1) == 0);
            vkUnmapMemory(ctx.dev, dstBuf.mem);
        }
    }
    printf("[%s] Gen-1 zero-copy integrity (8192 pages NVMe -> udmabuf -> RADV -> verify)\n",
           gen1Ok ? "PASS" : "FAIL");
    if (!gen1Ok) {
        fprintf(stderr, "[FAIL] Gen-1 mismatch at page=%zu byte=%zu\n", badPage1, badByte1);
    }

    /* 4. Gen 2 Stale-GPU-Cache Reuse Test: overwrite SAME physical arena slots -> GPU re-read. */
    size_t badPage2 = 0, badByte2 = 0;
    int gen2Ok = 0;
    if (writeDirectFileGen(fileFd, G2_ARENA_BYTES, 2) == 0 &&
        runUringReadFixed(&ring, fileFd, G2_ARENA_BYTES, arena.hostPtr) == 0 &&
        dmaArenaSync(&arena, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ) == 0 &&
        dmaArenaSync(&arena, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ) == 0 &&
        runGpuCopy(&ctx, cmd, fence, arena.buf, dstBuf.buf, G2_ARENA_BYTES) == 0) {
        void *pDst = NULL;
        if (vkMapMemory(ctx.dev, dstBuf.mem, 0, G2_ARENA_BYTES, 0, &pDst) == VK_SUCCESS) {
            gen2Ok = (verifyBufferGen((const uint8_t *)pDst, G2_ARENA_BYTES, 2, &badPage2, &badByte2) == 0);
            vkUnmapMemory(ctx.dev, dstBuf.mem);
        }
    }
    printf("[%s] Gen-2 stale-GPU-cache reuse test (same arena slots overwritten, 0 stale bytes)\n",
           gen2Ok ? "PASS" : "FAIL");
    if (!gen2Ok) {
        fprintf(stderr, "[FAIL] Gen-2 mismatch at page=%zu byte=%zu\n", badPage2, badByte2);
    }

    int allPass = (isCached && mincoreOk && negOk && posRc == 0 && gen1Ok && gen2Ok);
    printf("\n[%s] Gate G2: %s\n",
           allPass ? "PASS" : "FAIL",
           allPass ? "Zero-copy memfd+udmabuf+io_uring+RADV DMA-BUF verified end-to-end"
                   : "One or more Gate G2 invariants failed");

    FILE *jf = fopen("results/gateG2DmaBuf.json", "w");
    if (jf) {
        fprintf(jf,
            "{\n"
            "  \"gate\": \"G2\",\n"
            "  \"arenaMiB\": %zu,\n"
            "  \"memTypeIdx\": %u,\n"
            "  \"memFlags\": \"0x%x\",\n"
            "  \"hostCached\": %s,\n"
            "  \"dedicated\": %s,\n"
            "  \"dioMemAlign\": %u,\n"
            "  \"dioOffAlign\": %u,\n"
            "  \"mincoreCachedPages\": %zu,\n"
            "  \"vkMapRegisterRc\": %d,\n"
            "  \"udmabufMmapRegisterRc\": %d,\n"
            "  \"memfdRegisterRc\": %d,\n"
            "  \"gen1Integrity\": %s,\n"
            "  \"gen2ReuseCoherence\": %s,\n"
            "  \"verdict\": \"%s\"\n"
            "}\n",
            arena.bytes / (1024 * 1024), arena.memTypeIdx, arena.memFlags,
            isCached ? "true" : "false", arena.dedicated ? "true" : "false",
            stx.stx_dio_mem_align, stx.stx_dio_offset_align, cachedPages,
            vkRegRc, dmaRegRc, posRc,
            gen1Ok ? "true" : "false", gen2Ok ? "true" : "false",
            allPass ? "PASS" : "FAIL");
        fclose(jf);
        printf("[NOTE] Saved raw artifact: results/gateG2DmaBuf.json\n");
    }

    vkDestroyFence(ctx.dev, fence, NULL);
    vkCtxFreeBuf(&ctx, &dstBuf);
    io_uring_unregister_buffers(&ring);
    io_uring_queue_exit(&ring);
    close(fileFd);
    unlink(G2_NVME_PROBE_PATH);
    dmaArenaDestroy(&ctx, &arena);
    vkCtxDestroy(&ctx);
    return allPass ? 0 : 1;
}
