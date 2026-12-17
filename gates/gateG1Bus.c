#define _GNU_SOURCE
#include "gateStats.h"
#include "vkCtx.h"
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

/* Gate G1 constants: 128 MiB src + 128 MiB dst = 256 MiB DDR4 traffic per copy. */
enum {
    G1_GPU_BUF_BYTES = 128 * 1024 * 1024,
    G1_CPU_BUF_BYTES = 128 * 1024 * 1024,
    G1_WARMUP_RUNS   = 5,
    G1_TRIALS        = 30,
    G1_MAX_THREADS   = 4
};

static const double G1_GO_DROP_THRESH = 0.20;
static const double G1_MAX_DRIFT_FRAC = 0.05;

typedef struct {
    int            cpuId;
    uint8_t       *src;
    uint8_t       *dst;
    size_t         len;
    atomic_int    *runFlag;
    atomic_int    *readyCnt;
    atomic_uint_fast64_t bytesMoved;
} StreamArg;

static void *streamWorker(void *arg) {
    StreamArg *sa = (StreamArg *)arg;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(sa->cpuId, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);

    /* Prefault slice before signalling ready so no page faults pollute timing. */
    memcpy(sa->dst, sa->src, sa->len);
    atomic_fetch_add_explicit(sa->readyCnt, 1, memory_order_release);

    while (atomic_load_explicit(sa->runFlag, memory_order_acquire)) {
        memcpy(sa->dst, sa->src, sa->len);
        /* Count read + write DDR4 traffic (2 * len, matching STREAM Copy). */
        atomic_fetch_add_explicit(&sa->bytesMoved, 2ULL * (uint64_t)sa->len, memory_order_relaxed);
    }
    return NULL;
}

typedef struct {
    pthread_t  tids[G1_MAX_THREADS];
    StreamArg  args[G1_MAX_THREADS];
    int        nThreads;
    atomic_int runFlag;
    atomic_int readyCnt;
    uint64_t   startNs;
} StreamPool;

static int startStream(StreamPool *pool, int nThreads, const int *cpus,
                       uint8_t *src, uint8_t *dst, size_t totalBytes) {
    memset(pool, 0, sizeof(*pool));
    pool->nThreads = nThreads;
    atomic_init(&pool->runFlag, 1);
    atomic_init(&pool->readyCnt, 0);

    size_t slice = (totalBytes / (size_t)nThreads) & ~4095ULL;
    for (int i = 0; i < nThreads; i++) {
        pool->args[i] = (StreamArg){
            .cpuId    = cpus[i],
            .src      = src + (size_t)i * slice,
            .dst      = dst + (size_t)i * slice,
            .len      = slice,
            .runFlag  = &pool->runFlag,
            .readyCnt = &pool->readyCnt
        };
        atomic_init(&pool->args[i].bytesMoved, 0);
        if (pthread_create(&pool->tids[i], NULL, streamWorker, &pool->args[i]) != 0) {
            return -1;
        }
    }
    while (atomic_load_explicit(&pool->readyCnt, memory_order_acquire) < nThreads) {
        sched_yield();
    }
    /* Reset counters after warmup prefault so throughput reflects steady state. */
    for (int i = 0; i < nThreads; i++) {
        atomic_store_explicit(&pool->args[i].bytesMoved, 0, memory_order_relaxed);
    }
    pool->startNs = nowMonoNs();
    return 0;
}

static double stopStreamGbS(StreamPool *pool) {
    uint64_t endNs = nowMonoNs();
    atomic_store_explicit(&pool->runFlag, 0, memory_order_release);
    uint64_t totBytes = 0;
    for (int i = 0; i < pool->nThreads; i++) {
        pthread_join(pool->tids[i], NULL);
        totBytes += atomic_load_explicit(&pool->args[i].bytesMoved, memory_order_relaxed);
    }
    double sec = (double)(endNs - pool->startNs) * 1e-9;
    return (sec > 1e-6) ? ((double)totBytes / 1e9 / sec) : 0.0;
}

typedef struct {
    VkCommandBuffer cmd;
    VkQueryPool     qPool;
    VkFence         fence;
    VkBufObj        src;
    VkBufObj        dst;
} GpuCopyHarness;

static int initGpuCopy(const VkCtx *ctx, GpuCopyHarness *h) {
    memset(h, 0, sizeof(*h));
    const VkBufferUsageFlags uSrc = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    const VkBufferUsageFlags uDst = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    /* Use GTT_WC (HOST_VISIBLE|HOST_COHERENT, non-HOST_CACHED) so 256 MiB lives in DDR4 GTT. */
    const VkMemoryPropertyFlags req   = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags avoid = VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    if (vkCtxAllocBuf(ctx, G1_GPU_BUF_BYTES, uSrc, req, avoid, &h->src) != 0 ||
        vkCtxAllocBuf(ctx, G1_GPU_BUF_BYTES, uDst, req, avoid, &h->dst) != 0) {
        return -1;
    }

    /* Prefault both GPU buffers with deterministic patterns so TTM/GART binds pages upfront. */
    void *pSrc = NULL, *pDst = NULL;
    if (vkMapMemory(ctx->dev, h->src.mem, 0, G1_GPU_BUF_BYTES, 0, &pSrc) != VK_SUCCESS ||
        vkMapMemory(ctx->dev, h->dst.mem, 0, G1_GPU_BUF_BYTES, 0, &pDst) != VK_SUCCESS) {
        return -1;
    }
    memset(pSrc, 0x5A, G1_GPU_BUF_BYTES);
    memset(pDst, 0x00, G1_GPU_BUF_BYTES);
    vkUnmapMemory(ctx->dev, h->src.mem);
    vkUnmapMemory(ctx->dev, h->dst.mem);

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = ctx->cmdPool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1
    };
    VkQueryPoolCreateInfo qpci = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 2
    };
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };

    if (vkAllocateCommandBuffers(ctx->dev, &cbai, &h->cmd) != VK_SUCCESS ||
        vkCreateQueryPool(ctx->dev, &qpci, NULL, &h->qPool) != VK_SUCCESS ||
        vkCreateFence(ctx->dev, &fci, NULL, &h->fence) != VK_SUCCESS) {
        return -1;
    }
    return 0;
}

static void freeGpuCopy(const VkCtx *ctx, GpuCopyHarness *h) {
    if (h->fence) vkDestroyFence(ctx->dev, h->fence, NULL);
    if (h->qPool) vkDestroyQueryPool(ctx->dev, h->qPool, NULL);
    vkCtxFreeBuf(ctx, &h->src);
    vkCtxFreeBuf(ctx, &h->dst);
    memset(h, 0, sizeof(*h));
}

static double runGpuCopyGbS(const VkCtx *ctx, GpuCopyHarness *h) {
    vkResetFences(ctx->dev, 1, &h->fence);
    vkResetCommandBuffer(h->cmd, 0);

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    vkBeginCommandBuffer(h->cmd, &bi);
    vkCmdResetQueryPool(h->cmd, h->qPool, 0, 2);
    vkCmdWriteTimestamp(h->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, h->qPool, 0);
    VkBufferCopy reg = { .srcOffset = 0, .dstOffset = 0, .size = G1_GPU_BUF_BYTES };
    vkCmdCopyBuffer(h->cmd, h->src.buf, h->dst.buf, 1, &reg);
    vkCmdWriteTimestamp(h->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, h->qPool, 1);
    vkEndCommandBuffer(h->cmd);

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &h->cmd
    };
    if (vkQueueSubmit(ctx->queue, 1, &si, h->fence) != VK_SUCCESS) return -1.0;
    if (vkWaitForFences(ctx->dev, 1, &h->fence, VK_TRUE, 10000000000ULL) != VK_SUCCESS) return -1.0;

    uint64_t ts[2] = {0, 0};
    if (vkGetQueryPoolResults(ctx->dev, h->qPool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
        return -1.0;
    }
    double sec = vkCtxTsDeltaNs(ctx, ts[0], ts[1]) * 1e-9;
    /* Total DDR4 bytes moved = read src + write dst = 2 * G1_GPU_BUF_BYTES. */
    return (sec > 1e-9) ? ((2.0 * (double)G1_GPU_BUF_BYTES) / 1e9 / sec) : -1.0;
}

static int verifyGpuCopyIntegrity(const VkCtx *ctx, GpuCopyHarness *h) {
    void *pDst = NULL;
    if (vkMapMemory(ctx->dev, h->dst.mem, 0, G1_GPU_BUF_BYTES, 0, &pDst) != VK_SUCCESS) return -1;
    const uint8_t *b = (const uint8_t *)pDst;
    int bad = (b[0] != 0x5A || b[G1_GPU_BUF_BYTES / 2] != 0x5A || b[G1_GPU_BUF_BYTES - 1] != 0x5A);
    vkUnmapMemory(ctx->dev, h->dst.mem);
    return bad ? -1 : 0;
}

static uint8_t *allocPinnedBuf(size_t bytes, uint8_t fill) {
    uint8_t *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return NULL;
    mlock(p, bytes);
    memset(p, fill, bytes);
    return p;
}

int main(void) {
    char gov[32], dpm[32];
    if (checkFixedClocks(gov, sizeof(gov), dpm, sizeof(dpm)) != 0) {
        fprintf(stderr, "[FAIL] Clocks not locked (gov=%s, dpm=%s)\n", gov, dpm);
        return 1;
    }

    VkCtx ctx;
    if (vkCtxInit(&ctx, NULL, 0) != 0) return 1;
    printf("[NOTE] Device: %s (qFam=%u, tsValidBits=%u, tsPeriod=%.2f ns)\n",
           ctx.devProps.deviceName, ctx.qFam, ctx.tsValidBits, ctx.tsPeriodNs);
    printf("[PASS] Fixed clocks verified: gov=%s, dpm=%s\n", gov, dpm);

    GpuCopyHarness gpu;
    if (initGpuCopy(&ctx, &gpu) != 0) {
        fprintf(stderr, "[FAIL] initGpuCopy failed\n");
        vkCtxDestroy(&ctx);
        return 1;
    }
    printf("[NOTE] GPU copy buffers: 2 x %d MiB (GTT_WC memType=%u, 256 MiB DDR4/copy)\n",
           G1_GPU_BUF_BYTES / (1024 * 1024), gpu.src.memTypeIdx);

    uint8_t *cpuSrc = allocPinnedBuf(G1_CPU_BUF_BYTES, 0xA5);
    uint8_t *cpuDst = allocPinnedBuf(G1_CPU_BUF_BYTES, 0x00);
    if (!cpuSrc || !cpuDst) {
        fprintf(stderr, "[FAIL] allocPinnedBuf failed\n");
        return 1;
    }

    /* Warmup GPU copy and verify byte integrity once. */
    for (int i = 0; i < G1_WARMUP_RUNS; i++) {
        if (runGpuCopyGbS(&ctx, &gpu) <= 0.0) {
            fprintf(stderr, "[FAIL] GPU warmup copy failed\n");
            return 1;
        }
    }
    if (verifyGpuCopyIntegrity(&ctx, &gpu) != 0) {
        fprintf(stderr, "[FAIL] GPU copy integrity check failed\n");
        return 1;
    }
    printf("[PASS] GPU copy integrity verified (0x5A pattern)\n");

    const int cpus2T[2] = {0, 2};          /* Distinct physical Zen 1 cores */
    const int cpus4T[4] = {0, 1, 2, 3};    /* Both physical cores + SMT siblings */

    /* Measure CPU STREAM solo baselines (~250 ms each x 5 samples). */
    double cpuSolo2[5], cpuSolo4[5];
    for (int i = 0; i < 5; i++) {
        StreamPool sp;
        startStream(&sp, 2, cpus2T, cpuSrc, cpuDst, G1_CPU_BUF_BYTES);
        usleep(200000);
        cpuSolo2[i] = stopStreamGbS(&sp);

        startStream(&sp, 4, cpus4T, cpuSrc, cpuDst, G1_CPU_BUF_BYTES);
        usleep(200000);
        cpuSolo4[i] = stopStreamGbS(&sp);
    }

    /* 30 interleaved trials: solo -> conc2T -> conc4T per round. */
    double gpuSolo[G1_TRIALS], gpuConc2[G1_TRIALS], gpuConc4[G1_TRIALS];
    double drop2[G1_TRIALS], drop4[G1_TRIALS];
    double cpuConc2[G1_TRIALS], cpuConc4[G1_TRIALS];

    for (int t = 0; t < G1_TRIALS; t++) {
        gpuSolo[t] = runGpuCopyGbS(&ctx, &gpu);

        StreamPool sp2;
        startStream(&sp2, 2, cpus2T, cpuSrc, cpuDst, G1_CPU_BUF_BYTES);
        usleep(10000); /* Ensure STREAM is actively saturating DDR4 before GPU submit */
        gpuConc2[t] = runGpuCopyGbS(&ctx, &gpu);
        cpuConc2[t] = stopStreamGbS(&sp2);

        StreamPool sp4;
        startStream(&sp4, 4, cpus4T, cpuSrc, cpuDst, G1_CPU_BUF_BYTES);
        usleep(10000);
        gpuConc4[t] = runGpuCopyGbS(&ctx, &gpu);
        cpuConc4[t] = stopStreamGbS(&sp4);

        drop2[t] = 1.0 - (gpuConc2[t] / gpuSolo[t]);
        drop4[t] = 1.0 - (gpuConc4[t] / gpuSolo[t]);
    }

    StatSummary stSolo, stC2, stC4, stD2, stD4, stCpuS2, stCpuS4, stCpuC2, stCpuC4;
    StatSummary stHalf1, stHalf2;
    calcStats(gpuSolo, G1_TRIALS, &stSolo);
    calcStats(gpuConc2, G1_TRIALS, &stC2);
    calcStats(gpuConc4, G1_TRIALS, &stC4);
    calcStats(drop2, G1_TRIALS, &stD2);
    calcStats(drop4, G1_TRIALS, &stD4);
    calcStats(cpuSolo2, 5, &stCpuS2);
    calcStats(cpuSolo4, 5, &stCpuS4);
    calcStats(cpuConc2, G1_TRIALS, &stCpuC2);
    calcStats(cpuConc4, G1_TRIALS, &stCpuC4);
    calcStats(gpuSolo, G1_TRIALS / 2, &stHalf1);
    calcStats(gpuSolo + G1_TRIALS / 2, G1_TRIALS / 2, &stHalf2);

    double driftFrac = fabs(stHalf2.median - stHalf1.median) / stHalf1.median;
    int go2T = (stD2.ciLo >= G1_GO_DROP_THRESH);
    int go4T = (stD4.ciLo >= G1_GO_DROP_THRESH);
    int driftOk = (driftFrac < G1_MAX_DRIFT_FRAC);
    int overallPass = (go2T || go4T) && driftOk;

    printf("\n=== Gate G1 Results (N=%d interleaved trials, 256 MiB DDR4/copy) ===\n", G1_TRIALS);
    printf("GPU Solo       : median=%.2f GB/s | mean=%.2f | 95%% CI=[%.2f, %.2f]\n",
           stSolo.median, stSolo.mean, stSolo.ciLo, stSolo.ciHi);
    printf("GPU + 2T STREAM: median=%.2f GB/s | drop=%.1f%% | 95%% CI=[%.1f%%, %.1f%%]\n",
           stC2.median, stD2.median * 100.0, stD2.ciLo * 100.0, stD2.ciHi * 100.0);
    printf("GPU + 4T STREAM: median=%.2f GB/s | drop=%.1f%% | 95%% CI=[%.1f%%, %.1f%%]\n",
           stC4.median, stD4.median * 100.0, stD4.ciLo * 100.0, stD4.ciHi * 100.0);
    printf("CPU 2T STREAM  : solo=%.2f GB/s -> conc=%.2f GB/s (drop=%.1f%%)\n",
           stCpuS2.median, stCpuC2.median, (1.0 - stCpuC2.median / stCpuS2.median) * 100.0);
    printf("CPU 4T STREAM  : solo=%.2f GB/s -> conc=%.2f GB/s (drop=%.1f%%)\n",
           stCpuS4.median, stCpuC4.median, (1.0 - stCpuC4.median / stCpuS4.median) * 100.0);
    printf("No-load drift  : half1=%.2f vs half2=%.2f GB/s (%.2f%%, limit <5.0%%)\n",
           stHalf1.median, stHalf2.median, driftFrac * 100.0);
    printf("\n[%s] Gate G1: %s\n",
           overallPass ? "PASS" : "FAIL",
           overallPass ? "GO - real DDR4 UMA interference proven (95% CI lower bound >= 20%)"
                       : "NO-GO - interference or stability threshold not met");

    FILE *jf = fopen("results/gateG1Bus.json", "w");
    if (jf) {
        fprintf(jf,
            "{\n"
            "  \"gate\": \"G1\",\n"
            "  \"device\": \"%s\",\n"
            "  \"gov\": \"%s\",\n"
            "  \"dpm\": \"%s\",\n"
            "  \"trials\": %d,\n"
            "  \"gpuBufMiB\": %d,\n"
            "  \"gpuMemTypeIdx\": %u,\n"
            "  \"gpuSoloMedianGbS\": %.3f,\n"
            "  \"gpuConc2MedianGbS\": %.3f,\n"
            "  \"gpuConc4MedianGbS\": %.3f,\n"
            "  \"gpuDrop2MedianPct\": %.2f,\n"
            "  \"gpuDrop2CiLoPct\": %.2f,\n"
            "  \"gpuDrop2CiHiPct\": %.2f,\n"
            "  \"gpuDrop4MedianPct\": %.2f,\n"
            "  \"gpuDrop4CiLoPct\": %.2f,\n"
            "  \"gpuDrop4CiHiPct\": %.2f,\n"
            "  \"cpuSolo2MedianGbS\": %.3f,\n"
            "  \"cpuConc2MedianGbS\": %.3f,\n"
            "  \"cpuSolo4MedianGbS\": %.3f,\n"
            "  \"cpuConc4MedianGbS\": %.3f,\n"
            "  \"driftPct\": %.3f,\n"
            "  \"verdict\": \"%s\"\n"
            "}\n",
            ctx.devProps.deviceName, gov, dpm, G1_TRIALS,
            G1_GPU_BUF_BYTES / (1024 * 1024), gpu.src.memTypeIdx,
            stSolo.median, stC2.median, stC4.median,
            stD2.median * 100.0, stD2.ciLo * 100.0, stD2.ciHi * 100.0,
            stD4.median * 100.0, stD4.ciLo * 100.0, stD4.ciHi * 100.0,
            stCpuS2.median, stCpuC2.median, stCpuS4.median, stCpuC4.median,
            driftFrac * 100.0, overallPass ? "PASS" : "FAIL");
        fclose(jf);
        printf("[NOTE] Saved raw artifact: results/gateG1Bus.json\n");
    }

    munmap(cpuSrc, G1_CPU_BUF_BYTES);
    munmap(cpuDst, G1_CPU_BUF_BYTES);
    freeGpuCopy(&ctx, &gpu);
    vkCtxDestroy(&ctx);
    return overallPass ? 0 : 1;
}
