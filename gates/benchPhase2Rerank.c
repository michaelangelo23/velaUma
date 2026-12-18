#define _GNU_SOURCE
#include "gateStats.h"
#include "velaFormat.h"
#include "velaPipe.h"
#include "velaRing.h"
#include "velaShaNi.h"
#include "velaTopK.h"
#include "velaTypes.h"
#include "velaVk.h"
#include "vkCtx.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>

enum {
    P2_INT4_VECS   = 1000000,   /* 15,625 pages = 61.04 MiB */
    P2_INT8_VECS   = 1000000,   /* 31,250 pages = 122.07 MiB */
    P2_SLOT_PAGES  = 64,        /* 256 KiB slots = 4,096 INT4 or 2,048 INT8 vecs/slot */
    P2_QD          = 64,
    P2_QUERIES     = 8,
    P2_TOPK        = 10,
    P2_TRIALS      = 10,
    P2_OOO_RUNS    = 100,
    P2_CAND_PAGES  = 256
};

static const double P2_TCRIT_9 = 2.262157; /* Student-t 95% two-tailed, df=9 (N=10) */
static const char *P2_INT4_PRE = "build/p2Int4";
static const char *P2_INT8_PRE = "build/p2Int8";
static const char *P2_PROOF_F  = "build/p2Sample.vprf";
static const char *P2_PROOF_T  = "build/p2SampleBad.vprf";

static inline uint64_t splitMix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void genQueries(uint32_t fmt, uint8_t *out, uint32_t nQueries, uint64_t seed) {
    uint32_t vBytes = (fmt == VELA_FMT_INT4) ? VELA_BYTES_VEC_INT4 : VELA_BYTES_VEC_INT8;
    uint64_t st = seed;
    for (uint32_t q = 0; q < nQueries; q++) {
        uint8_t *dst = out + (size_t)q * vBytes;
        for (uint32_t b = 0; b < vBytes; b += 8) {
            uint64_t rnd = splitMix64(&st);
            memcpy(dst + b, &rnd, 8);
        }
    }
}

typedef struct {
    int             fd;
    const VelaMeta *meta;
    const uint8_t  *queries;
    uint32_t        nQueries;
    uint32_t        k;
    uint64_t        pStart;
    uint64_t        pEnd;
    VelaTopK        localTk[P2_QUERIES];
    int             err;
} CpuBenchArg;

static void *cpuBenchWorker(void *arg) {
    CpuBenchArg *a = (CpuBenchArg *)arg;
    uint8_t *chunk = malloc(64u * VELA_PAGE_BYTES);
    if (!chunk) { a->err = 1; return NULL; }

    for (uint64_t p0 = a->pStart; p0 < a->pEnd; p0 += 64ULL) {
        uint64_t cnt = (a->pEnd - p0 > 64ULL) ? 64ULL : (a->pEnd - p0);
        size_t need = (size_t)cnt * VELA_PAGE_BYTES;
        size_t got = 0;
        off_t baseOff = (off_t)(p0 * VELA_PAGE_BYTES);
        while (got < need) {
            ssize_t r = pread(a->fd, chunk + got, need - got, baseOff + (off_t)got);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) { a->err = 1; free(chunk); return NULL; }
            got += (size_t)r;
        }
        for (uint64_t i = 0; i < cnt; i++) {
            velaCpuScorePage(a->meta->hdr.fmt, chunk + i * VELA_PAGE_BYTES, p0 + i,
                             a->meta->hdr.nVecs, a->queries, a->nQueries, a->localTk);
        }
    }
    free(chunk);
    return NULL;
}

static int runCpu4T(int fd, const VelaMeta *meta, const uint8_t *queries, uint32_t nQueries,
                    uint32_t k, bool dropCache, VelaTopK *outTopK, double *outMs, double *outGmacS) {
    if (dropCache && posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) != 0) return -1;
    for (uint32_t q = 0; q < nQueries; q++) velaTopKReset(&outTopK[q]);

    CpuBenchArg args[4];
    pthread_t th[4];
    memset(args, 0, sizeof(args));
    for (int t = 0; t < 4; t++) {
        args[t].fd = fd; args[t].meta = meta; args[t].queries = queries;
        args[t].nQueries = nQueries; args[t].k = k;
        args[t].pStart = (meta->hdr.nPages * (uint64_t)t) / 4ULL;
        args[t].pEnd   = (meta->hdr.nPages * (uint64_t)(t + 1)) / 4ULL;
        for (uint32_t q = 0; q < nQueries; q++) {
            if (velaTopKInit(&args[t].localTk[q], k) != 0) {
                for (int pt = 0; pt <= t; pt++)
                    for (uint32_t pq = 0; pq < nQueries; pq++) velaTopKDestroy(&args[pt].localTk[pq]);
                return -1;
            }
        }
    }

    uint64_t t0 = nowMonoNs();
    int started = 0, err = 0;
    for (int t = 0; t < 4; t++) {
        if (pthread_create(&th[t], NULL, cpuBenchWorker, &args[t]) != 0) { err = 1; break; }
        started++;
    }
    for (int t = 0; t < started; t++) pthread_join(th[t], NULL);
    for (int t = 0; t < 4; t++) {
        if (args[t].err) err = 1;
        if (!err) {
            for (uint32_t q = 0; q < nQueries; q++) velaTopKMerge(&outTopK[q], &args[t].localTk[q]);
        }
        for (uint32_t q = 0; q < nQueries; q++) velaTopKDestroy(&args[t].localTk[q]);
    }
    uint64_t t1 = nowMonoNs();
    if (err) return -1;

    double sec = (double)(t1 - t0) * 1e-9;
    double macs = (double)meta->hdr.nVecs * (double)VELA_VEC_DIM * (double)nQueries;
    if (outMs) *outMs = sec * 1e3;
    if (outGmacS) *outGmacS = (macs / 1e9) / (sec > 1e-9 ? sec : 1e-9);
    return 0;
}

/* Fair double-buffered pipelined POSIX pread + memcpy into 2 Vulkan staging buffers overlapped with Vega 3. */
typedef struct {
    int             fd;
    uint64_t        nPages;
    uint32_t        vpp;
    void           *stagingMap[2];
    uint8_t        *hostBounce[2];
    uint64_t        baseDoc[2];
    uint32_t        nVecs[2];
    int             bufState[2]; /* 0 = free for reader, 1 = ready for GPU, -1 = done/err */
    int             err;
    pthread_mutex_t mu;
    pthread_cond_t  cv;
} PosixPipeState;

static void *posixReaderFn(void *arg) {
    PosixPipeState *ps = (PosixPipeState *)arg;
    uint32_t cur = 0;
    for (uint64_t p0 = 0; p0 < ps->nPages; p0 += P2_SLOT_PAGES) {
        pthread_mutex_lock(&ps->mu);
        while (ps->bufState[cur] != 0 && !ps->err) pthread_cond_wait(&ps->cv, &ps->mu);
        int aborted = ps->err;
        pthread_mutex_unlock(&ps->mu);
        if (aborted) return NULL;

        uint64_t cnt = (ps->nPages - p0 > P2_SLOT_PAGES) ? P2_SLOT_PAGES : (ps->nPages - p0);
        size_t need = (size_t)cnt * VELA_PAGE_BYTES;
        size_t got = 0;
        off_t off = (off_t)(p0 * VELA_PAGE_BYTES);
        while (got < need) {
            ssize_t r = pread(ps->fd, ps->hostBounce[cur] + got, need - got, off + (off_t)got);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) {
                pthread_mutex_lock(&ps->mu);
                ps->err = 1;
                pthread_cond_broadcast(&ps->cv);
                pthread_mutex_unlock(&ps->mu);
                return NULL;
            }
            got += (size_t)r;
        }
        memcpy(ps->stagingMap[cur], ps->hostBounce[cur], need);

        pthread_mutex_lock(&ps->mu);
        ps->baseDoc[cur]  = p0 * (uint64_t)ps->vpp;
        ps->nVecs[cur]    = (uint32_t)(cnt * ps->vpp);
        ps->bufState[cur] = 1;
        pthread_cond_broadcast(&ps->cv);
        pthread_mutex_unlock(&ps->mu);
        cur ^= 1u;
    }

    pthread_mutex_lock(&ps->mu);
    while (ps->bufState[cur] != 0 && !ps->err) pthread_cond_wait(&ps->cv, &ps->mu);
    ps->bufState[cur] = -1;
    pthread_cond_broadcast(&ps->cv);
    pthread_mutex_unlock(&ps->mu);
    return NULL;
}

static int runPosixPipelinedStagingVk(VelaVkEngine *vk, int fd, const VelaMeta *meta,
                                      const uint8_t *queries, uint32_t nQueries,
                                      VkBufObj stagingBuf[2], void *stagingMap[2],
                                      VelaTopK *outTopK, double *outMs, double *outGmacS) {
    if (posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) != 0) return -1;
    if (velaVkUploadQueries(vk, meta->hdr.fmt, meta->hdr.dim, queries, nQueries) != 0) return -1;
    for (uint32_t q = 0; q < nQueries; q++) velaTopKReset(&outTopK[q]);

    size_t chunkBytes = (size_t)P2_SLOT_PAGES * VELA_PAGE_BYTES;
    PosixPipeState ps;
    memset(&ps, 0, sizeof(ps));
    ps.fd = fd;
    ps.nPages = meta->hdr.nPages;
    ps.vpp = meta->hdr.vecsPerPage;
    ps.stagingMap[0] = stagingMap[0];
    ps.stagingMap[1] = stagingMap[1];
    ps.hostBounce[0] = malloc(chunkBytes);
    ps.hostBounce[1] = malloc(chunkBytes);
    if (!ps.hostBounce[0] || !ps.hostBounce[1]) {
        free(ps.hostBounce[0]); free(ps.hostBounce[1]); return -1;
    }
    if (pthread_mutex_init(&ps.mu, NULL) != 0) {
        free(ps.hostBounce[0]); free(ps.hostBounce[1]); return -1;
    }
    if (pthread_cond_init(&ps.cv, NULL) != 0) {
        pthread_mutex_destroy(&ps.mu); free(ps.hostBounce[0]); free(ps.hostBounce[1]); return -1;
    }

    uint64_t t0 = nowMonoNs();
    pthread_t rdTh;
    if (pthread_create(&rdTh, NULL, posixReaderFn, &ps) != 0) {
        pthread_cond_destroy(&ps.cv); pthread_mutex_destroy(&ps.mu);
        free(ps.hostBounce[0]); free(ps.hostBounce[1]); return -1;
    }

    uint32_t cur = 0;
    int inflightSlot = -1;
    int err = 0;
    while (1) {
        pthread_mutex_lock(&ps.mu);
        while (ps.bufState[cur] == 0 && !ps.err) pthread_cond_wait(&ps.cv, &ps.mu);
        int st = ps.bufState[cur];
        uint64_t bDoc = ps.baseDoc[cur];
        uint32_t nv = ps.nVecs[cur];
        int rdErr = ps.err;
        pthread_mutex_unlock(&ps.mu);

        if (rdErr) { err = 1; break; }
        if (st == -1) break;

        if (velaVkSubmitStaging(vk, cur, meta->hdr.fmt, meta->hdr.dim, &stagingBuf[cur], bDoc, nv / meta->hdr.vecsPerPage) != 0) {
            err = 1;
            break;
        }
        /* Wait on previous slot while current slot runs on Vega 3 -> true 2-stage overlap! */
        if (inflightSlot >= 0) {
            if (velaVkWaitStagingMerge(vk, (uint32_t)inflightSlot, meta->hdr.nVecs, outTopK) != 0) {
                err = 1;
                break;
            }
            pthread_mutex_lock(&ps.mu);
            ps.bufState[inflightSlot] = 0;
            pthread_cond_broadcast(&ps.cv);
            pthread_mutex_unlock(&ps.mu);
        }
        inflightSlot = (int)cur;
        cur ^= 1u;
    }

    if (inflightSlot >= 0) {
        if (!err) {
            if (velaVkWaitStagingMerge(vk, (uint32_t)inflightSlot, meta->hdr.nVecs, outTopK) != 0) err = 1;
        }
        pthread_mutex_lock(&ps.mu);
        ps.bufState[inflightSlot] = 0;
        if (err) ps.err = 1;
        pthread_cond_broadcast(&ps.cv);
        pthread_mutex_unlock(&ps.mu);
    }
    if (err) {
        pthread_mutex_lock(&ps.mu);
        ps.err = 1;
        pthread_cond_broadcast(&ps.cv);
        pthread_mutex_unlock(&ps.mu);
        velaVkDrainAbort(vk, NULL);
    }

    pthread_join(rdTh, NULL);
    uint64_t t1 = nowMonoNs();

    pthread_cond_destroy(&ps.cv);
    pthread_mutex_destroy(&ps.mu);
    free(ps.hostBounce[0]);
    free(ps.hostBounce[1]);
    if (err) return -1;

    double sec = (double)(t1 - t0) * 1e-9;
    double macs = (double)meta->hdr.nVecs * (double)VELA_VEC_DIM * (double)nQueries;
    if (outMs) *outMs = sec * 1e3;
    if (outGmacS) *outGmacS = (macs / 1e9) / (sec > 1e-9 ? sec : 1e-9);
    return 0;
}

static bool allTopKEqual(const VelaTopK *a, const VelaTopK *b, uint32_t nQueries) {
    for (uint32_t q = 0; q < nQueries; q++) {
        if (!velaTopKEqual(&a[q], &b[q])) return false;
    }
    return true;
}

static int countCachedPages(int fd, uint64_t nPages, uint64_t *outCached) {
    size_t mapBytes = (size_t)nPages * VELA_PAGE_BYTES;
    void *m = mmap(NULL, mapBytes, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) return -1;
    unsigned char *vec = calloc((size_t)nPages, 1);
    if (!vec) { munmap(m, mapBytes); return -1; }
    int rc = mincore(m, mapBytes, vec);
    uint64_t cached = 0;
    if (rc == 0) {
        for (uint64_t i = 0; i < nPages; i++) cached += (vec[i] & 1u);
    }
    free(vec);
    munmap(m, mapBytes);
    if (rc != 0) return -1;
    *outCached = cached;
    return 0;
}

static int flipBitInFile(const char *path, off_t byteOff, uint8_t mask) {
    int fd = open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0) return -1;
    uint8_t b = 0;
    if (pread(fd, &b, 1, byteOff) != 1) { close(fd); return -1; }
    b ^= mask;
    if (pwrite(fd, &b, 1, byteOff) != 1 || fdatasync(fd) != 0) { close(fd); return -1; }
    close(fd);
    return 0;
}

static int copyFileWithDelta(const char *src, const char *dst, ssize_t sizeDelta) {
    struct stat st;
    if (stat(src, &st) != 0 || st.st_size <= 0) return -1;
    ssize_t newSz = (ssize_t)st.st_size + sizeDelta;
    if (newSz <= 0) return -1;
    uint8_t *buf = calloc(1, (size_t)newSz);
    if (!buf) return -1;
    int sfd = open(src, O_RDONLY | O_CLOEXEC);
    if (sfd < 0) { free(buf); return -1; }
    ssize_t toRead = (newSz < (ssize_t)st.st_size) ? newSz : (ssize_t)st.st_size;
    ssize_t r = pread(sfd, buf, (size_t)toRead, 0);
    close(sfd);
    if (r != toRead) { free(buf); return -1; }
    int dfd = open(dst, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (dfd < 0) { free(buf); return -1; }
    ssize_t w = pwrite(dfd, buf, (size_t)newSz, 0);
    close(dfd);
    free(buf);
    return (w == newSz) ? 0 : -1;
}

static int studentCi95(const double *vals, size_t n, StatSummary *out, double tCrit) {
    if (calcStats(vals, n, out) != 0) return -1;
    double half = (n > 1) ? (tCrit * out->stdDev / sqrt((double)n)) : 0.0;
    out->ciLo = out->mean - half;
    out->ciHi = out->mean + half;
    return 0;
}

int main(void) {
    int rcExit = 1;
    char gov[32], dpm[32];
    if (checkFixedClocks(gov, sizeof(gov), dpm, sizeof(dpm)) != 0) {
        fprintf(stderr, "[FAIL] Clocks not fixed (gov=%s, dpm=%s)\n", gov, dpm);
        return 1;
    }

    struct utsname uts;
    uname(&uts);

    VkCtx ctx = {0};
    VelaRing ring = VELA_RING_INIT;
    VelaVkEngine vk = {0};
    VelaMeta metaInt4 = {0}, metaInt8 = {0};
    VkBufObj stagingBuf[2] = {{0}, {0}};
    void *stagingMap[2] = {NULL, NULL};
    int fdInt4Dir = -1, fdInt8Dir = -1, fdInt4Buf = -1, fdInt8Buf = -1;
    char sInt4[256] = "", mInt4[256] = "", sInt8[256] = "", mInt8[256] = "";

    VelaTopK goldInt4[P2_QUERIES] = {0}, goldInt8[P2_QUERIES] = {0}, gotTk[P2_QUERIES] = {0};
    VelaTopK goldCand = {0}, gotCand = {0};
    for (uint32_t q = 0; q < P2_QUERIES; q++) {
        if (velaTopKInit(&goldInt4[q], P2_TOPK) != 0 ||
            velaTopKInit(&goldInt8[q], P2_TOPK) != 0 ||
            velaTopKInit(&gotTk[q],    P2_TOPK) != 0) goto cleanup;
    }
    if (velaTopKInit(&goldCand, P2_TOPK) != 0 || velaTopKInit(&gotCand, P2_TOPK) != 0) goto cleanup;

    snprintf(sInt4, sizeof(sInt4), "%s.vshard", P2_INT4_PRE);
    snprintf(mInt4, sizeof(mInt4), "%s.vmeta",  P2_INT4_PRE);
    snprintf(sInt8, sizeof(sInt8), "%s.vshard", P2_INT8_PRE);
    snprintf(mInt8, sizeof(mInt8), "%s.vmeta",  P2_INT8_PRE);

    if (velaVkInitDevice(&ctx) != 0) goto cleanup;
    printf("[NOTE] Host: Linux %s | %s | gov=%s | dpm=%s\n",
           uts.release, ctx.devProps.deviceName, gov, dpm);

    VelaPackStats pk4 = {0}, pk8 = {0};
    if (velaPackGenerate(P2_INT4_PRE, VELA_FMT_INT4, P2_INT4_VECS, 1111, &pk4) != 0 ||
        velaPackGenerate(P2_INT8_PRE, VELA_FMT_INT8, P2_INT8_VECS, 2222, &pk8) != 0 ||
        velaMetaLoad(mInt4, pk4.anchorHash, &metaInt4) != 0 ||
        velaMetaLoad(mInt8, pk8.anchorHash, &metaInt8) != 0) {
        fprintf(stderr, "[FAIL] Pack/load Phase 2 fixtures failed\n");
        goto cleanup;
    }

    fdInt4Dir = open(sInt4, O_RDONLY | O_DIRECT | O_CLOEXEC);
    fdInt8Dir = open(sInt8, O_RDONLY | O_DIRECT | O_CLOEXEC);
    fdInt4Buf = open(sInt4, O_RDONLY | O_CLOEXEC);
    fdInt8Buf = open(sInt8, O_RDONLY | O_CLOEXEC);
    if (fdInt4Dir < 0 || fdInt8Dir < 0 || fdInt4Buf < 0 || fdInt8Buf < 0 ||
        velaShardCheckFdSize(fdInt4Dir, &metaInt4) != 0 ||
        velaShardCheckFdSize(fdInt8Dir, &metaInt8) != 0) {
        fprintf(stderr, "[FAIL] Shard open/size check failed\n");
        goto cleanup;
    }

    VelaRingCfg rcfg = {
        .nSlabs = 2, .slabBytes = VELA_SLAB_BYTES, .pagesPerSlot = P2_SLOT_PAGES,
        .queueDepth = P2_QD,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .sqPoll = false
    };
    if (velaRingInit(&ctx, &rcfg, &ring) != 0 ||
        velaVkInit(&ctx, VELA_SHADER_DIR, P2_SLOT_PAGES, &vk) != 0) {
        fprintf(stderr, "[FAIL] velaRingInit / velaVkInit failed\n");
        goto cleanup;
    }

    size_t stgBytes = (size_t)P2_SLOT_PAGES * VELA_PAGE_BYTES;
    VkMemoryPropertyFlags wcReq   = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkMemoryPropertyFlags wcAvoid = VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    for (int i = 0; i < 2; i++) {
        if (vkCtxAllocBuf(&ctx, stgBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, wcReq, wcAvoid, &stagingBuf[i]) != 0 ||
            vkMapMemory(ctx.dev, stagingBuf[i].mem, 0, stgBytes, 0, &stagingMap[i]) != VK_SUCCESS) {
            fprintf(stderr, "[FAIL] Staging buffer alloc/map failed\n");
            goto cleanup;
        }
    }

    uint8_t qInt4[P2_QUERIES * VELA_BYTES_VEC_INT4];
    uint8_t qInt8[P2_QUERIES * VELA_BYTES_VEC_INT8];
    genQueries(VELA_FMT_INT4, qInt4, P2_QUERIES, 40404ULL);
    genQueries(VELA_FMT_INT8, qInt8, P2_QUERIES, 80808ULL);

    /* 1. Compute golden CPU Top-10 + warm up all 6 modes (1 discarded pass each) */
    double dummyMs = 0.0, dummyGm = 0.0;
    VelaPipeStats pst = {0};
    if (runCpu4T(fdInt4Buf, &metaInt4, qInt4, P2_QUERIES, P2_TOPK, true, goldInt4, &dummyMs, &dummyGm) != 0 ||
        runCpu4T(fdInt8Buf, &metaInt8, qInt8, P2_QUERIES, P2_TOPK, true, goldInt8, &dummyMs, &dummyGm) != 0) {
        fprintf(stderr, "[FAIL] CPU oracle failed\n");
        goto cleanup;
    }
    if (runPosixPipelinedStagingVk(&vk, fdInt4Buf, &metaInt4, qInt4, P2_QUERIES, stagingBuf, stagingMap, gotTk, &dummyMs, &dummyGm) != 0 ||
        !allTopKEqual(goldInt4, gotTk, P2_QUERIES)) {
        fprintf(stderr, "[FAIL] Pipelined POSIX staging INT4 exactness mismatch\n");
        goto cleanup;
    }
    if (velaPipeScanRerank(&vk, &ring, fdInt4Dir, &metaInt4, qInt4, P2_QUERIES, P2_TOPK, 4, false, gotTk, &pst) != 0 ||
        !allTopKEqual(goldInt4, gotTk, P2_QUERIES) ||
        velaPipeScanRerank(&vk, &ring, fdInt4Dir, &metaInt4, qInt4, P2_QUERIES, P2_TOPK, 4, true, gotTk, &pst) != 0 ||
        !allTopKEqual(goldInt4, gotTk, P2_QUERIES) ||
        velaPipeScanRerank(&vk, &ring, fdInt8Dir, &metaInt8, qInt8, P2_QUERIES, P2_TOPK, 4, true, gotTk, &pst) != 0 ||
        !allTopKEqual(goldInt8, gotTk, P2_QUERIES)) {
        fprintf(stderr, "[FAIL] Vela-UMA pipeline exactness mismatch against CPU oracle\n");
        goto cleanup;
    }
    printf("[PASS] Exactness verified: 8/8 INT4 + 8/8 INT8 1M-vector Top-10 bit-identical to CPU oracle\n");

    /* 2. Rotated N=10 trials across all 6 modes (fair pipelined POSIX+staging, CPU 4T INT4 & INT8, Vela unverified/full) */
    double cpu4Ms[P2_TRIALS], cpu4Gm[P2_TRIALS], cpu8Ms[P2_TRIALS], cpu8Gm[P2_TRIALS];
    double posMs[P2_TRIALS],  posGm[P2_TRIALS];
    double unvMs[P2_TRIALS],  unvGm[P2_TRIALS];
    double ful4Ms[P2_TRIALS], ful4Gm[P2_TRIALS], ful4MiB[P2_TRIALS];
    double ful8Ms[P2_TRIALS], ful8Gm[P2_TRIALS], ful8MiB[P2_TRIALS];
    double spCpu4[P2_TRIALS], spPos[P2_TRIALS], spCpu8[P2_TRIALS], taxArr[P2_TRIALS];

    int exactMatches = 0;
    for (int t = 0; t < P2_TRIALS; t++) {
        for (int k = 0; k < 6; k++) {
            int m = (t + k) % 6;
            if (m == 0) {
                if (runCpu4T(fdInt4Buf, &metaInt4, qInt4, P2_QUERIES, P2_TOPK, true, gotTk, &cpu4Ms[t], &cpu4Gm[t]) != 0 ||
                    !allTopKEqual(goldInt4, gotTk, P2_QUERIES)) goto cleanup;
                exactMatches++;
            } else if (m == 1) {
                if (runCpu4T(fdInt8Buf, &metaInt8, qInt8, P2_QUERIES, P2_TOPK, true, gotTk, &cpu8Ms[t], &cpu8Gm[t]) != 0 ||
                    !allTopKEqual(goldInt8, gotTk, P2_QUERIES)) goto cleanup;
                exactMatches++;
            } else if (m == 2) {
                if (runPosixPipelinedStagingVk(&vk, fdInt4Buf, &metaInt4, qInt4, P2_QUERIES, stagingBuf, stagingMap, gotTk, &posMs[t], &posGm[t]) != 0 ||
                    !allTopKEqual(goldInt4, gotTk, P2_QUERIES)) goto cleanup;
                exactMatches++;
            } else if (m == 3) {
                if (posix_fadvise(fdInt4Dir, 0, 0, POSIX_FADV_DONTNEED) != 0) goto cleanup;
                if (velaPipeScanRerank(&vk, &ring, fdInt4Dir, &metaInt4, qInt4, P2_QUERIES, P2_TOPK, 4, false, gotTk, &pst) != 0 ||
                    !allTopKEqual(goldInt4, gotTk, P2_QUERIES)) goto cleanup;
                unvMs[t] = pst.elapsedMs; unvGm[t] = pst.effectiveGmacS;
                exactMatches++;
            } else if (m == 4) {
                if (posix_fadvise(fdInt4Dir, 0, 0, POSIX_FADV_DONTNEED) != 0) goto cleanup;
                if (velaPipeScanRerank(&vk, &ring, fdInt4Dir, &metaInt4, qInt4, P2_QUERIES, P2_TOPK, 4, true, gotTk, &pst) != 0 ||
                    !allTopKEqual(goldInt4, gotTk, P2_QUERIES)) goto cleanup;
                ful4Ms[t] = pst.elapsedMs; ful4Gm[t] = pst.effectiveGmacS; ful4MiB[t] = pst.scanMiBS;
                exactMatches++;
            } else {
                if (posix_fadvise(fdInt8Dir, 0, 0, POSIX_FADV_DONTNEED) != 0) goto cleanup;
                if (velaPipeScanRerank(&vk, &ring, fdInt8Dir, &metaInt8, qInt8, P2_QUERIES, P2_TOPK, 4, true, gotTk, &pst) != 0 ||
                    !allTopKEqual(goldInt8, gotTk, P2_QUERIES)) goto cleanup;
                ful8Ms[t] = pst.elapsedMs; ful8Gm[t] = pst.effectiveGmacS; ful8MiB[t] = pst.scanMiBS;
                exactMatches++;
            }
        }
        spCpu4[t] = cpu4Ms[t] / ful4Ms[t];
        spPos[t]  = posMs[t]  / ful4Ms[t];
        spCpu8[t] = cpu8Ms[t] / ful8Ms[t];
        taxArr[t] = (ful4Ms[t] / unvMs[t] - 1.0) * 100.0;
    }

    /* Dedicated O_DIRECT page-cache bypass check on BOTH INT4 and INT8 shards (pre == 0 && post == 0) */
    uint64_t cachedPre4 = 999, cachedPost4 = 999, cachedPre8 = 999, cachedPost8 = 999;
    if (posix_fadvise(fdInt4Dir, 0, 0, POSIX_FADV_DONTNEED) != 0 ||
        posix_fadvise(fdInt8Dir, 0, 0, POSIX_FADV_DONTNEED) != 0 ||
        countCachedPages(fdInt4Dir, metaInt4.hdr.nPages, &cachedPre4) != 0 ||
        countCachedPages(fdInt8Dir, metaInt8.hdr.nPages, &cachedPre8) != 0 ||
        velaPipeScanRerank(&vk, &ring, fdInt4Dir, &metaInt4, qInt4, P2_QUERIES, P2_TOPK, 4, true, gotTk, &pst) != 0 ||
        velaPipeScanRerank(&vk, &ring, fdInt8Dir, &metaInt8, qInt8, P2_QUERIES, P2_TOPK, 4, true, gotTk, &pst) != 0 ||
        countCachedPages(fdInt4Dir, metaInt4.hdr.nPages, &cachedPost4) != 0 ||
        countCachedPages(fdInt8Dir, metaInt8.hdr.nPages, &cachedPost8) != 0) goto cleanup;

    StatSummary stCpu4Ms, stCpu4Gm, stCpu8Ms, stCpu8Gm, stPosMs, stPosGm, stUnvMs, stUnvGm;
    StatSummary stFul4Ms, stFul4Gm, stFul4MiB, stFul8Ms, stFul8Gm, stFul8MiB;
    StatSummary stSpCpu4, stSpPos, stSpCpu8, stTax;
    if (studentCi95(cpu4Ms,  P2_TRIALS, &stCpu4Ms,  P2_TCRIT_9) != 0 ||
        studentCi95(cpu4Gm,  P2_TRIALS, &stCpu4Gm,  P2_TCRIT_9) != 0 ||
        studentCi95(cpu8Ms,  P2_TRIALS, &stCpu8Ms,  P2_TCRIT_9) != 0 ||
        studentCi95(cpu8Gm,  P2_TRIALS, &stCpu8Gm,  P2_TCRIT_9) != 0 ||
        studentCi95(posMs,   P2_TRIALS, &stPosMs,   P2_TCRIT_9) != 0 ||
        studentCi95(posGm,   P2_TRIALS, &stPosGm,   P2_TCRIT_9) != 0 ||
        studentCi95(unvMs,   P2_TRIALS, &stUnvMs,   P2_TCRIT_9) != 0 ||
        studentCi95(unvGm,   P2_TRIALS, &stUnvGm,   P2_TCRIT_9) != 0 ||
        studentCi95(ful4Ms,  P2_TRIALS, &stFul4Ms,  P2_TCRIT_9) != 0 ||
        studentCi95(ful4Gm,  P2_TRIALS, &stFul4Gm,  P2_TCRIT_9) != 0 ||
        studentCi95(ful4MiB, P2_TRIALS, &stFul4MiB, P2_TCRIT_9) != 0 ||
        studentCi95(ful8Ms,  P2_TRIALS, &stFul8Ms,  P2_TCRIT_9) != 0 ||
        studentCi95(ful8Gm,  P2_TRIALS, &stFul8Gm,  P2_TCRIT_9) != 0 ||
        studentCi95(ful8MiB, P2_TRIALS, &stFul8MiB, P2_TCRIT_9) != 0 ||
        studentCi95(spCpu4,  P2_TRIALS, &stSpCpu4,  P2_TCRIT_9) != 0 ||
        studentCi95(spPos,   P2_TRIALS, &stSpPos,   P2_TCRIT_9) != 0 ||
        studentCi95(spCpu8,  P2_TRIALS, &stSpCpu8,  P2_TCRIT_9) != 0 ||
        studentCi95(taxArr,  P2_TRIALS, &stTax,     P2_TCRIT_9) != 0) goto cleanup;

    /* 3. 100-query randomized out-of-order determinism + offline .vprf proof verification + 6 tamper tests */
    uint64_t candPages[P2_CAND_PAGES];
    for (uint32_t i = 0; i < P2_CAND_PAGES; i++) candPages[i] = (uint64_t)i * 61ULL;

    uint8_t pgBuf[VELA_PAGE_BYTES];
    for (uint32_t i = 0; i < P2_CAND_PAGES; i++) {
        if (pread(fdInt4Buf, pgBuf, VELA_PAGE_BYTES, (off_t)(candPages[i] * VELA_PAGE_BYTES)) != VELA_PAGE_BYTES) goto cleanup;
        velaCpuScorePage(VELA_FMT_INT4, pgBuf, candPages[i], metaInt4.hdr.nVecs, qInt4, 1, &goldCand);
    }

    int oooExact = 0;
    uint64_t shufSeed = 0xCAFEBABE12345678ULL;
    for (int run = 0; run < P2_OOO_RUNS; run++) {
        uint64_t shuf[P2_CAND_PAGES];
        memcpy(shuf, candPages, sizeof(shuf));
        for (uint32_t i = P2_CAND_PAGES - 1u; i > 0; i--) {
            uint32_t j = (uint32_t)(splitMix64(&shufSeed) % (uint64_t)(i + 1u));
            uint64_t tmp = shuf[i]; shuf[i] = shuf[j]; shuf[j] = tmp;
        }
        const char *prfPath = (run == 0) ? P2_PROOF_F : NULL;
        if (velaPipeCandRerank(&vk, &ring, fdInt4Dir, &metaInt4, shuf, P2_CAND_PAGES,
                               qInt4, P2_TOPK, prfPath, &gotCand) != 0) {
            fprintf(stderr, "[FAIL] velaPipeCandRerank failed at run %d\n", run);
            goto cleanup;
        }
        if (velaTopKEqual(&goldCand, &gotCand)) oooExact++;
    }

    /* Offline no-GPU replay verification binding pinnedRoot + expectedQuery + expectedK */
    VelaProofReport prfRep = {0};
    int offlineOk = (velaProofVerifyOffline(P2_PROOF_F, pk4.anchorHash, qInt4, VELA_BYTES_VEC_INT4, P2_TOPK, &prfRep) == 0) ? 1 : 0;
    int prfTamperCaught = 0;
    /* 1. Wrong pinned root */
    {
        uint8_t badRoot[VELA_HASH_BYTES];
        memcpy(badRoot, pk4.anchorHash, VELA_HASH_BYTES);
        badRoot[0] ^= 0x01u;
        if (velaProofVerifyOffline(P2_PROOF_F, badRoot, qInt4, VELA_BYTES_VEC_INT4, P2_TOPK, NULL) != 0) prfTamperCaught++;
    }
    /* 2. Wrong expected query */
    {
        uint8_t badQ[VELA_BYTES_VEC_INT4];
        memcpy(badQ, qInt4, sizeof(badQ));
        badQ[0] ^= 0x01u;
        if (velaProofVerifyOffline(P2_PROOF_F, pk4.anchorHash, badQ, sizeof(badQ), P2_TOPK, NULL) != 0) prfTamperCaught++;
    }
    /* 3. Flipped claimed Top-K score (checked restore + clean re-verify) */
    if (flipBitInFile(P2_PROOF_F, 256, 0x01u) == 0) {
        int badRc = velaProofVerifyOffline(P2_PROOF_F, pk4.anchorHash, qInt4, VELA_BYTES_VEC_INT4, P2_TOPK, NULL);
        if (flipBitInFile(P2_PROOF_F, 256, 0x01u) != 0) goto cleanup;
        if (badRc != 0 && velaProofVerifyOffline(P2_PROOF_F, pk4.anchorHash, qInt4, VELA_BYTES_VEC_INT4, P2_TOPK, NULL) == 0) prfTamperCaught++;
    }
    /* 4. Flipped proof page byte (checked restore + clean re-verify) */
    struct stat pstStat;
    if (stat(P2_PROOF_F, &pstStat) == 0 && pstStat.st_size > 16) {
        if (flipBitInFile(P2_PROOF_F, pstStat.st_size - 1, 0x80u) == 0) {
            int badRc = velaProofVerifyOffline(P2_PROOF_F, pk4.anchorHash, qInt4, VELA_BYTES_VEC_INT4, P2_TOPK, NULL);
            if (flipBitInFile(P2_PROOF_F, pstStat.st_size - 1, 0x80u) != 0) goto cleanup;
            if (badRc != 0 && velaProofVerifyOffline(P2_PROOF_F, pk4.anchorHash, qInt4, VELA_BYTES_VEC_INT4, P2_TOPK, NULL) == 0) prfTamperCaught++;
        }
    }
    /* 5. Truncated .vprf */
    if (copyFileWithDelta(P2_PROOF_F, P2_PROOF_T, -1) == 0) {
        if (velaProofVerifyOffline(P2_PROOF_T, pk4.anchorHash, qInt4, VELA_BYTES_VEC_INT4, P2_TOPK, NULL) != 0) prfTamperCaught++;
        unlink(P2_PROOF_T);
    }
    /* 6. Trailing garbage byte in .vprf */
    if (copyFileWithDelta(P2_PROOF_F, P2_PROOF_T, +1) == 0) {
        if (velaProofVerifyOffline(P2_PROOF_T, pk4.anchorHash, qInt4, VELA_BYTES_VEC_INT4, P2_TOPK, NULL) != 0) prfTamperCaught++;
        unlink(P2_PROOF_T);
    }

    int passAll = (exactMatches == 6 * P2_TRIALS &&
                   cachedPre4 == 0 && cachedPost4 == 0 && cachedPre8 == 0 && cachedPost8 == 0 &&
                   oooExact == P2_OOO_RUNS && offlineOk == 1 && prfTamperCaught == 6 &&
                   stSpCpu4.ciLo > 1.0 && stSpPos.ciLo > 1.0 && stSpCpu8.ciLo > 1.0);

    printf("\n=== Phase 2 End-to-End Reranking (1M vecs, Q=%d, K=%d, N=%d rotated trials, 95%% Student-t CI) ===\n",
           P2_QUERIES, P2_TOPK, P2_TRIALS);
    printf("CPU 4T INT4 oracle (61.04 MiB)           : %.2f ms mean (CI [%.2f, %.2f]) | %.2f GMAC/s\n",
           stCpu4Ms.mean, stCpu4Ms.ciLo, stCpu4Ms.ciHi, stCpu4Gm.mean);
    printf("CPU 4T INT8 oracle (122.07 MiB)          : %.2f ms mean (CI [%.2f, %.2f]) | %.2f GMAC/s\n",
           stCpu8Ms.mean, stCpu8Ms.ciLo, stCpu8Ms.ciHi, stCpu8Gm.mean);
    printf("POSIX pipelined 2x staging (INT4 Q=8)    : %.2f ms mean (CI [%.2f, %.2f]) | %.2f GMAC/s\n",
           stPosMs.mean, stPosMs.ciLo, stPosMs.ciHi, stPosGm.mean);
    printf("Vela-UMA unverified udmabuf (INT4 Q=8)   : %.2f ms mean (CI [%.2f, %.2f]) | %.2f GMAC/s\n",
           stUnvMs.mean, stUnvMs.ciLo, stUnvMs.ciHi, stUnvGm.mean);
    printf("Vela-UMA FULL verified (INT4 Q=8)        : %.2f ms mean (CI [%.2f, %.2f]) | %.2f GMAC/s | %.1f MiB/s\n",
           stFul4Ms.mean, stFul4Ms.ciLo, stFul4Ms.ciHi, stFul4Gm.mean, stFul4MiB.mean);
    printf("Vela-UMA FULL verified (INT8 Q=8)        : %.2f ms mean (CI [%.2f, %.2f]) | %.2f GMAC/s | %.1f MiB/s\n",
           stFul8Ms.mean, stFul8Ms.ciLo, stFul8Ms.ciHi, stFul8Gm.mean, stFul8MiB.mean);
    printf("Paired Speedups (95%% CI)                 : INT4 vs CPU4T=%.2fx [%.2f, %.2f] | INT4 vs POSIX-pipe=%.2fx [%.2f, %.2f] | INT8 vs CPU4T=%.2fx [%.2f, %.2f]\n",
           stSpCpu4.mean, stSpCpu4.ciLo, stSpCpu4.ciHi,
           stSpPos.mean,  stSpPos.ciLo,  stSpPos.ciHi,
           stSpCpu8.mean, stSpCpu8.ciLo, stSpCpu8.ciHi);
    printf("Paired INT4 verify tax vs unverified     : %+.2f%% mean (95%% CI [%+.2f%%, %+.2f%%])\n",
           stTax.mean, stTax.ciLo, stTax.ciHi);
    printf("Determinism, O_DIRECT & Offline Replay   : exact=%d/%d, OOO=%d/%d, replay=%d/1 (%.2f ms), prfTamper=%d/6, cached4=%llu/%llu, cached8=%llu/%llu\n",
           exactMatches, 6 * P2_TRIALS, oooExact, P2_OOO_RUNS, offlineOk, prfRep.elapsedMs, prfTamperCaught,
           (unsigned long long)cachedPre4, (unsigned long long)cachedPost4,
           (unsigned long long)cachedPre8, (unsigned long long)cachedPost8);
    printf("\n[%s] Phase 2: %s\n", passAll ? "PASS" : "FAIL",
           passAll ? "3-stage NVMe->SHA-NI->Vega3 reranker verified bit-exact, paired faster than CPU & pipelined POSIX, 100/100 OOO replay"
                   : "Phase 2 checks failed");

    FILE *jf = fopen("results/phase2Rerank.json", "w");
    if (!jf) goto cleanup;
    int wr = fprintf(jf,
        "{\n"
        "  \"phase\": \"2\",\n"
        "  \"kernel\": \"%s\",\n"
        "  \"gov\": \"%s\",\n"
        "  \"dpm\": \"%s\",\n"
        "  \"design\": \"rotated_6x10_1warmup\",\n"
        "  \"trials\": %d,\n"
        "  \"tCrit95\": %.6f,\n"
        "  \"nVecs\": %d, \"nQueries\": %d, \"topK\": %d,\n"
        "  \"cpu4TInt4MeanMs\": %.3f, \"cpu4TInt4CiLo\": %.3f, \"cpu4TInt4CiHi\": %.3f, \"cpu4TInt4MeanGmacS\": %.3f,\n"
        "  \"cpu4TInt8MeanMs\": %.3f, \"cpu4TInt8CiLo\": %.3f, \"cpu4TInt8CiHi\": %.3f, \"cpu4TInt8MeanGmacS\": %.3f,\n"
        "  \"posixPipeInt4MeanMs\": %.3f, \"posixPipeInt4CiLo\": %.3f, \"posixPipeInt4CiHi\": %.3f, \"posixPipeInt4MeanGmacS\": %.3f,\n"
        "  \"velaUnverInt4MeanMs\": %.3f, \"velaUnverInt4CiLo\": %.3f, \"velaUnverInt4CiHi\": %.3f, \"velaUnverInt4MeanGmacS\": %.3f,\n"
        "  \"velaFullInt4MeanMs\": %.3f, \"velaFullInt4MedMs\": %.3f, \"velaFullInt4CiLo\": %.3f, \"velaFullInt4CiHi\": %.3f, \"velaFullInt4MeanGmacS\": %.3f, \"velaFullInt4MeanMiBS\": %.2f,\n"
        "  \"velaFullInt8MeanMs\": %.3f, \"velaFullInt8MedMs\": %.3f, \"velaFullInt8CiLo\": %.3f, \"velaFullInt8CiHi\": %.3f, \"velaFullInt8MeanGmacS\": %.3f, \"velaFullInt8MeanMiBS\": %.2f,\n"
        "  \"pairedSpeedupVsCpu4TMean\": %.2f, \"pairedSpeedupVsCpu4TCiLo\": %.2f, \"pairedSpeedupVsCpu4TCiHi\": %.2f,\n"
        "  \"pairedSpeedupVsPosixPipeMean\": %.2f, \"pairedSpeedupVsPosixPipeCiLo\": %.2f, \"pairedSpeedupVsPosixPipeCiHi\": %.2f,\n"
        "  \"pairedSpeedupInt8VsCpu4TMean\": %.2f, \"pairedSpeedupInt8VsCpu4TCiLo\": %.2f, \"pairedSpeedupInt8VsCpu4TCiHi\": %.2f,\n"
        "  \"pairedVerifyTaxMeanPct\": %.2f, \"pairedVerifyTaxCiLo\": %.2f, \"pairedVerifyTaxCiHi\": %.2f,\n"
        "  \"exactScanMatches\": %d, \"exactScanTotal\": %d,\n"
        "  \"oooExactRuns\": %d, \"oooTotalRuns\": %d, \"oooCandPages\": %d,\n"
        "  \"offlineReplayPassed\": %d, \"offlineReplayMs\": %.3f,\n"
        "  \"proofTamperCaught\": %d, \"proofTamperTotal\": 6,\n"
        "  \"cachedPreInt4\": %llu, \"cachedPostInt4\": %llu,\n"
        "  \"cachedPreInt8\": %llu, \"cachedPostInt8\": %llu,\n"
        "  \"verdict\": \"%s\"\n"
        "}\n",
        uts.release, gov, dpm, P2_TRIALS, P2_TCRIT_9, P2_INT4_VECS, P2_QUERIES, P2_TOPK,
        stCpu4Ms.mean, stCpu4Ms.ciLo, stCpu4Ms.ciHi, stCpu4Gm.mean,
        stCpu8Ms.mean, stCpu8Ms.ciLo, stCpu8Ms.ciHi, stCpu8Gm.mean,
        stPosMs.mean, stPosMs.ciLo, stPosMs.ciHi, stPosGm.mean,
        stUnvMs.mean, stUnvMs.ciLo, stUnvMs.ciHi, stUnvGm.mean,
        stFul4Ms.mean, stFul4Ms.median, stFul4Ms.ciLo, stFul4Ms.ciHi, stFul4Gm.mean, stFul4MiB.mean,
        stFul8Ms.mean, stFul8Ms.median, stFul8Ms.ciLo, stFul8Ms.ciHi, stFul8Gm.mean, stFul8MiB.mean,
        stSpCpu4.mean, stSpCpu4.ciLo, stSpCpu4.ciHi,
        stSpPos.mean,  stSpPos.ciLo,  stSpPos.ciHi,
        stSpCpu8.mean, stSpCpu8.ciLo, stSpCpu8.ciHi,
        stTax.mean, stTax.ciLo, stTax.ciHi,
        exactMatches, 6 * P2_TRIALS, oooExact, P2_OOO_RUNS, P2_CAND_PAGES,
        offlineOk, prfRep.elapsedMs, prfTamperCaught,
        (unsigned long long)cachedPre4, (unsigned long long)cachedPost4,
        (unsigned long long)cachedPre8, (unsigned long long)cachedPost8,
        passAll ? "PASS" : "FAIL");
    if (wr < 0 || fclose(jf) != 0) goto cleanup;
    rcExit = passAll ? 0 : 1;

cleanup:
    if (ctx.dev) vkDeviceWaitIdle(ctx.dev);
    for (int i = 0; i < 2; i++) {
        if (stagingMap[i] && stagingBuf[i].mem) vkUnmapMemory(ctx.dev, stagingBuf[i].mem);
        vkCtxFreeBuf(&ctx, &stagingBuf[i]);
    }
    velaVkDestroy(&vk);
    velaRingDestroy(&ctx, &ring);
    if (fdInt8Buf >= 0) close(fdInt8Buf);
    if (fdInt4Buf >= 0) close(fdInt4Buf);
    if (fdInt8Dir >= 0) close(fdInt8Dir);
    if (fdInt4Dir >= 0) close(fdInt4Dir);
    velaMetaDestroy(&metaInt8);
    velaMetaDestroy(&metaInt4);
    vkCtxDestroy(&ctx);
    for (uint32_t q = 0; q < P2_QUERIES; q++) {
        velaTopKDestroy(&goldInt4[q]); velaTopKDestroy(&goldInt8[q]); velaTopKDestroy(&gotTk[q]);
    }
    velaTopKDestroy(&goldCand); velaTopKDestroy(&gotCand);
    if (sInt4[0]) unlink(sInt4);
    if (mInt4[0]) unlink(mInt4);
    if (sInt8[0]) unlink(sInt8);
    if (mInt8[0]) unlink(mInt8);
    unlink(P2_PROOF_F);
    unlink(P2_PROOF_T);
    return rcExit;
}
