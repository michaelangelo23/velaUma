#define _GNU_SOURCE
#include "gateStats.h"
#include "velaFormat.h"
#include "velaRing.h"
#include "velaShaNi.h"
#include "velaTypes.h"
#include "vkCtx.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>

enum {
    P1_INT4_VECS   = 1000000,   /* 15,625 pages = 64,000,000 B (~61.04 MiB) */
    P1_INT8_VECS   = 1000000,   /* 31,250 pages = 128,000,000 B (~122.07 MiB) */
    P1_TAMPER_VECS = 32768,     /* 1,024 pages = 4 MiB INT8 tamper fixture */
    P1_SLOT_PAGES  = 64,        /* 256 KiB slots -> saturates NVMe PCIe 3.0 x2 */
    P1_QD          = 64,
    P1_TRIALS      = 10,
    P1_MAX_WORKERS = 4
};

static const char *P1_INT4_PRE   = "build/p1Int4";
static const char *P1_INT8_PRE   = "build/p1Int8";
static const char *P1_TAMPER_PRE = "build/p1Tamper";

typedef struct {
    uint32_t       buf[512];
    uint32_t       head;
    uint32_t       tail;
    uint32_t       cnt;
    bool           done;
    pthread_mutex_t mu;
    pthread_cond_t  cvNotEmpty;
    pthread_cond_t  cvNotFull;
} SlotQueue;

static int sqInit(SlotQueue *q) {
    memset(q, 0, sizeof(*q));
    if (pthread_mutex_init(&q->mu, NULL) != 0) return -1;
    if (pthread_cond_init(&q->cvNotEmpty, NULL) != 0) {
        pthread_mutex_destroy(&q->mu); return -1;
    }
    if (pthread_cond_init(&q->cvNotFull, NULL) != 0) {
        pthread_cond_destroy(&q->cvNotEmpty); pthread_mutex_destroy(&q->mu); return -1;
    }
    return 0;
}

static void sqDestroy(SlotQueue *q) {
    pthread_cond_destroy(&q->cvNotFull);
    pthread_cond_destroy(&q->cvNotEmpty);
    pthread_mutex_destroy(&q->mu);
}

static void sqPush(SlotQueue *q, uint32_t slotIdx) {
    pthread_mutex_lock(&q->mu);
    while (q->cnt == 512) pthread_cond_wait(&q->cvNotFull, &q->mu);
    q->buf[q->tail] = slotIdx;
    q->tail = (q->tail + 1u) & 511u;
    q->cnt++;
    pthread_cond_signal(&q->cvNotEmpty);
    pthread_mutex_unlock(&q->mu);
}

static void sqClose(SlotQueue *q) {
    pthread_mutex_lock(&q->mu);
    q->done = true;
    pthread_cond_broadcast(&q->cvNotEmpty);
    pthread_mutex_unlock(&q->mu);
}

static bool sqPop(SlotQueue *q, uint32_t *outSlot) {
    pthread_mutex_lock(&q->mu);
    while (q->cnt == 0 && !q->done) pthread_cond_wait(&q->cvNotEmpty, &q->mu);
    if (q->cnt == 0 && q->done) {
        pthread_mutex_unlock(&q->mu);
        return false;
    }
    *outSlot = q->buf[q->head];
    q->head = (q->head + 1u) & 511u;
    q->cnt--;
    pthread_cond_signal(&q->cvNotFull);
    pthread_mutex_unlock(&q->mu);
    return true;
}

typedef struct {
    VelaRing       *ring;
    const VelaMeta *meta;
    SlotQueue      *q;
    atomic_int     *failCnt;
    atomic_uint_fast64_t *doneSlots;
    bool            doDmaSync;
} VerifyWorkerArg;

static void *verifyWorker(void *arg) {
    VerifyWorkerArg *va = (VerifyWorkerArg *)arg;
    uint32_t slotIdx = 0;
    while (sqPop(va->q, &slotIdx)) {
        if (velaRingVerifySlot(va->ring, slotIdx, &va->meta->tree, va->meta->hdr.rootHash, va->doDmaSync) == 0) {
            velaRingReleaseSlot(va->ring, slotIdx);
        } else {
            atomic_fetch_add_explicit(va->failCnt, 1, memory_order_relaxed);
        }
        atomic_fetch_add_explicit(va->doneSlots, 1, memory_order_release);
    }
    return NULL;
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

static int runScanOnce(VelaRing *ring, int shardFd, const VelaMeta *meta,
                       int nWorkers, bool verify, bool doDmaSync,
                       double *outMiBS, uint64_t *outQuarantined) {
    uint64_t nPages = meta->hdr.nPages;
    uint64_t totalSlots = (nPages + ring->pagesPerSlot - 1ULL) / ring->pagesPerSlot;
    uint32_t maxInflight = (ring->nSlots < 32u) ? ring->nSlots : 32u;

    SlotQueue q;
    pthread_t th[P1_MAX_WORKERS];
    atomic_int failCnt;
    atomic_uint_fast64_t doneSlots;
    atomic_init(&failCnt, 0);
    atomic_init(&doneSlots, 0);

    VerifyWorkerArg wa = {
        .ring = ring, .meta = meta, .q = &q,
        .failCnt = &failCnt, .doneSlots = &doneSlots, .doDmaSync = doDmaSync
    };

    int started = 0;
    if (verify && nWorkers > 0) {
        if (sqInit(&q) != 0) return -1;
        for (int i = 0; i < nWorkers; i++) {
            if (pthread_create(&th[i], NULL, verifyWorker, &wa) != 0) {
                sqClose(&q);
                for (int j = 0; j < started; j++) pthread_join(th[j], NULL);
                sqDestroy(&q);
                return -1;
            }
            started++;
        }
    }

    uint64_t qBefore = ring->quarantineCnt;
    uint64_t t0 = nowMonoNs();

    uint64_t nextPage = 0;
    uint32_t ioInflight = 0;
    uint32_t pendingSubmit = 0;
    int ioErr = 0;

    while (nextPage < nPages || ioInflight > 0) {
        while (nextPage < nPages && ioInflight < maxInflight) {
            uint32_t slotIdx = 0;
            int ar = velaRingAcquireSlot(ring, &slotIdx);
            if (ar == -EAGAIN) break;
            if (ar != 0) { ioErr = 1; break; }

            uint64_t rem = nPages - nextPage;
            uint32_t cnt = (rem > ring->pagesPerSlot) ? ring->pagesPerSlot : (uint32_t)rem;
            int pr = velaRingPrepRead(ring, slotIdx, shardFd, nextPage, cnt);
            if (pr != 0) {
                /* Should not happen with QD=64 > maxInflight=32; flush submit first. */
                if (pendingSubmit > 0) {
                    if (velaRingSubmit(ring) != 0) { ioErr = 1; break; }
                    pendingSubmit = 0;
                }
                pr = velaRingPrepRead(ring, slotIdx, shardFd, nextPage, cnt);
                if (pr != 0) { ioErr = 1; break; }
            }
            nextPage += cnt;
            ioInflight++;
            pendingSubmit++;
        }

        if (pendingSubmit > 0) {
            if (velaRingSubmit(ring) != 0) { ioErr = 1; break; }
            pendingSubmit = 0;
        }

        if (ioInflight > 0) {
            uint32_t slotIdx = 0;
            int ok = 0;
            if (velaRingReapOne(ring, &slotIdx, &ok) != 0) { ioErr = 1; break; }
            ioInflight--;
            if (!ok) {
                atomic_fetch_add_explicit(&failCnt, 1, memory_order_relaxed);
                atomic_fetch_add_explicit(&doneSlots, 1, memory_order_release);
            } else if (!verify) {
                /* Raw I/O benchmark: skip SHA-NI and return slot directly to FREE. */
                ring->meta[slotIdx].verified = 1;
                __atomic_store_n(&ring->meta[slotIdx].state, (uint32_t)slotGpuReady, __ATOMIC_RELEASE);
                velaRingReleaseSlot(ring, slotIdx);
                atomic_fetch_add_explicit(&doneSlots, 1, memory_order_release);
            } else if (nWorkers == 0) {
                if (velaRingVerifySlot(ring, slotIdx, &meta->tree, meta->hdr.rootHash, doDmaSync) == 0) {
                    velaRingReleaseSlot(ring, slotIdx);
                } else {
                    atomic_fetch_add_explicit(&failCnt, 1, memory_order_relaxed);
                }
                atomic_fetch_add_explicit(&doneSlots, 1, memory_order_release);
            } else {
                sqPush(&q, slotIdx);
            }
        }
        if (ioErr) break;
    }

    if (verify && nWorkers > 0) {
        sqClose(&q);
        for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
        sqDestroy(&q);
    }

    uint64_t t1 = nowMonoNs();
    if (outQuarantined) *outQuarantined = ring->quarantineCnt - qBefore;

    /* Reclaim any quarantined slots so subsequent trials start clean. */
    for (uint32_t i = 0; i < ring->nSlots; i++) {
        if (__atomic_load_n(&ring->meta[i].state, __ATOMIC_ACQUIRE) == (uint32_t)slotQuarantined) {
            velaRingReclaimQuarantined(ring, i);
        }
    }

    double sec = (double)(t1 - t0) * 1e-9;
    double mib = (double)(nPages * (uint64_t)VELA_PAGE_BYTES) / (1024.0 * 1024.0);
    if (outMiBS) *outMiBS = mib / (sec > 1e-9 ? sec : 1e-9);

    if (ioErr || atomic_load(&doneSlots) != totalSlots) return -1;
    return (atomic_load(&failCnt) == 0) ? 0 : 1;
}

typedef struct {
    const uint8_t  *buf;
    const VelaMeta *meta;
    uint64_t        pStart;
    uint64_t        pEnd;
    atomic_int     *badCnt;
} PureShaArg;

static void *pureShaWorker(void *arg) {
    PureShaArg *a = (PureShaArg *)arg;
    for (uint64_t p = a->pStart; p < a->pEnd; p++) {
        uint8_t leaf[VELA_HASH_BYTES];
        merkleLeafHash(p, a->buf + p * VELA_PAGE_BYTES, leaf);
        MerkleProof proof;
        if (merkleExtractProof(&a->meta->tree, p, &proof) != 0 ||
            !merkleVerifyProof(leaf, &proof, a->meta->hdr.rootHash)) {
            atomic_fetch_add_explicit(a->badCnt, 1, memory_order_relaxed);
            return NULL;
        }
    }
    return NULL;
}

static int benchPureShaNi(const uint8_t *buf, const VelaMeta *meta, int nThreads, double *outMiBS) {
    uint64_t nPages = meta->hdr.nPages;
    atomic_int badCnt;
    atomic_init(&badCnt, 0);
    pthread_t th[P1_MAX_WORKERS];
    PureShaArg args[P1_MAX_WORKERS];

    uint64_t t0 = nowMonoNs();
    int started = 0;
    for (int i = 0; i < nThreads; i++) {
        args[i].buf    = buf;
        args[i].meta   = meta;
        args[i].pStart = (nPages * (uint64_t)i) / (uint64_t)nThreads;
        args[i].pEnd   = (nPages * (uint64_t)(i + 1)) / (uint64_t)nThreads;
        args[i].badCnt = &badCnt;
        if (pthread_create(&th[i], NULL, pureShaWorker, &args[i]) != 0) {
            for (int j = 0; j < started; j++) pthread_join(th[j], NULL);
            return -1;
        }
        started++;
    }
    for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
    uint64_t t1 = nowMonoNs();
    if (atomic_load(&badCnt) != 0) return -1;

    double sec = (double)(t1 - t0) * 1e-9;
    double mib = (double)(nPages * (uint64_t)VELA_PAGE_BYTES) / (1024.0 * 1024.0);
    *outMiBS = mib / (sec > 1e-9 ? sec : 1e-9);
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

static int swapPagesInFile(const char *path, uint64_t pA, uint64_t pB) {
    int fd = open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0) return -1;
    uint8_t bufA[VELA_PAGE_BYTES], bufB[VELA_PAGE_BYTES];
    off_t offA = (off_t)(pA * VELA_PAGE_BYTES), offB = (off_t)(pB * VELA_PAGE_BYTES);
    if (pread(fd, bufA, VELA_PAGE_BYTES, offA) != VELA_PAGE_BYTES ||
        pread(fd, bufB, VELA_PAGE_BYTES, offB) != VELA_PAGE_BYTES ||
        pwrite(fd, bufB, VELA_PAGE_BYTES, offA) != VELA_PAGE_BYTES ||
        pwrite(fd, bufA, VELA_PAGE_BYTES, offB) != VELA_PAGE_BYTES ||
        fdatasync(fd) != 0) {
        close(fd); return -1;
    }
    close(fd);
    return 0;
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
    if (!sha256HasHw()) {
        fprintf(stderr, "[FAIL] Hardware SHA-NI unavailable on host\n");
        return 1;
    }

    VkCtx ctx = {0};
    VelaRing ring = VELA_RING_INIT;
    VelaMeta metaInt4 = {0}, metaInt8 = {0}, metaTamper = {0};
    int fdInt4 = -1, fdInt8 = -1, fdTamper = -1;
    uint8_t *ramCopy = NULL;

    char sInt4[256], mInt4[256], sInt8[256], mInt8[256], sTamper[256], mTamper[256];
    snprintf(sInt4,   sizeof(sInt4),   "%s.vshard", P1_INT4_PRE);
    snprintf(mInt4,   sizeof(mInt4),   "%s.vmeta",  P1_INT4_PRE);
    snprintf(sInt8,   sizeof(sInt8),   "%s.vshard", P1_INT8_PRE);
    snprintf(mInt8,   sizeof(mInt8),   "%s.vmeta",  P1_INT8_PRE);
    snprintf(sTamper, sizeof(sTamper), "%s.vshard", P1_TAMPER_PRE);
    snprintf(mTamper, sizeof(mTamper), "%s.vmeta",  P1_TAMPER_PRE);

    const char *exts[] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME
    };
    if (vkCtxInit(&ctx, exts, 2) != 0) goto cleanup;
    printf("[NOTE] Host: Linux %s | %s | SHA-NI=YES | gov=%s | dpm=%s\n",
           uts.release, ctx.devProps.deviceName, gov, dpm);

    /* 1. Pack 1M INT4 (64 MiB), 1M INT8 (128 MiB), and 4 MiB Tamper fixture */
    VelaPackStats pkInt4 = {0}, pkInt8 = {0}, pkTamper = {0};
    if (velaPackGenerate(P1_INT4_PRE,   VELA_FMT_INT4, P1_INT4_VECS,   101, &pkInt4)   != 0 ||
        velaPackGenerate(P1_INT8_PRE,   VELA_FMT_INT8, P1_INT8_VECS,   202, &pkInt8)   != 0 ||
        velaPackGenerate(P1_TAMPER_PRE, VELA_FMT_INT8, P1_TAMPER_VECS, 303, &pkTamper) != 0) {
        fprintf(stderr, "[FAIL] velaPackGenerate failed\n");
        goto cleanup;
    }
    if (velaMetaLoad(mInt4, &metaInt4) != 0 || velaShardCheckSize(sInt4, &metaInt4) != 0 ||
        velaMetaLoad(mInt8, &metaInt8) != 0 || velaShardCheckSize(sInt8, &metaInt8) != 0 ||
        velaMetaLoad(mTamper, &metaTamper) != 0 || velaShardCheckSize(sTamper, &metaTamper) != 0) {
        fprintf(stderr, "[FAIL] velaMetaLoad / size check failed\n");
        goto cleanup;
    }
    printf("[PASS] Packed & authenticated: INT4 1M (%.1f MiB @ %.1f MiB/s), INT8 1M (%.1f MiB @ %.1f MiB/s)\n",
           (double)pkInt4.shardBytes / (1024.0 * 1024.0), pkInt4.packMiBS,
           (double)pkInt8.shardBytes / (1024.0 * 1024.0), pkInt8.packMiBS);

    /* Evict pack-time page cache before O_DIRECT scan benchmarks */
    fdInt4 = open(sInt4, O_RDONLY | O_DIRECT | O_CLOEXEC);
    fdInt8 = open(sInt8, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fdInt4 < 0 || fdInt8 < 0) { perror("[FAIL] open O_DIRECT"); goto cleanup; }
    posix_fadvise(fdInt4, 0, 0, POSIX_FADV_DONTNEED);
    posix_fadvise(fdInt8, 0, 0, POSIX_FADV_DONTNEED);

    /* 2. Init 128 MiB zero-copy VelaRing (2 x 64 MiB memfd/udmabuf slabs, 256 KiB slots) */
    VelaRingCfg rcfg = {
        .nSlabs       = 2,
        .slabBytes    = VELA_SLAB_BYTES,
        .pagesPerSlot = P1_SLOT_PAGES,
        .queueDepth   = P1_QD,
        .usage        = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .sqPoll       = false
    };
    if (velaRingInit(&ctx, &rcfg, &ring) != 0) {
        fprintf(stderr, "[FAIL] velaRingInit 128 MiB failed\n");
        goto cleanup;
    }
    printf("[PASS] velaRingInit: %u x %zu MiB udmabuf slabs (%u slots x %u KiB, memType=%u flags=0x%x)\n",
           ring.nSlabs, ring.slabBytes / (1024 * 1024), ring.nSlots, ring.slotBytes / 1024,
           ring.slabs[0].memTypeIdx, ring.slabs[0].memFlags);

    /* 3. Pure in-RAM SHA-NI RFC 9162 Merkle leaf+path benchmark (on 1M INT4 = 61.04 MiB) */
    ramCopy = malloc((size_t)pkInt4.shardBytes);
    if (!ramCopy) goto cleanup;
    int rfd = open(sInt4, O_RDONLY | O_CLOEXEC);
    if (rfd < 0) goto cleanup;
    size_t got = 0;
    while (got < (size_t)pkInt4.shardBytes) {
        ssize_t r = read(rfd, ramCopy + got, (size_t)pkInt4.shardBytes - got);
        if (r <= 0) { close(rfd); goto cleanup; }
        got += (size_t)r;
    }
    close(rfd);
    posix_fadvise(fdInt4, 0, 0, POSIX_FADV_DONTNEED);

    double pureSha1T = 0.0, pureSha2T = 0.0, pureSha4T = 0.0;
    if (benchPureShaNi(ramCopy, &metaInt4, 1, &pureSha1T) != 0 ||
        benchPureShaNi(ramCopy, &metaInt4, 2, &pureSha2T) != 0 ||
        benchPureShaNi(ramCopy, &metaInt4, 4, &pureSha4T) != 0) {
        fprintf(stderr, "[FAIL] benchPureShaNi failed\n");
        goto cleanup;
    }
    free(ramCopy); ramCopy = NULL;
    printf("[NOTE] Pure in-RAM SHA-NI RFC 9162 (leaf+14-step proof): 1T=%.1f | 2T=%.1f | 4T=%.1f MiB/s\n",
           pureSha1T, pureSha2T, pureSha4T);

    /* 4. Interleaved O_DIRECT io_uring READ_FIXED scan benchmarks (N=10 trials, t_crit(df=9)=2.2622) */
    double rawArr[P1_TRIALS], v1Arr[P1_TRIALS], v2Arr[P1_TRIALS], v4Arr[P1_TRIALS], vInt4Arr[P1_TRIALS];
    for (int t = 0; t < P1_TRIALS; t++) {
        uint64_t q = 0;
        if (runScanOnce(&ring, fdInt8, &metaInt8, 0, false, false, &rawArr[t],   &q) != 0 || q != 0) goto cleanup;
        if (runScanOnce(&ring, fdInt8, &metaInt8, 1, true,  true,  &v1Arr[t],    &q) != 0 || q != 0) goto cleanup;
        if (runScanOnce(&ring, fdInt8, &metaInt8, 2, true,  true,  &v2Arr[t],    &q) != 0 || q != 0) goto cleanup;
        if (runScanOnce(&ring, fdInt8, &metaInt8, 4, true,  true,  &v4Arr[t],    &q) != 0 || q != 0) goto cleanup;
        if (runScanOnce(&ring, fdInt4, &metaInt4, 2, true,  true,  &vInt4Arr[t], &q) != 0 || q != 0) goto cleanup;
    }

    /* Confirm O_DIRECT page-cache bypass (0 cached pages) on both shards */
    uint64_t cachedInt4 = 999999, cachedInt8 = 999999;
    if (countCachedPages(fdInt4, metaInt4.hdr.nPages, &cachedInt4) != 0 ||
        countCachedPages(fdInt8, metaInt8.hdr.nPages, &cachedInt8) != 0) goto cleanup;

    StatSummary stRaw, stV1, stV2, stV4, stVInt4;
    if (studentCi95(rawArr,   P1_TRIALS, &stRaw,   2.2622) != 0 ||
        studentCi95(v1Arr,    P1_TRIALS, &stV1,    2.2622) != 0 ||
        studentCi95(v2Arr,    P1_TRIALS, &stV2,    2.2622) != 0 ||
        studentCi95(v4Arr,    P1_TRIALS, &stV4,    2.2622) != 0 ||
        studentCi95(vInt4Arr, P1_TRIALS, &stVInt4, 2.2622) != 0) goto cleanup;

    /* 5. Adversarial Tamper & Quarantine Proof (4 attacks + 1 tampered .vmeta) */
    int tamperCaught = 0;
    const off_t flipOffs[3] = { 0, (off_t)(512 * VELA_PAGE_BYTES + 4095), (off_t)(1023 * VELA_PAGE_BYTES + 2048) };
    const uint8_t flipMasks[3] = { 0x01u, 0x80u, 0x04u };

    for (int a = 0; a < 4; a++) {
        if (a < 3) {
            if (flipBitInFile(sTamper, flipOffs[a], flipMasks[a]) != 0) goto cleanup;
        } else {
            if (swapPagesInFile(sTamper, 10, 11) != 0) goto cleanup;
        }

        fdTamper = open(sTamper, O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fdTamper < 0) goto cleanup;
        uint64_t qCnt = 0;
        double dummyRate = 0.0;
        int sr = runScanOnce(&ring, fdTamper, &metaTamper, 2, true, true, &dummyRate, &qCnt);
        close(fdTamper); fdTamper = -1;

        /* Restore fixture before next attack */
        if (a < 3) {
            if (flipBitInFile(sTamper, flipOffs[a], flipMasks[a]) != 0) goto cleanup;
        } else {
            if (swapPagesInFile(sTamper, 10, 11) != 0) goto cleanup;
        }
        if (sr == 1 && qCnt >= 1) tamperCaught++;
    }

    /* Attack 5: Tampered .vmeta leaf byte rejected by velaMetaLoad */
    int metaTamperCaught = 0;
    if (flipBitInFile(mTamper, (off_t)(sizeof(VelaMetaHdr) + 64), 0x01u) == 0) {
        VelaMeta badMeta = {0};
        if (velaMetaLoad(mTamper, &badMeta) != 0) {
            metaTamperCaught = 1;
        } else {
            velaMetaDestroy(&badMeta);
        }
    }

    /* Verify quarantined slot cannot be admitted to GPU */
    uint32_t qSlot = 0;
    int gpuGateOk = 0;
    if (velaRingAcquireSlot(&ring, &qSlot) == 0) {
        __atomic_store_n(&ring.meta[qSlot].state, (uint32_t)slotQuarantined, __ATOMIC_RELEASE);
        if (velaRingMarkGpuInflight(&ring, qSlot, 1) != 0 &&
            velaRingReclaimQuarantined(&ring, qSlot) == 0) {
            gpuGateOk = 1;
        }
    }

    double bestVerMiBS = stV2.mean;
    if (stV4.mean > bestVerMiBS) bestVerMiBS = stV4.mean;
    double overheadPct = (1.0 - (bestVerMiBS / stRaw.mean)) * 100.0;

    int passAll = (cachedInt4 == 0 && cachedInt8 == 0 &&
                   tamperCaught == 4 && metaTamperCaught == 1 && gpuGateOk == 1 &&
                   bestVerMiBS >= 1450.0);

    printf("\n=== Phase 1 Storage + SHA-NI RFC 9162 Verified Scan (N=%d trials, 95%% Student-t CI) ===\n", P1_TRIALS);
    printf("Raw io_uring O_DIRECT (128 MiB INT8) : %.1f med / %.1f mean MiB/s (CI [%.1f, %.1f])\n",
           stRaw.median, stRaw.mean, stRaw.ciLo, stRaw.ciHi);
    printf("Verified 1T SHA-NI    (128 MiB INT8) : %.1f med / %.1f mean MiB/s (CI [%.1f, %.1f])\n",
           stV1.median, stV1.mean, stV1.ciLo, stV1.ciHi);
    printf("Verified 2T SHA-NI    (128 MiB INT8) : %.1f med / %.1f mean MiB/s (CI [%.1f, %.1f])\n",
           stV2.median, stV2.mean, stV2.ciLo, stV2.ciHi);
    printf("Verified 4T SHA-NI    (128 MiB INT8) : %.1f med / %.1f mean MiB/s (CI [%.1f, %.1f])\n",
           stV4.median, stV4.mean, stV4.ciLo, stV4.ciHi);
    printf("Verified 2T SHA-NI    ( 64 MiB INT4) : %.1f med / %.1f mean MiB/s (CI [%.1f, %.1f])\n",
           stVInt4.median, stVInt4.mean, stVInt4.ciLo, stVInt4.ciHi);
    printf("Page-cache bypass (mincore)          : INT4=%llu/%llu, INT8=%llu/%llu cached\n",
           (unsigned long long)cachedInt4, (unsigned long long)metaInt4.hdr.nPages,
           (unsigned long long)cachedInt8, (unsigned long long)metaInt8.hdr.nPages);
    printf("Tamper & quarantine proof            : shard=%d/4, vmeta=%d/1, gpuGateRefuse=%d/1 | authTax=%+.2f%%\n",
           tamperCaught, metaTamperCaught, gpuGateOk, overheadPct);
    printf("\n[%s] Phase 1: %s\n", passAll ? "PASS" : "FAIL",
           passAll ? "velaRing + SHA-NI RFC 9162 verified scan >= 1450 MiB/s with 100% tamper detection"
                   : "Phase 1 target not met");

    FILE *jf = fopen("results/phase1Storage.json", "w");
    if (!jf) { perror("[FAIL] fopen results/phase1Storage.json"); goto cleanup; }
    int wr = fprintf(jf,
        "{\n"
        "  \"phase\": \"1\",\n"
        "  \"kernel\": \"%s\",\n"
        "  \"trials\": %d,\n"
        "  \"slotKiB\": %u,\n"
        "  \"arenaMiB\": %zu,\n"
        "  \"int4Vecs\": %llu, \"int4Pages\": %llu, \"int4PackMiBS\": %.2f,\n"
        "  \"int8Vecs\": %llu, \"int8Pages\": %llu, \"int8PackMiBS\": %.2f,\n"
        "  \"pureShaNi1TMiBS\": %.2f, \"pureShaNi2TMiBS\": %.2f, \"pureShaNi4TMiBS\": %.2f,\n"
        "  \"rawIoUringMedMiBS\": %.2f, \"rawIoUringMeanMiBS\": %.2f, \"rawCiLo\": %.2f, \"rawCiHi\": %.2f,\n"
        "  \"ver1TMedMiBS\": %.2f, \"ver1TMeanMiBS\": %.2f, \"ver1TCiLo\": %.2f, \"ver1TCiHi\": %.2f,\n"
        "  \"ver2TMedMiBS\": %.2f, \"ver2TMeanMiBS\": %.2f, \"ver2TCiLo\": %.2f, \"ver2TCiHi\": %.2f,\n"
        "  \"ver4TMedMiBS\": %.2f, \"ver4TMeanMiBS\": %.2f, \"ver4TCiLo\": %.2f, \"ver4TCiHi\": %.2f,\n"
        "  \"verInt4_2TMedMiBS\": %.2f, \"verInt4_2TMeanMiBS\": %.2f, \"verInt4_2TCiLo\": %.2f, \"verInt4_2TCiHi\": %.2f,\n"
        "  \"authOverheadPct\": %.2f,\n"
        "  \"cachedPagesInt4\": %llu, \"cachedPagesInt8\": %llu,\n"
        "  \"tamperShardCaught\": %d, \"tamperShardTotal\": 4,\n"
        "  \"tamperMetaCaught\": %d, \"gpuGateRefuseQuarantine\": %d,\n"
        "  \"verdict\": \"%s\"\n"
        "}\n",
        uts.release, P1_TRIALS, ring.slotBytes / 1024, (ring.nSlabs * ring.slabBytes) / (1024 * 1024),
        (unsigned long long)pkInt4.nVecs, (unsigned long long)pkInt4.nPages, pkInt4.packMiBS,
        (unsigned long long)pkInt8.nVecs, (unsigned long long)pkInt8.nPages, pkInt8.packMiBS,
        pureSha1T, pureSha2T, pureSha4T,
        stRaw.median, stRaw.mean, stRaw.ciLo, stRaw.ciHi,
        stV1.median, stV1.mean, stV1.ciLo, stV1.ciHi,
        stV2.median, stV2.mean, stV2.ciLo, stV2.ciHi,
        stV4.median, stV4.mean, stV4.ciLo, stV4.ciHi,
        stVInt4.median, stVInt4.mean, stVInt4.ciLo, stVInt4.ciHi,
        overheadPct,
        (unsigned long long)cachedInt4, (unsigned long long)cachedInt8,
        tamperCaught, metaTamperCaught, gpuGateOk,
        passAll ? "PASS" : "FAIL");
    if (wr < 0 || fclose(jf) != 0) goto cleanup;
    rcExit = passAll ? 0 : 1;

cleanup:
    free(ramCopy);
    if (fdTamper >= 0) close(fdTamper);
    if (fdInt8 >= 0)   close(fdInt8);
    if (fdInt4 >= 0)   close(fdInt4);
    velaRingDestroy(&ctx, &ring);
    velaMetaDestroy(&metaTamper);
    velaMetaDestroy(&metaInt8);
    velaMetaDestroy(&metaInt4);
    vkCtxDestroy(&ctx);
    unlink(sInt4); unlink(mInt4);
    unlink(sInt8); unlink(mInt8);
    unlink(sTamper); unlink(mTamper);
    return rcExit;
}
