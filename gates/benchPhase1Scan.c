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
    P1_INT4_VECS   = 1000000,   /* 15,625 pages = 64,000,000 B (61.04 MiB) */
    P1_INT8_VECS   = 1000000,   /* 31,250 pages = 128,000,000 B (122.07 MiB) */
    P1_TAMPER_VECS = 32768,     /* 1,024 pages = 4 MiB INT8 tamper fixture */
    P1_SLOT_PAGES  = 64,        /* 256 KiB slots */
    P1_QD          = 64,
    P1_TRIALS      = 10,
    P1_SHA_TRIALS  = 5,
    P1_MAX_WORKERS = 4
};

static const double P1_TCRIT_9  = 2.262157; /* Student-t 95% two-tailed, df=9 (N=10) */
static const char *P1_INT4_PRE   = "build/p1Int4";
static const char *P1_INT8_PRE   = "build/p1Int8";
static const char *P1_TAMPER_PRE = "build/p1Tamper";

typedef struct {
    uint32_t       *buf;
    uint32_t        cap;
    uint32_t        head;
    uint32_t        tail;
    uint32_t        cnt;
    uint32_t        inVerify;
    bool            done;
    pthread_mutex_t mu;
    pthread_cond_t  cvNotEmpty;
    pthread_cond_t  cvNotFull;
    pthread_cond_t  cvVerifyDone;
} SlotQueue;

static int sqInit(SlotQueue *q, uint32_t cap) {
    memset(q, 0, sizeof(*q));
    if (cap == 0) return -1;
    q->buf = malloc((size_t)cap * sizeof(uint32_t));
    if (!q->buf) return -1;
    q->cap = cap;
    if (pthread_mutex_init(&q->mu, NULL) != 0) { free(q->buf); return -1; }
    if (pthread_cond_init(&q->cvNotEmpty, NULL) != 0) {
        pthread_mutex_destroy(&q->mu); free(q->buf); return -1;
    }
    if (pthread_cond_init(&q->cvNotFull, NULL) != 0) {
        pthread_cond_destroy(&q->cvNotEmpty); pthread_mutex_destroy(&q->mu); free(q->buf); return -1;
    }
    if (pthread_cond_init(&q->cvVerifyDone, NULL) != 0) {
        pthread_cond_destroy(&q->cvNotFull); pthread_cond_destroy(&q->cvNotEmpty);
        pthread_mutex_destroy(&q->mu); free(q->buf); return -1;
    }
    return 0;
}

static void sqDestroy(SlotQueue *q) {
    pthread_cond_destroy(&q->cvVerifyDone);
    pthread_cond_destroy(&q->cvNotFull);
    pthread_cond_destroy(&q->cvNotEmpty);
    pthread_mutex_destroy(&q->mu);
    free(q->buf);
    q->buf = NULL;
}

static bool sqPush(SlotQueue *q, uint32_t slotIdx) {
    pthread_mutex_lock(&q->mu);
    while (q->cnt == q->cap && !q->done) pthread_cond_wait(&q->cvNotFull, &q->mu);
    if (q->done) {
        pthread_mutex_unlock(&q->mu);
        return false;
    }
    q->buf[q->tail] = slotIdx;
    q->tail = (q->tail + 1u) % q->cap;
    q->cnt++;
    q->inVerify++;
    pthread_cond_signal(&q->cvNotEmpty);
    pthread_mutex_unlock(&q->mu);
    return true;
}

static void sqClose(SlotQueue *q) {
    pthread_mutex_lock(&q->mu);
    q->done = true;
    pthread_cond_broadcast(&q->cvNotEmpty);
    pthread_cond_broadcast(&q->cvNotFull);
    pthread_cond_broadcast(&q->cvVerifyDone);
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
    q->head = (q->head + 1u) % q->cap;
    q->cnt--;
    pthread_cond_signal(&q->cvNotFull);
    pthread_mutex_unlock(&q->mu);
    return true;
}

static void sqMarkDone(SlotQueue *q) {
    pthread_mutex_lock(&q->mu);
    if (q->inVerify > 0) q->inVerify--;
    pthread_cond_signal(&q->cvVerifyDone);
    pthread_mutex_unlock(&q->mu);
}

/* Wait until at least one verifier completes; returns false if none are active (avoids livelock). */
static bool sqWaitAnyProgress(SlotQueue *q) {
    pthread_mutex_lock(&q->mu);
    if (q->inVerify == 0) {
        pthread_mutex_unlock(&q->mu);
        return false;
    }
    uint32_t before = q->inVerify;
    while (q->inVerify == before && !q->done) {
        pthread_cond_wait(&q->cvVerifyDone, &q->mu);
    }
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
            if (velaRingReleaseSlot(va->ring, slotIdx, 0) != 0) {
                atomic_fetch_add_explicit(va->failCnt, 1, memory_order_relaxed);
            }
        } else {
            atomic_fetch_add_explicit(va->failCnt, 1, memory_order_relaxed);
        }
        atomic_fetch_add_explicit(va->doneSlots, 1, memory_order_release);
        sqMarkDone(va->q);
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

static int checkDioAlign(const char *path, uint32_t *outMemAlign, uint32_t *outOffAlign) {
    struct statx stx;
    memset(&stx, 0, sizeof(stx));
    if (statx(AT_FDCWD, path, 0, STATX_DIOALIGN, &stx) != 0) return -1;
    if ((stx.stx_mask & STATX_DIOALIGN) == 0 || stx.stx_dio_mem_align == 0 ||
        stx.stx_dio_offset_align == 0) {
        return -1;
    }
    if ((VELA_PAGE_BYTES % stx.stx_dio_mem_align) != 0 ||
        (VELA_PAGE_BYTES % stx.stx_dio_offset_align) != 0) {
        return -1;
    }
    if (outMemAlign) *outMemAlign = stx.stx_dio_mem_align;
    if (outOffAlign) *outOffAlign = stx.stx_dio_offset_align;
    return 0;
}

static int runScanOnce(VelaRing *ring, int shardFd, const VelaMeta *meta,
                       int nWorkers, bool verify, bool doDmaSync, bool autoReclaim,
                       double *outMiBS, uint64_t *outQuarantined) {
    uint64_t nPages = meta->hdr.nPages;
    uint64_t totalSlots = (nPages + ring->pagesPerSlot - 1ULL) / ring->pagesPerSlot;
    uint32_t maxInflight = (ring->nSlots < 32u) ? ring->nSlots : 32u;

    SlotQueue q;
    bool qInit = false;
    pthread_t th[P1_MAX_WORKERS];
    atomic_int failCnt;
    atomic_uint_fast64_t doneSlots;
    atomic_init(&failCnt, 0);
    atomic_init(&doneSlots, 0);

    VerifyWorkerArg wa = {
        .ring = ring, .meta = meta, .q = &q,
        .failCnt = &failCnt, .doneSlots = &doneSlots,
        .doDmaSync = doDmaSync
    };

    int started = 0;
    if (verify && nWorkers > 0) {
        if (sqInit(&q, ring->nSlots) != 0) return -1;
        qInit = true;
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

    uint64_t qBefore = __atomic_load_n(&ring->quarantineCnt, __ATOMIC_RELAXED);
    uint64_t t0 = nowMonoNs();

    uint64_t nextPage = 0;
    uint32_t submittedInflight = 0;
    uint32_t pendingSubmit = 0;
    int ioErr = 0;

    while (nextPage < nPages || submittedInflight > 0 || pendingSubmit > 0) {
        while (nextPage < nPages && (submittedInflight + pendingSubmit) < maxInflight) {
            uint32_t slotIdx = 0;
            int ar = velaRingAcquireSlot(ring, &slotIdx);
            if (ar == -EAGAIN) break;
            if (ar != 0) { ioErr = 1; break; }

            uint64_t rem = nPages - nextPage;
            uint32_t cnt = (rem > ring->pagesPerSlot) ? ring->pagesPerSlot : (uint32_t)rem;
            int pr = velaRingPrepRead(ring, slotIdx, shardFd, nextPage, cnt);
            if (pr == -EAGAIN && pendingSubmit > 0) {
                uint32_t sub = 0;
                int sRc = velaRingSubmitAll(ring, pendingSubmit, &sub);
                submittedInflight += sub;
                pendingSubmit -= sub;
                if (sRc != 0) {
                    __atomic_store_n(&ring->meta[slotIdx].state, (uint32_t)slotQuarantined, __ATOMIC_RELEASE);
                    ioErr = 1;
                    break;
                }
                pr = velaRingPrepRead(ring, slotIdx, shardFd, nextPage, cnt);
            }
            if (pr != 0) {
                __atomic_store_n(&ring->meta[slotIdx].state, (uint32_t)slotQuarantined, __ATOMIC_RELEASE);
                ioErr = 1;
                break;
            }
            nextPage += cnt;
            pendingSubmit++;
        }

        if (pendingSubmit > 0 && !ioErr) {
            uint32_t sub = 0;
            int sRc = velaRingSubmitAll(ring, pendingSubmit, &sub);
            submittedInflight += sub;
            pendingSubmit -= sub;
            if (sRc != 0) {
                ioErr = 1;
                break;
            }
        }

        if (submittedInflight > 0) {
            uint32_t slotIdx = 0;
            int ok = 0;
            if (velaRingReapOne(ring, &slotIdx, &ok) != 0) { ioErr = 1; break; }
            submittedInflight--;
            if (!ok) {
                atomic_fetch_add_explicit(&failCnt, 1, memory_order_relaxed);
                atomic_fetch_add_explicit(&doneSlots, 1, memory_order_release);
            } else if (!verify) {
                if (velaRingReleaseUnverified(ring, slotIdx) != 0) { ioErr = 1; break; }
                atomic_fetch_add_explicit(&doneSlots, 1, memory_order_release);
            } else if (nWorkers == 0) {
                if (velaRingVerifySlot(ring, slotIdx, &meta->tree, meta->hdr.rootHash, doDmaSync) == 0) {
                    if (velaRingReleaseSlot(ring, slotIdx, 0) != 0) { ioErr = 1; break; }
                } else {
                    atomic_fetch_add_explicit(&failCnt, 1, memory_order_relaxed);
                }
                atomic_fetch_add_explicit(&doneSlots, 1, memory_order_release);
            } else {
                if (!sqPush(&q, slotIdx)) { ioErr = 1; break; }
            }
        } else if (nextPage < nPages) {
            /* Wait for verifier progress; if 0 inVerify, re-check once in case last verifier just freed a slot. */
            if (!qInit) { ioErr = 1; break; }
            if (!sqWaitAnyProgress(&q)) {
                uint32_t probeSlot = 0;
                if (velaRingAcquireSlot(ring, &probeSlot) == 0) {
                    __atomic_store_n(&ring->meta[probeSlot].state, (uint32_t)slotFree, __ATOMIC_RELEASE);
                } else {
                    ioErr = 1;
                    break;
                }
            }
        }
        if (ioErr) break;
    }

    /* Drain ONLY actually submitted CQEs (never wait on unsubmitted SQEs). */
    while (submittedInflight > 0) {
        uint32_t s = 0;
        int ok = 0;
        if (velaRingReapOne(ring, &s, &ok) != 0) break;
        if (ok) (void)velaRingReleaseUnverified(ring, s);
        submittedInflight--;
    }

    if (qInit) {
        sqClose(&q);
        for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
        sqDestroy(&q);
    }

    uint64_t t1 = nowMonoNs();
    if (outQuarantined) {
        *outQuarantined = __atomic_load_n(&ring->quarantineCnt, __ATOMIC_RELAXED) - qBefore;
    }

    if (autoReclaim) {
        for (uint32_t i = 0; i < ring->nSlots; i++) {
            uint32_t st = __atomic_load_n(&ring->meta[i].state, __ATOMIC_ACQUIRE);
            if (st == (uint32_t)slotQuarantined) {
                velaRingReclaimQuarantined(ring, i);
            } else if (ioErr && st != (uint32_t)slotFree) {
                ring->meta[i].gen++;
                ring->meta[i].verified = 0;
                __atomic_store_n(&ring->meta[i].state, (uint32_t)slotFree, __ATOMIC_RELEASE);
            }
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
            !merkleVerifyProof(leaf, p, a->meta->hdr.nPages, &proof, a->meta->hdr.rootHash)) {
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

/* Verify that a quarantined slot covers targetPage and rejects GPU admission, then reclaim all. */
static int verifyQuarantinedTarget(VelaRing *ring, uint64_t targetPage, int *outGpuRefused) {
    int hitTarget = 0;
    for (uint32_t i = 0; i < ring->nSlots; i++) {
        if (__atomic_load_n(&ring->meta[i].state, __ATOMIC_ACQUIRE) == (uint32_t)slotQuarantined) {
            uint64_t p0 = ring->meta[i].pageIdx;
            uint64_t p1 = p0 + (uint64_t)ring->meta[i].pageCnt;
            if (targetPage >= p0 && targetPage < p1) hitTarget = 1;
            if (velaRingMarkGpuInflight(ring, i, 1) != 0 && outGpuRefused) {
                (*outGpuRefused)++;
            }
            velaRingReclaimQuarantined(ring, i);
        }
    }
    return hitTarget;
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

    /* 1. Pack 1M INT4, 1M INT8, and 4 MiB Tamper fixture (authenticated with pinned roots) */
    VelaPackStats pkInt4 = {0}, pkInt8 = {0}, pkTamper = {0};
    if (velaPackGenerate(P1_INT4_PRE,   VELA_FMT_INT4, P1_INT4_VECS,   101, &pkInt4)   != 0 ||
        velaPackGenerate(P1_INT8_PRE,   VELA_FMT_INT8, P1_INT8_VECS,   202, &pkInt8)   != 0 ||
        velaPackGenerate(P1_TAMPER_PRE, VELA_FMT_INT8, P1_TAMPER_VECS, 303, &pkTamper) != 0) {
        fprintf(stderr, "[FAIL] velaPackGenerate failed\n");
        goto cleanup;
    }
    if (velaMetaLoad(mInt4, pkInt4.anchorHash, &metaInt4) != 0 ||
        velaMetaLoad(mInt8, pkInt8.anchorHash, &metaInt8) != 0 ||
        velaMetaLoad(mTamper, pkTamper.anchorHash, &metaTamper) != 0) {
        fprintf(stderr, "[FAIL] velaMetaLoad with pinned roots failed\n");
        goto cleanup;
    }

    uint32_t dioMemAlign = 0, dioOffAlign = 0;
    if (checkDioAlign(sInt4, NULL, NULL) != 0 ||
        checkDioAlign(sInt8, &dioMemAlign, &dioOffAlign) != 0) {
        fprintf(stderr, "[FAIL] STATX_DIOALIGN check failed on %s / %s\n", sInt4, sInt8);
        goto cleanup;
    }

    fdInt4 = open(sInt4, O_RDONLY | O_DIRECT | O_CLOEXEC);
    fdInt8 = open(sInt8, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fdInt4 < 0 || fdInt8 < 0 ||
        velaShardCheckFdSize(fdInt4, &metaInt4) != 0 ||
        velaShardCheckFdSize(fdInt8, &metaInt8) != 0) {
        fprintf(stderr, "[FAIL] O_DIRECT open or FD size check failed\n");
        goto cleanup;
    }

    /* 2. Init 128 MiB zero-copy VelaRing */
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
    printf("[PASS] velaRingInit: %u x %zu MiB udmabuf slabs (%u slots x %u KiB, memType=%u flags=0x%x, dioAlign=%u/%u)\n",
           ring.nSlabs, ring.slabBytes / (1024 * 1024), ring.nSlots, ring.slotBytes / 1024,
           ring.slabs[0].memTypeIdx, ring.slabs[0].memFlags, dioMemAlign, dioOffAlign);

    /* 3. Pure in-RAM SHA-NI RFC 9162 benchmark (N=5 rotated trials on 1M INT4 = 61.04 MiB) */
    ramCopy = malloc((size_t)pkInt4.shardBytes);
    if (!ramCopy) goto cleanup;
    int rfd = open(sInt4, O_RDONLY | O_CLOEXEC);
    if (rfd < 0) goto cleanup;
    size_t got = 0;
    while (got < (size_t)pkInt4.shardBytes) {
        ssize_t r = read(rfd, ramCopy + got, (size_t)pkInt4.shardBytes - got);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) { close(rfd); goto cleanup; }
        got += (size_t)r;
    }
    close(rfd);

    double sha1Arr[P1_SHA_TRIALS], sha2Arr[P1_SHA_TRIALS], sha4Arr[P1_SHA_TRIALS];
    for (int t = 0; t < P1_SHA_TRIALS; t++) {
        for (int k = 0; k < 3; k++) {
            int cfg = (t + k) % 3;
            if (cfg == 0 && benchPureShaNi(ramCopy, &metaInt4, 1, &sha1Arr[t]) != 0) goto cleanup;
            if (cfg == 1 && benchPureShaNi(ramCopy, &metaInt4, 2, &sha2Arr[t]) != 0) goto cleanup;
            if (cfg == 2 && benchPureShaNi(ramCopy, &metaInt4, 4, &sha4Arr[t]) != 0) goto cleanup;
        }
    }
    free(ramCopy); ramCopy = NULL;

    StatSummary stSha1, stSha2, stSha4;
    if (calcStats(sha1Arr, P1_SHA_TRIALS, &stSha1) != 0 ||
        calcStats(sha2Arr, P1_SHA_TRIALS, &stSha2) != 0 ||
        calcStats(sha4Arr, P1_SHA_TRIALS, &stSha4) != 0) goto cleanup;
    printf("[NOTE] Pure in-RAM SHA-NI RFC 9162 (N=%d rotated med): 1T=%.1f | 2T=%.1f | 4T=%.1f MiB/s\n",
           P1_SHA_TRIALS, stSha1.median, stSha2.median, stSha4.median);

    /* Evict pack/RAM-copy page cache & assert 0 cached pages BEFORE Trial 0 */
    if (posix_fadvise(fdInt4, 0, 0, POSIX_FADV_DONTNEED) != 0 ||
        posix_fadvise(fdInt8, 0, 0, POSIX_FADV_DONTNEED) != 0) {
        fprintf(stderr, "[FAIL] posix_fadvise DONTNEED failed\n");
        goto cleanup;
    }
    uint64_t cachedPreInt4 = 999999, cachedPreInt8 = 999999;
    if (countCachedPages(fdInt4, metaInt4.hdr.nPages, &cachedPreInt4) != 0 ||
        countCachedPages(fdInt8, metaInt8.hdr.nPages, &cachedPreInt8) != 0) goto cleanup;

    /* 4. Warmup (1 full discarded pass across all 5 modes) + cyclic-rotated (t+k)%5 O_DIRECT trials (N=10) */
    double dummy = 0.0;
    uint64_t q = 0;
    if (runScanOnce(&ring, fdInt8, &metaInt8, 0, false, false, true, &dummy, &q) != 0 ||
        runScanOnce(&ring, fdInt8, &metaInt8, 1, true,  true,  true, &dummy, &q) != 0 ||
        runScanOnce(&ring, fdInt8, &metaInt8, 2, true,  true,  true, &dummy, &q) != 0 ||
        runScanOnce(&ring, fdInt8, &metaInt8, 4, true,  true,  true, &dummy, &q) != 0 ||
        runScanOnce(&ring, fdInt4, &metaInt4, 2, true,  true,  true, &dummy, &q) != 0) {
        goto cleanup;
    }

    double rawArr[P1_TRIALS], v1Arr[P1_TRIALS], v2Arr[P1_TRIALS], v4Arr[P1_TRIALS], vInt4Arr[P1_TRIALS];
    double taxArr[P1_TRIALS];
    for (int t = 0; t < P1_TRIALS; t++) {
        for (int k = 0; k < 5; k++) {
            int mode = (t + k) % 5;
            if (mode == 0 && (runScanOnce(&ring, fdInt8, &metaInt8, 0, false, false, true, &rawArr[t],   &q) != 0 || q != 0)) goto cleanup;
            if (mode == 1 && (runScanOnce(&ring, fdInt8, &metaInt8, 1, true,  true,  true, &v1Arr[t],    &q) != 0 || q != 0)) goto cleanup;
            if (mode == 2 && (runScanOnce(&ring, fdInt8, &metaInt8, 2, true,  true,  true, &v2Arr[t],    &q) != 0 || q != 0)) goto cleanup;
            if (mode == 3 && (runScanOnce(&ring, fdInt8, &metaInt8, 4, true,  true,  true, &v4Arr[t],    &q) != 0 || q != 0)) goto cleanup;
            if (mode == 4 && (runScanOnce(&ring, fdInt4, &metaInt4, 2, true,  true,  true, &vInt4Arr[t], &q) != 0 || q != 0)) goto cleanup;
        }
        taxArr[t] = (1.0 - (v4Arr[t] / rawArr[t])) * 100.0;
    }

    uint64_t cachedPostInt4 = 999999, cachedPostInt8 = 999999;
    if (countCachedPages(fdInt4, metaInt4.hdr.nPages, &cachedPostInt4) != 0 ||
        countCachedPages(fdInt8, metaInt8.hdr.nPages, &cachedPostInt8) != 0) goto cleanup;

    StatSummary stRaw, stV1, stV2, stV4, stVInt4, stTax;
    if (studentCi95(rawArr,   P1_TRIALS, &stRaw,   P1_TCRIT_9) != 0 ||
        studentCi95(v1Arr,    P1_TRIALS, &stV1,    P1_TCRIT_9) != 0 ||
        studentCi95(v2Arr,    P1_TRIALS, &stV2,    P1_TCRIT_9) != 0 ||
        studentCi95(v4Arr,    P1_TRIALS, &stV4,    P1_TCRIT_9) != 0 ||
        studentCi95(vInt4Arr, P1_TRIALS, &stVInt4, P1_TCRIT_9) != 0 ||
        studentCi95(taxArr,   P1_TRIALS, &stTax,   P1_TCRIT_9) != 0) goto cleanup;

    /* 5. Adversarial Tamper & Quarantine Proof: clean pre-check + 5 shard attacks + clean post-restore checks + 3 meta attacks */
    int cleanControlsOk = 0;
    int tamperCaught = 0;
    int gpuRefusedOnRealQuarantine = 0;

    fdTamper = open(sTamper, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fdTamper < 0) goto cleanup;
    if (runScanOnce(&ring, fdTamper, &metaTamper, 2, true, true, true, &dummy, &q) == 0 && q == 0) {
        cleanControlsOk++;
    }
    close(fdTamper); fdTamper = -1;

    const off_t flipOffs[3] = { 0, (off_t)(512 * VELA_PAGE_BYTES + 4095), (off_t)(1023 * VELA_PAGE_BYTES + 2048) };
    const uint8_t flipMasks[3] = { 0x01u, 0x80u, 0x04u };
    const uint64_t targetPages[5] = { 0, 512, 1023, 10, 200 };

    for (int a = 0; a < 5; a++) {
        if (a < 3) {
            if (flipBitInFile(sTamper, flipOffs[a], flipMasks[a]) != 0) goto cleanup;
        } else if (a == 3) {
            if (swapPagesInFile(sTamper, 10, 11) != 0) goto cleanup;   /* intra-slot swap */
        } else {
            if (swapPagesInFile(sTamper, 10, 200) != 0) goto cleanup;  /* cross-slot swap */
        }

        fdTamper = open(sTamper, O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fdTamper < 0) goto cleanup;
        uint64_t qCnt = 0;
        int sr = runScanOnce(&ring, fdTamper, &metaTamper, 2, true, true, false, &dummy, &qCnt);
        close(fdTamper); fdTamper = -1;

        int hit = verifyQuarantinedTarget(&ring, targetPages[a], &gpuRefusedOnRealQuarantine);

        /* Restore fixture & run clean post-restore control scan */
        if (a < 3) {
            if (flipBitInFile(sTamper, flipOffs[a], flipMasks[a]) != 0) goto cleanup;
        } else if (a == 3) {
            if (swapPagesInFile(sTamper, 10, 11) != 0) goto cleanup;
        } else {
            if (swapPagesInFile(sTamper, 10, 200) != 0) goto cleanup;
        }

        fdTamper = open(sTamper, O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fdTamper < 0) goto cleanup;
        uint64_t qClean = 99;
        int cr = runScanOnce(&ring, fdTamper, &metaTamper, 2, true, true, true, &dummy, &qClean);
        close(fdTamper); fdTamper = -1;
        if (cr == 0 && qClean == 0) cleanControlsOk++;

        if (sr == 1 && qCnt >= 1 && hit) tamperCaught++;
    }

    /* 3 Metadata attacks: (1) wrong pinned root, (2) non-zero reserved byte, (3) flipped leaf byte */
    int metaTamperCaught = 0;
    {
        uint8_t badRoot[VELA_HASH_BYTES];
        memcpy(badRoot, pkTamper.anchorHash, VELA_HASH_BYTES);
        badRoot[0] ^= 0xFFu;
        VelaMeta bm = {0};
        if (velaMetaLoad(mTamper, badRoot, &bm) != 0) metaTamperCaught++;
        else velaMetaDestroy(&bm);
    }
    if (flipBitInFile(mTamper, 148, 0x01u) == 0) { /* reserved[4] inside bytes [80..95] */
        VelaMeta bm = {0};
        if (velaMetaLoad(mTamper, pkTamper.anchorHash, &bm) != 0) metaTamperCaught++;
        else velaMetaDestroy(&bm);
        (void)flipBitInFile(mTamper, 148, 0x01u);
    }
    if (flipBitInFile(mTamper, (off_t)(sizeof(VelaMetaHdr) + 64), 0x01u) == 0) {
        VelaMeta bm = {0};
        if (velaMetaLoad(mTamper, pkTamper.anchorHash, &bm) != 0) metaTamperCaught++;
        else velaMetaDestroy(&bm);
        (void)flipBitInFile(mTamper, (off_t)(sizeof(VelaMetaHdr) + 64), 0x01u);
    }

    /* Pre-specified pass criterion: 95% Student-t CI lower bound of 4T verified scan >= 1450 MiB/s */
    int passAll = (cachedPreInt4 == 0 && cachedPreInt8 == 0 &&
                   cachedPostInt4 == 0 && cachedPostInt8 == 0 &&
                   cleanControlsOk == 6 && tamperCaught == 5 &&
                   gpuRefusedOnRealQuarantine >= 5 && metaTamperCaught == 3 &&
                   stV4.ciLo >= 1450.0);

    printf("\n=== Phase 1 Storage + SHA-NI RFC 9162 Verified Scan (N=%d rotated trials, 95%% Student-t CI) ===\n", P1_TRIALS);
    printf("Raw io_uring O_DIRECT (122.07 MiB INT8) : %.1f med / %.1f mean MiB/s (CI [%.1f, %.1f])\n",
           stRaw.median, stRaw.mean, stRaw.ciLo, stRaw.ciHi);
    printf("Verified 1T SHA-NI    (122.07 MiB INT8) : %.1f med / %.1f mean MiB/s (CI [%.1f, %.1f])\n",
           stV1.median, stV1.mean, stV1.ciLo, stV1.ciHi);
    printf("Verified 2T SHA-NI    (122.07 MiB INT8) : %.1f med / %.1f mean MiB/s (CI [%.1f, %.1f])\n",
           stV2.median, stV2.mean, stV2.ciLo, stV2.ciHi);
    printf("Verified 4T SHA-NI    (122.07 MiB INT8) : %.1f med / %.1f mean MiB/s (CI [%.1f, %.1f])\n",
           stV4.median, stV4.mean, stV4.ciLo, stV4.ciHi);
    printf("Verified 2T SHA-NI    ( 61.04 MiB INT4) : %.1f med / %.1f mean MiB/s (CI [%.1f, %.1f])\n",
           stVInt4.median, stVInt4.mean, stVInt4.ciLo, stVInt4.ciHi);
    printf("Paired 4T auth tax vs raw            : %+.2f%% mean (95%% CI [%+.2f%%, %+.2f%%])\n",
           stTax.mean, stTax.ciLo, stTax.ciHi);
    printf("Page-cache bypass (mincore pre/post) : INT4=%llu/%llu, INT8=%llu/%llu cached\n",
           (unsigned long long)cachedPreInt4, (unsigned long long)cachedPostInt4,
           (unsigned long long)cachedPreInt8, (unsigned long long)cachedPostInt8);
    printf("Tamper & quarantine proof            : cleanCtrl=%d/6, shard=%d/5, meta=%d/3, realGpuRefuse=%d\n",
           cleanControlsOk, tamperCaught, metaTamperCaught, gpuRefusedOnRealQuarantine);
    printf("\n[%s] Phase 1: %s\n", passAll ? "PASS" : "FAIL",
           passAll ? "velaRing + SHA-NI RFC 9162 verified 4T CI lower bound >= 1450 MiB/s with 100% tamper detection"
                   : "Phase 1 target not met");

    FILE *jf = fopen("results/phase1Storage.json", "w");
    if (!jf) { perror("[FAIL] fopen results/phase1Storage.json"); goto cleanup; }
    int wr = fprintf(jf,
        "{\n"
        "  \"phase\": \"1\",\n"
        "  \"kernel\": \"%s\",\n"
        "  \"gov\": \"%s\",\n"
        "  \"dpm\": \"%s\",\n"
        "  \"design\": \"rotated_5x10_1warmup\",\n"
        "  \"trials\": %d,\n"
        "  \"tCrit95\": %.6f,\n"
        "  \"slotKiB\": %u,\n"
        "  \"arenaMiB\": %zu,\n"
        "  \"dioMemAlign\": %u, \"dioOffAlign\": %u,\n"
        "  \"int4Vecs\": %llu, \"int4Pages\": %llu, \"int4PackMiBS\": %.2f,\n"
        "  \"int8Vecs\": %llu, \"int8Pages\": %llu, \"int8PackMiBS\": %.2f,\n"
        "  \"pureShaNiTrials\": %d, \"pureShaNi1TMedMiBS\": %.2f, \"pureShaNi2TMedMiBS\": %.2f, \"pureShaNi4TMedMiBS\": %.2f,\n"
        "  \"rawIoUringMedMiBS\": %.2f, \"rawIoUringMeanMiBS\": %.2f, \"rawCiLo\": %.2f, \"rawCiHi\": %.2f,\n"
        "  \"ver1TMedMiBS\": %.2f, \"ver1TMeanMiBS\": %.2f, \"ver1TCiLo\": %.2f, \"ver1TCiHi\": %.2f,\n"
        "  \"ver2TMedMiBS\": %.2f, \"ver2TMeanMiBS\": %.2f, \"ver2TCiLo\": %.2f, \"ver2TCiHi\": %.2f,\n"
        "  \"ver4TMedMiBS\": %.2f, \"ver4TMeanMiBS\": %.2f, \"ver4TCiLo\": %.2f, \"ver4TCiHi\": %.2f,\n"
        "  \"verInt4_2TMedMiBS\": %.2f, \"verInt4_2TMeanMiBS\": %.2f, \"verInt4_2TCiLo\": %.2f, \"verInt4_2TCiHi\": %.2f,\n"
        "  \"pairedAuthTaxMeanPct\": %.2f, \"pairedAuthTaxCiLo\": %.2f, \"pairedAuthTaxCiHi\": %.2f,\n"
        "  \"cachedPreInt4\": %llu, \"cachedPostInt4\": %llu, \"cachedPreInt8\": %llu, \"cachedPostInt8\": %llu,\n"
        "  \"cleanControlsPassed\": %d, \"cleanControlsTotal\": 6,\n"
        "  \"tamperShardCaught\": %d, \"tamperShardTotal\": 5,\n"
        "  \"tamperMetaCaught\": %d, \"tamperMetaTotal\": 3,\n"
        "  \"realGpuRefuseCount\": %d,\n"
        "  \"verdict\": \"%s\"\n"
        "}\n",
        uts.release, gov, dpm, P1_TRIALS, P1_TCRIT_9,
        ring.slotBytes / 1024, (ring.nSlabs * ring.slabBytes) / (1024 * 1024),
        dioMemAlign, dioOffAlign,
        (unsigned long long)pkInt4.nVecs, (unsigned long long)pkInt4.nPages, pkInt4.packMiBS,
        (unsigned long long)pkInt8.nVecs, (unsigned long long)pkInt8.nPages, pkInt8.packMiBS,
        P1_SHA_TRIALS, stSha1.median, stSha2.median, stSha4.median,
        stRaw.median, stRaw.mean, stRaw.ciLo, stRaw.ciHi,
        stV1.median, stV1.mean, stV1.ciLo, stV1.ciHi,
        stV2.median, stV2.mean, stV2.ciLo, stV2.ciHi,
        stV4.median, stV4.mean, stV4.ciLo, stV4.ciHi,
        stVInt4.median, stVInt4.mean, stVInt4.ciLo, stVInt4.ciHi,
        stTax.mean, stTax.ciLo, stTax.ciHi,
        (unsigned long long)cachedPreInt4, (unsigned long long)cachedPostInt4,
        (unsigned long long)cachedPreInt8, (unsigned long long)cachedPostInt8,
        cleanControlsOk, tamperCaught, metaTamperCaught, gpuRefusedOnRealQuarantine,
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
