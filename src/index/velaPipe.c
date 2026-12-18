#define _GNU_SOURCE
#include "velaPipe.h"
#include "gateStats.h"
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static uint32_t curTid(void) { return (uint32_t)syscall(SYS_gettid); }

typedef struct {
    uint32_t       *buf;
    uint32_t        cap;
    uint32_t        head;
    uint32_t        tail;
    uint32_t        cnt;
    bool            done;
    pthread_mutex_t mu;
    pthread_cond_t  cvNotEmpty;
    pthread_cond_t  cvNotFull;
} PipeQueue;

static int initMonoCond(pthread_cond_t *cv) {
    pthread_condattr_t attr;
    if (pthread_condattr_init(&attr) != 0) return -1;
    int rc = pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
    if (rc == 0) rc = pthread_cond_init(cv, &attr);
    pthread_condattr_destroy(&attr);
    return (rc == 0) ? 0 : -1;
}

static int pqInit(PipeQueue *q, uint32_t cap) {
    memset(q, 0, sizeof(*q));
    q->buf = malloc((size_t)cap * sizeof(uint32_t));
    if (!q->buf) return -1;
    q->cap = cap;
    if (pthread_mutex_init(&q->mu, NULL) != 0) { free(q->buf); return -1; }
    if (initMonoCond(&q->cvNotEmpty) != 0) { pthread_mutex_destroy(&q->mu); free(q->buf); return -1; }
    if (initMonoCond(&q->cvNotFull) != 0) {
        pthread_cond_destroy(&q->cvNotEmpty); pthread_mutex_destroy(&q->mu); free(q->buf); return -1;
    }
    return 0;
}

static void pqDestroy(PipeQueue *q) {
    pthread_cond_destroy(&q->cvNotFull);
    pthread_cond_destroy(&q->cvNotEmpty);
    pthread_mutex_destroy(&q->mu);
    free(q->buf);
    q->buf = NULL;
}

static void pqClose(PipeQueue *q) {
    pthread_mutex_lock(&q->mu);
    q->done = true;
    pthread_cond_broadcast(&q->cvNotEmpty);
    pthread_cond_broadcast(&q->cvNotFull);
    pthread_mutex_unlock(&q->mu);
}

static bool pqPush(PipeQueue *q, uint32_t v) {
    pthread_mutex_lock(&q->mu);
    while (q->cnt == q->cap && !q->done) pthread_cond_wait(&q->cvNotFull, &q->mu);
    if (q->done) { pthread_mutex_unlock(&q->mu); return false; }
    q->buf[q->tail] = v;
    q->tail = (q->tail + 1u) % q->cap;
    q->cnt++;
    pthread_cond_signal(&q->cvNotEmpty);
    pthread_mutex_unlock(&q->mu);
    return true;
}

static bool pqPop(PipeQueue *q, uint32_t *out) {
    pthread_mutex_lock(&q->mu);
    while (q->cnt == 0 && !q->done) pthread_cond_wait(&q->cvNotEmpty, &q->mu);
    if (q->cnt == 0 && q->done) { pthread_mutex_unlock(&q->mu); return false; }
    *out = q->buf[q->head];
    q->head = (q->head + 1u) % q->cap;
    q->cnt--;
    pthread_cond_signal(&q->cvNotFull);
    pthread_mutex_unlock(&q->mu);
    return true;
}

typedef struct {
    VelaRing       *ring;
    int             shardFd;
    uint64_t        nPages;
    PipeQueue      *dstQ;
    atomic_int     *abortFlag;
    pthread_mutex_t *slotAvailMu;
    pthread_cond_t  *slotAvailCv;
    const VelaPipeHooks *hooks;
} IoProdArg;

static void *ioProducerFn(void *arg) {
    IoProdArg *a = (IoProdArg *)arg;
    uint32_t tid = curTid();
    if (a->hooks && a->hooks->onThreadEnter) a->hooks->onThreadEnter(tid, 1, a->hooks->ctx);

    VelaRing *r = a->ring;
    uint32_t maxInflight = (r->nSlots < 48u) ? r->nSlots : 48u;
    uint32_t preppedSlots[48];
    uint64_t nextPage = 0;
    uint32_t submittedInflight = 0;
    uint32_t pendingSubmit = 0;

    while (!atomic_load_explicit(a->abortFlag, memory_order_acquire) &&
           (nextPage < a->nPages || submittedInflight > 0 || pendingSubmit > 0)) {
        while (!atomic_load_explicit(a->abortFlag, memory_order_acquire) &&
               nextPage < a->nPages && (submittedInflight + pendingSubmit) < maxInflight) {
            uint32_t slotIdx = 0;
            int ar = velaRingAcquireSlot(r, &slotIdx);
            if (ar == -EAGAIN) break;
            if (ar != 0) { atomic_store_explicit(a->abortFlag, 1, memory_order_release); break; }

            uint64_t rem = a->nPages - nextPage;
            uint32_t cnt = (rem > r->pagesPerSlot) ? r->pagesPerSlot : (uint32_t)rem;
            int pr = velaRingPrepRead(r, slotIdx, a->shardFd, nextPage, cnt);
            if (pr == -EAGAIN && pendingSubmit > 0) {
                uint32_t sub = 0;
                int sRc = velaRingSubmitAll(r, pendingSubmit, &sub);
                submittedInflight += sub;
                for (uint32_t k = sub; k < pendingSubmit; k++) velaRingQuarantineSlot(r, preppedSlots[k]);
                pendingSubmit = 0;
                if (sRc != 0) {
                    velaRingQuarantineSlot(r, slotIdx);
                    atomic_store_explicit(a->abortFlag, 1, memory_order_release);
                    break;
                }
                pr = velaRingPrepRead(r, slotIdx, a->shardFd, nextPage, cnt);
            }
            if (pr != 0) {
                velaRingQuarantineSlot(r, slotIdx);
                atomic_store_explicit(a->abortFlag, 1, memory_order_release);
                break;
            }
            preppedSlots[pendingSubmit++] = slotIdx;
            nextPage += cnt;
        }

        if (pendingSubmit > 0 && !atomic_load_explicit(a->abortFlag, memory_order_acquire)) {
            uint32_t sub = 0;
            int sRc = velaRingSubmitAll(r, pendingSubmit, &sub);
            submittedInflight += sub;
            for (uint32_t k = sub; k < pendingSubmit; k++) velaRingQuarantineSlot(r, preppedSlots[k]);
            pendingSubmit = 0;
            if (sRc != 0) { atomic_store_explicit(a->abortFlag, 1, memory_order_release); break; }
        }

        if (submittedInflight > 0) {
            uint32_t slots[32];
            int oks[32];
            uint32_t reaped = 0;
            uint32_t want = (submittedInflight < 32u) ? submittedInflight : 32u;
            int rrc = velaRingReapBatch(r, slots, oks, want, &reaped);
            if (rrc != 0 && rrc != -EPROTO) {
                atomic_store_explicit(a->abortFlag, 1, memory_order_release);
                break;
            }
            submittedInflight = (reaped >= submittedInflight) ? 0u : (submittedInflight - reaped);
            for (uint32_t i = 0; i < reaped; i++) {
                if (oks[i] <= 0) {
                    atomic_store_explicit(a->abortFlag, 1, memory_order_release);
                } else if (atomic_load_explicit(a->abortFlag, memory_order_acquire) || !pqPush(a->dstQ, slots[i])) {
                    (void)velaRingReleaseUnverified(r, slots[i]);
                    atomic_store_explicit(a->abortFlag, 1, memory_order_release);
                }
            }
            if (rrc == -EPROTO) {
                atomic_store_explicit(a->abortFlag, 1, memory_order_release);
                break;
            }
        } else if (nextPage < a->nPages && !atomic_load_explicit(a->abortFlag, memory_order_acquire)) {
            pthread_mutex_lock(a->slotAvailMu);
            struct timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            ts.tv_nsec += 2000000L;
            if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
            pthread_cond_timedwait(a->slotAvailCv, a->slotAvailMu, &ts);
            pthread_mutex_unlock(a->slotAvailMu);
        }
    }

    if (pendingSubmit > 0) {
        uint32_t sub = 0;
        (void)velaRingSubmitAll(r, pendingSubmit, &sub);
        submittedInflight += sub;
        for (uint32_t k = sub; k < pendingSubmit; k++) velaRingQuarantineSlot(r, preppedSlots[k]);
        pendingSubmit = 0;
    }
    while (submittedInflight > 0) {
        uint32_t s = 0;
        int ok = 0;
        int rrc = velaRingReapOne(r, &s, &ok);
        if (rrc != 0 && rrc != -EPROTO) break;
        if (rrc == 0 && ok) (void)velaRingReleaseUnverified(r, s);
        submittedInflight--;
    }

    pqClose(a->dstQ);
    if (a->hooks && a->hooks->onThreadExit) a->hooks->onThreadExit(tid, 1, a->hooks->ctx);
    return NULL;
}

typedef struct {
    VelaRing       *ring;
    const VelaMeta *meta;
    PipeQueue      *inQ;
    PipeQueue      *outQ;
    atomic_int     *abortFlag;
    atomic_int     *activeWorkers;
    const VelaPipeHooks *hooks;
} VerifyPipeArg;

static void *verifyPipeFn(void *arg) {
    VerifyPipeArg *a = (VerifyPipeArg *)arg;
    uint32_t tid = curTid();
    if (a->hooks && a->hooks->onThreadEnter) a->hooks->onThreadEnter(tid, 2, a->hooks->ctx);

    uint32_t slotIdx = 0;
    while (pqPop(a->inQ, &slotIdx)) {
        if (atomic_load_explicit(a->abortFlag, memory_order_acquire)) {
            (void)velaRingReleaseUnverified(a->ring, slotIdx);
            continue;
        }
        if (velaRingVerifySlot(a->ring, slotIdx, &a->meta->tree, a->meta->hdr.rootHash, true) != 0) {
            atomic_store_explicit(a->abortFlag, 1, memory_order_release);
            continue;
        }
        if (!pqPush(a->outQ, slotIdx)) {
            (void)velaRingReleaseSlot(a->ring, slotIdx, 0);
            atomic_store_explicit(a->abortFlag, 1, memory_order_release);
        }
    }
    if (atomic_fetch_sub_explicit(a->activeWorkers, 1, memory_order_acq_rel) == 1) pqClose(a->outQ);
    if (a->hooks && a->hooks->onThreadExit) a->hooks->onThreadExit(tid, 2, a->hooks->ctx);
    return NULL;
}

int velaPipeScanRerankEx(VelaVkEngine *vk, VelaRing *ring, int shardFd, const VelaMeta *meta,
                         const uint8_t *queries, uint32_t nQueries, uint32_t k,
                         int nVerifyWorkers, bool verify,
                         const VelaPipeHooks *hooksOpt,
                         VelaTopK *outTopKPerQ, VelaPipeStats *outStats) {
    if (!vk || !vk->initialized || !ring || !ring->initialized || shardFd < 0 || !meta ||
        !queries || !outTopKPerQ || nQueries == 0 || nQueries > VELA_VK_MAX_QUERIES ||
        k == 0 || k > VELA_MAX_TOPK) {
        return -1;
    }
    if (verify && (nVerifyWorkers < 1 || nVerifyWorkers > 4)) return -1;
    for (uint32_t q = 0; q < nQueries; q++) {
        if (outTopKPerQ[q].cap != k) return -1;
        velaTopKReset(&outTopKPerQ[q]);
    }

    if (vk->boundRingId != ring->ringId && velaVkBindRing(vk, ring) != 0) return -1;
    if (velaVkUploadQueries(vk, meta->hdr.fmt, meta->hdr.dim, queries, nQueries) != 0) return -1;

    PipeQueue verifyQ, gpuQ;
    if (pqInit(&gpuQ, ring->nSlots) != 0) return -1;
    if (verify && pqInit(&verifyQ, ring->nSlots) != 0) { pqDestroy(&gpuQ); return -1; }

    pthread_mutex_t availMu;
    pthread_cond_t  availCv;
    if (pthread_mutex_init(&availMu, NULL) != 0) {
        if (verify) pqDestroy(&verifyQ);
        pqDestroy(&gpuQ); return -1;
    }
    if (initMonoCond(&availCv) != 0) {
        pthread_mutex_destroy(&availMu);
        if (verify) pqDestroy(&verifyQ);
        pqDestroy(&gpuQ); return -1;
    }

    atomic_int abortFlag, activeWorkers;
    atomic_init(&abortFlag, 0);
    atomic_init(&activeWorkers, verify ? nVerifyWorkers : 0);

    uint64_t t0 = nowMonoNs();
    uint32_t gpuTid = curTid();
    if (hooksOpt && hooksOpt->onThreadEnter) hooksOpt->onThreadEnter(gpuTid, 0, hooksOpt->ctx);

    pthread_t verTh[4];
    int verStarted = 0;
    VerifyPipeArg vArg = {
        .ring = ring, .meta = meta, .inQ = &verifyQ, .outQ = &gpuQ,
        .abortFlag = &abortFlag, .activeWorkers = &activeWorkers, .hooks = hooksOpt
    };
    if (verify) {
        for (int i = 0; i < nVerifyWorkers; i++) {
            if (pthread_create(&verTh[i], NULL, verifyPipeFn, &vArg) != 0) {
                atomic_store_explicit(&abortFlag, 1, memory_order_release);
                pqClose(&verifyQ);
                for (int j = 0; j < verStarted; j++) pthread_join(verTh[j], NULL);
                pthread_cond_destroy(&availCv); pthread_mutex_destroy(&availMu);
                pqDestroy(&verifyQ); pqDestroy(&gpuQ);
                if (hooksOpt && hooksOpt->onThreadExit) hooksOpt->onThreadExit(gpuTid, 0, hooksOpt->ctx);
                return -1;
            }
            verStarted++;
        }
    }

    IoProdArg ioArg = {
        .ring = ring, .shardFd = shardFd, .nPages = meta->hdr.nPages,
        .dstQ = verify ? &verifyQ : &gpuQ,
        .abortFlag = &abortFlag, .slotAvailMu = &availMu, .slotAvailCv = &availCv, .hooks = hooksOpt
    };
    (void)velaRingRegisterFile(ring, shardFd);
    pthread_t ioTh;
    if (pthread_create(&ioTh, NULL, ioProducerFn, &ioArg) != 0) {
        velaRingUnregisterFile(ring);
        atomic_store_explicit(&abortFlag, 1, memory_order_release);
        if (verify) {
            pqClose(&verifyQ);
            for (int j = 0; j < verStarted; j++) pthread_join(verTh[j], NULL);
            pqDestroy(&verifyQ);
        }
        pthread_cond_destroy(&availCv); pthread_mutex_destroy(&availMu);
        pqDestroy(&gpuQ);
        if (hooksOpt && hooksOpt->onThreadExit) hooksOpt->onThreadExit(gpuTid, 0, hooksOpt->ctx);
        return -1;
    }

    uint32_t maxGpu = VELA_VK_MAX_INFLIGHT;
    if (ring->nSlots <= maxGpu) maxGpu = (ring->nSlots > 1u) ? (ring->nSlots - 1u) : 1u;

    uint32_t vpp = meta->hdr.vecsPerPage;
    uint32_t inFlightJobs[VELA_VK_MAX_INFLIGHT];
    uint32_t jHead = 0, jTail = 0, jCnt = 0;
    uint64_t pagesDone = 0;
    uint32_t slotIdx = 0;

    while (pqPop(&gpuQ, &slotIdx)) {
        if (atomic_load_explicit(&abortFlag, memory_order_acquire)) {
            if (verify) (void)velaRingReleaseSlot(ring, slotIdx, 0);
            else        (void)velaRingReleaseUnverified(ring, slotIdx);
            continue;
        }

        const SlotMeta *m = &ring->meta[slotIdx];
        uint64_t baseDocId = m->pageIdx * (uint64_t)vpp;
        uint32_t jobIdx = 0;
        if (velaVkSubmitSlot(vk, ring, meta->hdr.fmt, meta->hdr.dim, slotIdx,
                             baseDocId, m->pageCnt, verify, &jobIdx) != 0) {
            atomic_store_explicit(&abortFlag, 1, memory_order_release);
            if (verify) (void)velaRingReleaseSlot(ring, slotIdx, 0);
            else        (void)velaRingReleaseUnverified(ring, slotIdx);
            continue;
        }
        inFlightJobs[jTail] = jobIdx;
        jTail = (jTail + 1u) % VELA_VK_MAX_INFLIGHT;
        jCnt++;
        pagesDone += m->pageCnt;

        if (jCnt == maxGpu) {
            if (velaVkWaitAndMerge(vk, ring, inFlightJobs[jHead], meta->hdr.nVecs, outTopKPerQ) != 0) {
                atomic_store_explicit(&abortFlag, 1, memory_order_release);
            } else {
                jHead = (jHead + 1u) % VELA_VK_MAX_INFLIGHT;
                jCnt--;
                pthread_mutex_lock(&availMu);
                pthread_cond_signal(&availCv);
                pthread_mutex_unlock(&availMu);
            }
        }
    }

    while (jCnt > 0 && !atomic_load_explicit(&abortFlag, memory_order_acquire)) {
        if (velaVkWaitAndMerge(vk, ring, inFlightJobs[jHead], meta->hdr.nVecs, outTopKPerQ) != 0) {
            atomic_store_explicit(&abortFlag, 1, memory_order_release);
            break;
        }
        jHead = (jHead + 1u) % VELA_VK_MAX_INFLIGHT;
        jCnt--;
    }
    if (atomic_load_explicit(&abortFlag, memory_order_acquire)) velaVkDrainAbort(vk, ring);

    pthread_mutex_lock(&availMu);
    pthread_cond_broadcast(&availCv);
    pthread_mutex_unlock(&availMu);

    pthread_join(ioTh, NULL);
    for (int i = 0; i < verStarted; i++) pthread_join(verTh[i], NULL);

    velaRingUnregisterFile(ring);
    if (verify) pqDestroy(&verifyQ);
    pqDestroy(&gpuQ);
    pthread_cond_destroy(&availCv);
    pthread_mutex_destroy(&availMu);
    if (hooksOpt && hooksOpt->onThreadExit) hooksOpt->onThreadExit(gpuTid, 0, hooksOpt->ctx);

    uint64_t t1 = nowMonoNs();
    int failed = atomic_load_explicit(&abortFlag, memory_order_acquire) || (pagesDone != meta->hdr.nPages);
    if (failed) {
        for (uint32_t i = 0; i < ring->nSlots; i++) {
            if (__atomic_load_n(&ring->meta[i].state, __ATOMIC_ACQUIRE) == (uint32_t)slotQuarantined) {
                velaRingReclaimQuarantined(ring, i);
            }
        }
        return -1;
    }

    if (outStats) {
        double sec = (double)(t1 - t0) * 1e-9;
        double mib = (double)(meta->hdr.nPages * (uint64_t)VELA_PAGE_BYTES) / (1024.0 * 1024.0);
        double macs = (double)meta->hdr.nVecs * (double)meta->hdr.dim * (double)nQueries;
        outStats->pagesProcessed = pagesDone;
        outStats->vecsScored     = meta->hdr.nVecs * (uint64_t)nQueries;
        outStats->elapsedMs      = sec * 1e3;
        outStats->scanMiBS       = mib / (sec > 1e-9 ? sec : 1e-9);
        outStats->effectiveGmacS = (macs / 1e9) / (sec > 1e-9 ? sec : 1e-9);
    }
    return 0;
}

int velaPipeScanRerank(VelaVkEngine *vk, VelaRing *ring, int shardFd, const VelaMeta *meta,
                       const uint8_t *queries, uint32_t nQueries, uint32_t k,
                       int nVerifyWorkers, bool verify,
                       VelaTopK *outTopKPerQ, VelaPipeStats *outStats) {
    return velaPipeScanRerankEx(vk, ring, shardFd, meta, queries, nQueries, k,
                                nVerifyWorkers, verify, NULL, outTopKPerQ, outStats);
}

static int cmpU64(const void *a, const void *b) {
    uint64_t pa = *(const uint64_t *)a;
    uint64_t pb = *(const uint64_t *)b;
    return (pa > pb) - (pa < pb);
}

typedef struct {
    uint64_t startPage;
    uint32_t nPages;
} PageRun;

/* Coalesced batched candidate rerank:
   1) Deduplicates & sorts candidate pages into contiguous NVMe runs (up to ring->pagesPerSlot),
   2) Reads runs via io_uring READ_FIXED (O_DIRECT) with IOSQE_FIXED_FILE,
   3) Verifies every page via SHA-NI RFC 9162,
   4) Packs up to ring->pagesPerSlot verified pages into 1 contiguous ring slot for full-occupancy Vega 3 submit! */
int velaPipeCandRerankEx(VelaVkEngine *vk, VelaRing *ring, int shardFd, const VelaMeta *meta,
                         const VelaIndex *idxOpt, uint32_t nProbeOpt,
                         const uint64_t *candPages, uint32_t nCandPages,
                         const uint8_t *queryVec, uint32_t k,
                         const char *proofOutPathOpt, VelaTopK *outTopK) {
    if (!vk || !vk->initialized || !ring || !ring->initialized || shardFd < 0 || !meta ||
        !candPages || nCandPages == 0 || nCandPages > VELA_MAX_PROOF_PAGES ||
        !queryVec || !outTopK || k == 0 || k > VELA_MAX_TOPK || outTopK->cap != k) {
        return -1;
    }

    /* Deduplicate & sort up front (also guarantees canonical order for coalesced NVMe reads & .vprf). */
    uint64_t *sorted = malloc((size_t)nCandPages * sizeof(uint64_t));
    if (!sorted) return -1;
    memcpy(sorted, candPages, (size_t)nCandPages * sizeof(uint64_t));
    qsort(sorted, nCandPages, sizeof(uint64_t), cmpU64);
    for (uint32_t i = 0; i < nCandPages; i++) {
        if (sorted[i] >= meta->hdr.nPages || (i > 0 && sorted[i] == sorted[i - 1])) {
            free(sorted);
            return -1;
        }
    }

    if (vk->boundRingId != ring->ringId && velaVkBindRing(vk, ring) != 0) { free(sorted); return -1; }
    if (velaVkUploadQueries(vk, meta->hdr.fmt, meta->hdr.dim, queryVec, 1) != 0) { free(sorted); return -1; }

    velaTopKReset(outTopK);
    uint8_t (*savedPages)[VELA_PAGE_BYTES] = NULL;
    if (proofOutPathOpt) {
        savedPages = malloc((size_t)nCandPages * VELA_PAGE_BYTES);
        if (!savedPages) { free(sorted); return -1; }
    }

    /* Coalesce contiguous runs capped at ring->pagesPerSlot. */
    PageRun *runs = malloc((size_t)nCandPages * sizeof(PageRun));
    if (!runs) { free(savedPages); free(sorted); return -1; }
    uint32_t nRuns = 0;
    for (uint32_t i = 0; i < nCandPages; ) {
        uint64_t start = sorted[i];
        uint32_t len = 1;
        while (i + len < nCandPages && sorted[i + len] == start + len && len < ring->pagesPerSlot) {
            len++;
        }
        runs[nRuns].startPage = start;
        runs[nRuns].nPages    = len;
        nRuns++;
        i += len;
    }

    /* Batch-submit up to 32 coalesced runs at a time, verify & pack into full GPU batch slots! */
    uint32_t gpuSlot = 0;
    bool haveGpuSlot = false;
    uint32_t packedPages = 0;
    uint64_t *packedIds = malloc((size_t)ring->pagesPerSlot * sizeof(uint64_t));
    if (!packedIds) { free(runs); free(savedPages); free(sorted); return -1; }
    if (ring->nSlots < 2u) { free(packedIds); free(runs); free(savedPages); free(sorted); return -1; }
    (void)velaRingRegisterFile(ring, shardFd);

    int rc = 0;
    uint32_t savedCursor = 0;

    uint32_t maxBatch = (ring->nSlots - 1u < 32u) ? (ring->nSlots - 1u) : 32u;
    for (uint32_t rBase = 0; rBase < nRuns && rc == 0; rBase += maxBatch) {
        uint32_t rCnt = (nRuns - rBase > maxBatch) ? maxBatch : (nRuns - rBase);
        uint32_t ioSlots[32];
        uint32_t prepped = 0;

        for (uint32_t i = 0; i < rCnt; i++) {
            if (velaRingAcquireSlot(ring, &ioSlots[i]) != 0) { rc = -1; break; }
            if (velaRingPrepRead(ring, ioSlots[i], shardFd, runs[rBase + i].startPage, runs[rBase + i].nPages) != 0) {
                velaRingQuarantineSlot(ring, ioSlots[i]);
                rc = -1;
                break;
            }
            prepped++;
        }

        uint32_t sub = 0;
        if (prepped > 0) {
            if (velaRingSubmitAll(ring, prepped, &sub) != 0) rc = -1;
            for (uint32_t k0 = sub; k0 < prepped; k0++) velaRingQuarantineSlot(ring, ioSlots[k0]);
        }

        /* Reap all submitted runs in order of completion, verify via SHA-NI, and pack into full GPU batches. */
        uint32_t reapedTotal = 0;
        while (reapedTotal < sub) {
            uint32_t rSlots[32];
            int rOks[32];
            uint32_t got = 0;
            int rrc = velaRingReapBatch(ring, rSlots, rOks, sub - reapedTotal, &got);
            if (rrc != 0 && rrc != -EPROTO) { rc = -1; break; }
            reapedTotal += got;
            if (rrc == -EPROTO) rc = -1;

            for (uint32_t bi = 0; bi < got; bi++) {
                uint32_t s = rSlots[bi];
                if (rOks[bi] <= 0 || rc != 0) {
                    if (rOks[bi] > 0) (void)velaRingReleaseUnverified(ring, s);
                    rc = -1;
                    continue;
                }
                if (velaRingVerifySlot(ring, s, &meta->tree, meta->hdr.rootHash, true) != 0) {
                    rc = -1;
                    continue;
                }

                uint64_t pStart = ring->meta[s].pageIdx;
                uint32_t pCnt   = ring->meta[s].pageCnt;
                const uint8_t *srcBase = velaRingSlotPtr(ring, s);

                /* If proof requested, place verified pages into exact sorted slot in savedPages[]. */
                if (proofOutPathOpt) {
                    /* Binary search start position of pStart inside sorted[0..nCandPages). */
                    uint32_t lo = 0, hi = nCandPages;
                    while (lo < hi) {
                        uint32_t mid = lo + (hi - lo) / 2u;
                        if (sorted[mid] < pStart) lo = mid + 1u;
                        else hi = mid;
                    }
                    if (lo + pCnt <= nCandPages && sorted[lo] == pStart) {
                        memcpy(savedPages[lo], srcBase, (size_t)pCnt * VELA_PAGE_BYTES);
                        savedCursor += pCnt;
                    } else {
                        rc = -1;
                    }
                }

                /* Fast path: full slot-sized run -> dispatch directly zero-copy with ZERO memcpy! */
                if (rc == 0 && pCnt == ring->pagesPerSlot) {
                    uint64_t baseDoc = pStart * (uint64_t)meta->hdr.vecsPerPage;
                    uint32_t jobIdx = 0;
                    if (velaVkSubmitSlot(vk, ring, meta->hdr.fmt, meta->hdr.dim, s, baseDoc, pCnt, true, &jobIdx) != 0 ||
                        velaVkWaitAndMerge(vk, ring, jobIdx, meta->hdr.nVecs, outTopK) != 0) {
                        (void)velaRingReleaseSlot(ring, s, 0);
                        rc = -1;
                    }
                    continue;
                }

                /* Pack smaller verified runs into a full contiguous GPU slot to amortize Vega 3 dispatches! */
                for (uint32_t p = 0; rc == 0 && p < pCnt; p++) {
                    if (!haveGpuSlot) {
                        if (velaRingAcquireSlot(ring, &gpuSlot) != 0) { rc = -1; break; }
                        ring->meta[gpuSlot].verified = 1;
                        __atomic_store_n(&ring->meta[gpuSlot].state, (uint32_t)slotGpuReady, __ATOMIC_RELEASE);
                        haveGpuSlot = true;
                        packedPages = 0;
                    }
                    memcpy(velaRingSlotPtr(ring, gpuSlot) + (size_t)packedPages * VELA_PAGE_BYTES,
                           srcBase + (size_t)p * VELA_PAGE_BYTES, VELA_PAGE_BYTES);
                    packedIds[packedPages++] = pStart + (uint64_t)p;

                    if (packedPages == ring->pagesPerSlot) {
                        ring->meta[gpuSlot].pageCnt = packedPages;
                        uint32_t jobIdx = 0;
                        if (velaVkSubmitSlot(vk, ring, meta->hdr.fmt, meta->hdr.dim, gpuSlot, 0, packedPages, true, &jobIdx) != 0) {
                            (void)velaRingReleaseSlot(ring, gpuSlot, 0);
                            rc = -1;
                        } else if (velaVkWaitAndMergePages(vk, ring, jobIdx, packedIds, packedPages, meta->hdr.nVecs, outTopK) != 0) {
                            rc = -1;
                        }
                        haveGpuSlot = false;
                        packedPages = 0;
                    }
                }
                (void)velaRingReleaseSlot(ring, s, 0);
            }
        }
    }

    /* Flush final packed GPU batch slot */
    if (haveGpuSlot) {
        if (rc == 0 && packedPages > 0) {
            ring->meta[gpuSlot].pageCnt = packedPages;
            uint32_t jobIdx = 0;
            if (velaVkSubmitSlot(vk, ring, meta->hdr.fmt, meta->hdr.dim, gpuSlot, 0, packedPages, true, &jobIdx) != 0) {
                (void)velaRingReleaseSlot(ring, gpuSlot, 0);
                rc = -1;
            } else if (velaVkWaitAndMergePages(vk, ring, jobIdx, packedIds, packedPages, meta->hdr.nVecs, outTopK) != 0) {
                rc = -1;
            }
        } else {
            (void)velaRingReleaseSlot(ring, gpuSlot, 0);
        }
        haveGpuSlot = false;
    }

    if (rc != 0) {
        velaVkDrainAbort(vk, ring);
        for (uint32_t i = 0; i < ring->nSlots; i++) {
            if (__atomic_load_n(&ring->meta[i].state, __ATOMIC_ACQUIRE) == (uint32_t)slotQuarantined) {
                velaRingReclaimQuarantined(ring, i);
            }
        }
    }

    if (rc == 0 && proofOutPathOpt) {
        if (savedCursor != nCandPages ||
            velaProofWriteEx(proofOutPathOpt, meta, idxOpt, nProbeOpt, queryVec, sorted,
                             (const uint8_t (*)[VELA_PAGE_BYTES])savedPages,
                             nCandPages, outTopK) != 0) {
            rc = -1;
        }
    }

    velaRingUnregisterFile(ring);
    free(packedIds);
    free(runs);
    free(savedPages);
    free(sorted);
    return rc;
}

int velaPipeCandRerank(VelaVkEngine *vk, VelaRing *ring, int shardFd, const VelaMeta *meta,
                       const uint64_t *candPages, uint32_t nCandPages,
                       const uint8_t *queryVec, uint32_t k,
                       const char *proofOutPathOpt, VelaTopK *outTopK) {
    return velaPipeCandRerankEx(vk, ring, shardFd, meta, NULL, 0,
                                candPages, nCandPages, queryVec, k,
                                proofOutPathOpt, outTopK);
}
