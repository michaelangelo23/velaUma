#define _GNU_SOURCE
#include "velaPipe.h"
#include "gateStats.h"
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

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

static int pqInit(PipeQueue *q, uint32_t cap) {
    memset(q, 0, sizeof(*q));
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
} IoProdArg;

static void *ioProducerFn(void *arg) {
    IoProdArg *a = (IoProdArg *)arg;
    VelaRing *r = a->ring;
    uint32_t maxInflight = (r->nSlots < 32u) ? r->nSlots : 32u;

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
                pendingSubmit -= sub;
                if (sRc != 0) {
                    __atomic_store_n(&r->meta[slotIdx].state, (uint32_t)slotQuarantined, __ATOMIC_RELEASE);
                    atomic_store_explicit(a->abortFlag, 1, memory_order_release);
                    break;
                }
                pr = velaRingPrepRead(r, slotIdx, a->shardFd, nextPage, cnt);
            }
            if (pr != 0) {
                __atomic_store_n(&r->meta[slotIdx].state, (uint32_t)slotQuarantined, __ATOMIC_RELEASE);
                atomic_store_explicit(a->abortFlag, 1, memory_order_release);
                break;
            }
            nextPage += cnt;
            pendingSubmit++;
        }

        if (pendingSubmit > 0 && !atomic_load_explicit(a->abortFlag, memory_order_acquire)) {
            uint32_t sub = 0;
            int sRc = velaRingSubmitAll(r, pendingSubmit, &sub);
            submittedInflight += sub;
            pendingSubmit -= sub;
            if (sRc != 0) {
                atomic_store_explicit(a->abortFlag, 1, memory_order_release);
                break;
            }
        }

        if (submittedInflight > 0) {
            uint32_t slotIdx = 0;
            int ok = 0;
            if (velaRingReapOne(r, &slotIdx, &ok) != 0) {
                atomic_store_explicit(a->abortFlag, 1, memory_order_release);
                break;
            }
            submittedInflight--;
            if (!ok || !pqPush(a->dstQ, slotIdx)) {
                atomic_store_explicit(a->abortFlag, 1, memory_order_release);
                break;
            }
        } else if (nextPage < a->nPages && !atomic_load_explicit(a->abortFlag, memory_order_acquire)) {
            pthread_mutex_lock(a->slotAvailMu);
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_nsec += 5000000L;
            if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
            pthread_cond_timedwait(a->slotAvailCv, a->slotAvailMu, &ts);
            pthread_mutex_unlock(a->slotAvailMu);
        }
    }

    while (submittedInflight > 0) {
        uint32_t s = 0;
        int ok = 0;
        if (velaRingReapOne(r, &s, &ok) != 0) break;
        if (ok) (void)velaRingReleaseUnverified(r, s);
        submittedInflight--;
    }

    pqClose(a->dstQ);
    return NULL;
}

typedef struct {
    VelaRing       *ring;
    const VelaMeta *meta;
    PipeQueue      *inQ;
    PipeQueue      *outQ;
    atomic_int     *abortFlag;
    atomic_int     *activeWorkers;
} VerifyPipeArg;

static void *verifyPipeFn(void *arg) {
    VerifyPipeArg *a = (VerifyPipeArg *)arg;
    uint32_t slotIdx = 0;
    while (pqPop(a->inQ, &slotIdx)) {
        if (atomic_load_explicit(a->abortFlag, memory_order_acquire)) {
            (void)velaRingReleaseUnverified(a->ring, slotIdx);
            continue;
        }
        if (velaRingVerifySlot(a->ring, slotIdx, &a->meta->tree, a->meta->hdr.rootHash, true) != 0) {
            atomic_store_explicit(a->abortFlag, 1, memory_order_release);
            pqClose(a->outQ);
            continue;
        }
        if (!pqPush(a->outQ, slotIdx)) {
            (void)velaRingReleaseSlot(a->ring, slotIdx, 0);
            atomic_store_explicit(a->abortFlag, 1, memory_order_release);
        }
    }
    if (atomic_fetch_sub_explicit(a->activeWorkers, 1, memory_order_acq_rel) == 1) {
        pqClose(a->outQ);
    }
    return NULL;
}

int velaPipeScanRerank(VelaVkEngine *vk, VelaRing *ring, int shardFd, const VelaMeta *meta,
                       const uint8_t *queries, uint32_t nQueries, uint32_t k,
                       int nVerifyWorkers, bool verify,
                       VelaTopK *outTopKPerQ, VelaPipeStats *outStats) {
    if (!vk || !vk->initialized || !ring || !ring->initialized || shardFd < 0 || !meta ||
        !queries || !outTopKPerQ || nQueries == 0 || nQueries > VELA_VK_MAX_QUERIES ||
        k == 0 || k > VELA_MAX_TOPK) {
        return -1;
    }
    if (verify && (nVerifyWorkers < 1 || nVerifyWorkers > 4)) return -1;

    for (uint32_t q = 0; q < nQueries; q++) velaTopKReset(&outTopKPerQ[q]);

    PipeQueue verifyQ, gpuQ;
    if (pqInit(&gpuQ, ring->nSlots) != 0) return -1;
    if (verify && pqInit(&verifyQ, ring->nSlots) != 0) {
        pqDestroy(&gpuQ); return -1;
    }

    pthread_mutex_t availMu = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t  availCv = PTHREAD_COND_INITIALIZER;
    atomic_int abortFlag, activeWorkers;
    atomic_init(&abortFlag, 0);
    atomic_init(&activeWorkers, verify ? nVerifyWorkers : 0);

    uint64_t t0 = nowMonoNs();

    pthread_t verTh[4];
    int verStarted = 0;
    VerifyPipeArg vArg = {
        .ring = ring, .meta = meta, .inQ = &verifyQ, .outQ = &gpuQ,
        .abortFlag = &abortFlag, .activeWorkers = &activeWorkers
    };
    if (verify) {
        for (int i = 0; i < nVerifyWorkers; i++) {
            if (pthread_create(&verTh[i], NULL, verifyPipeFn, &vArg) != 0) {
                atomic_store_explicit(&abortFlag, 1, memory_order_release);
                pqClose(&verifyQ);
                for (int j = 0; j < verStarted; j++) pthread_join(verTh[j], NULL);
                pqDestroy(&verifyQ); pqDestroy(&gpuQ);
                return -1;
            }
            verStarted++;
        }
    }

    IoProdArg ioArg = {
        .ring = ring, .shardFd = shardFd, .nPages = meta->hdr.nPages,
        .dstQ = verify ? &verifyQ : &gpuQ,
        .abortFlag = &abortFlag, .slotAvailMu = &availMu, .slotAvailCv = &availCv
    };
    pthread_t ioTh;
    if (pthread_create(&ioTh, NULL, ioProducerFn, &ioArg) != 0) {
        atomic_store_explicit(&abortFlag, 1, memory_order_release);
        if (verify) {
            pqClose(&verifyQ);
            for (int j = 0; j < verStarted; j++) pthread_join(verTh[j], NULL);
            pqDestroy(&verifyQ);
        }
        pqDestroy(&gpuQ);
        return -1;
    }

    /* Stage 3 (Main thread): async Vega 3 compute submits + timeline-ordered Top-K merges */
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

        if (jCnt == VELA_VK_MAX_INFLIGHT) {
            if (velaVkWaitAndMerge(vk, ring, inFlightJobs[jHead], meta->hdr.nVecs, outTopKPerQ) != 0) {
                atomic_store_explicit(&abortFlag, 1, memory_order_release);
                if (verify) (void)velaRingReleaseSlot(ring, slotIdx, 0);
                else        (void)velaRingReleaseUnverified(ring, slotIdx);
                break;
            }
            jHead = (jHead + 1u) % VELA_VK_MAX_INFLIGHT;
            jCnt--;
            pthread_mutex_lock(&availMu);
            pthread_cond_signal(&availCv);
            pthread_mutex_unlock(&availMu);
        }

        const SlotMeta *m = &ring->meta[slotIdx];
        uint64_t baseDocId = m->pageIdx * (uint64_t)vpp;
        uint32_t slotVecs  = m->pageCnt * vpp;
        uint32_t jobIdx = 0;
        if (velaVkSubmitSlot(vk, ring, meta->hdr.fmt, slotIdx, baseDocId, slotVecs,
                             queries, nQueries, verify, &jobIdx) != 0) {
            atomic_store_explicit(&abortFlag, 1, memory_order_release);
            if (verify) (void)velaRingReleaseSlot(ring, slotIdx, 0);
            else        (void)velaRingReleaseUnverified(ring, slotIdx);
            break;
        }
        inFlightJobs[jTail] = jobIdx;
        jTail = (jTail + 1u) % VELA_VK_MAX_INFLIGHT;
        jCnt++;
        pagesDone += m->pageCnt;
    }

    /* Drain remaining in-flight Vega 3 jobs */
    while (jCnt > 0) {
        if (velaVkWaitAndMerge(vk, ring, inFlightJobs[jHead], meta->hdr.nVecs, outTopKPerQ) != 0) {
            atomic_store_explicit(&abortFlag, 1, memory_order_release);
        }
        jHead = (jHead + 1u) % VELA_VK_MAX_INFLIGHT;
        jCnt--;
        pthread_mutex_lock(&availMu);
        pthread_cond_broadcast(&availCv);
        pthread_mutex_unlock(&availMu);
    }

    pqClose(&gpuQ);
    if (verify) pqClose(&verifyQ);
    pthread_mutex_lock(&availMu);
    pthread_cond_broadcast(&availCv);
    pthread_mutex_unlock(&availMu);

    pthread_join(ioTh, NULL);
    for (int i = 0; i < verStarted; i++) pthread_join(verTh[i], NULL);

    if (verify) pqDestroy(&verifyQ);
    pqDestroy(&gpuQ);
    pthread_cond_destroy(&availCv);
    pthread_mutex_destroy(&availMu);

    uint64_t t1 = nowMonoNs();
    int failed = atomic_load_explicit(&abortFlag, memory_order_acquire) || (pagesDone != meta->hdr.nPages);

    /* Reclaim any quarantined/stranded slots on error so caller ring stays clean. */
    if (failed) {
        for (uint32_t i = 0; i < ring->nSlots; i++) {
            uint32_t st = __atomic_load_n(&ring->meta[i].state, __ATOMIC_ACQUIRE);
            if (st == (uint32_t)slotQuarantined) {
                velaRingReclaimQuarantined(ring, i);
            }
        }
        return -1;
    }

    if (outStats) {
        double sec = (double)(t1 - t0) * 1e-9;
        double mib = (double)(meta->hdr.nPages * (uint64_t)VELA_PAGE_BYTES) / (1024.0 * 1024.0);
        double macs = (double)meta->hdr.nVecs * (double)VELA_VEC_DIM * (double)nQueries;
        outStats->pagesProcessed = pagesDone;
        outStats->vecsScored     = meta->hdr.nVecs * (uint64_t)nQueries;
        outStats->elapsedMs      = sec * 1e3;
        outStats->scanMiBS       = mib / (sec > 1e-9 ? sec : 1e-9);
        outStats->effectiveGmacS = (macs / 1e9) / (sec > 1e-9 ? sec : 1e-9);
    }
    return 0;
}

typedef struct {
    uint64_t pageIdx;
    uint32_t origPos;
} PagePair;

static int cmpPagePair(const void *a, const void *b) {
    uint64_t pa = ((const PagePair *)a)->pageIdx;
    uint64_t pb = ((const PagePair *)b)->pageIdx;
    return (pa > pb) - (pa < pb);
}

int velaPipeCandRerank(VelaVkEngine *vk, VelaRing *ring, int shardFd, const VelaMeta *meta,
                       const uint64_t *candPages, uint32_t nCandPages,
                       const uint8_t *queryVec, uint32_t k,
                       const char *proofOutPathOpt, VelaTopK *outTopK) {
    if (!vk || !vk->initialized || !ring || !ring->initialized || shardFd < 0 || !meta ||
        !candPages || nCandPages == 0 || nCandPages > VELA_MAX_PROOF_PAGES ||
        !queryVec || !outTopK || k == 0 || k > VELA_MAX_TOPK) {
        return -1;
    }

    velaTopKReset(outTopK);
    uint8_t (*savedPages)[VELA_PAGE_BYTES] = NULL;
    PagePair *order = NULL;
    if (proofOutPathOpt) {
        savedPages = malloc((size_t)nCandPages * VELA_PAGE_BYTES);
        order = malloc((size_t)nCandPages * sizeof(PagePair));
        if (!savedPages || !order) { free(savedPages); free(order); return -1; }
    }

    uint32_t vpp = meta->hdr.vecsPerPage;
    uint32_t batch = (ring->nSlots < 32u) ? ring->nSlots : 32u;
    int rc = 0;

    for (uint32_t base = 0; base < nCandPages && rc == 0; base += batch) {
        uint32_t cnt = (nCandPages - base > batch) ? batch : (nCandPages - base);
        uint32_t slots[32];
        uint32_t prepped = 0;

        for (uint32_t i = 0; i < cnt; i++) {
            uint64_t pg = candPages[base + i];
            if (pg >= meta->hdr.nPages) { rc = -1; break; }
            if (velaRingAcquireSlot(ring, &slots[i]) != 0 ||
                velaRingPrepRead(ring, slots[i], shardFd, pg, 1) != 0) {
                rc = -1;
                break;
            }
            prepped++;
        }

        uint32_t sub = 0;
        if (prepped > 0) {
            if (velaRingSubmitAll(ring, prepped, &sub) != 0) rc = -1;
        }

        uint32_t jobs[VELA_VK_MAX_INFLIGHT];
        uint32_t jHead = 0, jTail = 0, jCnt = 0;

        for (uint32_t i = 0; i < sub; i++) {
            uint32_t s = 0;
            int ok = 0;
            if (velaRingReapOne(ring, &s, &ok) != 0) { rc = -1; break; }
            if (!ok || rc != 0) {
                if (ok) (void)velaRingReleaseUnverified(ring, s);
                rc = -1;
                continue;
            }
            if (velaRingVerifySlot(ring, s, &meta->tree, meta->hdr.rootHash, true) != 0) {
                rc = -1;
                continue;
            }
            if (proofOutPathOpt) {
                uint64_t pg = ring->meta[s].pageIdx;
                /* Locate slot index within [base..base+cnt) by matching pageIdx. */
                for (uint32_t j = 0; j < cnt; j++) {
                    if (slots[j] == s) {
                        memcpy(savedPages[base + j], velaRingSlotPtr(ring, s), VELA_PAGE_BYTES);
                        order[base + j].pageIdx = pg;
                        order[base + j].origPos = base + j;
                        break;
                    }
                }
            }
            if (jCnt == VELA_VK_MAX_INFLIGHT) {
                if (velaVkWaitAndMerge(vk, ring, jobs[jHead], meta->hdr.nVecs, outTopK) != 0) rc = -1;
                jHead = (jHead + 1u) % VELA_VK_MAX_INFLIGHT;
                jCnt--;
            }
            uint64_t baseDoc = ring->meta[s].pageIdx * (uint64_t)vpp;
            uint32_t jobIdx = 0;
            if (velaVkSubmitSlot(vk, ring, meta->hdr.fmt, s, baseDoc, vpp, queryVec, 1, true, &jobIdx) != 0) {
                (void)velaRingReleaseSlot(ring, s, 0);
                rc = -1;
            } else {
                jobs[jTail] = jobIdx;
                jTail = (jTail + 1u) % VELA_VK_MAX_INFLIGHT;
                jCnt++;
            }
        }

        while (jCnt > 0) {
            if (velaVkWaitAndMerge(vk, ring, jobs[jHead], meta->hdr.nVecs, outTopK) != 0) rc = -1;
            jHead = (jHead + 1u) % VELA_VK_MAX_INFLIGHT;
            jCnt--;
        }
    }

    if (rc == 0 && proofOutPathOpt) {
        qsort(order, nCandPages, sizeof(PagePair), cmpPagePair);
        uint64_t *sortedPages = malloc((size_t)nCandPages * sizeof(uint64_t));
        uint8_t (*sortedData)[VELA_PAGE_BYTES] = malloc((size_t)nCandPages * VELA_PAGE_BYTES);
        if (!sortedPages || !sortedData) {
            rc = -1;
        } else {
            for (uint32_t i = 0; i < nCandPages; i++) {
                sortedPages[i] = order[i].pageIdx;
                memcpy(sortedData[i], savedPages[order[i].origPos], VELA_PAGE_BYTES);
            }
            if (velaProofWrite(proofOutPathOpt, meta, queryVec, sortedPages,
                               (const uint8_t (*)[VELA_PAGE_BYTES])sortedData,
                               nCandPages, outTopK) != 0) {
                rc = -1;
            }
        }
        free(sortedPages);
        free(sortedData);
    }

    free(savedPages);
    free(order);
    return rc;
}
