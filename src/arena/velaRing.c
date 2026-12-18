#define _GNU_SOURCE
#include "velaRing.h"
#include <errno.h>
#include <limits.h>
#include <linux/dma-buf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void resetRing(VelaRing *r) {
    memset(r, 0, sizeof(*r));
    r->regShardFd = -1;
    for (int i = 0; i < VELA_MAX_SLABS; i++) {
        r->slabs[i].memFd = -1;
        r->slabs[i].dmaBufFd = -1;
    }
}

static int slabSyncReadBegin(VelaRing *r, uint32_t slabIdx) {
    /* On x86-64 hardware-coherent HOST_COHERENT | HOST_CACHED UMA slabs, per-slot DMA sync is a no-op
       once the SG table is pre-warmed at init, avoiding slab mutex contention & refcount skew. */
    if (r->slabCoherent[slabIdx]) {
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        return 0;
    }
    pthread_mutex_lock(&r->syncMu[slabIdx]);
    int rc = dmaArenaSync(&r->slabs[slabIdx], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    pthread_mutex_unlock(&r->syncMu[slabIdx]);
    return rc;
}

static int slabSyncReadEnd(VelaRing *r, uint32_t slabIdx) {
    if (r->slabCoherent[slabIdx]) {
        __atomic_thread_fence(__ATOMIC_RELEASE);
        return 0;
    }
    pthread_mutex_lock(&r->syncMu[slabIdx]);
    int rc = dmaArenaSync(&r->slabs[slabIdx], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
    pthread_mutex_unlock(&r->syncMu[slabIdx]);
    return rc;
}

int velaRingInit(const VkCtx *ctx, const VelaRingCfg *cfg, VelaRing *out) {
    if (!out) return -1;
    resetRing(out);
    if (!ctx || !cfg || cfg->nSlabs == 0 || cfg->nSlabs > VELA_MAX_SLABS ||
        cfg->pagesPerSlot == 0 || cfg->pagesPerSlot > 65536u ||
        cfg->slabBytes == 0 || cfg->queueDepth < 2) {
        return -1;
    }

    uint64_t slotBytes64 = (uint64_t)cfg->pagesPerSlot * (uint64_t)VELA_PAGE_BYTES;
    if (slotBytes64 == 0 || slotBytes64 > (uint64_t)INT32_MAX ||
        (cfg->slabBytes % (size_t)slotBytes64) != 0) {
        return -1;
    }
    size_t slotBytes = (size_t)slotBytes64;
    uint32_t slotsPerSlab = (uint32_t)(cfg->slabBytes / slotBytes);
    uint64_t totalSlots = (uint64_t)slotsPerSlab * (uint64_t)cfg->nSlabs;
    if (totalSlots < 2 || totalSlots > 1048576ULL) return -1;

    out->nSlabs       = cfg->nSlabs;
    out->slabBytes    = cfg->slabBytes;
    out->pagesPerSlot = cfg->pagesPerSlot;
    out->slotBytes    = (uint32_t)slotBytes;
    out->slotsPerSlab = slotsPerSlab;
    static uint64_t nextRingId = 1;
    out->nSlots       = (uint32_t)totalSlots;
    out->ringId       = __atomic_fetch_add(&nextRingId, 1, __ATOMIC_RELAXED);
    out->initialized  = true;

    const VkMemoryPropertyFlags cohMask =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

    struct iovec iovs[VELA_MAX_SLABS];
    for (uint32_t s = 0; s < cfg->nSlabs; s++) {
        if (pthread_mutex_init(&out->syncMu[s], NULL) != 0) {
            velaRingDestroy(ctx, out); return -1;
        }
        out->syncMuInit[s] = true;
        if (dmaArenaInit(ctx, cfg->slabBytes, cfg->usage, &out->slabs[s]) != 0) {
            velaRingDestroy(ctx, out); return -1;
        }
        /* Pre-warm lazy udmabuf SG table once under single-threaded init. */
        if (dmaArenaSync(&out->slabs[s], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ) != 0 ||
            dmaArenaSync(&out->slabs[s], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ) != 0) {
            velaRingDestroy(ctx, out); return -1;
        }
#if defined(__x86_64__)
        out->slabCoherent[s] = ((out->slabs[s].memFlags & cohMask) == cohMask);
#else
        out->slabCoherent[s] = false;
#endif
        iovs[s].iov_base = out->slabs[s].hostPtr;
        iovs[s].iov_len  = out->slabs[s].logicalBytes;
    }

    size_t metaBytes = (size_t)out->nSlots * sizeof(SlotMeta);
    void *m = NULL;
    if (posix_memalign(&m, VELA_CACHE_LINE, metaBytes) != 0 || !m) {
        velaRingDestroy(ctx, out); return -1;
    }
    memset(m, 0, metaBytes);
    out->meta = (SlotMeta *)m;

    for (uint32_t i = 0; i < out->nSlots; i++) {
        out->meta[i].gen     = 1;
        out->meta[i].state   = (uint32_t)slotFree;
        out->meta[i].slabIdx = i / slotsPerSlab;
        out->meta[i].slotOff = (i % slotsPerSlab) * out->slotBytes;
    }

    struct io_uring_params params;
    memset(&params, 0, sizeof(params));
    int rc = -1;
    if (cfg->sqPoll) {
        params.flags = IORING_SETUP_SQPOLL;
        params.sq_thread_idle = 1000;
        rc = io_uring_queue_init_params(cfg->queueDepth, &out->ring, &params);
    }
    if (rc != 0) {
        /* Prefer Linux 6.1+ COOP_TASKRUN (safe across producer thread handoff); fallback to default. */
        memset(&params, 0, sizeof(params));
#ifdef IORING_SETUP_COOP_TASKRUN
        params.flags = IORING_SETUP_COOP_TASKRUN;
#endif
        rc = io_uring_queue_init_params(cfg->queueDepth, &out->ring, &params);
    }
    if (rc != 0) {
        memset(&params, 0, sizeof(params));
        rc = io_uring_queue_init_params(cfg->queueDepth, &out->ring, &params);
    }
    if (rc != 0) {
        velaRingDestroy(ctx, out); return -1;
    }
    out->ringInit = true;

    if (io_uring_register_buffers(&out->ring, iovs, cfg->nSlabs) != 0) {
        velaRingDestroy(ctx, out); return -1;
    }
    out->bufsReg = true;
    return 0;
}

int velaRingRegisterFile(VelaRing *r, int shardFd) {
    if (!r || !r->initialized || !r->ringInit || shardFd < 0) return -1;
    velaRingUnregisterFile(r);
    int fds[1] = { shardFd };
    if (io_uring_register_files(&r->ring, fds, 1) != 0) return -1;
    r->regShardFd = shardFd;
    r->fileReg = true;
    return 0;
}

void velaRingUnregisterFile(VelaRing *r) {
    if (!r || !r->initialized || !r->fileReg) return;
    (void)io_uring_unregister_files(&r->ring);
    r->regShardFd = -1;
    r->fileReg = false;
}

void velaRingDestroy(const VkCtx *ctx, VelaRing *r) {
    if (!r) return;
    if (!r->initialized) { resetRing(r); return; }
    velaRingUnregisterFile(r);
    if (r->bufsReg) {
        io_uring_unregister_buffers(&r->ring);
        r->bufsReg = false;
    }
    if (r->ringInit) {
        io_uring_queue_exit(&r->ring);
        r->ringInit = false;
    }
    free(r->meta);
    r->meta = NULL;
    for (uint32_t s = 0; s < r->nSlabs; s++) {
        dmaArenaDestroy(ctx, &r->slabs[s]);
        if (r->syncMuInit[s]) {
            pthread_mutex_destroy(&r->syncMu[s]);
            r->syncMuInit[s] = false;
        }
    }
    resetRing(r);
}

uint8_t *velaRingSlotPtr(const VelaRing *r, uint32_t slotIdx) {
    if (!r || !r->initialized || slotIdx >= r->nSlots) return NULL;
    const SlotMeta *m = &r->meta[slotIdx];
    return (uint8_t *)r->slabs[m->slabIdx].hostPtr + m->slotOff;
}

int velaRingAcquireSlot(VelaRing *r, uint32_t *outSlot) {
    if (!r || !r->initialized || !outSlot) return -1;
    uint32_t start = __atomic_load_n(&r->nextHint, __ATOMIC_RELAXED);
    for (uint32_t n = 0; n < r->nSlots; n++) {
        uint32_t idx = (start + n) % r->nSlots;
        SlotMeta *m = &r->meta[idx];
        uint32_t expected = (uint32_t)slotFree;
        if (__atomic_compare_exchange_n(&m->state, &expected, (uint32_t)slotClaiming,
                                        false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            m->gen++;
            m->pageIdx  = 0;
            m->pageCnt  = 0;
            m->tlTarget = 0;
            m->ioRes    = 0;
            m->verified = 0;
            __atomic_store_n(&m->state, (uint32_t)slotIoInflight, __ATOMIC_RELEASE);
            __atomic_store_n(&r->nextHint, (idx + 1u) % r->nSlots, __ATOMIC_RELAXED);
            *outSlot = idx;
            return 0;
        }
    }
    return -EAGAIN;
}

int velaRingPrepRead(VelaRing *r, uint32_t slotIdx, int shardFd, uint64_t startPage, uint32_t nPages) {
    if (!r || !r->initialized || slotIdx >= r->nSlots || shardFd < 0 ||
        nPages == 0 || nPages > r->pagesPerSlot) {
        return -1;
    }
    SlotMeta *m = &r->meta[slotIdx];
    if (__atomic_load_n(&m->state, __ATOMIC_ACQUIRE) != (uint32_t)slotIoInflight) return -1;

    struct io_uring_sqe *sqe = io_uring_get_sqe(&r->ring);
    if (!sqe) return -EAGAIN;

    uint8_t *dst = velaRingSlotPtr(r, slotIdx);
    size_t len = (size_t)nPages * (size_t)VELA_PAGE_BYTES;
    uint64_t off = startPage * (uint64_t)VELA_PAGE_BYTES;

    m->pageIdx = startPage;
    m->pageCnt = nPages;
    if (r->fileReg && shardFd == r->regShardFd) {
        io_uring_prep_read_fixed(sqe, 0, dst, (unsigned)len, off, (int)m->slabIdx);
        io_uring_sqe_set_flags(sqe, IOSQE_FIXED_FILE);
    } else {
        io_uring_prep_read_fixed(sqe, shardFd, dst, (unsigned)len, off, (int)m->slabIdx);
    }
    uint64_t ud = ((m->gen & 0xFFFFFFFFULL) << 32) | (uint64_t)slotIdx;
    io_uring_sqe_set_data64(sqe, ud);
    return 0;
}

int velaRingSubmitAll(VelaRing *r, uint32_t expectedSqes, uint32_t *outSubmitted) {
    if (outSubmitted) *outSubmitted = 0;
    if (!r || !r->initialized) return -1;
    uint32_t done = 0;
    while (done < expectedSqes) {
        int rc = io_uring_submit(&r->ring);
        if (rc == -EINTR) continue;
        if (rc <= 0) {
            if (outSubmitted) *outSubmitted = done;
            return (rc < 0) ? rc : -EIO;
        }
        uint32_t step = (uint32_t)rc;
        done = (step >= expectedSqes - done) ? expectedSqes : (done + step);
    }
    if (outSubmitted) *outSubmitted = done;
    return 0;
}

static int processCqe(VelaRing *r, uint64_t ud, int32_t res, uint32_t *outSlot, int *outOk) {
    uint32_t slotIdx = (uint32_t)(ud & 0xFFFFFFFFu);
    uint32_t cqeGen  = (uint32_t)(ud >> 32);
    *outSlot = slotIdx;
    *outOk = 0;

    if (slotIdx >= r->nSlots) {
        __atomic_fetch_add(&r->ioFailCnt, 1, __ATOMIC_RELAXED);
        return -EPROTO;
    }
    SlotMeta *m = &r->meta[slotIdx];
    uint32_t curState = __atomic_load_n(&m->state, __ATOMIC_ACQUIRE);
    if (curState != (uint32_t)slotIoInflight || (uint32_t)(m->gen & 0xFFFFFFFFu) != cqeGen) {
        __atomic_fetch_add(&r->ioFailCnt, 1, __ATOMIC_RELAXED);
        return -EPROTO;
    }

    m->ioRes = res;
    int32_t expBytes = (int32_t)(m->pageCnt * (uint32_t)VELA_PAGE_BYTES);
    if (res != expBytes) {
        m->gen++;
        m->verified = 0;
        __atomic_store_n(&m->state, (uint32_t)slotQuarantined, __ATOMIC_RELEASE);
        __atomic_fetch_add(&r->ioFailCnt, 1, __ATOMIC_RELAXED);
        __atomic_fetch_add(&r->quarantineCnt, 1, __ATOMIC_RELAXED);
        return 0;
    }

    __atomic_fetch_add(&r->ioBytesRead, (uint64_t)expBytes, __ATOMIC_RELAXED);
    __atomic_store_n(&m->state, (uint32_t)slotVerifying, __ATOMIC_RELEASE);
    *outOk = 1;
    return 0;
}

int velaRingReapOne(VelaRing *r, uint32_t *outSlot, int *outOk) {
    if (!r || !r->initialized || !outSlot || !outOk) return -1;
    struct io_uring_cqe *cqe = NULL;
    int rc;
    do {
        rc = io_uring_wait_cqe(&r->ring, &cqe);
    } while (rc == -EINTR);
    if (rc < 0 || !cqe) return (rc < 0) ? rc : -1;

    uint64_t ud = io_uring_cqe_get_data64(cqe);
    int32_t res = cqe->res;
    io_uring_cqe_seen(&r->ring, cqe);
    return processCqe(r, ud, res, outSlot, outOk);
}

int velaRingReapBatch(VelaRing *r, uint32_t *outSlots, int *outOks, uint32_t maxBatch, uint32_t *outCnt) {
    if (!r || !r->initialized || !outSlots || !outOks || !outCnt || maxBatch == 0) return -1;
    *outCnt = 0;
    if (maxBatch > 32u) maxBatch = 32u;

    struct io_uring_cqe *cqes[32];
    unsigned n = io_uring_peek_batch_cqe(&r->ring, cqes, maxBatch);
    if (n == 0) {
        struct io_uring_cqe *one = NULL;
        int rc;
        do {
            rc = io_uring_wait_cqe(&r->ring, &one);
        } while (rc == -EINTR);
        if (rc < 0 || !one) return (rc < 0) ? rc : -1;
        n = io_uring_peek_batch_cqe(&r->ring, cqes, maxBatch);
        if (n == 0) { cqes[0] = one; n = 1; }
    }

    uint64_t uds[32];
    int32_t  ress[32];
    for (unsigned i = 0; i < n; i++) {
        uds[i]  = io_uring_cqe_get_data64(cqes[i]);
        ress[i] = cqes[i]->res;
    }
    io_uring_cq_advance(&r->ring, n);

    int protoErr = 0;
    for (unsigned i = 0; i < n; i++) {
        uint32_t s = 0;
        int ok = 0;
        int prc = processCqe(r, uds[i], ress[i], &s, &ok);
        if (prc != 0) {
            protoErr = 1;
            outSlots[i] = UINT32_MAX;
            outOks[i]   = -1;
        } else {
            outSlots[i] = s;
            outOks[i]   = ok;
        }
    }
    *outCnt = (uint32_t)n; /* ALWAYS equals exact number of CQEs consumed from CQ */
    return protoErr ? -EPROTO : 0;
}

int velaRingVerifySlot(VelaRing *r, uint32_t slotIdx, const MerkleTree *tree,
                       const uint8_t rootHash[VELA_HASH_BYTES], bool doDmaSync) {
    if (!r || !r->initialized || slotIdx >= r->nSlots || !tree || !rootHash) return -1;
    SlotMeta *m = &r->meta[slotIdx];
    if (__atomic_load_n(&m->state, __ATOMIC_ACQUIRE) != (uint32_t)slotVerifying) return -1;

    uint32_t slabIdx = m->slabIdx;
    if (doDmaSync && slabSyncReadBegin(r, slabIdx) != 0) {
        m->gen++; m->verified = 0;
        __atomic_store_n(&m->state, (uint32_t)slotQuarantined, __ATOMIC_RELEASE);
        __atomic_fetch_add(&r->verifyFailCnt, 1, __ATOMIC_RELAXED);
        __atomic_fetch_add(&r->quarantineCnt, 1, __ATOMIC_RELAXED);
        return -1;
    }

    const uint8_t *base = velaRingSlotPtr(r, slotIdx);
    int bad = 0;
    if (m->pageCnt == 64u && (m->pageIdx & 63ULL) == 0 && tree->nPages >= 64ULL && m->pageIdx <= tree->nPages - 64ULL) {
        if (!merkleVerifyAligned64(tree, m->pageIdx, base, rootHash)) bad = 1;
    } else {
        for (uint32_t p = 0; p < m->pageCnt; p++) {
            uint64_t pageIdx = m->pageIdx + (uint64_t)p;
            uint8_t leaf[VELA_HASH_BYTES];
            merkleLeafHash(pageIdx, base + (size_t)p * VELA_PAGE_BYTES, leaf);
            MerkleProof proof;
            if (merkleExtractProof(tree, pageIdx, &proof) != 0 ||
                !merkleVerifyProof(leaf, pageIdx, tree->nPages, &proof, rootHash)) {
                bad = 1;
                break;
            }
        }
    }

    if (doDmaSync && slabSyncReadEnd(r, slabIdx) != 0) bad = 1;

    if (bad) {
        m->gen++; m->verified = 0;
        __atomic_store_n(&m->state, (uint32_t)slotQuarantined, __ATOMIC_RELEASE);
        __atomic_fetch_add(&r->verifyFailCnt, 1, __ATOMIC_RELAXED);
        __atomic_fetch_add(&r->quarantineCnt, 1, __ATOMIC_RELAXED);
        return -1;
    }

    m->verified = 1;
    __atomic_fetch_add(&r->verifiedPages, (uint64_t)m->pageCnt, __ATOMIC_RELAXED);
    __atomic_store_n(&m->state, (uint32_t)slotGpuReady, __ATOMIC_RELEASE);
    return 0;
}

int velaRingMarkGpuInflight(VelaRing *r, uint32_t slotIdx, uint64_t tlTarget) {
    if (!r || !r->initialized || slotIdx >= r->nSlots || tlTarget == 0) return -1;
    SlotMeta *m = &r->meta[slotIdx];
    if (__atomic_load_n(&m->state, __ATOMIC_ACQUIRE) != (uint32_t)slotGpuReady || m->verified != 1) return -1;
    m->tlTarget = tlTarget;
    __atomic_store_n(&m->state, (uint32_t)slotGpuInflight, __ATOMIC_RELEASE);
    return 0;
}

int velaRingMarkGpuInflightUnverified(VelaRing *r, uint32_t slotIdx, uint64_t tlTarget) {
    if (!r || !r->initialized || slotIdx >= r->nSlots || tlTarget == 0) return -1;
    SlotMeta *m = &r->meta[slotIdx];
    if (__atomic_load_n(&m->state, __ATOMIC_ACQUIRE) != (uint32_t)slotVerifying) return -1;
    m->verified = 0;
    m->tlTarget = tlTarget;
    __atomic_store_n(&m->state, (uint32_t)slotGpuInflight, __ATOMIC_RELEASE);
    return 0;
}

int velaRingReleaseSlot(VelaRing *r, uint32_t slotIdx, uint64_t tlCompleted) {
    if (!r || !r->initialized || slotIdx >= r->nSlots) return -1;
    SlotMeta *m = &r->meta[slotIdx];
    uint32_t st = __atomic_load_n(&m->state, __ATOMIC_ACQUIRE);
    if (st == (uint32_t)slotGpuInflight) {
        if (tlCompleted < m->tlTarget) return -EBUSY;
    } else if (st != (uint32_t)slotGpuReady) {
        return -1;
    }
    m->gen++; m->tlTarget = 0; m->verified = 0;
    __atomic_store_n(&m->state, (uint32_t)slotFree, __ATOMIC_RELEASE);
    return 0;
}

int velaRingReleaseUnverified(VelaRing *r, uint32_t slotIdx) {
    if (!r || !r->initialized || slotIdx >= r->nSlots) return -1;
    SlotMeta *m = &r->meta[slotIdx];
    if (__atomic_load_n(&m->state, __ATOMIC_ACQUIRE) != (uint32_t)slotVerifying) return -1;
    m->gen++; m->verified = 0;
    __atomic_store_n(&m->state, (uint32_t)slotFree, __ATOMIC_RELEASE);
    return 0;
}

int velaRingQuarantineSlot(VelaRing *r, uint32_t slotIdx) {
    if (!r || !r->initialized || slotIdx >= r->nSlots) return -1;
    SlotMeta *m = &r->meta[slotIdx];
    m->gen++; m->tlTarget = 0; m->verified = 0;
    __atomic_store_n(&m->state, (uint32_t)slotQuarantined, __ATOMIC_RELEASE);
    __atomic_fetch_add(&r->quarantineCnt, 1, __ATOMIC_RELAXED);
    return 0;
}

int velaRingCopyVerifiedSlot(VelaRing *r, uint32_t slotIdx, void *dst, size_t len) {
    if (!r || !r->initialized || slotIdx >= r->nSlots || !dst || len == 0 || len > r->slotBytes) return -1;
    SlotMeta *m = &r->meta[slotIdx];
    if (__atomic_load_n(&m->state, __ATOMIC_ACQUIRE) != (uint32_t)slotGpuReady || m->verified != 1) return -1;
    uint32_t slabIdx = m->slabIdx;
    if (slabSyncReadBegin(r, slabIdx) != 0) return -1;
    memcpy(dst, velaRingSlotPtr(r, slotIdx), len);
    return slabSyncReadEnd(r, slabIdx);
}

int velaRingReclaimQuarantined(VelaRing *r, uint32_t slotIdx) {
    if (!r || !r->initialized || slotIdx >= r->nSlots) return -1;
    if (io_uring_sq_ready(&r->ring) > 0) return -EBUSY;
    SlotMeta *m = &r->meta[slotIdx];
    if (__atomic_load_n(&m->state, __ATOMIC_ACQUIRE) != (uint32_t)slotQuarantined) return -1;
    m->gen++; m->tlTarget = 0; m->verified = 0;
    __atomic_store_n(&m->state, (uint32_t)slotFree, __ATOMIC_RELEASE);
    return 0;
}
