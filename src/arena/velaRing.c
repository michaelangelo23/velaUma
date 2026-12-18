#define _GNU_SOURCE
#include "velaRing.h"
#include <errno.h>
#include <linux/dma-buf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void resetRing(VelaRing *r) {
    memset(r, 0, sizeof(*r));
    for (int i = 0; i < VELA_MAX_SLABS; i++) {
        r->slabs[i].memFd = -1;
        r->slabs[i].dmaBufFd = -1;
    }
}

int velaRingInit(const VkCtx *ctx, const VelaRingCfg *cfg, VelaRing *out) {
    if (!out) return -1;
    resetRing(out);
    if (!ctx || !cfg || cfg->nSlabs == 0 || cfg->nSlabs > VELA_MAX_SLABS ||
        cfg->pagesPerSlot == 0 || cfg->slabBytes == 0 || cfg->queueDepth < 2) {
        return -1;
    }

    size_t slotBytes = (size_t)cfg->pagesPerSlot * (size_t)VELA_PAGE_BYTES;
    if ((cfg->slabBytes % slotBytes) != 0) return -1;
    uint32_t slotsPerSlab = (uint32_t)(cfg->slabBytes / slotBytes);
    uint64_t totalSlots = (uint64_t)slotsPerSlab * (uint64_t)cfg->nSlabs;
    if (totalSlots == 0 || totalSlots > 1048576ULL) return -1;

    out->nSlabs       = cfg->nSlabs;
    out->slabBytes    = cfg->slabBytes;
    out->pagesPerSlot = cfg->pagesPerSlot;
    out->slotBytes    = (uint32_t)slotBytes;
    out->slotsPerSlab = slotsPerSlab;
    out->nSlots       = (uint32_t)totalSlots;
    out->initialized  = true;

    struct iovec iovs[VELA_MAX_SLABS];
    for (uint32_t s = 0; s < cfg->nSlabs; s++) {
        if (dmaArenaInit(ctx, cfg->slabBytes, cfg->usage, &out->slabs[s]) != 0) {
            velaRingDestroy(ctx, out);
            return -1;
        }
        iovs[s].iov_base = out->slabs[s].hostPtr;
        iovs[s].iov_len  = out->slabs[s].logicalBytes;
    }

    size_t metaBytes = (size_t)out->nSlots * sizeof(SlotMeta);
    void *m = NULL;
    if (posix_memalign(&m, VELA_CACHE_LINE, metaBytes) != 0 || !m) {
        velaRingDestroy(ctx, out);
        return -1;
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
    if (cfg->sqPoll) {
        params.flags |= IORING_SETUP_SQPOLL;
        params.sq_thread_idle = 1000;
    }
    int rc = io_uring_queue_init_params(cfg->queueDepth, &out->ring, &params);
    if (rc != 0 && cfg->sqPoll) {
        /* Fallback cleanly when SQPOLL is unavailable to non-root user. */
        memset(&params, 0, sizeof(params));
        rc = io_uring_queue_init_params(cfg->queueDepth, &out->ring, &params);
    }
    if (rc != 0) {
        velaRingDestroy(ctx, out);
        return -1;
    }
    out->ringInit = true;

    if (io_uring_register_buffers(&out->ring, iovs, cfg->nSlabs) != 0) {
        velaRingDestroy(ctx, out);
        return -1;
    }
    out->bufsReg = true;
    return 0;
}

void velaRingDestroy(const VkCtx *ctx, VelaRing *r) {
    if (!r) return;
    if (!r->initialized) {
        resetRing(r);
        return;
    }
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
    for (uint32_t n = 0; n < r->nSlots; n++) {
        uint32_t idx = (r->nextHint + n) % r->nSlots;
        SlotMeta *m = &r->meta[idx];
        if (__atomic_load_n(&m->state, __ATOMIC_ACQUIRE) == (uint32_t)slotFree) {
            m->gen++;
            m->pageIdx  = 0;
            m->pageCnt  = 0;
            m->tlTarget = 0;
            m->ioRes    = 0;
            m->verified = 0;
            __atomic_store_n(&m->state, (uint32_t)slotIoInflight, __ATOMIC_RELEASE);
            r->nextHint = (idx + 1u) % r->nSlots;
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
    off_t off = (off_t)(startPage * (uint64_t)VELA_PAGE_BYTES);

    m->pageIdx = startPage;
    m->pageCnt = nPages;
    io_uring_prep_read_fixed(sqe, shardFd, dst, (unsigned)len, (uint64_t)off, (int)m->slabIdx);
    uint64_t ud = ((m->gen & 0xFFFFFFFFULL) << 32) | (uint64_t)slotIdx;
    io_uring_sqe_set_data64(sqe, ud);
    return 0;
}

int velaRingSubmit(VelaRing *r) {
    if (!r || !r->initialized) return -1;
    int rc = io_uring_submit(&r->ring);
    return (rc < 0) ? rc : 0;
}

int velaRingReapOne(VelaRing *r, uint32_t *outSlot, int *outOk) {
    if (!r || !r->initialized || !outSlot || !outOk) return -1;
    struct io_uring_cqe *cqe = NULL;
    int rc = io_uring_wait_cqe(&r->ring, &cqe);
    if (rc < 0 || !cqe) return (rc < 0) ? rc : -1;

    uint64_t ud = io_uring_cqe_get_data64(cqe);
    int32_t res = cqe->res;
    io_uring_cqe_seen(&r->ring, cqe);

    uint32_t slotIdx = (uint32_t)(ud & 0xFFFFFFFFu);
    uint32_t cqeGen  = (uint32_t)(ud >> 32);
    *outSlot = slotIdx;
    *outOk = 0;

    if (slotIdx >= r->nSlots) {
        r->ioFailCnt++;
        return -1;
    }
    SlotMeta *m = &r->meta[slotIdx];
    m->ioRes = res;

    int32_t expBytes = (int32_t)(m->pageCnt * (uint32_t)VELA_PAGE_BYTES);
    uint32_t curState = __atomic_load_n(&m->state, __ATOMIC_ACQUIRE);
    if (curState != (uint32_t)slotIoInflight ||
        (uint32_t)(m->gen & 0xFFFFFFFFu) != cqeGen ||
        res != expBytes) {
        m->gen++;
        m->verified = 0;
        __atomic_store_n(&m->state, (uint32_t)slotQuarantined, __ATOMIC_RELEASE);
        r->ioFailCnt++;
        r->quarantineCnt++;
        return 0;
    }

    r->ioBytesRead += (uint64_t)expBytes;
    __atomic_store_n(&m->state, (uint32_t)slotVerifying, __ATOMIC_RELEASE);
    *outOk = 1;
    return 0;
}

int velaRingVerifySlot(VelaRing *r, uint32_t slotIdx, const MerkleTree *tree,
                       const uint8_t rootHash[VELA_HASH_BYTES], bool doDmaSync) {
    if (!r || !r->initialized || slotIdx >= r->nSlots || !tree || !rootHash) return -1;
    SlotMeta *m = &r->meta[slotIdx];
    if (__atomic_load_n(&m->state, __ATOMIC_ACQUIRE) != (uint32_t)slotVerifying) return -1;

    const DmaArena *slab = &r->slabs[m->slabIdx];
    if (doDmaSync) {
        if (dmaArenaSync(slab, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ) != 0) {
            m->gen++;
            m->verified = 0;
            __atomic_store_n(&m->state, (uint32_t)slotQuarantined, __ATOMIC_RELEASE);
            __atomic_fetch_add(&r->verifyFailCnt, 1, __ATOMIC_RELAXED);
            __atomic_fetch_add(&r->quarantineCnt, 1, __ATOMIC_RELAXED);
            return -1;
        }
    }

    const uint8_t *base = velaRingSlotPtr(r, slotIdx);
    int bad = 0;
    for (uint32_t p = 0; p < m->pageCnt; p++) {
        uint64_t pageIdx = m->pageIdx + (uint64_t)p;
        uint8_t leaf[VELA_HASH_BYTES];
        merkleLeafHash(pageIdx, base + (size_t)p * VELA_PAGE_BYTES, leaf);
        MerkleProof proof;
        if (merkleExtractProof(tree, pageIdx, &proof) != 0 ||
            !merkleVerifyProof(leaf, &proof, rootHash)) {
            bad = 1;
            break;
        }
    }

    if (doDmaSync) {
        if (dmaArenaSync(slab, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ) != 0) bad = 1;
    }

    if (bad) {
        m->gen++;
        m->verified = 0;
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
    if (!r || !r->initialized || slotIdx >= r->nSlots) return -1;
    SlotMeta *m = &r->meta[slotIdx];
    if (__atomic_load_n(&m->state, __ATOMIC_ACQUIRE) != (uint32_t)slotGpuReady || m->verified != 1) {
        return -1;
    }
    m->tlTarget = tlTarget;
    __atomic_store_n(&m->state, (uint32_t)slotGpuInflight, __ATOMIC_RELEASE);
    return 0;
}

int velaRingReleaseSlot(VelaRing *r, uint32_t slotIdx) {
    if (!r || !r->initialized || slotIdx >= r->nSlots) return -1;
    SlotMeta *m = &r->meta[slotIdx];
    uint32_t st = __atomic_load_n(&m->state, __ATOMIC_ACQUIRE);
    if (st != (uint32_t)slotGpuReady && st != (uint32_t)slotGpuInflight) return -1;
    m->gen++;
    m->verified = 0;
    __atomic_store_n(&m->state, (uint32_t)slotFree, __ATOMIC_RELEASE);
    return 0;
}

int velaRingReclaimQuarantined(VelaRing *r, uint32_t slotIdx) {
    if (!r || !r->initialized || slotIdx >= r->nSlots) return -1;
    SlotMeta *m = &r->meta[slotIdx];
    if (__atomic_load_n(&m->state, __ATOMIC_ACQUIRE) != (uint32_t)slotQuarantined) return -1;
    m->gen++;
    m->verified = 0;
    __atomic_store_n(&m->state, (uint32_t)slotFree, __ATOMIC_RELEASE);
    return 0;
}
