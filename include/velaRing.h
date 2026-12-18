#ifndef VELA_RING_H
#define VELA_RING_H

#include "dmaArena.h"
#include "velaShaNi.h"
#include "velaTypes.h"
#include <liburing.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t           nSlabs;        /* 1..VELA_MAX_SLABS */
    size_t             slabBytes;     /* multiple of pagesPerSlot * 4096 */
    uint32_t           pagesPerSlot;  /* e.g. 1 (4 KiB), 16 (64 KiB), 64 (256 KiB) */
    uint32_t           queueDepth;    /* io_uring entries (e.g. 32..128) */
    VkBufferUsageFlags usage;         /* e.g. STORAGE_BUFFER | TRANSFER_SRC */
    bool               sqPoll;
} VelaRingCfg;

typedef struct {
    DmaArena        slabs[VELA_MAX_SLABS];
    bool            slabCoherent[VELA_MAX_SLABS];
    pthread_mutex_t syncMu[VELA_MAX_SLABS];
    bool            syncMuInit[VELA_MAX_SLABS];
    uint32_t        nSlabs;
    size_t          slabBytes;
    uint32_t        pagesPerSlot;
    uint32_t        slotBytes;
    uint32_t        slotsPerSlab;
    uint32_t        nSlots;
    uint64_t        ringId;
    SlotMeta       *meta;
    struct io_uring ring;
    int             regShardFd;
    bool            fileReg;
    bool            ringInit;
    bool            bufsReg;
    bool            initialized;
    uint32_t        nextHint;
    uint64_t        ioBytesRead;
    uint64_t        verifiedPages;
    uint64_t        ioFailCnt;
    uint64_t        verifyFailCnt;
    uint64_t        quarantineCnt;
} VelaRing;

#define VELA_RING_INIT { .slabs = { DMA_ARENA_INIT, DMA_ARENA_INIT }, .regShardFd = -1 }

int  velaRingInit(const VkCtx *ctx, const VelaRingCfg *cfg, VelaRing *out);
void velaRingDestroy(const VkCtx *ctx, VelaRing *r);

/* Optional IOSQE_FIXED_FILE registration for a shard FD (reduces per-I/O kernel fdget overhead). */
int  velaRingRegisterFile(VelaRing *r, int shardFd);
void velaRingUnregisterFile(VelaRing *r);

uint8_t *velaRingSlotPtr(const VelaRing *r, uint32_t slotIdx);

int velaRingAcquireSlot(VelaRing *r, uint32_t *outSlot);
int velaRingPrepRead(VelaRing *r, uint32_t slotIdx, int shardFd, uint64_t startPage, uint32_t nPages);
int velaRingSubmitAll(VelaRing *r, uint32_t expectedSqes, uint32_t *outSubmitted);
int velaRingReapOne(VelaRing *r, uint32_t *outSlot, int *outOk);
int velaRingReapBatch(VelaRing *r, uint32_t *outSlots, int *outOks, uint32_t maxBatch, uint32_t *outCnt);

/* Verify all nPages in slotIdx against RFC 9162 Merkle tree + rootHash using 64-page subtree batching when aligned. */
int velaRingVerifySlot(VelaRing *r, uint32_t slotIdx, const MerkleTree *tree,
                       const uint8_t rootHash[VELA_HASH_BYTES], bool doDmaSync);

int velaRingMarkGpuInflight(VelaRing *r, uint32_t slotIdx, uint64_t tlTarget);
int velaRingMarkGpuInflightUnverified(VelaRing *r, uint32_t slotIdx, uint64_t tlTarget);
int velaRingReleaseSlot(VelaRing *r, uint32_t slotIdx, uint64_t tlCompleted);
int velaRingReleaseUnverified(VelaRing *r, uint32_t slotIdx);
int velaRingQuarantineSlot(VelaRing *r, uint32_t slotIdx);
int velaRingCopyVerifiedSlot(VelaRing *r, uint32_t slotIdx, void *dst, size_t len);
int velaRingReclaimQuarantined(VelaRing *r, uint32_t slotIdx);

#endif
