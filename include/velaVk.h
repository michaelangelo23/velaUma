#ifndef VELA_VK_H
#define VELA_VK_H

#include "velaFormat.h"
#include "velaRing.h"
#include "velaTopK.h"
#include "vkCtx.h"
#include <stdbool.h>
#include <stdint.h>

enum {
    VELA_VK_MAX_INFLIGHT = 4,
    VELA_VK_MAX_QUERIES  = 8
};

typedef struct {
    VkCommandBuffer cmd;
    VkDescriptorSet slabDesc[VELA_MAX_SLABS]; /* static slab binding (zero per-submit vkUpdateDescriptorSets) */
    VkDescriptorSet dynDesc;                  /* used for staging baseline only */
    VkBufObj        outBuf;
    int32_t        *outMap;
    uint32_t        ringSlotIdx;
    uint32_t        nVecs;
    uint32_t        nQueries;
    uint32_t        vpp;
    uint32_t        nPages;
    uint64_t        baseDocId;
    uint64_t        tlTarget;
    bool            active;
    bool            isStaging;
} VelaVkJob;

typedef struct {
    const VkCtx          *ctx;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout      pipeLayout;
    VkPipeline            pipeInt4;
    VkPipeline            pipeInt8;
    VkDescriptorPool      descPool;
    VkBufObj              qBuf;               /* shared query buffer uploaded once per scan */
    void                 *qMap;
    uint32_t              qFmt;
    uint32_t              qDim;
    uint32_t              qCount;
    VkSemaphore           tlSem;
    uint64_t              nextTl;
    uint32_t              maxVecsPerSlot;
    uint64_t              boundRingId;
    VelaVkJob             jobs[VELA_VK_MAX_INFLIGHT];
    bool                  initialized;
} VelaVkEngine;

int  velaVkInitDevice(VkCtx *ctx);
int  velaVkInit(const VkCtx *ctx, const char *shaderDir, uint32_t maxPagesPerSlot, VelaVkEngine *out);
void velaVkDestroy(VelaVkEngine *e);

/* Bind VelaRing slab VkBuffers statically once (eliminates per-submit vkUpdateDescriptorSets). */
int velaVkBindRing(VelaVkEngine *e, const VelaRing *r);

/* Upload query batch once before a scan/rerank (eliminates per-submit query memcpy & dirty snoops). */
int velaVkUploadQueries(VelaVkEngine *e, uint32_t fmt, uint32_t dim, const uint8_t *queries, uint32_t nQueries);

/* Submit verified (or unverified ablation) ring slot directly to Vega 3 via static slab descriptors. */
int velaVkSubmitSlot(VelaVkEngine *e, VelaRing *r, uint32_t fmt, uint32_t dim, uint32_t slotIdx,
                     uint64_t baseDocId, uint32_t nPages, bool requireVerified, uint32_t *outJobIdx);

/* Wait on timeline semaphore, merge exact INT32 scores via AVX2 scanner, and release slot with tlDone. */
int velaVkWaitAndMerge(VelaVkEngine *e, VelaRing *r, uint32_t jobIdx, uint64_t nVecsTotal,
                       VelaTopK *topKPerQ);

/* Wait on timeline semaphore and merge arbitrary page-mapped scores (coalesced batched candidate rerank). */
int velaVkWaitAndMergePages(VelaVkEngine *e, VelaRing *r, uint32_t jobIdx,
                            const uint64_t *pageIds, uint32_t nPages, uint64_t nVecsTotal,
                            VelaTopK *topKPerQ);

void velaVkDrainAbort(VelaVkEngine *e, VelaRing *r);

/* Async staging helpers (for pipelined double-buffered POSIX+staging & io_uring+staging baselines). */
int velaVkSubmitStaging(VelaVkEngine *e, uint32_t jobSlot, uint32_t fmt, uint32_t dim,
                        const VkBufObj *stagingBuf, uint64_t baseDocId, uint32_t nPages);
int velaVkWaitStagingMerge(VelaVkEngine *e, uint32_t jobSlot, uint64_t nVecsTotal,
                           VelaTopK *topKPerQ);

#endif
