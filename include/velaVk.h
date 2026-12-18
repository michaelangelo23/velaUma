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
    VkDescriptorSet descSet;
    VkBufObj        qBuf;
    void           *qMap;
    VkBufObj        outBuf;
    int32_t        *outMap;
    uint32_t        ringSlotIdx;
    uint32_t        nVecs;
    uint32_t        nQueries;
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
    VkSemaphore           tlSem;
    uint64_t              nextTl;
    uint32_t              maxVecsPerSlot;
    VelaVkJob             jobs[VELA_VK_MAX_INFLIGHT];
    bool                  initialized;
} VelaVkEngine;

int  velaVkInitDevice(VkCtx *ctx);
int  velaVkInit(const VkCtx *ctx, const char *shaderDir, uint32_t maxPagesPerSlot, VelaVkEngine *out);
void velaVkDestroy(VelaVkEngine *e);

/* Submit verified (or explicitly unverified ablation) ring slot directly to Vega 3 via DMA-BUF zero-copy.
   Records command buffer before marking slotGpuInflight so pre-submit errors never strand a ring slot. */
int velaVkSubmitSlot(VelaVkEngine *e, VelaRing *r, uint32_t fmt, uint32_t slotIdx,
                     uint64_t baseDocId, uint32_t nVecs, const uint8_t *queries, uint32_t nQueries,
                     bool requireVerified, uint32_t *outJobIdx);

/* Wait on timeline semaphore, merge exact INT32 scores into topKPerQ[], and release slot with real tlDone. */
int velaVkWaitAndMerge(VelaVkEngine *e, VelaRing *r, uint32_t jobIdx, uint64_t nVecsTotal,
                       VelaTopK *topKPerQ);

/* Abort helper: calls vkDeviceWaitIdle and cleanly quarantines/clears all active GPU jobs. */
void velaVkDrainAbort(VelaVkEngine *e, VelaRing *r);

/* Async staging helpers (for pipelined double-buffered POSIX+staging baseline; refuses if ring jobs active). */
int velaVkSubmitStaging(VelaVkEngine *e, uint32_t jobSlot, uint32_t fmt,
                        const VkBufObj *stagingBuf, uint64_t baseDocId, uint32_t nVecs,
                        const uint8_t *queries, uint32_t nQueries);
int velaVkWaitStagingMerge(VelaVkEngine *e, uint32_t jobSlot, uint64_t nVecsTotal,
                           VelaTopK *topKPerQ);

#endif
