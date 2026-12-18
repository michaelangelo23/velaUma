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

/* Initialize headless RADV Vulkan 1.3 device with DMA-BUF, FOREIGN_EXT, FP16, and timeline semaphores. */
int velaVkInitDevice(VkCtx *ctx);

/* Initialize compute pipelines (INT4_FP16x2 + INT8_FP32), timeline semaphore, and in-flight job pools. */
int  velaVkInit(const VkCtx *ctx, const char *shaderDir, uint32_t maxPagesPerSlot, VelaVkEngine *out);
void velaVkDestroy(VelaVkEngine *e);

/* Submit verified (or explicitly unverified ablation) ring slot directly to Vega 3 via DMA-BUF zero-copy. */
int velaVkSubmitSlot(VelaVkEngine *e, VelaRing *r, uint32_t fmt, uint32_t slotIdx,
                     uint64_t baseDocId, uint32_t nVecs, const uint8_t *queries, uint32_t nQueries,
                     bool requireVerified, uint32_t *outJobIdx);

/* Wait on timeline semaphore, merge exact INT32 scores into topKPerQ[], and release slot with real tlDone. */
int velaVkWaitAndMerge(VelaVkEngine *e, VelaRing *r, uint32_t jobIdx, uint64_t nVecsTotal,
                       VelaTopK *topKPerQ);

/* POSIX staging helper for baseline comparison (copies host buf -> staging VkBuffer -> Vega 3 -> TopK). */
int velaVkScoreHostStaging(VelaVkEngine *e, uint32_t fmt, const uint8_t *hostVecs,
                           uint64_t baseDocId, uint32_t nVecs, uint64_t nVecsTotal,
                           const uint8_t *queries, uint32_t nQueries,
                           VkBufObj *stagingBuf, void *stagingMap, VelaTopK *topKPerQ);

#endif
