#ifndef VELA_PIPE_H
#define VELA_PIPE_H

#include "velaFormat.h"
#include "velaRing.h"
#include "velaIndex.h"
#include "velaTopK.h"
#include "velaVk.h"
#include <stdbool.h>
#include <stdint.h>

typedef struct {
    void (*onThreadEnter)(uint32_t tid, int role, void *ctx); /* role: 0=gpu, 1=io, 2=verify */
    void (*onThreadExit)(uint32_t tid, int role, void *ctx);
    void *ctx;
} VelaPipeHooks;

typedef struct {
    uint64_t pagesProcessed;
    uint64_t vecsScored;
    double   elapsedMs;
    double   scanMiBS;
    double   effectiveGmacS;
} VelaPipeStats;

/* 3-stage overlapped pipeline: NVMe io_uring O_DIRECT -> SHA-NI RFC 9162 -> Vega 3 Vulkan Top-K. */
int velaPipeScanRerankEx(VelaVkEngine *vk, VelaRing *ring, int shardFd, const VelaMeta *meta,
                         const uint8_t *queries, uint32_t nQueries, uint32_t k,
                         int nVerifyWorkers, bool verify,
                         const VelaPipeHooks *hooksOpt,
                         VelaTopK *outTopKPerQ, VelaPipeStats *outStats);

int velaPipeScanRerank(VelaVkEngine *vk, VelaRing *ring, int shardFd, const VelaMeta *meta,
                       const uint8_t *queries, uint32_t nQueries, uint32_t k,
                       int nVerifyWorkers, bool verify,
                       VelaTopK *outTopKPerQ, VelaPipeStats *outStats);

/* Rerank an arbitrary (possibly shuffled) list of candidate page indices via zero-copy VelaRing + Vega 3.
   If proofOutPathOpt != NULL, emits a canonical sorted offline .vprf proof bundle. */
int velaPipeCandRerankEx(VelaVkEngine *vk, VelaRing *ring, int shardFd, const VelaMeta *meta,
                         const VelaIndex *idxOpt, uint32_t nProbeOpt,
                         const uint64_t *candPages, uint32_t nCandPages,
                         const uint8_t *queryVec, uint32_t k,
                         const char *proofOutPathOpt, VelaTopK *outTopK);

int velaPipeCandRerank(VelaVkEngine *vk, VelaRing *ring, int shardFd, const VelaMeta *meta,
                       const uint64_t *candPages, uint32_t nCandPages,
                       const uint8_t *queryVec, uint32_t k,
                       const char *proofOutPathOpt, VelaTopK *outTopK);

#endif
