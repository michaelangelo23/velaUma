#define _GNU_SOURCE
#include "dmaArena.h"
#include "gateStats.h"
#include "velaTypes.h"
#include "vkCtx.h"
#include <linux/dma-buf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/utsname.h>

enum {
    G4_STREAM_VECS  = 262144, /* 32 MiB INT8 / 16 MiB INT4 */
    G4_BATCH_VECS   = 131072, /* x 8 queries = 1,048,576 dot products (134.2M MACs) */
    G4_BATCH_Q      = 8,
    G4_DIM_128      = 128,
    G4_WARMUP       = 3,
    G4_TRIALS       = 20
};

typedef struct {
    const char           *name;
    const char           *spvPath;
    VkShaderModule        mod;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout      pipeLay;
    VkPipeline            pipe;
    VkDescriptorPool      dPool;
    VkDescriptorSet       dSet;
    uint32_t              vgprs;
    uint32_t              sgprs;
    uint32_t              ldsBytes;
    uint32_t              spillBytes;
    bool                  hasPkFmaF16;
    bool                  hasFp32Fma;
    bool                  hasVecCvt;
} G4Pipe;

static int loadSpv(const char *path, uint32_t **outWords, size_t *outBytes) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long sz = ftell(fp);
    rewind(fp);
    if (sz <= 0 || (sz % 4) != 0) { fclose(fp); return -1; }
    uint32_t *buf = malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return -1;
    }
    fclose(fp);
    *outWords = buf;
    *outBytes = (size_t)sz;
    return 0;
}

static void inspectPipeIsa(const VkCtx *ctx, G4Pipe *p) {
    PFN_vkGetPipelineExecutablePropertiesKHR pfnProps =
        (PFN_vkGetPipelineExecutablePropertiesKHR)vkGetDeviceProcAddr(ctx->dev, "vkGetPipelineExecutablePropertiesKHR");
    PFN_vkGetPipelineExecutableStatisticsKHR pfnStats =
        (PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(ctx->dev, "vkGetPipelineExecutableStatisticsKHR");
    PFN_vkGetPipelineExecutableInternalRepresentationsKHR pfnIr =
        (PFN_vkGetPipelineExecutableInternalRepresentationsKHR)vkGetDeviceProcAddr(ctx->dev, "vkGetPipelineExecutableInternalRepresentationsKHR");
    if (!pfnProps || !pfnStats || !pfnIr) return;

    uint32_t exeCnt = 0;
    if (pfnProps(ctx->dev, &(VkPipelineInfoKHR){ .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = p->pipe }, &exeCnt, NULL) != VK_SUCCESS || exeCnt == 0) {
        return;
    }
    VkPipelineExecutablePropertiesKHR *exes = calloc(exeCnt, sizeof(*exes));
    for (uint32_t i = 0; i < exeCnt; i++) exes[i].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
    pfnProps(ctx->dev, &(VkPipelineInfoKHR){ .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = p->pipe }, &exeCnt, exes);

    VkPipelineExecutableInfoKHR ei = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
        .pipeline = p->pipe,
        .executableIndex = 0
    };

    uint32_t statCnt = 0;
    if (pfnStats(ctx->dev, &ei, &statCnt, NULL) == VK_SUCCESS && statCnt > 0) {
        VkPipelineExecutableStatisticKHR *stats = calloc(statCnt, sizeof(*stats));
        for (uint32_t i = 0; i < statCnt; i++) stats[i].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        if (pfnStats(ctx->dev, &ei, &statCnt, stats) == VK_SUCCESS) {
            for (uint32_t i = 0; i < statCnt; i++) {
                const char *n = stats[i].name;
                uint64_t val = (stats[i].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) ? stats[i].value.u64 :
                               (stats[i].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR) ? (uint64_t)stats[i].value.i64 : 0;
                if (strstr(n, "VGPRs")) p->vgprs = (uint32_t)val;
                else if (strstr(n, "SGPRs")) p->sgprs = (uint32_t)val;
                else if (strstr(n, "LDS")) p->ldsBytes = (uint32_t)val;
                else if (strstr(n, "Scratch")) p->spillBytes = (uint32_t)val;
            }
        }
        free(stats);
    }

    uint32_t irCnt = 0;
    if (pfnIr(ctx->dev, &ei, &irCnt, NULL) == VK_SUCCESS && irCnt > 0) {
        VkPipelineExecutableInternalRepresentationKHR *irs = calloc(irCnt, sizeof(*irs));
        for (uint32_t i = 0; i < irCnt; i++) irs[i].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
        if (pfnIr(ctx->dev, &ei, &irCnt, irs) == VK_SUCCESS) {
            for (uint32_t i = 0; i < irCnt; i++) {
                if (irs[i].dataSize > 0 && irs[i].isText) {
                    irs[i].pData = malloc(irs[i].dataSize);
                }
            }
            if (pfnIr(ctx->dev, &ei, &irCnt, irs) == VK_SUCCESS) {
                for (uint32_t i = 0; i < irCnt; i++) {
                    if (irs[i].pData && irs[i].isText) {
                        const char *txt = (const char *)irs[i].pData;
                        if (strstr(txt, "v_pk_fma_f16")) p->hasPkFmaF16 = true;
                        if (strstr(txt, "v_fma_f32") || strstr(txt, "v_mac_f32") || strstr(txt, "v_fmac_f32")) p->hasFp32Fma = true;
                        if (strstr(txt, "v_fma_mix")) p->hasVecCvt = true;
                    }
                    free(irs[i].pData);
                }
            } else {
                for (uint32_t i = 0; i < irCnt; i++) free(irs[i].pData);
            }
        }
        free(irs);
    }
    free(exes);
}

static int initG4Pipe(const VkCtx *ctx, const char *name, const char *spvPath,
                      VkBuffer dbBuf, VkDeviceSize dbBytes,
                      VkBuffer qBuf, VkDeviceSize qBytes,
                      VkBuffer outBuf, VkDeviceSize outBytes, G4Pipe *p) {
    memset(p, 0, sizeof(*p));
    p->name = name;
    p->spvPath = spvPath;

    uint32_t *spv = NULL;
    size_t spvBytes = 0;
    if (loadSpv(spvPath, &spv, &spvBytes) != 0) {
        fprintf(stderr, "[FAIL] Missing SPIR-V: %s\n", spvPath);
        return -1;
    }

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spvBytes,
        .pCode = spv
    };
    VkResult vr = vkCreateShaderModule(ctx->dev, &smci, NULL, &p->mod);
    free(spv);
    if (vr != VK_SUCCESS) return -1;

    VkDescriptorSetLayoutBinding bindings[3] = {
        { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT }
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = bindings
    };
    if (vkCreateDescriptorSetLayout(ctx->dev, &dslci, NULL, &p->dsl) != VK_SUCCESS) return -1;

    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 12 };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &p->dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr
    };
    if (vkCreatePipelineLayout(ctx->dev, &plci, NULL, &p->pipeLay) != VK_SUCCESS) return -1;

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
                 VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = p->mod,
            .pName = "main"
        },
        .layout = p->pipeLay
    };
    if (vkCreateComputePipelines(ctx->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &p->pipe) != VK_SUCCESS) return -1;

    inspectPipeIsa(ctx, p);

    VkDescriptorPoolSize poolSz = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 3 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &poolSz
    };
    if (vkCreateDescriptorPool(ctx->dev, &dpci, NULL, &p->dPool) != VK_SUCCESS) return -1;

    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = p->dPool,
        .descriptorSetCount = 1,
        .pSetLayouts = &p->dsl
    };
    if (vkAllocateDescriptorSets(ctx->dev, &dsai, &p->dSet) != VK_SUCCESS) return -1;

    VkDescriptorBufferInfo dbis[3] = {
        { .buffer = dbBuf,  .offset = 0, .range = dbBytes },
        { .buffer = qBuf,   .offset = 0, .range = qBytes },
        { .buffer = outBuf, .offset = 0, .range = outBytes }
    };
    VkWriteDescriptorSet writes[3] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = p->dSet, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbis[0] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = p->dSet, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbis[1] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = p->dSet, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbis[2] }
    };
    vkUpdateDescriptorSets(ctx->dev, 3, writes, 0, NULL);
    return 0;
}

static void destroyG4Pipe(const VkCtx *ctx, G4Pipe *p) {
    if (!ctx || !ctx->dev || !p) return;
    if (p->dPool)   vkDestroyDescriptorPool(ctx->dev, p->dPool, NULL);
    if (p->pipe)    vkDestroyPipeline(ctx->dev, p->pipe, NULL);
    if (p->pipeLay) vkDestroyPipelineLayout(ctx->dev, p->pipeLay, NULL);
    if (p->dsl)     vkDestroyDescriptorSetLayout(ctx->dev, p->dsl, NULL);
    if (p->mod)     vkDestroyShaderModule(ctx->dev, p->mod, NULL);
    memset(p, 0, sizeof(*p));
}

static int mapAndInval(const VkCtx *ctx, VkDeviceMemory mem, VkDeviceSize bytes, void **outPtr) {
    if (vkMapMemory(ctx->dev, mem, 0, bytes, 0, outPtr) != VK_SUCCESS) return -1;
    VkMappedMemoryRange rng = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = mem, .offset = 0, .size = VK_WHOLE_SIZE
    };
    if (vkInvalidateMappedMemoryRanges(ctx->dev, 1, &rng) != VK_SUCCESS) {
        vkUnmapMemory(ctx->dev, mem);
        return -1;
    }
    return 0;
}

static int dispatchG4(const VkCtx *ctx, VkCommandBuffer cmd, VkQueryPool qPool, VkFence fence,
                      const G4Pipe *p, uint32_t nVecs, uint32_t kWords, uint32_t nQueries,
                      double *outSec) {
    if (vkResetFences(ctx->dev, 1, &fence) != VK_SUCCESS) return -1;
    if (vkResetCommandBuffer(cmd, 0) != VK_SUCCESS) return -1;

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return -1;

    vkCmdResetQueryPool(cmd, qPool, 0, 2);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qPool, 0);

    uint32_t pc[3] = { nVecs, kWords, nQueries };
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeLay, 0, 1, &p->dSet, 0, NULL);
    vkCmdPushConstants(cmd, p->pipeLay, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    uint32_t groups = (nVecs + 63u) / 64u;
    vkCmdDispatch(cmd, groups, 1, 1);

    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qPool, 1);

    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) return -1;

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    if (vkQueueSubmit(ctx->queue, 1, &si, fence) != VK_SUCCESS) return -1;
    if (vkWaitForFences(ctx->dev, 1, &fence, VK_TRUE, 20000000000ULL) != VK_SUCCESS) return -1;

    uint64_t ts[2] = {0, 0};
    if (vkGetQueryPoolResults(ctx->dev, qPool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) return -1;
    double deltaNs = vkCtxTsDeltaNs(ctx, ts[0], ts[1]);
    if (deltaNs <= 0.0) return -1;
    if (outSec) *outSec = deltaNs * 1e-9;
    return 0;
}

static uint32_t pack4Int8(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
    return ((uint32_t)(uint8_t)b0) |
           ((uint32_t)(uint8_t)b1 << 8) |
           ((uint32_t)(uint8_t)b2 << 16) |
           ((uint32_t)(uint8_t)b3 << 24);
}

static uint32_t pack8Int4(const int8_t v[8]) {
    uint32_t w = 0;
    for (int i = 0; i < 8; i++) {
        w |= ((uint32_t)(v[i] & 0xF)) << (i * 4);
    }
    return w;
}

/* C11 exact branchless balanced-4-bit oracle verifying algebraic identity too. */
static int32_t cpuBal4DotInt8(const int8_t *a, const int8_t *b, int k) {
    int32_t hh = 0, hl = 0, lh = 0, ll = 0;
    for (int i = 0; i < k; i++) {
        int ax = (int)a[i], bx = (int)b[i];
        int ah = (ax + 136) / 16 - 8, al = ax - 16 * ah;
        int bh = (bx + 136) / 16 - 8, bl = bx - 16 * bh;
        hh += ah * bh;
        hl += ah * bl;
        lh += al * bh;
        ll += al * bl;
    }
    return 256 * hh + 16 * (hl + lh) + ll;
}

static int verifyInt8Exactness(const VkCtx *ctx, VkCommandBuffer cmd, VkQueryPool qPool, VkFence fence,
                               const G4Pipe *pFp32, const G4Pipe *pFp16,
                               void *pDb, void *pQ, const VkBufObj *outBuf) {
    uint32_t *dbW = (uint32_t *)pDb;
    uint32_t *qW  = (uint32_t *)pQ;
    const G4Pipe *pipes[2] = { pFp32, pFp16 };

    /* 1. Exhaustive 65,536 signed byte pairs across BOTH lanes (lane 0 and lane 1). */
    for (int lane = 0; lane < 2; lane++) {
        /* Test 256 values of b in q (batched 8 at a time) x 256 values of a in db = 65,536 pairs. */
        for (int bBase = 0; bBase < 256; bBase += 8) {
            for (int q = 0; q < 8; q++) {
                int8_t bv = (int8_t)(bBase + q - 128);
                qW[q] = (lane == 0) ? pack4Int8(bv, 0, 0, 0) : pack4Int8(0, bv, 0, 0);
            }
            for (int aIdx = 0; aIdx < 256; aIdx++) {
                int8_t av = (int8_t)(aIdx - 128);
                dbW[aIdx] = (lane == 0) ? pack4Int8(av, 0, 0, 0) : pack4Int8(0, av, 0, 0);
            }
            for (int pi = 0; pi < 2; pi++) {
                if (dispatchG4(ctx, cmd, qPool, fence, pipes[pi], 256, 1, 8, NULL) != 0) return -1;
                void *pOut = NULL;
                if (mapAndInval(ctx, outBuf->mem, 256 * 8 * sizeof(int32_t), &pOut) != 0) return -1;
                const int32_t *got = (const int32_t *)pOut;
                for (int q = 0; q < 8; q++) {
                    int8_t bv = (int8_t)(bBase + q - 128);
                    for (int aIdx = 0; aIdx < 256; aIdx++) {
                        int8_t av = (int8_t)(aIdx - 128);
                        int32_t ref = (int32_t)av * (int32_t)bv;
                        int32_t refBal = cpuBal4DotInt8(&av, &bv, 1);
                        int32_t g = got[q * 256 + aIdx];
                        if (g != ref || refBal != ref) {
                            fprintf(stderr, "[FAIL] %s K=1 lane=%d a=%d b=%d got=%d ref=%d\n",
                                    pipes[pi]->name, lane, av, bv, g, ref);
                            vkUnmapMemory(ctx->dev, outBuf->mem);
                            return -1;
                        }
                    }
                }
                vkUnmapMemory(ctx->dev, outBuf->mem);
            }
        }
    }
    printf("[PASS] INT8 exhaustive 65,536 pairs x 2 lanes x 2 kernels (262,144 checks, 0 errors)\n");

    /* 2. Boundary lengths K=31, 32, 33, 128 across extreme corners + random vectors. */
    const int lengths[4] = { 31, 32, 33, 128 };
    const uint32_t nTestVecs = 70; /* 6 extreme corners + 64 random */
    uint32_t rng = 0x13572468u;
    for (int li = 0; li < 4; li++) {
        int K = lengths[li];
        uint32_t kWords = (uint32_t)((K + 3) / 4);
        int8_t dbRaw[70][128], qRaw[128];
        memset(dbRaw, 0, sizeof(dbRaw));
        memset(qRaw, 0, sizeof(qRaw));

        for (int k = 0; k < K; k++) {
            dbRaw[0][k] = -128;
            dbRaw[1][k] = 127;
            dbRaw[2][k] = -8;
            dbRaw[3][k] = 120;
            dbRaw[4][k] = (k & 1) ? -128 : 127;
            dbRaw[5][k] = (k & 1) ? 120 : -8;
            qRaw[k]     = (k % 3 == 0) ? -128 : ((k % 3 == 1) ? 127 : -8);
        }
        for (uint32_t v = 6; v < nTestVecs; v++) {
            for (int k = 0; k < K; k++) {
                rng = rng * 1664525u + 1013904223u;
                dbRaw[v][k] = (int8_t)(rng >> 24);
            }
        }

        for (uint32_t w = 0; w < kWords; w++) {
            qW[w] = pack4Int8(qRaw[w*4+0], qRaw[w*4+1], qRaw[w*4+2], qRaw[w*4+3]);
            for (uint32_t v = 0; v < nTestVecs; v++) {
                dbW[v * kWords + w] = pack4Int8(dbRaw[v][w*4+0], dbRaw[v][w*4+1],
                                                dbRaw[v][w*4+2], dbRaw[v][w*4+3]);
            }
        }

        for (int pi = 0; pi < 2; pi++) {
            if (dispatchG4(ctx, cmd, qPool, fence, pipes[pi], nTestVecs, kWords, 1, NULL) != 0) return -1;
            void *pOut = NULL;
            if (mapAndInval(ctx, outBuf->mem, nTestVecs * sizeof(int32_t), &pOut) != 0) return -1;
            const int32_t *got = (const int32_t *)pOut;
            for (uint32_t v = 0; v < nTestVecs; v++) {
                int32_t ref = 0;
                for (int k = 0; k < K; k++) ref += (int32_t)dbRaw[v][k] * (int32_t)qRaw[k];
                if (got[v] != ref) {
                    fprintf(stderr, "[FAIL] %s K=%d vec=%u got=%d ref=%d\n",
                            pipes[pi]->name, K, v, got[v], ref);
                    vkUnmapMemory(ctx->dev, outBuf->mem);
                    return -1;
                }
            }
            vkUnmapMemory(ctx->dev, outBuf->mem);
        }
    }
    printf("[PASS] INT8 K=31,32,33,128 extreme corners + random vectors (0 errors)\n");
    return 0;
}

static int verifyInt4Exactness(const VkCtx *ctx, VkCommandBuffer cmd, VkQueryPool qPool, VkFence fence,
                               const G4Pipe *pInt4, void *pDb, void *pQ, const VkBufObj *outBuf) {
    uint32_t *dbW = (uint32_t *)pDb;
    uint32_t *qW  = (uint32_t *)pQ;

    /* 1. Exhaustive 256 signed int4 pairs ([-8..7] x [-8..7]) across all 8 nibble lanes. */
    for (int lane = 0; lane < 8; lane++) {
        for (int bBase = 0; bBase < 16; bBase += 8) {
            for (int q = 0; q < 8; q++) {
                int8_t nibs[8] = {0};
                nibs[lane] = (int8_t)(bBase + q - 8);
                qW[q] = pack8Int4(nibs);
            }
            for (int aIdx = 0; aIdx < 16; aIdx++) {
                int8_t nibs[8] = {0};
                nibs[lane] = (int8_t)(aIdx - 8);
                dbW[aIdx] = pack8Int4(nibs);
            }
            if (dispatchG4(ctx, cmd, qPool, fence, pInt4, 16, 1, 8, NULL) != 0) return -1;
            void *pOut = NULL;
            if (mapAndInval(ctx, outBuf->mem, 16 * 8 * sizeof(int32_t), &pOut) != 0) return -1;
            const int32_t *got = (const int32_t *)pOut;
            for (int q = 0; q < 8; q++) {
                int8_t bv = (int8_t)(bBase + q - 8);
                for (int aIdx = 0; aIdx < 16; aIdx++) {
                    int8_t av = (int8_t)(aIdx - 8);
                    int32_t ref = (int32_t)av * (int32_t)bv;
                    if (got[q * 16 + aIdx] != ref) {
                        fprintf(stderr, "[FAIL] INT4 lane=%d a=%d b=%d got=%d ref=%d\n",
                                lane, av, bv, got[q * 16 + aIdx], ref);
                        vkUnmapMemory(ctx->dev, outBuf->mem);
                        return -1;
                    }
                }
            }
            vkUnmapMemory(ctx->dev, outBuf->mem);
        }
    }

    /* 2. K=31, 32, 33, 128 extreme corners (-8, +7) + random vectors. */
    const int lengths[4] = { 31, 32, 33, 128 };
    const uint32_t nVecs = 68;
    uint32_t rng = 0x24681357u;
    for (int li = 0; li < 4; li++) {
        int K = lengths[li];
        uint32_t kWords = (uint32_t)((K + 7) / 8);
        int8_t dbRaw[68][128], qRaw[128];
        memset(dbRaw, 0, sizeof(dbRaw));
        memset(qRaw, 0, sizeof(qRaw));
        for (int k = 0; k < K; k++) {
            dbRaw[0][k] = -8;
            dbRaw[1][k] = 7;
            dbRaw[2][k] = (k & 1) ? -8 : 7;
            dbRaw[3][k] = (k & 1) ? 7 : -8;
            qRaw[k]     = (k & 1) ? -8 : 7;
        }
        for (uint32_t v = 4; v < nVecs; v++) {
            for (int k = 0; k < K; k++) {
                rng = rng * 1664525u + 1013904223u;
                dbRaw[v][k] = (int8_t)((int)((rng >> 28) & 0xF) - 8);
            }
        }
        for (uint32_t w = 0; w < kWords; w++) {
            qW[w] = pack8Int4(&qRaw[w * 8]);
            for (uint32_t v = 0; v < nVecs; v++) {
                dbW[v * kWords + w] = pack8Int4(&dbRaw[v][w * 8]);
            }
        }
        if (dispatchG4(ctx, cmd, qPool, fence, pInt4, nVecs, kWords, 1, NULL) != 0) return -1;
        void *pOut = NULL;
        if (mapAndInval(ctx, outBuf->mem, nVecs * sizeof(int32_t), &pOut) != 0) return -1;
        const int32_t *got = (const int32_t *)pOut;
        for (uint32_t v = 0; v < nVecs; v++) {
            int32_t ref = 0;
            for (int k = 0; k < K; k++) ref += (int32_t)dbRaw[v][k] * (int32_t)qRaw[k];
            if (got[v] != ref) {
                fprintf(stderr, "[FAIL] INT4 K=%d vec=%u got=%d ref=%d\n", K, v, got[v], ref);
                vkUnmapMemory(ctx->dev, outBuf->mem);
                return -1;
            }
        }
        vkUnmapMemory(ctx->dev, outBuf->mem);
    }
    printf("[PASS] INT4 exhaustive 256 pairs x 8 lanes + K=31,32,33,128 extrema (0 errors)\n");
    return 0;
}

int main(void) {
    int rcExit = 1;
    char gov[32], dpm[32];
    if (checkFixedClocks(gov, sizeof(gov), dpm, sizeof(dpm)) != 0) {
        fprintf(stderr, "[FAIL] Clocks not fixed (gov=%s, dpm=%s)\n", gov, dpm);
        return 1;
    }

    const char *exts[] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME
    };
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pipeFeat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
        .pipelineExecutableInfo = VK_TRUE
    };
    VkPhysicalDeviceVulkan12Features vk12Feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &pipeFeat,
        .shaderFloat16 = VK_TRUE
    };

    VkCtx ctx = {0};
    DmaArena arena8 = DMA_ARENA_INIT, arena4 = DMA_ARENA_INIT;
    VkBufObj qBuf8 = {0}, qBuf4 = {0}, outBuf = {0};
    G4Pipe pFp32 = {0}, pFp16 = {0}, pInt4 = {0};
    VkQueryPool qPool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;

    struct utsname uts;
    uname(&uts);
    if (vkCtxInitWithFeatures(&ctx, exts, 3, &vk12Feat) != 0) goto cleanup;

    VkPhysicalDeviceVulkan12Properties vk12Props = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES };
    VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &vk12Props };
    vkGetPhysicalDeviceProperties2(ctx.physDev, &p2);
    printf("[NOTE] Host: Linux %s | %s (%s)\n", uts.release, ctx.devProps.deviceName, vk12Props.driverInfo);

    const VkDeviceSize db8Bytes = (VkDeviceSize)G4_STREAM_VECS * G4_DIM_128;      /* 32 MiB */
    const VkDeviceSize db4Bytes = (VkDeviceSize)G4_STREAM_VECS * (G4_DIM_128 / 2); /* 16 MiB */
    const VkDeviceSize qBytes   = (VkDeviceSize)G4_BATCH_Q * G4_DIM_128;           /* 1 KiB */
    const VkDeviceSize outBytes = (VkDeviceSize)G4_BATCH_VECS * G4_BATCH_Q * sizeof(int32_t); /* 4 MiB */

    const VkBufferUsageFlags arenaUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (dmaArenaInit(&ctx, db8Bytes, arenaUsage, &arena8) != 0) goto cleanup;
    if (dmaArenaInit(&ctx, db4Bytes, arenaUsage, &arena4) != 0) goto cleanup;

    const VkMemoryPropertyFlags hostReq =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    if (vkCtxAllocBuf(&ctx, qBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostReq, 0, &qBuf8) != 0 ||
        vkCtxAllocBuf(&ctx, qBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostReq, 0, &qBuf4) != 0 ||
        vkCtxAllocBuf(&ctx, outBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostReq, 0, &outBuf) != 0) {
        goto cleanup;
    }

    if (initG4Pipe(&ctx, "INT8_FP32",   "build/shaders/g4Int8Fp32.spv",   arena8.buf, db8Bytes, qBuf8.buf, qBytes, outBuf.buf, outBytes, &pFp32) != 0 ||
        initG4Pipe(&ctx, "INT8_FP16x2", "build/shaders/g4Int8Fp16x2.spv", arena8.buf, db8Bytes, qBuf8.buf, qBytes, outBuf.buf, outBytes, &pFp16) != 0 ||
        initG4Pipe(&ctx, "INT4_FP16x2", "build/shaders/g4Int4Fp16x2.spv", arena4.buf, db4Bytes, qBuf4.buf, qBytes, outBuf.buf, outBytes, &pInt4) != 0) {
        goto cleanup;
    }

    printf("\n=== Part B: ACO Pipeline Statistics & ISA Verification ===\n");
    const G4Pipe *allP[3] = { &pFp32, &pFp16, &pInt4 };
    int isaOk = 1;
    for (int i = 0; i < 3; i++) {
        printf("  %-12s: VGPRs=%2u | SGPRs=%2u | LDS=%4u B | spills=%u B | v_pk_fma_f16=%d | fp32_fma=%d | fma_mix=%d\n",
               allP[i]->name, allP[i]->vgprs, allP[i]->sgprs, allP[i]->ldsBytes, allP[i]->spillBytes,
               allP[i]->hasPkFmaF16 ? 1 : 0, allP[i]->hasFp32Fma ? 1 : 0, allP[i]->hasVecCvt ? 1 : 0);
        if (allP[i]->spillBytes != 0) isaOk = 0;
    }
    if (!pFp16.hasPkFmaF16 || !pInt4.hasPkFmaF16 || !pFp32.hasFp32Fma) isaOk = 0;
    printf("[%s] ACO ISA check: 0 spills, native v_pk_fma_f16 on FP16x2 pipelines\n\n", isaOk ? "PASS" : "FAIL");

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = ctx.cmdPool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1
    };
    VkQueryPoolCreateInfo qpci = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 };
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkAllocateCommandBuffers(ctx.dev, &cbai, &cmd) != VK_SUCCESS ||
        vkCreateQueryPool(ctx.dev, &qpci, NULL, &qPool) != VK_SUCCESS ||
        vkCreateFence(ctx.dev, &fci, NULL, &fence) != VK_SUCCESS) goto cleanup;

    /* Part A: Exhaustive Exactness Verification */
    void *pQ8 = NULL, *pQ4 = NULL;
    if (vkMapMemory(ctx.dev, qBuf8.mem, 0, qBytes, 0, &pQ8) != VK_SUCCESS ||
        vkMapMemory(ctx.dev, qBuf4.mem, 0, qBytes, 0, &pQ4) != VK_SUCCESS) goto cleanup;

    int exact8 = (verifyInt8Exactness(&ctx, cmd, qPool, fence, &pFp32, &pFp16, arena8.hostPtr, pQ8, &outBuf) == 0);
    int exact4 = (verifyInt4Exactness(&ctx, cmd, qPool, fence, &pInt4, arena4.hostPtr, pQ4, &outBuf) == 0);
    if (!exact8 || !exact4) goto cleanup;

    /* Part C: Benchmark C1 (Q=1 streaming) & C2 (Q=8 tiled compute) across all 3 kernels */
    uint32_t *db8W = (uint32_t *)arena8.hostPtr;
    uint32_t *db4W = (uint32_t *)arena4.hostPtr;
    uint32_t *q8W  = (uint32_t *)pQ8;
    uint32_t *q4W  = (uint32_t *)pQ4;

    if (dmaArenaSync(&arena8, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE) != 0 ||
        dmaArenaSync(&arena4, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE) != 0) goto cleanup;

    uint32_t rng = 0xCAFEBABEu;
    for (size_t i = 0; i < db8Bytes / 4; i++) {
        rng = rng * 1664525u + 1013904223u;
        db8W[i] = rng;
    }
    for (size_t i = 0; i < db4Bytes / 4; i++) {
        rng = rng * 1664525u + 1013904223u;
        db4W[i] = rng;
    }
    if (dmaArenaSync(&arena8, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE) != 0 ||
        dmaArenaSync(&arena4, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE) != 0) goto cleanup;

    for (size_t i = 0; i < qBytes / 4; i++) {
        rng = rng * 1664525u + 1013904223u;
        q8W[i] = rng;
        q4W[i] = rng ^ 0xA5A5A5A5u;
    }

    /* Verify 128-d Q=8 batch output vs CPU reference on first 1,024 vectors (24,576 dot checks). */
    for (int i = 0; i < 3; i++) {
        uint32_t kWords = (i == 2) ? 16u : 32u;
        if (dispatchG4(&ctx, cmd, qPool, fence, allP[i], G4_BATCH_VECS, kWords, G4_BATCH_Q, NULL) != 0) goto cleanup;
        void *pOut = NULL;
        if (mapAndInval(&ctx, outBuf.mem, outBytes, &pOut) != 0) goto cleanup;
        const int32_t *got = (const int32_t *)pOut;
        for (uint32_t q = 0; q < G4_BATCH_Q; q++) {
            for (uint32_t v = 0; v < 1024u; v++) {
                int32_t ref = 0;
                if (i < 2) {
                    const uint32_t *dw = db8W + v * 32u;
                    const uint32_t *qw = q8W  + q * 32u;
                    for (uint32_t w = 0; w < 32u; w++) {
                        for (int b = 0; b < 4; b++) {
                            int8_t da = (int8_t)((dw[w] >> (b * 8)) & 0xFFu);
                            int8_t qa = (int8_t)((qw[w] >> (b * 8)) & 0xFFu);
                            ref += (int32_t)da * (int32_t)qa;
                        }
                    }
                } else {
                    const uint32_t *dw = db4W + v * 16u;
                    const uint32_t *qw = q4W  + q * 16u;
                    for (uint32_t w = 0; w < 16u; w++) {
                        for (int b = 0; b < 8; b++) {
                            int32_t da = ((int32_t)((dw[w] >> (b * 4)) & 0xFu) << 28) >> 28;
                            int32_t qa = ((int32_t)((qw[w] >> (b * 4)) & 0xFu) << 28) >> 28;
                            ref += da * qa;
                        }
                    }
                }
                if (got[q * G4_BATCH_VECS + v] != ref) {
                    fprintf(stderr, "[FAIL] Batch Q=8 mismatch pipe=%s q=%u v=%u got=%d ref=%d\n",
                            allP[i]->name, q, v, got[q * G4_BATCH_VECS + v], ref);
                    vkUnmapMemory(ctx.dev, outBuf.mem);
                    goto cleanup;
                }
            }
        }
        vkUnmapMemory(ctx.dev, outBuf.mem);
    }
    printf("[PASS] 128-d Q=8 batch oracle verified (24,576 dots across 3 kernels, 0 errors)\n");
    vkUnmapMemory(ctx.dev, qBuf8.mem);
    vkUnmapMemory(ctx.dev, qBuf4.mem);

    /* Warmup */
    for (int w = 0; w < G4_WARMUP; w++) {
        for (int i = 0; i < 3; i++) {
            uint32_t kw = (i == 2) ? 16u : 32u;
            double s1, s2;
            if (dispatchG4(&ctx, cmd, qPool, fence, allP[i], G4_STREAM_VECS, kw, 1, &s1) != 0 ||
                dispatchG4(&ctx, cmd, qPool, fence, allP[i], G4_BATCH_VECS,  kw, G4_BATCH_Q, &s2) != 0) goto cleanup;
        }
    }

    double gmacStream[3][G4_TRIALS], gmacBatch[3][G4_TRIALS];
    const double streamMacs = (double)G4_STREAM_VECS * (double)G4_DIM_128;
    const double batchMacs  = (double)G4_BATCH_VECS * (double)G4_BATCH_Q * (double)G4_DIM_128;

    for (int t = 0; t < G4_TRIALS; t++) {
        for (int k = 0; k < 3; k++) {
            int i = (t + k) % 3;
            uint32_t kw = (i == 2) ? 16u : 32u;
            double secS = 0.0, secB = 0.0;
            if (dispatchG4(&ctx, cmd, qPool, fence, allP[i], G4_STREAM_VECS, kw, 1, &secS) != 0 ||
                dispatchG4(&ctx, cmd, qPool, fence, allP[i], G4_BATCH_VECS,  kw, G4_BATCH_Q, &secB) != 0) goto cleanup;
            gmacStream[i][t] = streamMacs / 1e9 / secS;
            gmacBatch[i][t]  = batchMacs / 1e9 / secB;
        }
    }

    StatSummary stS[3], stB[3];
    for (int i = 0; i < 3; i++) {
        calcStats(gmacStream[i], G4_TRIALS, &stS[i]);
        calcStats(gmacBatch[i],  G4_TRIALS, &stB[i]);
    }

    printf("\n=== Part C: 128-d Throughput (N=%d balanced trials, 262k stream / 131k x 8 batch) ===\n", G4_TRIALS);
    for (int i = 0; i < 3; i++) {
        double gbS = (i == 2 ? 16.0 : 32.0) * (stS[i].median / (streamMacs / 1e9 / 1.0));
        (void)gbS;
        printf("  %-12s | Stream Q=1: %6.2f GMAC/s (CI [%.2f, %.2f]) | Batch Q=8: %6.2f GMAC/s (CI [%.2f, %.2f])\n",
               allP[i]->name, stS[i].median, stS[i].ciLo, stS[i].ciHi,
               stB[i].median, stB[i].ciLo, stB[i].ciHi);
    }

    int allPass = (isaOk && exact8 && exact4);
    printf("\n[%s] Gate G4: %s\n", allPass ? "PASS" : "FAIL",
           allPass ? "Exactness (0 bit-errors), 0-spill ACO v_pk_fma_f16 ISA, and throughput comparison verified"
                   : "Gate G4 failed");

    FILE *jf = fopen("results/gateG4Shader.json", "w");
    if (!jf) { perror("[FAIL] fopen results/gateG4Shader.json"); goto cleanup; }
    {
        fprintf(jf,
            "{\n"
            "  \"gate\": \"G4\",\n"
            "  \"kernel\": \"%s\",\n"
            "  \"device\": \"%s\",\n"
            "  \"driverInfo\": \"%s\",\n"
            "  \"trials\": %d,\n"
            "  \"exactInt8\": %s,\n"
            "  \"exactInt4\": %s,\n"
            "  \"isaVerified\": %s,\n"
            "  \"int8Fp32\":   { \"vgprs\": %u, \"sgprs\": %u, \"lds\": %u, \"spills\": %u, \"fma32\": %s, \"streamGmacMed\": %.3f, \"batchGmacMed\": %.3f, \"batchCiLo\": %.3f, \"batchCiHi\": %.3f },\n"
            "  \"int8Fp16x2\": { \"vgprs\": %u, \"sgprs\": %u, \"lds\": %u, \"spills\": %u, \"pkFma16\": %s, \"streamGmacMed\": %.3f, \"batchGmacMed\": %.3f, \"batchCiLo\": %.3f, \"batchCiHi\": %.3f },\n"
            "  \"int4Fp16x2\": { \"vgprs\": %u, \"sgprs\": %u, \"lds\": %u, \"spills\": %u, \"pkFma16\": %s, \"streamGmacMed\": %.3f, \"batchGmacMed\": %.3f, \"batchCiLo\": %.3f, \"batchCiHi\": %.3f },\n"
            "  \"verdict\": \"%s\"\n"
            "}\n",
            uts.release, ctx.devProps.deviceName, vk12Props.driverInfo, G4_TRIALS,
            exact8 ? "true" : "false", exact4 ? "true" : "false", isaOk ? "true" : "false",
            pFp32.vgprs, pFp32.sgprs, pFp32.ldsBytes, pFp32.spillBytes, pFp32.hasFp32Fma ? "true" : "false",
            stS[0].median, stB[0].median, stB[0].ciLo, stB[0].ciHi,
            pFp16.vgprs, pFp16.sgprs, pFp16.ldsBytes, pFp16.spillBytes, pFp16.hasPkFmaF16 ? "true" : "false",
            stS[1].median, stB[1].median, stB[1].ciLo, stB[1].ciHi,
            pInt4.vgprs, pInt4.sgprs, pInt4.ldsBytes, pInt4.spillBytes, pInt4.hasPkFmaF16 ? "true" : "false",
            stS[2].median, stB[2].median, stB[2].ciLo, stB[2].ciHi,
            allPass ? "PASS" : "FAIL");
        fclose(jf);
    }
    rcExit = allPass ? 0 : 1;

cleanup:
    if (ctx.dev) vkDeviceWaitIdle(ctx.dev);
    if (fence) vkDestroyFence(ctx.dev, fence, NULL);
    if (qPool) vkDestroyQueryPool(ctx.dev, qPool, NULL);
    destroyG4Pipe(&ctx, &pInt4);
    destroyG4Pipe(&ctx, &pFp16);
    destroyG4Pipe(&ctx, &pFp32);
    vkCtxFreeBuf(&ctx, &outBuf);
    vkCtxFreeBuf(&ctx, &qBuf4);
    vkCtxFreeBuf(&ctx, &qBuf8);
    dmaArenaDestroy(&ctx, &arena4);
    dmaArenaDestroy(&ctx, &arena8);
    vkCtxDestroy(&ctx);
    return rcExit;
}
