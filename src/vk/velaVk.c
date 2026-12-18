#define _GNU_SOURCE
#include "velaVk.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t nVecs;
    uint32_t kWords;
    uint32_t nQueries;
} VelaPushConst;

int velaVkInitDevice(VkCtx *ctx) {
    const char *exts[] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME
    };
    VkPhysicalDeviceVulkan12Features feat12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .shaderFloat16 = VK_TRUE,
        .timelineSemaphore = VK_TRUE
    };
    return vkCtxInitWithFeatures(ctx, exts, 3, &feat12);
}

static int loadShaderModule(VkDevice dev, const char *path, VkShaderModule *outMod) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long sz = ftell(fp);
    if (sz <= 0 || (sz & 3L) != 0 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -1; }
    uint32_t *code = malloc((size_t)sz);
    if (!code) { fclose(fp); return -1; }
    if (fread(code, 1, (size_t)sz, fp) != (size_t)sz) { free(code); fclose(fp); return -1; }
    fclose(fp);

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = (size_t)sz,
        .pCode = code
    };
    VkResult vr = vkCreateShaderModule(dev, &smci, NULL, outMod);
    free(code);
    return (vr == VK_SUCCESS) ? 0 : -1;
}

static int createComputePipe(VkDevice dev, VkPipelineLayout layout, const char *spvPath, VkPipeline *outPipe) {
    VkShaderModule mod = VK_NULL_HANDLE;
    if (loadShaderModule(dev, spvPath, &mod) != 0) return -1;
    VkComputePipelineCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = mod,
            .pName = "main"
        },
        .layout = layout
    };
    VkResult vr = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, NULL, outPipe);
    vkDestroyShaderModule(dev, mod, NULL);
    return (vr == VK_SUCCESS) ? 0 : -1;
}

int velaVkInit(const VkCtx *ctx, const char *shaderDir, uint32_t maxPagesPerSlot, VelaVkEngine *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!ctx || !ctx->dev || !shaderDir || maxPagesPerSlot == 0 || maxPagesPerSlot > 1024) return -1;

    VkDeviceSize minAlign = ctx->devProps.limits.minStorageBufferOffsetAlignment;
    if (minAlign == 0 || ((VkDeviceSize)VELA_PAGE_BYTES % minAlign) != 0) return -1;

    out->ctx = ctx;
    out->maxVecsPerSlot = maxPagesPerSlot * (uint32_t)VELA_ROWS_PAGE_INT4;
    out->nextTl = 1;
    out->initialized = true;

    VkDescriptorSetLayoutBinding binds[3] = {
        { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT }
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3, .pBindings = binds
    };
    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(VelaPushConst)
    };
    if (vkCreateDescriptorSetLayout(ctx->dev, &dslci, NULL, &out->dsl) != VK_SUCCESS) {
        velaVkDestroy(out); return -1;
    }

    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &out->dsl,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr
    };
    if (vkCreatePipelineLayout(ctx->dev, &plci, NULL, &out->pipeLayout) != VK_SUCCESS) {
        velaVkDestroy(out); return -1;
    }

    char spvInt4[512], spvInt8[512];
    if (snprintf(spvInt4, sizeof(spvInt4), "%s/g4Int4Fp16x2.spv", shaderDir) >= (int)sizeof(spvInt4) ||
        snprintf(spvInt8, sizeof(spvInt8), "%s/g4Int8Fp32.spv",   shaderDir) >= (int)sizeof(spvInt8)) {
        velaVkDestroy(out); return -1;
    }
    if (createComputePipe(ctx->dev, out->pipeLayout, spvInt4, &out->pipeInt4) != 0 ||
        createComputePipe(ctx->dev, out->pipeLayout, spvInt8, &out->pipeInt8) != 0) {
        velaVkDestroy(out); return -1;
    }

    VkDescriptorPoolSize poolSz = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 3u * VELA_VK_MAX_INFLIGHT
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = VELA_VK_MAX_INFLIGHT, .poolSizeCount = 1, .pPoolSizes = &poolSz
    };
    if (vkCreateDescriptorPool(ctx->dev, &dpci, NULL, &out->descPool) != VK_SUCCESS) {
        velaVkDestroy(out); return -1;
    }

    VkSemaphoreTypeCreateInfo tlType = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue = 0
    };
    VkSemaphoreCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &tlType };
    if (vkCreateSemaphore(ctx->dev, &sci, NULL, &out->tlSem) != VK_SUCCESS) {
        velaVkDestroy(out); return -1;
    }

    VkMemoryPropertyFlags cachedReq =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    VkDeviceSize qBytes = (VkDeviceSize)VELA_VK_MAX_QUERIES * VELA_BYTES_VEC_INT8;
    VkDeviceSize oBytes = (VkDeviceSize)out->maxVecsPerSlot * VELA_VK_MAX_QUERIES * sizeof(int32_t);

    for (uint32_t i = 0; i < VELA_VK_MAX_INFLIGHT; i++) {
        VelaVkJob *j = &out->jobs[i];
        VkCommandBufferAllocateInfo cbai = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = ctx->cmdPool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1
        };
        VkDescriptorSetAllocateInfo dsai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = out->descPool, .descriptorSetCount = 1, .pSetLayouts = &out->dsl
        };
        if (vkAllocateCommandBuffers(ctx->dev, &cbai, &j->cmd) != VK_SUCCESS ||
            vkAllocateDescriptorSets(ctx->dev, &dsai, &j->descSet) != VK_SUCCESS ||
            vkCtxAllocBuf(ctx, qBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, cachedReq, 0, &j->qBuf) != 0 ||
            vkCtxAllocBuf(ctx, oBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, cachedReq, 0, &j->outBuf) != 0) {
            velaVkDestroy(out); return -1;
        }
        void *mp = NULL;
        if (vkMapMemory(ctx->dev, j->qBuf.mem, 0, qBytes, 0, &mp) != VK_SUCCESS) { velaVkDestroy(out); return -1; }
        j->qMap = mp;
        if (vkMapMemory(ctx->dev, j->outBuf.mem, 0, oBytes, 0, &mp) != VK_SUCCESS) { velaVkDestroy(out); return -1; }
        j->outMap = (int32_t *)mp;
    }
    return 0;
}

void velaVkDestroy(VelaVkEngine *e) {
    if (!e || !e->initialized) return;
    if (e->ctx && e->ctx->dev) {
        VkDevice dev = e->ctx->dev;
        vkDeviceWaitIdle(dev);
        for (uint32_t i = 0; i < VELA_VK_MAX_INFLIGHT; i++) {
            VelaVkJob *j = &e->jobs[i];
            if (j->cmd && e->ctx->cmdPool) vkFreeCommandBuffers(dev, e->ctx->cmdPool, 1, &j->cmd);
            if (j->qMap && j->qBuf.mem)     vkUnmapMemory(dev, j->qBuf.mem);
            if (j->outMap && j->outBuf.mem) vkUnmapMemory(dev, j->outBuf.mem);
            vkCtxFreeBuf(e->ctx, &j->outBuf);
            vkCtxFreeBuf(e->ctx, &j->qBuf);
        }
        if (e->tlSem)      vkDestroySemaphore(dev, e->tlSem, NULL);
        if (e->descPool)   vkDestroyDescriptorPool(dev, e->descPool, NULL);
        if (e->pipeInt8)   vkDestroyPipeline(dev, e->pipeInt8, NULL);
        if (e->pipeInt4)   vkDestroyPipeline(dev, e->pipeInt4, NULL);
        if (e->pipeLayout) vkDestroyPipelineLayout(dev, e->pipeLayout, NULL);
        if (e->dsl)        vkDestroyDescriptorSetLayout(dev, e->dsl, NULL);
    }
    memset(e, 0, sizeof(*e));
}

int velaVkSubmitSlot(VelaVkEngine *e, VelaRing *r, uint32_t fmt, uint32_t slotIdx,
                     uint64_t baseDocId, uint32_t nVecs, const uint8_t *queries, uint32_t nQueries,
                     bool requireVerified, uint32_t *outJobIdx) {
    if (!e || !e->initialized || !r || !r->initialized || !queries || !outJobIdx ||
        (fmt != VELA_FMT_INT4 && fmt != VELA_FMT_INT8) ||
        nVecs == 0 || nVecs > e->maxVecsPerSlot ||
        nQueries == 0 || nQueries > VELA_VK_MAX_QUERIES ||
        slotIdx >= r->nSlots) {
        return -1;
    }

    uint32_t vecBytes = (fmt == VELA_FMT_INT4) ? VELA_BYTES_VEC_INT4 : VELA_BYTES_VEC_INT8;
    uint32_t kWords   = (fmt == VELA_FMT_INT4) ? 16u : 32u;
    const SlotMeta *m = &r->meta[slotIdx];

    /* Pre-check state before recording commands so caller sees refusal without touching VK objects. */
    uint32_t curState = __atomic_load_n(&m->state, __ATOMIC_ACQUIRE);
    if (requireVerified) {
        if (curState != (uint32_t)slotGpuReady || m->verified != 1) return -1;
    } else {
        if (curState != (uint32_t)slotVerifying) return -1;
    }

    size_t slotLen = (size_t)m->pageCnt * (size_t)VELA_PAGE_BYTES;
    if ((size_t)nVecs * (size_t)vecBytes > slotLen) return -1;

    uint32_t jobIdx = VELA_VK_MAX_INFLIGHT;
    for (uint32_t i = 0; i < VELA_VK_MAX_INFLIGHT; i++) {
        if (!e->jobs[i].active) { jobIdx = i; break; }
    }
    if (jobIdx >= VELA_VK_MAX_INFLIGHT) return -1;

    VelaVkJob *j = &e->jobs[jobIdx];
    memcpy(j->qMap, queries, (size_t)nQueries * vecBytes);

    const DmaArena *slab = &r->slabs[m->slabIdx];
    VkDescriptorBufferInfo dbInfo  = { .buffer = slab->buf,     .offset = m->slotOff, .range = slotLen };
    VkDescriptorBufferInfo qInfo   = { .buffer = j->qBuf.buf,   .offset = 0, .range = (size_t)nQueries * vecBytes };
    VkDescriptorBufferInfo outInfo = { .buffer = j->outBuf.buf, .offset = 0, .range = (size_t)nQueries * nVecs * sizeof(int32_t) };

    VkWriteDescriptorSet writes[3] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = j->descSet, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbInfo },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = j->descSet, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &qInfo },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = j->descSet, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &outInfo }
    };
    vkUpdateDescriptorSets(e->ctx->dev, 3, writes, 0, NULL);

    if (vkResetCommandBuffer(j->cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    if (vkBeginCommandBuffer(j->cmd, &bi) != VK_SUCCESS) return -1;

    VkBufferMemoryBarrier acq = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
        .dstQueueFamilyIndex = e->ctx->qFam,
        .buffer = slab->buf,
        .offset = m->slotOff,
        .size   = slotLen
    };
    vkCmdPipelineBarrier(j->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 1, &acq, 0, NULL);

    VkPipeline pipe = (fmt == VELA_FMT_INT4) ? e->pipeInt4 : e->pipeInt8;
    VelaPushConst pc = { .nVecs = nVecs, .kWords = kWords, .nQueries = nQueries };
    vkCmdBindPipeline(j->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(j->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, e->pipeLayout, 0, 1, &j->descSet, 0, NULL);
    vkCmdPushConstants(j->cmd, e->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(j->cmd, (nVecs + 63u) / 64u, 1, 1);

    VkBufferMemoryBarrier rels[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .dstAccessMask = 0,
            .srcQueueFamilyIndex = e->ctx->qFam,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
            .buffer = slab->buf,
            .offset = m->slotOff,
            .size   = slotLen
        },
        {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = j->outBuf.buf,
            .offset = 0,
            .size   = (size_t)nQueries * nVecs * sizeof(int32_t)
        }
    };
    vkCmdPipelineBarrier(j->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                         0, 0, NULL, 2, rels, 0, NULL);
    if (vkEndCommandBuffer(j->cmd) != VK_SUCCESS) {
        (void)vkResetCommandBuffer(j->cmd, 0);
        return -1;
    }

    /* Mark slot GPU-inflight only after command buffer recording succeeds; quarantine on vkQueueSubmit error. */
    uint64_t tlTarget = e->nextTl++;
    int gateRc = requireVerified
        ? velaRingMarkGpuInflight(r, slotIdx, tlTarget)
        : velaRingMarkGpuInflightUnverified(r, slotIdx, tlTarget);
    if (gateRc != 0) return -1;

    VkTimelineSemaphoreSubmitInfo tlSi = {
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .signalSemaphoreValueCount = 1,
        .pSignalSemaphoreValues = &tlTarget
    };
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = &tlSi,
        .commandBufferCount = 1,
        .pCommandBuffers = &j->cmd,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &e->tlSem
    };
    if (vkQueueSubmit(e->ctx->queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) {
        velaRingQuarantineSlot(r, slotIdx);
        return -1;
    }

    j->ringSlotIdx = slotIdx;
    j->nVecs       = nVecs;
    j->nQueries    = nQueries;
    j->baseDocId   = baseDocId;
    j->tlTarget    = tlTarget;
    j->active      = true;
    j->isStaging   = false;
    *outJobIdx     = jobIdx;
    return 0;
}

int velaVkWaitAndMerge(VelaVkEngine *e, VelaRing *r, uint32_t jobIdx, uint64_t nVecsTotal,
                       VelaTopK *topKPerQ) {
    if (!e || !e->initialized || !r || jobIdx >= VELA_VK_MAX_INFLIGHT || !topKPerQ) return -1;
    VelaVkJob *j = &e->jobs[jobIdx];
    if (!j->active || j->isStaging) return -1;

    VkSemaphoreWaitInfo wi = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = 1,
        .pSemaphores = &e->tlSem,
        .pValues = &j->tlTarget
    };
    if (vkWaitSemaphores(e->ctx->dev, &wi, 10000000000ULL) != VK_SUCCESS) {
        return -1;
    }

    uint64_t tlDone = 0;
    if (vkGetSemaphoreCounterValue(e->ctx->dev, e->tlSem, &tlDone) != VK_SUCCESS ||
        tlDone < j->tlTarget) {
        return -1;
    }

    uint64_t valid = (j->baseDocId < nVecsTotal) ? (nVecsTotal - j->baseDocId) : 0;
    if (valid > j->nVecs) valid = j->nVecs;

    for (uint32_t q = 0; q < j->nQueries; q++) {
        const int32_t *scores = j->outMap + (size_t)q * j->nVecs;
        VelaTopK *tk = &topKPerQ[q];
        for (uint64_t v = 0; v < valid; v++) {
            velaTopKPush(tk, scores[v], j->baseDocId + v);
        }
    }

    if (velaRingReleaseSlot(r, j->ringSlotIdx, tlDone) != 0) {
        return -1;
    }
    j->active = false;
    j->isStaging = false;
    return 0;
}

void velaVkDrainAbort(VelaVkEngine *e, VelaRing *r) {
    if (!e || !e->initialized) return;
    if (e->ctx && e->ctx->dev) vkDeviceWaitIdle(e->ctx->dev);
    for (uint32_t i = 0; i < VELA_VK_MAX_INFLIGHT; i++) {
        if (e->jobs[i].active) {
            if (!e->jobs[i].isStaging && r && r->initialized) velaRingQuarantineSlot(r, e->jobs[i].ringSlotIdx);
            e->jobs[i].active = false;
            e->jobs[i].isStaging = false;
        }
    }
}

int velaVkSubmitStaging(VelaVkEngine *e, uint32_t jobSlot, uint32_t fmt,
                        const VkBufObj *stagingBuf, uint64_t baseDocId, uint32_t nVecs,
                        const uint8_t *queries, uint32_t nQueries) {
    if (!e || !e->initialized || !stagingBuf || !queries ||
        jobSlot >= VELA_VK_MAX_INFLIGHT || e->jobs[jobSlot].active ||
        (fmt != VELA_FMT_INT4 && fmt != VELA_FMT_INT8) ||
        nVecs == 0 || nVecs > e->maxVecsPerSlot ||
        nQueries == 0 || nQueries > VELA_VK_MAX_QUERIES) {
        return -1;
    }

    for (uint32_t i = 0; i < VELA_VK_MAX_INFLIGHT; i++) {
        if (e->jobs[i].active && !e->jobs[i].isStaging) return -1;
    }
    uint32_t vecBytes = (fmt == VELA_FMT_INT4) ? VELA_BYTES_VEC_INT4 : VELA_BYTES_VEC_INT8;
    uint32_t kWords   = (fmt == VELA_FMT_INT4) ? 16u : 32u;
    size_t dbBytes = (size_t)nVecs * vecBytes;
    if (dbBytes > stagingBuf->bytes) return -1;

    VelaVkJob *j = &e->jobs[jobSlot];
    memcpy(j->qMap, queries, (size_t)nQueries * vecBytes);

    VkDescriptorBufferInfo dbInfo  = { .buffer = stagingBuf->buf, .offset = 0, .range = dbBytes };
    VkDescriptorBufferInfo qInfo   = { .buffer = j->qBuf.buf,     .offset = 0, .range = (size_t)nQueries * vecBytes };
    VkDescriptorBufferInfo outInfo = { .buffer = j->outBuf.buf,   .offset = 0, .range = (size_t)nQueries * nVecs * sizeof(int32_t) };
    VkWriteDescriptorSet writes[3] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = j->descSet, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbInfo },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = j->descSet, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &qInfo },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = j->descSet, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &outInfo }
    };
    vkUpdateDescriptorSets(e->ctx->dev, 3, writes, 0, NULL);

    if (vkResetCommandBuffer(j->cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    if (vkBeginCommandBuffer(j->cmd, &bi) != VK_SUCCESS) return -1;

    VkPipeline pipe = (fmt == VELA_FMT_INT4) ? e->pipeInt4 : e->pipeInt8;
    VelaPushConst pc = { .nVecs = nVecs, .kWords = kWords, .nQueries = nQueries };
    vkCmdBindPipeline(j->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(j->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, e->pipeLayout, 0, 1, &j->descSet, 0, NULL);
    vkCmdPushConstants(j->cmd, e->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(j->cmd, (nVecs + 63u) / 64u, 1, 1);

    VkBufferMemoryBarrier outBar = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = j->outBuf.buf,
        .offset = 0,
        .size   = (size_t)nQueries * nVecs * sizeof(int32_t)
    };
    vkCmdPipelineBarrier(j->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 0, NULL, 1, &outBar, 0, NULL);
    if (vkEndCommandBuffer(j->cmd) != VK_SUCCESS) {
        (void)vkResetCommandBuffer(j->cmd, 0);
        return -1;
    }

    uint64_t tlTarget = e->nextTl++;
    VkTimelineSemaphoreSubmitInfo tlSi = {
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .signalSemaphoreValueCount = 1, .pSignalSemaphoreValues = &tlTarget
    };
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &tlSi,
        .commandBufferCount = 1, .pCommandBuffers = &j->cmd,
        .signalSemaphoreCount = 1, .pSignalSemaphores = &e->tlSem
    };
    if (vkQueueSubmit(e->ctx->queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) return -1;

    j->nVecs     = nVecs;
    j->nQueries  = nQueries;
    j->baseDocId = baseDocId;
    j->tlTarget  = tlTarget;
    j->active    = true;
    j->isStaging = true;
    return 0;
}

int velaVkWaitStagingMerge(VelaVkEngine *e, uint32_t jobSlot, uint64_t nVecsTotal,
                           VelaTopK *topKPerQ) {
    if (!e || !e->initialized || jobSlot >= VELA_VK_MAX_INFLIGHT || !topKPerQ) return -1;
    VelaVkJob *j = &e->jobs[jobSlot];
    if (!j->active || !j->isStaging) return -1;

    VkSemaphoreWaitInfo wi = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = 1, .pSemaphores = &e->tlSem, .pValues = &j->tlTarget
    };
    if (vkWaitSemaphores(e->ctx->dev, &wi, 10000000000ULL) != VK_SUCCESS) return -1;

    uint64_t valid = (j->baseDocId < nVecsTotal) ? (nVecsTotal - j->baseDocId) : 0;
    if (valid > j->nVecs) valid = j->nVecs;
    for (uint32_t q = 0; q < j->nQueries; q++) {
        const int32_t *scores = j->outMap + (size_t)q * j->nVecs;
        for (uint64_t v = 0; v < valid; v++) {
            velaTopKPush(&topKPerQ[q], scores[v], j->baseDocId + v);
        }
    }
    j->active = false;
    j->isStaging = false;
    return 0;
}
