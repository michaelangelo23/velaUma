#include "vkCtx.h"
#include <stdio.h>
#include <string.h>

enum {
    VK_MAX_DEVS = 8,
    VK_MAX_QFAMS = 16
};

static int pickRadvDev(VkInstance inst, VkPhysicalDevice *outDev,
                       VkPhysicalDeviceProperties *outProps) {
    uint32_t devCnt = VK_MAX_DEVS;
    VkPhysicalDevice devs[VK_MAX_DEVS];
    if (vkEnumeratePhysicalDevices(inst, &devCnt, devs) != VK_SUCCESS || devCnt == 0) {
        return -1;
    }
    for (uint32_t i = 0; i < devCnt; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            continue;
        }
        *outDev = devs[i];
        *outProps = p;
        return 0;
    }
    return -1;
}

static int pickQueueFam(VkPhysicalDevice physDev, uint32_t *outFam, uint32_t *outTsBits) {
    uint32_t famCnt = VK_MAX_QFAMS;
    VkQueueFamilyProperties fams[VK_MAX_QFAMS];
    vkGetPhysicalDeviceQueueFamilyProperties(physDev, &famCnt, fams);

    const VkQueueFlags need = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    for (uint32_t i = 0; i < famCnt; i++) {
        if ((fams[i].queueFlags & need) == need && fams[i].timestampValidBits > 0) {
            *outFam = i;
            *outTsBits = fams[i].timestampValidBits;
            return 0;
        }
    }
    return -1;
}

int vkCtxInitWithFeatures(VkCtx *ctx, const char **devExts, uint32_t extCnt,
                          const void *pNextFeatures) {
    if (!ctx) return -1;
    memset(ctx, 0, sizeof(*ctx));

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "velaUma",
        .apiVersion = VK_API_VERSION_1_3
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app
    };
    if (vkCreateInstance(&ici, NULL, &ctx->inst) != VK_SUCCESS) {
        fprintf(stderr, "[FAIL] vkCreateInstance failed\n");
        return -1;
    }
    if (pickRadvDev(ctx->inst, &ctx->physDev, &ctx->devProps) != 0) {
        fprintf(stderr, "[FAIL] No non-CPU Vulkan device found\n");
        vkCtxDestroy(ctx);
        return -1;
    }
    if (pickQueueFam(ctx->physDev, &ctx->qFam, &ctx->tsValidBits) != 0) {
        fprintf(stderr, "[FAIL] No compute+transfer queue with timestamps found\n");
        vkCtxDestroy(ctx);
        return -1;
    }

    ctx->tsPeriodNs = ctx->devProps.limits.timestampPeriod;
    vkGetPhysicalDeviceMemoryProperties(ctx->physDev, &ctx->memProps);

    float qPrio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = ctx->qFam,
        .queueCount = 1,
        .pQueuePriorities = &qPrio
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = pNextFeatures,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = extCnt,
        .ppEnabledExtensionNames = devExts
    };
    if (vkCreateDevice(ctx->physDev, &dci, NULL, &ctx->dev) != VK_SUCCESS) {
        fprintf(stderr, "[FAIL] vkCreateDevice failed\n");
        vkCtxDestroy(ctx);
        return -1;
    }
    vkGetDeviceQueue(ctx->dev, ctx->qFam, 0, &ctx->queue);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = ctx->qFam
    };
    if (vkCreateCommandPool(ctx->dev, &cpci, NULL, &ctx->cmdPool) != VK_SUCCESS) {
        fprintf(stderr, "[FAIL] vkCreateCommandPool failed\n");
        vkCtxDestroy(ctx);
        return -1;
    }
    return 0;
}

int vkCtxInit(VkCtx *ctx, const char **devExts, uint32_t extCnt) {
    return vkCtxInitWithFeatures(ctx, devExts, extCnt, NULL);
}

void vkCtxDestroy(VkCtx *ctx) {
    if (!ctx) return;
    if (ctx->dev) {
        vkDeviceWaitIdle(ctx->dev);
        if (ctx->cmdPool) vkDestroyCommandPool(ctx->dev, ctx->cmdPool, NULL);
        vkDestroyDevice(ctx->dev, NULL);
    }
    if (ctx->inst) vkDestroyInstance(ctx->inst, NULL);
    memset(ctx, 0, sizeof(*ctx));
}

int vkCtxFindMemType(const VkCtx *ctx, uint32_t typeBits,
                     VkMemoryPropertyFlags req, VkMemoryPropertyFlags avoid) {
    if (!ctx) return -1;
    for (uint32_t i = 0; i < ctx->memProps.memoryTypeCount; i++) {
        if ((typeBits & (1u << i)) == 0) continue;
        VkMemoryPropertyFlags fl = ctx->memProps.memoryTypes[i].propertyFlags;
        if ((fl & req) == req && (fl & avoid) == 0) {
            return (int)i;
        }
    }
    return -1;
}

int vkCtxAllocBuf(const VkCtx *ctx, VkDeviceSize bytes, VkBufferUsageFlags usage,
                  VkMemoryPropertyFlags req, VkMemoryPropertyFlags avoid, VkBufObj *out) {
    if (!ctx || !out || bytes == 0) return -1;
    memset(out, 0, sizeof(*out));

    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = bytes,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    if (vkCreateBuffer(ctx->dev, &bci, NULL, &out->buf) != VK_SUCCESS) return -1;

    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(ctx->dev, out->buf, &mr);
    int mt = vkCtxFindMemType(ctx, mr.memoryTypeBits, req, avoid);
    if (mt < 0) {
        vkDestroyBuffer(ctx->dev, out->buf, NULL);
        memset(out, 0, sizeof(*out));
        return -1;
    }

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = (uint32_t)mt
    };
    if (vkAllocateMemory(ctx->dev, &mai, NULL, &out->mem) != VK_SUCCESS ||
        vkBindBufferMemory(ctx->dev, out->buf, out->mem, 0) != VK_SUCCESS) {
        vkCtxFreeBuf(ctx, out);
        return -1;
    }
    out->bytes = bytes;
    out->memTypeIdx = (uint32_t)mt;
    return 0;
}

void vkCtxFreeBuf(const VkCtx *ctx, VkBufObj *obj) {
    if (!ctx || !ctx->dev || !obj) return;
    if (obj->buf) vkDestroyBuffer(ctx->dev, obj->buf, NULL);
    if (obj->mem) vkFreeMemory(ctx->dev, obj->mem, NULL);
    memset(obj, 0, sizeof(*obj));
}

double vkCtxTsDeltaNs(const VkCtx *ctx, uint64_t t0, uint64_t t1) {
    uint64_t mask = (ctx->tsValidBits >= 64) ? ~0ULL : ((1ULL << ctx->tsValidBits) - 1ULL);
    uint64_t ticks = (t1 - t0) & mask;
    return (double)ticks * (double)ctx->tsPeriodNs;
}
