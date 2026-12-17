#ifndef VK_CTX_H
#define VK_CTX_H

#include <vulkan/vulkan.h>
#include <stdint.h>
#include <stdbool.h>

typedef struct {
    VkInstance                       inst;
    VkPhysicalDevice                 physDev;
    VkDevice                         dev;
    VkQueue                          queue;
    VkCommandPool                    cmdPool;
    uint32_t                         qFam;
    uint32_t                         tsValidBits;
    float                            tsPeriodNs;
    VkPhysicalDeviceProperties       devProps;
    VkPhysicalDeviceMemoryProperties memProps;
} VkCtx;

typedef struct {
    VkBuffer       buf;
    VkDeviceMemory mem;
    VkDeviceSize   bytes;
    uint32_t       memTypeIdx;
} VkBufObj;

/* Init headless RADV Vulkan 1.3+ context with optional device pNext feature chain. */
int vkCtxInitWithFeatures(VkCtx *ctx, const char **devExts, uint32_t extCnt,
                          const void *pNextFeatures);

/* Init headless RADV Vulkan 1.3+ context with compute+transfer queue & timestamps. */
int vkCtxInit(VkCtx *ctx, const char **devExts, uint32_t extCnt);

/* Cleanly release Vulkan device, command pool, and instance. */
void vkCtxDestroy(VkCtx *ctx);

/* Pick first memory type matching req flags and excluding avoid flags; -1 if none. */
int vkCtxFindMemType(const VkCtx *ctx, uint32_t typeBits,
                     VkMemoryPropertyFlags req, VkMemoryPropertyFlags avoid);

/* Allocate buffer + device memory with explicit property constraints. */
int vkCtxAllocBuf(const VkCtx *ctx, VkDeviceSize bytes, VkBufferUsageFlags usage,
                  VkMemoryPropertyFlags req, VkMemoryPropertyFlags avoid, VkBufObj *out);

void vkCtxFreeBuf(const VkCtx *ctx, VkBufObj *obj);

/* Convert GPU timestamp delta to nanoseconds, handling timestampValidBits wrap. */
double vkCtxTsDeltaNs(const VkCtx *ctx, uint64_t t0, uint64_t t1);

#endif
