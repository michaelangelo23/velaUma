#include "gateStats.h"
#include "vkCtx.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static const double EPS = 1e-5;

static int approxEq(double a, double b) {
    return fabs(a - b) < EPS;
}

static long readVmRssKb(void) {
    FILE *fp = fopen("/proc/self/status", "r");
    if (!fp) return -1;
    char line[128];
    long rss = -1;
    while (fgets(line, sizeof(line), fp)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            sscanf(line + 6, "%ld", &rss);
            break;
        }
    }
    fclose(fp);
    return rss;
}

static int testStatsBasic(void) {
    const double vals[5] = {10.0, 20.0, 30.0, 40.0, 50.0};
    StatSummary s;
    if (calcStats(vals, 5, &s) != 0) return -1;
    if (!approxEq(s.median, 30.0) || !approxEq(s.mean, 30.0)) return -1;
    if (!approxEq(s.minVal, 10.0) || !approxEq(s.maxVal, 50.0)) return -1;
    if (s.ciLo >= s.mean || s.ciHi <= s.mean) return -1;
    return 0;
}

static int testStatsEdges(void) {
    StatSummary s;
    if (calcStats(NULL, 3, &s) == 0) return -1;
    if (calcStats((const double[]){1.0}, 0, &s) == 0) return -1;
    if (calcStats((const double[]){1.0}, 1, NULL) == 0) return -1;

    const double single[1] = {42.0};
    if (calcStats(single, 1, &s) != 0) return -1;
    if (!approxEq(s.median, 42.0) || !approxEq(s.stdDev, 0.0)) return -1;

    const double evenVals[4] = {4.0, 1.0, 3.0, 2.0};
    if (calcStats(evenVals, 4, &s) != 0) return -1;
    if (!approxEq(s.median, 2.5)) return -1;
    return 0;
}

static int testTsWrap(void) {
    VkCtx c32 = { .tsValidBits = 32, .tsPeriodNs = 40.0f };
    double d32 = vkCtxTsDeltaNs(&c32, 0xFFFFFFF0ULL, 0x00000010ULL);
    if (!approxEq(d32, 32.0 * 40.0)) return -1;

    VkCtx c64 = { .tsValidBits = 64, .tsPeriodNs = 25.0f };
    double d64 = vkCtxTsDeltaNs(&c64, ~0ULL - 9ULL, 10ULL);
    if (!approxEq(d64, 20.0 * 25.0)) return -1;
    return 0;
}

static int testMemTypePicker(void) {
    VkCtx c = {0};
    c.memProps.memoryTypeCount = 3;
    c.memProps.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    c.memProps.memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    c.memProps.memoryTypes[2].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

    int wc = vkCtxFindMemType(&c, 0x7u,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    int cached = vkCtxFindMemType(&c, 0x7u,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
    int none = vkCtxFindMemType(&c, 0x1u, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
    if (wc != 1 || cached != 2 || none != -1) return -1;
    if (vkCtxFindMemType(NULL, 0x7u, 0, 0) != -1) return -1;
    return 0;
}

static int testVkGuardAndAllocLoop(void) {
    /* Null / zero-size fail-fast guards */
    if (vkCtxInit(NULL, NULL, 0) == 0) return -1;

    VkCtx ctx;
    if (vkCtxInit(&ctx, NULL, 0) != 0) return -1;

    VkBufObj b = {0};
    if (vkCtxAllocBuf(&ctx, 0, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0, 0, &b) == 0) {
        vkCtxDestroy(&ctx);
        return -1;
    }

    /* Audit all live RADV memory types for Gates G2/G3 */
    printf("[NOTE] Live RADV memory types (%u total):\n", ctx.memProps.memoryTypeCount);
    for (uint32_t i = 0; i < ctx.memProps.memoryTypeCount; i++) {
        VkMemoryType mt = ctx.memProps.memoryTypes[i];
        VkDeviceSize heapMb = ctx.memProps.memoryHeaps[mt.heapIndex].size / (1024 * 1024);
        printf("  type[%2u] heap=%u (%4llu MiB) flags=0x%02x [%s%s%s%s]\n",
               i, mt.heapIndex, (unsigned long long)heapMb, mt.propertyFlags,
               (mt.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)  ? "DEV "  : "",
               (mt.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)  ? "HVIS " : "",
               (mt.propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? "HCOH " : "",
               (mt.propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)   ? "HCAC " : "");
    }

    /* 20x allocate/free 16 MiB loop to verify no VRAM/GTT/RSS leak */
    const VkMemoryPropertyFlags req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    long rssWarm = 0;
    for (int i = 0; i < 20; i++) {
        if (vkCtxAllocBuf(&ctx, 16 * 1024 * 1024, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, req, 0, &b) != 0) {
            vkCtxDestroy(&ctx);
            return -1;
        }
        vkCtxFreeBuf(&ctx, &b);
        vkCtxFreeBuf(&ctx, &b); /* Double-free safety check */
        if (i == 2) rssWarm = readVmRssKb();
    }
    long rssEnd = readVmRssKb();
    printf("[NOTE] 20x 16MiB alloc/free loop RSS: warm=%ld KiB -> end=%ld KiB (delta=%+ld KiB)\n",
           rssWarm, rssEnd, rssEnd - rssWarm);
    if (rssEnd - rssWarm > 4096) {
        vkCtxDestroy(&ctx);
        return -1;
    }

    vkCtxDestroy(&ctx);
    vkCtxDestroy(&ctx); /* Double-destroy safety check */
    return 0;
}

int main(void) {
    if (testStatsBasic() != 0)          { fprintf(stderr, "[FAIL] testStatsBasic\n"); return 1; }
    if (testStatsEdges() != 0)          { fprintf(stderr, "[FAIL] testStatsEdges\n"); return 1; }
    if (testTsWrap() != 0)              { fprintf(stderr, "[FAIL] testTsWrap\n"); return 1; }
    if (testMemTypePicker() != 0)       { fprintf(stderr, "[FAIL] testMemTypePicker\n"); return 1; }
    if (testVkGuardAndAllocLoop() != 0) { fprintf(stderr, "[FAIL] testVkGuardAndAllocLoop\n"); return 1; }
    printf("[PASS] testCore: 5/5 unit + live Vulkan integration/leak tests passed\n");
    return 0;
}
