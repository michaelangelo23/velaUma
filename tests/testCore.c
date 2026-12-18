#include "dmaArena.h"
#include "gateStats.h"
#include "velaTypes.h"
#include "velaBpfShared.h"
#include "vkCtx.h"
#include <dirent.h>
#include <linux/dma-buf.h>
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

static int countOpenFds(void) {
    DIR *d = opendir("/proc/self/fd");
    if (!d) return -1;
    int cnt = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] != '.') cnt++;
    }
    closedir(d);
    return cnt;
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
    if (vkCtxInit(NULL, NULL, 0) == 0) return -1;
    VkCtx ctx;
    if (vkCtxInit(&ctx, NULL, 0) != 0) return -1;

    VkBufObj b = {0};
    if (vkCtxAllocBuf(&ctx, 0, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0, 0, &b) == 0) {
        vkCtxDestroy(&ctx);
        return -1;
    }

    const VkMemoryPropertyFlags req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    long rssWarm = 0;
    for (int i = 0; i < 20; i++) {
        if (vkCtxAllocBuf(&ctx, 16 * 1024 * 1024, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, req, 0, &b) != 0) {
            vkCtxDestroy(&ctx);
            return -1;
        }
        vkCtxFreeBuf(&ctx, &b);
        vkCtxFreeBuf(&ctx, &b);
        if (i == 2) rssWarm = readVmRssKb();
    }
    long rssEnd = readVmRssKb();
    if (rssEnd - rssWarm > 4096) { vkCtxDestroy(&ctx); return -1; }

    vkCtxDestroy(&ctx);
    vkCtxDestroy(&ctx);
    return 0;
}

static int testDmaArenaGuardsAndLoop(void) {
    DmaArena zeroed = {0};
    dmaArenaDestroy(NULL, &zeroed);

    const char *exts[] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME
    };
    VkCtx ctx;
    if (vkCtxInit(&ctx, exts, 2) != 0) return -1;

    const VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    DmaArena a = DMA_ARENA_INIT;

    if (dmaArenaInit(NULL, VELA_PAGE_BYTES, usage, &a) == 0) { vkCtxDestroy(&ctx); return -1; }
    if (dmaArenaInit(&ctx, 0, usage, &a) == 0)               { vkCtxDestroy(&ctx); return -1; }
    if (dmaArenaInit(&ctx, 4100, usage, &a) == 0)            { vkCtxDestroy(&ctx); return -1; }
    if (dmaArenaSync(NULL, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ) == 0) { vkCtxDestroy(&ctx); return -1; }
    if (dmaArenaSync(&a, DMA_BUF_SYNC_START) == 0)           { vkCtxDestroy(&ctx); return -1; }

    long rssWarm = 0;
    int fdsWarm = 0;
    for (int i = 0; i < 10; i++) {
        if (dmaArenaInit(&ctx, 16 * 1024 * 1024, usage, &a) != 0) {
            vkCtxDestroy(&ctx);
            return -1;
        }
        if (dmaArenaSync(&a, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE) != 0 ||
            dmaArenaSync(&a, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE) != 0) {
            dmaArenaDestroy(&ctx, &a);
            vkCtxDestroy(&ctx);
            return -1;
        }
        dmaArenaDestroy(&ctx, &a);
        dmaArenaDestroy(&ctx, &a);
        if (i == 2) { rssWarm = readVmRssKb(); fdsWarm = countOpenFds(); }
    }
    long rssEnd = readVmRssKb();
    int fdsEnd = countOpenFds();
    printf("[NOTE] dmaArena 10x 16MiB loop: RSS %ld->%ld KiB (%+ld), openFds %d->%d (%+d)\n",
           rssWarm, rssEnd, rssEnd - rssWarm, fdsWarm, fdsEnd, fdsEnd - fdsWarm);
    if (fdsWarm <= 0 || fdsEnd <= 0 || rssEnd - rssWarm > 4096 || fdsEnd != fdsWarm) {
        vkCtxDestroy(&ctx);
        return -1;
    }

    if (dmaArenaInit(&ctx, 2 * VELA_SLAB_BYTES, usage, &a) != 0) {
        vkCtxDestroy(&ctx);
        return -1;
    }
    /* Verify START-only (missing READ/WRITE) and unknown flag bits fail on LIVE arena. */
    if (dmaArenaSync(&a, DMA_BUF_SYNC_START) == 0 ||
        dmaArenaSync(&a, 0x8000ULL) == 0) {
        dmaArenaDestroy(&ctx, &a);
        vkCtxDestroy(&ctx);
        return -1;
    }
    dmaArenaDestroy(&ctx, &a);
    vkCtxDestroy(&ctx);
    return 0;
}

int main(void) {
    if (testStatsBasic() != 0)            { fprintf(stderr, "[FAIL] testStatsBasic\n"); return 1; }
    if (testStatsEdges() != 0)            { fprintf(stderr, "[FAIL] testStatsEdges\n"); return 1; }
    if (testTsWrap() != 0)                { fprintf(stderr, "[FAIL] testTsWrap\n"); return 1; }
    if (testMemTypePicker() != 0)         { fprintf(stderr, "[FAIL] testMemTypePicker\n"); return 1; }
    if (testVkGuardAndAllocLoop() != 0)   { fprintf(stderr, "[FAIL] testVkGuardAndAllocLoop\n"); return 1; }
    if (testDmaArenaGuardsAndLoop() != 0) { fprintf(stderr, "[FAIL] testDmaArenaGuardsAndLoop\n"); return 1; }
    if (sizeof(VelaEvent) != 32 || sizeof(VelaTaskMeta) != 32 ||
        sizeof(VelaConfig) != 32 || sizeof(VelaStats) != 144) {
        fprintf(stderr, "[FAIL] testBpfSharedAbi\n");
        return 1;
    }
    printf("[PASS] testBpfSharedAbi: passed\n");
    printf("[PASS] testCore: 7/7 unit + live Vulkan/udmabuf/FD + BPF ABI tests passed\n");
    return 0;
}
