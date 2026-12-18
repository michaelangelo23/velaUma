#define _GNU_SOURCE
#include "dmaArena.h"
#include "gateStats.h"
#include "velaTypes.h"
#include "velaBpfShared.h"
#include "velaFormat.h"
#include "velaRing.h"
#include "velaShaNi.h"
#include "velaTopK.h"
#include "velaVk.h"
#include "velaPipe.h"
#include "velaDocs.h"
#include "velaIndex.h"
#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>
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


static void refMerkleMth(const uint8_t (*leaves)[VELA_HASH_BYTES], uint64_t lo, uint64_t hi,
                         uint8_t out[VELA_HASH_BYTES]) {
    uint64_t n = hi - lo;
    if (n == 1) { memcpy(out, leaves[lo], VELA_HASH_BYTES); return; }
    uint64_t k = 1ULL << (63u - (uint32_t)__builtin_clzll(n - 1ULL));
    uint8_t l[VELA_HASH_BYTES], r[VELA_HASH_BYTES];
    refMerkleMth(leaves, lo, lo + k, l);
    refMerkleMth(leaves, lo + k, hi, r);
    merkleNodeHash(l, r, out);
}

static int testShaNiNist(void) {
    struct { const char *msg; const char *hex; } vecs[3] = {
        { "", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" },
        { "abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" },
        { "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1" }
    };
    for (int i = 0; i < 3; i++) {
        uint8_t hHw[32], hSc[32];
        char hexHw[65], hexSc[65];
        sha256Hash(vecs[i].msg, strlen(vecs[i].msg), hHw);
        sha256Scalar(vecs[i].msg, strlen(vecs[i].msg), hSc);
        velaHashToHex(hHw, hexHw);
        velaHashToHex(hSc, hexSc);
        if (strcmp(hexHw, vecs[i].hex) != 0 || strcmp(hexSc, vecs[i].hex) != 0) return -1;
    }

    /* 1,000,000 'a' NIST vector + 4,105-byte leaf-sized streaming vs one-shot parity. */
    uint8_t *big = malloc(1000000);
    if (!big) return -1;
    memset(big, 'a', 1000000);
    uint8_t hBigHw[32], hBigSc[32];
    char hexBigHw[65], hexBigSc[65];
    sha256Hash(big, 1000000, hBigHw);
    sha256Scalar(big, 1000000, hBigSc);
    velaHashToHex(hBigHw, hexBigHw);
    velaHashToHex(hBigSc, hexBigSc);
    free(big);
    if (strcmp(hexBigHw, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0") != 0 ||
        strcmp(hexBigHw, hexBigSc) != 0) return -1;

    uint8_t pg[VELA_PAGE_BYTES];
    for (int i = 0; i < VELA_PAGE_BYTES; i++) pg[i] = (uint8_t)((i * 37 + 13) & 0xFF);
    uint8_t l0[32], l1[32], flat[9 + VELA_PAGE_BYTES], lRef[32];
    merkleLeafHash(42, pg, l0);
    merkleLeafHash(43, pg, l1);
    if (sha256Equal(l0, l1)) return -1; /* pageIdx must domain-bind identical pages */
    flat[0] = 0x00;
    uint64_t idx = 42;
    memcpy(flat + 1, &idx, 8);
    memcpy(flat + 9, pg, VELA_PAGE_BYTES);
    sha256Scalar(flat, sizeof(flat), lRef);
    if (!sha256Equal(l0, lRef)) return -1;

    /* Exhaustive 0..256B SHA-NI vs scalar differential test across 1B, 7B, and 31B chunk splits. */
    uint8_t msg[256];
    for (int i = 0; i < 256; i++) msg[i] = (uint8_t)((i * 73 + 19) & 0xFF);
    const size_t steps[3] = { 1, 7, 31 };
    for (size_t n = 0; n <= 256; n++) {
        uint8_t hSc[32], hHw[32];
        sha256Scalar(msg, n, hSc);
        sha256Hash(msg, n, hHw);
        if (!sha256Equal(hSc, hHw)) return -1;
        for (int s = 0; s < 3; s++) {
            Sha256Ctx st;
            uint8_t hStr[32];
            sha256Init(&st, true);
            for (size_t off = 0; off < n; ) {
                size_t chunk = (n - off > steps[s]) ? steps[s] : (n - off);
                sha256Update(&st, msg + off, chunk);
                off += chunk;
            }
            if (sha256Final(&st, hStr) != 0 || !sha256Equal(hSc, hStr)) return -1;
        }
    }

    /* Verify 2^61-1 byte SHA-256 bit-length overflow guard and VELA_MAX_MERKLE_PAGES cap. */
    Sha256Ctx ovf;
    uint8_t dummyOut[32];
    sha256Init(&ovf, true);
    ovf.totalBytes = (UINT64_MAX >> 3) - 4ULL;
    sha256Update(&ovf, msg, 8);
    if (!ovf.overflow || sha256Final(&ovf, dummyOut) == 0) return -1;
    MerkleTree capT = {0};
    if (merkleBuild((const uint8_t (*)[32])msg, VELA_MAX_MERKLE_PAGES + 1ULL, &capT) == 0) return -1;
    return 0;
}

static int testMerkleRfc9162(void) {
    uint8_t leaves[65][VELA_HASH_BYTES];
    for (uint64_t i = 0; i < 65; i++) {
        uint8_t pg[VELA_PAGE_BYTES];
        memset(pg, (int)(i + 1), sizeof(pg));
        merkleLeafHash(i, pg, leaves[i]);
    }

    for (uint64_t n = 1; n <= 65; n++) {
        MerkleTree t = {0};
        if (merkleBuild((const uint8_t (*)[VELA_HASH_BYTES])leaves, n, &t) != 0) return -1;
        uint8_t refRoot[VELA_HASH_BYTES];
        refMerkleMth((const uint8_t (*)[VELA_HASH_BYTES])leaves, 0, n, refRoot);
        if (!sha256Equal(t.root, refRoot)) { merkleDestroy(&t); return -1; }

        for (uint64_t m = 0; m < n; m++) {
            MerkleProof pr;
            if (merkleExtractProof(&t, m, &pr) != 0) { merkleDestroy(&t); return -1; }
            if (!merkleVerifyProof(leaves[m], m, n, &pr, t.root)) { merkleDestroy(&t); return -1; }
            /* Tampered leaf must fail */
            uint8_t badLeaf[VELA_HASH_BYTES];
            memcpy(badLeaf, leaves[m], VELA_HASH_BYTES);
            badLeaf[0] ^= 0x01u;
            if (merkleVerifyProof(badLeaf, m, n, &pr, t.root)) { merkleDestroy(&t); return -1; }
            /* Wrong leafIdx must fail when n > 1 */
            if (n > 1) {
                MerkleProof badPr = pr;
                badPr.leafIdx = (m + 1) % n;
                if (merkleVerifyProof(leaves[m], (m + 1) % n, n, &badPr, t.root) || merkleVerifyProof(leaves[m], m, n + 1, &pr, t.root)) { merkleDestroy(&t); return -1; }
            }
        }
        merkleDestroy(&t);
    }
    return 0;
}

static int testFormatRoundTrip(void) {
    int8_t src[VELA_VEC_DIM], dst[VELA_VEC_DIM];
    uint8_t packed[VELA_BYTES_VEC_INT4];
    for (int i = 0; i < VELA_VEC_DIM; i++) src[i] = (int8_t)((i % 16) - 8);
    velaPackInt4Vec(src, packed);
    velaUnpackInt4Vec(packed, dst);
    if (memcmp(src, dst, VELA_VEC_DIM) != 0) return -1;

    const char *pre = "testFmtTmp";
    char sp[128], mp[128];
    snprintf(sp, sizeof(sp), "%s.vshard", pre);
    snprintf(mp, sizeof(mp), "%s.vmeta",  pre);

    /* Non-multiple of 64 vectors (135 vecs -> 3 pages with zero-padded tail). */
    VelaPackStats pst = {0};
    if (velaPackGenerate(pre, VELA_FMT_INT4, 135, 99, &pst) != 0) return -1;
    if (pst.nPages != 3 || pst.shardBytes != 3 * VELA_PAGE_BYTES) { unlink(sp); unlink(mp); return -1; }

    VelaMeta meta = {0};
    uint8_t badRoot[32]; memcpy(badRoot, pst.anchorHash, 32); badRoot[0] ^= 1u;
    if (velaMetaLoad(mp, badRoot, &meta) == 0) { velaMetaDestroy(&meta); unlink(sp); unlink(mp); return -1; }
    if (velaMetaLoad(mp, pst.anchorHash, &meta) != 0 || velaShardCheckSize(sp, &meta) != 0) {
        unlink(sp); unlink(mp); return -1;
    }
    if (!sha256Equal(meta.hdr.anchorHash, pst.anchorHash)) {
        velaMetaDestroy(&meta); unlink(sp); unlink(mp); return -1;
    }
    velaMetaDestroy(&meta);
    unlink(sp); unlink(mp);
    return 0;
}

static int testVelaRingLifecycle(void) {
    VkCtx ctx = {0};
    const char *exts[] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME
    };
    if (vkCtxInit(&ctx, exts, 2) != 0) return -1;

    const char *pre = "testRingTmp";
    char sp[128], mp[128];
    snprintf(sp, sizeof(sp), "%s.vshard", pre);
    snprintf(mp, sizeof(mp), "%s.vmeta",  pre);

    if (velaPackGenerate(pre, VELA_FMT_INT4, 1024, 777, NULL) != 0) { vkCtxDestroy(&ctx); return -1; }
    VelaMeta meta = {0};
    if (velaMetaLoad(mp, NULL, &meta) != 0) { unlink(sp); unlink(mp); vkCtxDestroy(&ctx); return -1; }

    VelaRingCfg cfg = {
        .nSlabs = 2, .slabBytes = 4 * 1024 * 1024, .pagesPerSlot = 4, .queueDepth = 16,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .sqPoll = false
    };
    VelaRing ring = VELA_RING_INIT;
    if (velaRingInit(&ctx, &cfg, &ring) != 0) {
        velaMetaDestroy(&meta); unlink(sp); unlink(mp); vkCtxDestroy(&ctx); return -1;
    }

    int fd = open(sp, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) {
        velaRingDestroy(&ctx, &ring); velaMetaDestroy(&meta);
        unlink(sp); unlink(mp); vkCtxDestroy(&ctx); return -1;
    }

    uint32_t slot = 0;
    if (velaRingAcquireSlot(&ring, &slot) != 0 ||
        velaRingPrepRead(&ring, slot, fd, 0, 4) != 0 ||
        velaRingSubmitAll(&ring, 1, NULL) != 0) {
        close(fd); velaRingDestroy(&ctx, &ring); velaMetaDestroy(&meta);
        unlink(sp); unlink(mp); vkCtxDestroy(&ctx); return -1;
    }

    uint32_t outSlot = 9999;
    int ok = 0;
    if (velaRingReapOne(&ring, &outSlot, &ok) != 0 || !ok || outSlot != slot) {
        close(fd); velaRingDestroy(&ctx, &ring); velaMetaDestroy(&meta);
        unlink(sp); unlink(mp); vkCtxDestroy(&ctx); return -1;
    }

    /* Unverified slot must be rejected by GPU admission gate. */
    if (velaRingMarkGpuInflight(&ring, slot, 1) == 0) {
        close(fd); velaRingDestroy(&ctx, &ring); velaMetaDestroy(&meta);
        unlink(sp); unlink(mp); vkCtxDestroy(&ctx); return -1;
    }

    /* Verify slot -> admit -> release. */
    if (velaRingVerifySlot(&ring, slot, &meta.tree, meta.hdr.rootHash, true) != 0 ||
        velaRingMarkGpuInflight(&ring, slot, 42) != 0 ||
        velaRingReleaseSlot(&ring, slot, 41) == 0 ||
        velaRingReleaseSlot(&ring, slot, 42) != 0) {
        close(fd); velaRingDestroy(&ctx, &ring); velaMetaDestroy(&meta);
        unlink(sp); unlink(mp); vkCtxDestroy(&ctx); return -1;
    }

    /* Tamper in-slot memory before verify -> must quarantine and block GPU admission. */
    if (velaRingAcquireSlot(&ring, &slot) != 0 ||
        velaRingPrepRead(&ring, slot, fd, 4, 4) != 0 ||
        velaRingSubmitAll(&ring, 1, NULL) != 0 ||
        velaRingReapOne(&ring, &outSlot, &ok) != 0 || !ok) {
        close(fd); velaRingDestroy(&ctx, &ring); velaMetaDestroy(&meta);
        unlink(sp); unlink(mp); vkCtxDestroy(&ctx); return -1;
    }
    velaRingSlotPtr(&ring, slot)[123] ^= 0x40u;
    if (velaRingVerifySlot(&ring, slot, &meta.tree, meta.hdr.rootHash, true) == 0 ||
        ring.meta[slot].state != (uint32_t)slotQuarantined ||
        velaRingMarkGpuInflight(&ring, slot, 99) == 0 ||
        velaRingReclaimQuarantined(&ring, slot) != 0) {
        close(fd); velaRingDestroy(&ctx, &ring); velaMetaDestroy(&meta);
        unlink(sp); unlink(mp); vkCtxDestroy(&ctx); return -1;
    }

    close(fd);
    velaRingDestroy(&ctx, &ring);
    velaRingDestroy(&ctx, &ring); /* idempotent double destroy */
    velaMetaDestroy(&meta);
    unlink(sp); unlink(mp);
    vkCtxDestroy(&ctx);
    return 0;
}


static int testTopKAssociative(void) {
    VelaTopK a = {0}, b = {0}, ab = {0}, ba = {0};
    if (velaTopKInit(&a, 4) != 0 || velaTopKInit(&b, 4) != 0 ||
        velaTopKInit(&ab, 4) != 0 || velaTopKInit(&ba, 4) != 0) return -1;
    /* Tie-break check: equal scores must order by ascending docId regardless of arrival order. */
    velaTopKPush(&a, 10, 50);
    velaTopKPush(&a, 10, 12);
    velaTopKPush(&a, 25, 99);
    velaTopKPush(&a, -3, 1);
    velaTopKPush(&b, 10, 7);
    velaTopKPush(&b, 25, 4);
    velaTopKPush(&b, 10, 30);
    velaTopKPush(&b, 100, 88);

    velaTopKMerge(&ab, &a); velaTopKMerge(&ab, &b);
    velaTopKMerge(&ba, &b); velaTopKMerge(&ba, &a);
    int ok = velaTopKEqual(&ab, &ba) && ab.count == 4 &&
             ab.items[0].score == 100 && ab.items[0].docId == 88 &&
             ab.items[1].score == 25  && ab.items[1].docId == 4  &&
             ab.items[2].score == 25  && ab.items[2].docId == 99 &&
             ab.items[3].score == 10  && ab.items[3].docId == 7;
    velaTopKDestroy(&a); velaTopKDestroy(&b); velaTopKDestroy(&ab); velaTopKDestroy(&ba);
    return ok ? 0 : -1;
}

static int testVelaVkAndReplay(void) {
    VkCtx ctx = {0};
    if (velaVkInitDevice(&ctx) != 0) return -1;

    const char *pre = "testP2Tmp";
    char sp[128], mp[128], prf[128];
    snprintf(sp, sizeof(sp), "%s.vshard", pre);
    snprintf(mp, sizeof(mp), "%s.vmeta",  pre);
    snprintf(prf, sizeof(prf), "%s.vprf", pre);

    VelaPackStats pst = {0};
    VelaMeta meta = {0};
    VelaRing ring = VELA_RING_INIT;
    VelaVkEngine vk = {0};
    VelaTopK gold[2] = {0}, got[2] = {0}, candGot = {0};
    int fd = -1, rc = -1;

    if (velaPackGenerate(pre, VELA_FMT_INT4, 500, 12345, &pst) != 0 ||
        velaMetaLoad(mp, pst.anchorHash, &meta) != 0) goto out;

    VelaRingCfg rcfg = {
        .nSlabs = 1, .slabBytes = 4 * 1024 * 1024, .pagesPerSlot = 4, .queueDepth = 16,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, .sqPoll = false
    };
    if (velaRingInit(&ctx, &rcfg, &ring) != 0 ||
        velaVkInit(&ctx, VELA_SHADER_DIR, 4, &vk) != 0) goto out;

    fd = open(sp, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) goto out;

    uint8_t q[2 * VELA_BYTES_VEC_INT4];
    for (size_t i = 0; i < sizeof(q); i++) q[i] = (uint8_t)((i * 29 + 7) & 0xFF);

    for (int i = 0; i < 2; i++) {
        if (velaTopKInit(&gold[i], 8) != 0 || velaTopKInit(&got[i], 8) != 0) goto out;
    }
    if (velaTopKInit(&candGot, 8) != 0) goto out;

    /* CPU reference on 500 vectors (8 pages, last page partial). */
    int bfd = open(sp, O_RDONLY | O_CLOEXEC);
    if (bfd < 0) goto out;
    uint8_t pg[VELA_PAGE_BYTES];
    for (uint64_t p = 0; p < meta.hdr.nPages; p++) {
        if (pread(bfd, pg, VELA_PAGE_BYTES, (off_t)(p * VELA_PAGE_BYTES)) != VELA_PAGE_BYTES) { close(bfd); goto out; }
        velaCpuScorePage(VELA_FMT_INT4, pg, p, meta.hdr.nVecs, q, 2, gold);
    }
    close(bfd);

    if (velaPipeScanRerank(&vk, &ring, fd, &meta, q, 2, 8, 2, true, got, NULL) != 0 ||
        !velaTopKEqual(&gold[0], &got[0]) || !velaTopKEqual(&gold[1], &got[1])) goto out;

    /* Shuffled candidate rerank + offline .vprf proof write & verify (no GPU). */
    uint64_t cands[8] = { 7, 2, 5, 0, 6, 1, 4, 3 };
    if (velaPipeCandRerank(&vk, &ring, fd, &meta, cands, 8, q, 8, prf, &candGot) != 0 ||
        !velaTopKEqual(&gold[0], &candGot)) goto out;

    /* Duplicate candidate page must be rejected up front before GPU scoring. */
    uint64_t dupCands[4] = { 0, 2, 2, 5 };
    if (velaPipeCandRerank(&vk, &ring, fd, &meta, dupCands, 4, q, 8, NULL, &candGot) == 0) goto out;

    VelaProofReport rep = {0};
    if (velaProofVerifyOffline(prf, pst.anchorHash, q, VELA_BYTES_VEC_INT4, 8, &rep) != 0 || rep.nVecsScored != 500) goto out;
    /* Wrong expectedK or wrong expectedQuery must fail offline verification. */
    if (velaProofVerifyOffline(prf, pst.anchorHash, q, VELA_BYTES_VEC_INT4, 5, NULL) == 0) goto out;
    uint8_t wrongQ[VELA_BYTES_VEC_INT4];
    memcpy(wrongQ, q, sizeof(wrongQ));
    wrongQ[0] ^= 0xFFu;
    if (velaProofVerifyOffline(prf, pst.anchorHash, wrongQ, VELA_BYTES_VEC_INT4, 8, NULL) == 0 || velaProofVerifyOffline(prf, pst.anchorHash, q, 128, 8, NULL) == 0) goto out;
    rc = 0;

out:
    if (fd >= 0) close(fd);
    for (int i = 0; i < 2; i++) { velaTopKDestroy(&gold[i]); velaTopKDestroy(&got[i]); }
    velaTopKDestroy(&candGot);
    velaVkDestroy(&vk);
    velaRingDestroy(&ctx, &ring);
    velaMetaDestroy(&meta);
    vkCtxDestroy(&ctx);
    unlink(sp); unlink(mp); unlink(prf);
    return rc;
}


static int testVelaIndexCoarse(void) {
    const char *pre = "testIvfTmp";
    char sp[128], mp[128];
    snprintf(sp, sizeof(sp), "%s.vshard", pre);
    snprintf(mp, sizeof(mp), "%s.vmeta",  pre);

    VelaPackStats pst = {0};
    VelaMeta meta = {0};
    VelaIndex idx = {0};
    int rc = -1;

    if (velaPackGenerate(pre, VELA_FMT_INT4, 4096, 555, &pst) != 0 ||
        velaMetaLoad(mp, pst.anchorHash, &meta) != 0) goto out;
    if (velaIndexBuildFromShard(sp, &meta, 16, &idx) != 0) goto out;
    if (idx.hdr.nBuckets != 16 || idx.hdr.nPages != meta.hdr.nPages || idx.ramBytes == 0) goto out;

    uint8_t q[VELA_BYTES_VEC_INT4];
    for (int i = 0; i < VELA_BYTES_VEC_INT4; i++) q[i] = (uint8_t)(i * 11 + 3);
    uint64_t pages[128];
    uint32_t cnt = 0;
    if (velaIndexSelectPages(&idx, q, 4, pages, 128, &cnt) != 0 || cnt == 0 || cnt > meta.hdr.nPages) goto out;
    /* Must be strictly ascending unique page indices. */
    for (uint32_t i = 0; i < cnt; i++) {
        if (pages[i] >= meta.hdr.nPages) goto out;
        if (i > 0 && pages[i] <= pages[i - 1]) goto out;
    }
    rc = 0;
out:
    velaIndexDestroy(&idx);
    velaMetaDestroy(&meta);
    unlink(sp); unlink(mp);
    return rc;
}


static int testV2AnchorSubtreeAnd768d(void) {
    /* 1. Test 64-page aligned subtree batch verify on nPages=130 (2 aligned 64-page subtrees + 2-page tail). */
    uint8_t (*pages)[VELA_PAGE_BYTES] = malloc(130u * VELA_PAGE_BYTES);
    uint8_t (*leaves)[VELA_HASH_BYTES] = malloc(130u * VELA_HASH_BYTES);
    if (!pages || !leaves) { free(pages); free(leaves); return -1; }
    for (uint64_t i = 0; i < 130; i++) {
        memset(pages[i], (int)((i * 17 + 3) & 0xFF), VELA_PAGE_BYTES);
        merkleLeafHash(i, pages[i], leaves[i]);
    }
    MerkleTree mt = {0};
    int ok = (merkleBuild((const uint8_t (*)[VELA_HASH_BYTES])leaves, 130, &mt) == 0 &&
              merkleVerifyAligned64(&mt, 0, pages[0], mt.root) &&
              merkleVerifyAligned64(&mt, 64, pages[64], mt.root) &&
              !merkleVerifyAligned64(&mt, 1, pages[1], mt.root));
    /* Single-bit tamper inside aligned 64-page subtree must fail! */
    pages[64 + 37][1234] ^= 0x04u;
    if (merkleVerifyAligned64(&mt, 64, pages[64], mt.root)) ok = 0;
    merkleDestroy(&mt);
    free(pages);
    free(leaves);
    if (!ok) return -1;

    /* 2. Test AVX2 Top-K scanner == scalar velaTopKPush parity on 4,096 scores with ties. */
    int32_t scores[4096];
    for (int i = 0; i < 4096; i++) scores[i] = ((i * 2654435761U) >> 20) - 2048;
    VelaTopK tkSc = {0}, tkAvx = {0};
    if (velaTopKInit(&tkSc, 10) != 0 || velaTopKInit(&tkAvx, 10) != 0) return -1;
    for (int i = 0; i < 4096; i++) velaTopKPush(&tkSc, scores[i], 1000ULL + (uint64_t)i);
    velaTopKScanContig(&tkAvx, scores, 4096, 1000ULL);
    int scanOk = velaTopKEqual(&tkSc, &tkAvx);
    velaTopKDestroy(&tkSc);
    velaTopKDestroy(&tkAvx);
    if (!scanOk) return -1;

    /* 3. Test 768-d INT4 & INT8 .fvecs import + v2 anchorHash + GPU == AVX2 CPU bit-exact parity! */
    const char *fvPath = "test768.fvecs";
    const char *pre4   = "test768i4";
    const char *pre8   = "test768i8";
    char sp4[64], mp4[64], sp8[64], mp8[64], prf[64];
    snprintf(sp4, sizeof(sp4), "%s.vshard", pre4); snprintf(mp4, sizeof(mp4), "%s.vmeta", pre4);
    snprintf(sp8, sizeof(sp8), "%s.vshard", pre8); snprintf(mp8, sizeof(mp8), "%s.vmeta", pre8);
    snprintf(prf, sizeof(prf), "%s.vprf",   pre4);

    FILE *fp = fopen(fvPath, "wb");
    if (!fp) return -1;
    uint32_t dim768 = 768;
    float fvec[768];
    for (int n = 0; n < 75; n++) { /* 75 x 768-d -> 8 INT4 pages (10/pg) & 15 INT8 pages (5/pg) */
        for (int d = 0; d < 768; d++) fvec[d] = (float)(((n * 31 + d * 17) % 101) - 50) * 0.02f;
        if (fwrite(&dim768, 4, 1, fp) != 1 || fwrite(fvec, 4, 768, fp) != 768) { fclose(fp); unlink(fvPath); return -1; }
    }
    fclose(fp);

    VelaPackStats ps4 = {0}, ps8 = {0};
    VelaMeta m4 = {0}, m8 = {0};
    VkCtx ctx = {0};
    VelaRing ring = VELA_RING_INIT;
    VelaVkEngine vk = {0};
    VelaTopK g4[2] = {0}, o4[2] = {0}, g8[2] = {0}, o8[2] = {0}, c4 = {0};
    int fd4 = -1, fd8 = -1, rc = -1;

    if (velaPackFromFvecs(fvPath, pre4, VELA_FMT_INT4, 0, &ps4) != 0 ||
        velaPackFromFvecs(fvPath, pre8, VELA_FMT_INT8, 0, &ps8) != 0 ||
        velaMetaLoad(mp4, ps4.anchorHash, &m4) != 0 ||
        velaMetaLoad(mp8, ps8.anchorHash, &m8) != 0) goto out768;

    /* Format-confusion tamper test: cross-anchor (m4 anchor on m8 file) must fail! */
    VelaMeta badM = {0};
    if (velaMetaLoad(mp8, ps4.anchorHash, &badM) == 0) { velaMetaDestroy(&badM); goto out768; }

    if (velaVkInitDevice(&ctx) != 0) goto out768;
    VelaRingCfg rcfg = {
        .nSlabs = 1, .slabBytes = 4 * 1024 * 1024, .pagesPerSlot = 16, .queueDepth = 16,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, .sqPoll = false
    };
    if (velaRingInit(&ctx, &rcfg, &ring) != 0 ||
        velaVkInit(&ctx, VELA_SHADER_DIR, 16, &vk) != 0) goto out768;

    fd4 = open(sp4, O_RDONLY | O_DIRECT | O_CLOEXEC);
    fd8 = open(sp8, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd4 < 0 || fd8 < 0) goto out768;

    uint8_t q4[2 * 384], q8[2 * 768];
    for (size_t i = 0; i < sizeof(q4); i++) q4[i] = (uint8_t)((i * 41 + 7) & 0xFF);
    for (size_t i = 0; i < sizeof(q8); i++) q8[i] = (uint8_t)((i * 23 + 11) & 0xFF);
    for (int i = 0; i < 2; i++) {
        if (velaTopKInit(&g4[i], 8) != 0 || velaTopKInit(&o4[i], 8) != 0 ||
            velaTopKInit(&g8[i], 8) != 0 || velaTopKInit(&o8[i], 8) != 0) goto out768;
    }
    if (velaTopKInit(&c4, 8) != 0) goto out768;

    /* CPU exact 768-d oracle */
    int bf4 = open(sp4, O_RDONLY | O_CLOEXEC), bf8 = open(sp8, O_RDONLY | O_CLOEXEC);
    if (bf4 < 0 || bf8 < 0) { if (bf4>=0) close(bf4); if (bf8>=0) close(bf8); goto out768; }
    uint8_t pg[VELA_PAGE_BYTES];
    for (uint64_t p = 0; p < m4.hdr.nPages; p++) {
        if (pread(bf4, pg, VELA_PAGE_BYTES, (off_t)(p * VELA_PAGE_BYTES)) != VELA_PAGE_BYTES) { close(bf4); close(bf8); goto out768; }
        velaCpuScorePageDim(VELA_FMT_INT4, 768, pg, p, m4.hdr.nVecs, q4, 2, g4);
    }
    for (uint64_t p = 0; p < m8.hdr.nPages; p++) {
        if (pread(bf8, pg, VELA_PAGE_BYTES, (off_t)(p * VELA_PAGE_BYTES)) != VELA_PAGE_BYTES) { close(bf4); close(bf8); goto out768; }
        velaCpuScorePageDim(VELA_FMT_INT8, 768, pg, p, m8.hdr.nVecs, q8, 2, g8);
    }
    close(bf4); close(bf8);

    if (velaPipeScanRerank(&vk, &ring, fd4, &m4, q4, 2, 8, 2, true, o4, NULL) != 0 ||
        !velaTopKEqual(&g4[0], &o4[0]) || !velaTopKEqual(&g4[1], &o4[1])) goto out768;
    if (velaPipeScanRerank(&vk, &ring, fd8, &m8, q8, 2, 8, 2, true, o8, NULL) != 0 ||
        !velaTopKEqual(&g8[0], &o8[0]) || !velaTopKEqual(&g8[1], &o8[1])) goto out768;

    /* Coalesced batched candidate rerank + 768-d offline .vprf proof replay */
    uint64_t cands[8] = { 7, 2, 5, 0, 6, 1, 4, 3 };
    VelaProofReport rep = {0};
    if (velaPipeCandRerank(&vk, &ring, fd4, &m4, cands, 8, q4, 8, prf, &c4) != 0 ||
        !velaTopKEqual(&g4[0], &c4) ||
        velaProofVerifyOffline(prf, ps4.anchorHash, q4, 384, 8, &rep) != 0 ||
        rep.dim != 768 || rep.nVecsScored != 75) goto out768;
    rc = 0;

out768:
    if (fd4 >= 0) close(fd4);
    if (fd8 >= 0) close(fd8);
    for (int i = 0; i < 2; i++) {
        velaTopKDestroy(&g4[i]); velaTopKDestroy(&o4[i]);
        velaTopKDestroy(&g8[i]); velaTopKDestroy(&o8[i]);
    }
    velaTopKDestroy(&c4);
    velaVkDestroy(&vk);
    velaRingDestroy(&ctx, &ring);
    velaMetaDestroy(&m4); velaMetaDestroy(&m8);
    vkCtxDestroy(&ctx);
    unlink(fvPath); unlink(sp4); unlink(mp4); unlink(sp8); unlink(mp8); unlink(prf);
    return rc;
}


static int testV2BClusterIvfDocsAndFullProof(void) {
    const char *pre = "test2bClust";
    char sp[64], mp[64], ip[64], dp[64], prf[64];
    snprintf(sp,  sizeof(sp),  "%s.vshard", pre);
    snprintf(mp,  sizeof(mp),  "%s.vmeta",  pre);
    snprintf(ip,  sizeof(ip),  "%s.vidx",   pre);
    snprintf(dp,  sizeof(dp),  "%s.vdocs",  pre);
    snprintf(prf, sizeof(prf), "%s.vprf",   pre);

    const uint32_t dim = 768;
    const uint32_t nClustersTrue = 8;
    const uint32_t nVecs = 320; /* 40 vectors per cluster, 32 INT4 pages */

    /* Synthesize 8 distinct cluster centers in 768-d unit sphere + small perturbations. */
    float *vecs = malloc((size_t)nVecs * dim * sizeof(float));
    if (!vecs) return -1;
    VelaDocsBuilder db;
    velaDocsBuilderInit(&db);
    uint32_t fIds[8];
    for (uint32_t c = 0; c < nClustersTrue; c++) {
        char fn[32];
        snprintf(fn, sizeof(fn), "cluster_%u.c", c);
        if (velaDocsBuilderAddFile(&db, fn, &fIds[c]) != 0) {
            velaDocsBuilderDestroy(&db); free(vecs); return -1;
        }
    }
    for (uint32_t i = 0; i < nVecs; i++) {
        uint32_t c = i % nClustersTrue;
        float *v = vecs + (size_t)i * dim;
        double n2 = 0.0;
        for (uint32_t d = 0; d < dim; d++) {
            float base = (((d / 16u) % nClustersTrue) == c) ? 1.0f : -0.15f;
            float jit  = (float)(((i * 37u + d * 13u) % 21u) - 10) * 0.005f;
            v[d] = base + jit;
            n2 += (double)v[d] * (double)v[d];
        }
        float inv = (float)(1.0 / sqrt(n2));
        for (uint32_t d = 0; d < dim; d++) v[d] *= inv;
        char sn[48];
        snprintf(sn, sizeof(sn), "chunk %u in cluster %u", i, c);
        if (velaDocsBuilderAddChunk(&db, fIds[c], i + 1u, i + 10u, sn) != 0) {
            velaDocsBuilderDestroy(&db); free(vecs); return -1;
        }
    }

    uint8_t docsHash[VELA_HASH_BYTES];
    if (velaDocsBuilderWrite(&db, dp, docsHash) != 0) {
        velaDocsBuilderDestroy(&db); free(vecs); return -1;
    }
    velaDocsBuilderDestroy(&db);

    VelaPackStats pst = {0};
    VelaMeta meta = {0};
    VelaIndex idx = {0};
    VelaDocs docs = {0};
    VkCtx ctx = {0};
    VelaRing ring = VELA_RING_INIT;
    VelaVkEngine vk = {0};
    VelaTopK gpuTk = {0}, cpuTk = {0};
    int fd = -1, rc = -1;

    if (velaIndexPackClusteredF32(pre, VELA_FMT_INT4, dim, vecs, nVecs, 0.0f,
                                  8, 12, docsHash, NULL, &pst) != 0) goto out2b;
    if (velaMetaLoad(mp, pst.anchorHash, &meta) != 0 ||
        velaIndexLoad(ip, &meta, &idx) != 0 ||
        velaDocsLoad(dp, meta.hdr.docsHash, &docs) != 0) goto out2b;

    /* Query identical to vector 3 (cluster 3); quantized query must retrieve cluster 3 top-1! */
    uint8_t q4[384];
    velaQuantizeF32ToInt4(vecs + 3u * dim, dim, meta.hdr.scale, q4);

    uint64_t candPages[64];
    uint32_t nCand = 0;
    if (velaIndexSelectPages(&idx, q4, 2, candPages, 64, &nCand) != 0 || nCand == 0) goto out2b;

    if (velaVkInitDevice(&ctx) != 0) goto out2b;
    VelaRingCfg rcfg = {
        .nSlabs = 1, .slabBytes = 4u * 1024u * 1024u, .pagesPerSlot = 16, .queueDepth = 16,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, .sqPoll = false
    };
    if (velaRingInit(&ctx, &rcfg, &ring) != 0 ||
        velaVkInit(&ctx, VELA_SHADER_DIR, 16, &vk) != 0) goto out2b;

    fd = open(sp, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) fd = open(sp, O_RDONLY | O_CLOEXEC);
    if (fd < 0) goto out2b;

    if (velaTopKInit(&gpuTk, 5) != 0 || velaTopKInit(&cpuTk, 5) != 0) goto out2b;
    if (velaPipeCandRerankEx(&vk, &ring, fd, &meta, &idx, 2, candPages, nCand, q4, 5, prf, &gpuTk) != 0) goto out2b;

    /* Verify top-1 mapped origId belongs to cluster 3! */
    uint64_t topOrig = velaIndexOrigId(&idx, gpuTk.items[0].docId);
    uint32_t fIdx = 99, sL = 0, eL = 0;
    const char *fPath = NULL, *fSnip = NULL;
    if (velaDocsGetChunk(&docs, topOrig, &fIdx, &fPath, &sL, &eL, &fSnip) != 0 || fIdx != 3u) goto out2b;

    /* Verify full v2 IVF+rerank offline proof replay! */
    VelaProofReport rep = {0};
    if (velaProofVerifyOffline(prf, pst.anchorHash, q4, 384, 5, &rep) != 0 ||
        !rep.ivfVerified || rep.nProbe != 2 || rep.dim != 768) goto out2b;

    /* Tamper test 1: flip 1 bit inside embedded IVF routing block in .vprf -> MUST FAIL! */
    int pfd = open(prf, O_RDWR | O_CLOEXEC);
    if (pfd < 0) goto out2b;
    off_t routOff = (off_t)(sizeof(VelaProofHdr) + 384u + 5u * sizeof(RankItem) + 16u);
    uint8_t b = 0;
    if (pread(pfd, &b, 1, routOff) != 1) { close(pfd); goto out2b; }
    b ^= 0x01u;
    if (pwrite(pfd, &b, 1, routOff) != 1) { close(pfd); goto out2b; }
    close(pfd);
    if (velaProofVerifyOffline(prf, pst.anchorHash, q4, 384, 5, NULL) == 0) goto out2b;

    /* Tamper test 2: flip 1 byte in .vdocs -> velaDocsLoad MUST FAIL! */
    int dfd = open(dp, O_RDWR | O_CLOEXEC);
    if (dfd < 0) goto out2b;
    if (pread(dfd, &b, 1, 32) != 1) { close(dfd); goto out2b; }
    b ^= 0x01u;
    if (pwrite(dfd, &b, 1, 32) != 1) { close(dfd); goto out2b; }
    close(dfd);
    VelaDocs badDocs = {0};
    if (velaDocsLoad(dp, meta.hdr.docsHash, &badDocs) == 0) { velaDocsDestroy(&badDocs); goto out2b; }

    /* Tamper test 3: flip 1 byte in .vidx origIds tail -> velaIndexLoad MUST FAIL! */
    int ifd = open(ip, O_RDWR | O_CLOEXEC);
    if (ifd < 0) goto out2b;
    struct stat ist;
    if (fstat(ifd, &ist) != 0 || pread(ifd, &b, 1, ist.st_size - 1) != 1) { close(ifd); goto out2b; }
    b ^= 0x01u;
    if (pwrite(ifd, &b, 1, ist.st_size - 1) != 1) { close(ifd); goto out2b; }
    close(ifd);
    VelaIndex badIdx = {0};
    if (velaIndexLoad(ip, &meta, &badIdx) == 0) { velaIndexDestroy(&badIdx); goto out2b; }

    rc = 0;
out2b:
    if (fd >= 0) close(fd);
    velaTopKDestroy(&gpuTk); velaTopKDestroy(&cpuTk);
    velaVkDestroy(&vk);
    velaRingDestroy(&ctx, &ring);
    vkCtxDestroy(&ctx);
    velaDocsDestroy(&docs);
    velaIndexDestroy(&idx);
    velaMetaDestroy(&meta);
    free(vecs);
    unlink(sp); unlink(mp); unlink(ip); unlink(dp); unlink(prf);
    return rc;
}

int main(void) {
    if (testStatsBasic() != 0)            { fprintf(stderr, "[FAIL] testStatsBasic\n"); return 1; }
    if (testStatsEdges() != 0)            { fprintf(stderr, "[FAIL] testStatsEdges\n"); return 1; }
    if (testTsWrap() != 0)                { fprintf(stderr, "[FAIL] testTsWrap\n"); return 1; }
    if (testMemTypePicker() != 0)         { fprintf(stderr, "[FAIL] testMemTypePicker\n"); return 1; }
    if (testVkGuardAndAllocLoop() != 0)   { fprintf(stderr, "[FAIL] testVkGuardAndAllocLoop\n"); return 1; }
    if (testDmaArenaGuardsAndLoop() != 0) { fprintf(stderr, "[FAIL] testDmaArenaGuardsAndLoop\n"); return 1; }
    if (sizeof(VelaEvent) != 32 || sizeof(VelaTaskMeta) != 32 ||
        sizeof(VelaConfig) != 48 || sizeof(VelaGlobalState) != 64 ||
        sizeof(VelaCpuStats) != 136 || sizeof(VelaStats) != 192) {
        fprintf(stderr, "[FAIL] testBpfSharedAbi\n");
        return 1;
    }
    printf("[PASS] testBpfSharedAbi: passed\n");
    if (testShaNiNist() != 0)             { fprintf(stderr, "[FAIL] testShaNiNist\n"); return 1; }
    if (testMerkleRfc9162() != 0)         { fprintf(stderr, "[FAIL] testMerkleRfc9162\n"); return 1; }
    if (testFormatRoundTrip() != 0)       { fprintf(stderr, "[FAIL] testFormatRoundTrip\n"); return 1; }
    if (testVelaRingLifecycle() != 0)     { fprintf(stderr, "[FAIL] testVelaRingLifecycle\n"); return 1; }
    if (testTopKAssociative() != 0)       { fprintf(stderr, "[FAIL] testTopKAssociative\n"); return 1; }
    if (testVelaVkAndReplay() != 0)       { fprintf(stderr, "[FAIL] testVelaVkAndReplay\n"); return 1; }
    if (testVelaIndexCoarse() != 0)       { fprintf(stderr, "[FAIL] testVelaIndexCoarse\n"); return 1; }
    if (testV2AnchorSubtreeAnd768d() != 0) { fprintf(stderr, "[FAIL] testV2AnchorSubtreeAnd768d\n"); return 1; }
    if (testV2BClusterIvfDocsAndFullProof() != 0) { fprintf(stderr, "[FAIL] testV2BClusterIvfDocsAndFullProof\n"); return 1; }
    printf("[PASS] testCore: 16/16 unit + v2B ClusterIVF/Docs/FullProof + v2A Anchor/Subtree64/AVX2/768d-GPU/Ring/Vk/Pipe/BPF tests passed\n");
    return 0;
}
