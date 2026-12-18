#define _GNU_SOURCE
#include "gateStats.h"
#include "velaDocs.h"
#include "velaEmbed.h"
#include "velaFormat.h"
#include "velaIndex.h"
#include "velaPipe.h"
#include "velaRing.h"
#include "velaTopK.h"
#include "velaVk.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef VELA_SHADER_DIR
#define VELA_SHADER_DIR "shaders"
#endif

static void usage(void) {
    fprintf(stderr,
        "usage: velaQuery --index PREFIX [--anchor HEX64]\n"
        "         (--text \"query\" [--embed-url URL] [--model GGUF] [--llama-server BIN]\n"
        "          | --fvec-file FILE.fvecs [--qidx N])\n"
        "         [--top K] [--nprobe P] [--chunks] [--full-scan] [--proof OUT.vprf]\n");
}

static int parseU64Strict(const char *s, uint64_t *out) {
    if (!s || s[0] == '\0' || s[0] < '0' || s[0] > '9') return -1;
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || !end || *end != '\0') return -1;
    *out = (uint64_t)v;
    return 0;
}

static int readQueryFromFvecs(const char *path, uint64_t qIdx, uint32_t expectedDim, float *outVec) {
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) { close(fd); return -1; }
    uint64_t recBytes = (uint64_t)sizeof(uint32_t) + (uint64_t)expectedDim * (uint64_t)sizeof(float);
    uint64_t maxRecs = (uint64_t)st.st_size / recBytes;
    if (qIdx >= maxRecs) { close(fd); return -1; }
    off_t off = (off_t)(qIdx * recBytes);
    uint32_t d = 0;
    if (pread(fd, &d, sizeof(d), off) != (ssize_t)sizeof(d) || d != expectedDim) {
        close(fd); return -1;
    }
    size_t vBytes = (size_t)expectedDim * sizeof(float);
    if (pread(fd, outVec, vBytes, off + (off_t)sizeof(d)) != (ssize_t)vBytes) {
        close(fd); return -1;
    }
    close(fd);
    for (uint32_t i = 0; i < expectedDim; i++) {
        if (!isfinite(outVec[i])) return -1;
    }
    return 0;
}

static void printSanitized(const char *s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p >= 0x20u && *p != 0x7Fu) putchar((int)*p);
        else putchar(' ');
    }
}

int main(int argc, char **argv) {
    const char *prefix = NULL, *ancHex = NULL;
    const char *queryText = NULL, *fvecPath = NULL, *proofPath = NULL;
    const char *embedUrl = NULL, *modelPath = NULL, *serverBin = NULL;
    uint64_t topK = 5, nProbe = 8, qIdx = 0;
    bool chunkMode = false, fullScan = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--index") == 0 && i + 1 < argc) prefix = argv[++i];
        else if ((strcmp(argv[i], "--anchor") == 0 || strcmp(argv[i], "--root") == 0) && i + 1 < argc) ancHex = argv[++i];
        else if (strcmp(argv[i], "--text") == 0 && i + 1 < argc) queryText = argv[++i];
        else if (strcmp(argv[i], "--fvec-file") == 0 && i + 1 < argc) fvecPath = argv[++i];
        else if (strcmp(argv[i], "--qidx") == 0 && i + 1 < argc) {
            if (parseU64Strict(argv[++i], &qIdx) != 0) { usage(); return 1; }
        } else if (strcmp(argv[i], "--top") == 0 && i + 1 < argc) {
            if (parseU64Strict(argv[++i], &topK) != 0 || topK == 0 || topK > VELA_MAX_TOPK) { usage(); return 1; }
        } else if (strcmp(argv[i], "--nprobe") == 0 && i + 1 < argc) {
            if (parseU64Strict(argv[++i], &nProbe) != 0 || nProbe == 0 || nProbe > VELA_INDEX_MAX_BUCKETS) { usage(); return 1; }
        } else if (strcmp(argv[i], "--chunks") == 0) chunkMode = true;
        else if (strcmp(argv[i], "--full-scan") == 0) fullScan = true;
        else if (strcmp(argv[i], "--proof") == 0 && i + 1 < argc) proofPath = argv[++i];
        else if (strcmp(argv[i], "--embed-url") == 0 && i + 1 < argc) embedUrl = argv[++i];
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) modelPath = argv[++i];
        else if (strcmp(argv[i], "--llama-server") == 0 && i + 1 < argc) serverBin = argv[++i];
        else { usage(); return 1; }
    }
    if (!prefix || (!queryText && !fvecPath) || (queryText && fvecPath)) {
        usage();
        return 1;
    }

    uint64_t tStart = nowMonoNs();

    uint8_t pinned[VELA_HASH_BYTES];
    const uint8_t *pinPtr = NULL;
    if (ancHex) {
        if (velaHexToHash(ancHex, pinned) != 0) {
            fprintf(stderr, "[FAIL] Invalid --anchor hex\n");
            return 1;
        }
        pinPtr = pinned;
    }

    char shardPath[512], metaPath[512], idxPath[512], docsPath[512];
    if (snprintf(shardPath, sizeof(shardPath), "%s.vshard", prefix) >= (int)sizeof(shardPath) ||
        snprintf(metaPath,  sizeof(metaPath),  "%s.vmeta",  prefix) >= (int)sizeof(metaPath) ||
        snprintf(idxPath,   sizeof(idxPath),   "%s.vidx",   prefix) >= (int)sizeof(idxPath) ||
        snprintf(docsPath,  sizeof(docsPath),  "%s.vdocs",  prefix) >= (int)sizeof(docsPath)) {
        return 1;
    }

    VelaMeta meta = {0};
    if (velaMetaLoad(metaPath, pinPtr, &meta) != 0) {
        fprintf(stderr, "[FAIL] Failed to load/authenticate %s\n", metaPath);
        return 1;
    }

    uint8_t zeroH[VELA_HASH_BYTES] = {0};
    bool hasIdx  = !sha256Equal(meta.hdr.idxHash,  zeroH);
    bool hasDocs = !sha256Equal(meta.hdr.docsHash, zeroH);

    VelaIndex idx = {0};
    VelaDocs docs = {0};
    int rc = 1;
    int shardFd = -1;
    VkCtx ctx = {0};
    VelaRing ring = VELA_RING_INIT;
    VelaVkEngine vk = {0};
    VelaTopK tk = {0};
    uint64_t *candPages = NULL;

    if (hasIdx && velaIndexLoad(idxPath, &meta, &idx) != 0) {
        fprintf(stderr, "[FAIL] Failed to authenticate %s against meta.idxHash\n", idxPath);
        goto cleanup;
    }
    if (hasDocs && (velaDocsLoad(docsPath, meta.hdr.docsHash, &docs) != 0 ||
                    (uint64_t)docs.hdr.nChunks != meta.hdr.nVecs)) {
        fprintf(stderr, "[FAIL] Failed to authenticate %s against meta.docsHash\n", docsPath);
        goto cleanup;
    }

    /* Obtain float32 query vector (either local nomic-embed or .fvecs file). */
    float qF32[VELA_MAX_DIM] = {0};
    uint64_t tEmb0 = nowMonoNs();
    if (queryText) {
        VelaEmbedClient emb = {0};
        if (velaEmbedOpen(embedUrl, modelPath, serverBin, &emb) != 0) {
            fprintf(stderr, "[FAIL] Could not connect to or start local embedding server\n");
            goto cleanup;
        }
        size_t qLen = strlen("search_query: ") + strlen(queryText) + 1u;
        char *prefixed = malloc(qLen);
        if (!prefixed) { velaEmbedClose(&emb); goto cleanup; }
        snprintf(prefixed, qLen, "search_query: %s", queryText);
        const char *arr[1] = { prefixed };
        int erc = velaEmbedBatch(&emb, arr, 1, meta.hdr.dim, qF32);
        free(prefixed);
        velaEmbedClose(&emb);
        if (erc != 0) {
            fprintf(stderr, "[FAIL] Query embedding failed (dim=%u)\n", meta.hdr.dim);
            goto cleanup;
        }
    } else {
        if (readQueryFromFvecs(fvecPath, qIdx, meta.hdr.dim, qF32) != 0) {
            fprintf(stderr, "[FAIL] Failed reading query %llu from %s\n",
                    (unsigned long long)qIdx, fvecPath);
            goto cleanup;
        }
    }
    uint64_t tEmb1 = nowMonoNs();

    uint8_t qQuant[VELA_MAX_DIM] = {0};
    if (meta.hdr.fmt == VELA_FMT_INT4) {
        velaQuantizeF32ToInt4(qF32, meta.hdr.dim, meta.hdr.scale, qQuant);
    } else {
        velaQuantizeF32ToInt8(qF32, meta.hdr.dim, meta.hdr.scale, (int8_t *)qQuant);
    }

    /* Open shard O_DIRECT (falls back cleanly if filesystem rejects O_DIRECT). */
    shardFd = open(shardPath, O_RDONLY | O_DIRECT | O_NOFOLLOW | O_CLOEXEC);
    if (shardFd < 0) shardFd = open(shardPath, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (shardFd < 0 || velaShardCheckFdSize(shardFd, &meta) != 0) {
        fprintf(stderr, "[FAIL] Failed opening/checking shard %s\n", shardPath);
        goto cleanup;
    }

    if (velaVkInitDevice(&ctx) != 0) {
        fprintf(stderr, "[FAIL] Vulkan device init failed\n");
        goto cleanup;
    }

    /* Lightweight non-root 8 MiB udmabuf ring (32 slots x 256 KiB). */
    VelaRingCfg rcfg = {
        .nSlabs       = 1,
        .slabBytes    = 8u * 1024u * 1024u,
        .pagesPerSlot = 64,
        .queueDepth   = 32,
        .usage        = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .sqPoll       = false
    };
    if (velaRingInit(&ctx, &rcfg, &ring) != 0 ||
        velaVkInit(&ctx, VELA_SHADER_DIR, rcfg.pagesPerSlot, &vk) != 0) {
        fprintf(stderr, "[FAIL] Zero-copy VelaRing/VelaVk init failed (check /dev/udmabuf permissions)\n");
        goto cleanup;
    }

    /* For file-ranked mode, pull up to 8x chunks so distinct-file dedup fills --top K. */
    uint32_t internalK = (uint32_t)topK;
    if (hasDocs && !chunkMode) {
        uint64_t expanded = topK * 8ULL;
        if (expanded > VELA_MAX_TOPK) expanded = VELA_MAX_TOPK;
        if (expanded > meta.hdr.nVecs) expanded = meta.hdr.nVecs;
        internalK = (uint32_t)expanded;
    } else if ((uint64_t)internalK > meta.hdr.nVecs) {
        internalK = (uint32_t)meta.hdr.nVecs;
    }
    if (velaTopKInit(&tk, internalK) != 0) goto cleanup;

    uint64_t tIvf0 = nowMonoNs();
    uint32_t pagesScanned = 0;
    uint32_t effProbe = 0;
    bool usedIvf = (hasIdx && !fullScan);

    if (usedIvf) {
        uint32_t maxP = (meta.hdr.nPages < VELA_MAX_PROOF_PAGES)
            ? (uint32_t)meta.hdr.nPages : (uint32_t)VELA_MAX_PROOF_PAGES;
        candPages = malloc((size_t)maxP * sizeof(uint64_t));
        if (!candPages) goto cleanup;
        effProbe = ((uint32_t)nProbe > idx.hdr.nBuckets) ? idx.hdr.nBuckets : (uint32_t)nProbe;
        if (velaIndexSelectPages(&idx, qQuant, effProbe, candPages, maxP, &pagesScanned) != 0) {
            fprintf(stderr, "[FAIL] IVF page selection failed\n");
            goto cleanup;
        }
    }
    uint64_t tIvf1 = nowMonoNs();

    uint64_t tRun0 = nowMonoNs();
    if (usedIvf) {
        if (velaPipeCandRerankEx(&vk, &ring, shardFd, &meta,
                                 proofPath ? &idx : NULL, proofPath ? effProbe : 0,
                                 candPages, pagesScanned, qQuant, internalK,
                                 proofPath, &tk) != 0) {
            fprintf(stderr, "[FAIL] Verified candidate rerank failed\n");
            goto cleanup;
        }
    } else {
        if (proofPath) {
            if (meta.hdr.nPages > VELA_MAX_PROOF_PAGES) {
                fprintf(stderr, "[FAIL] --proof exceeds %u page cap in full-scan mode (use IVF without --full-scan)\n",
                        (unsigned)VELA_MAX_PROOF_PAGES);
                goto cleanup;
            }
            candPages = malloc((size_t)meta.hdr.nPages * sizeof(uint64_t));
            if (!candPages) goto cleanup;
            for (uint64_t p = 0; p < meta.hdr.nPages; p++) candPages[p] = p;
            pagesScanned = (uint32_t)meta.hdr.nPages;
            if (velaPipeCandRerank(&vk, &ring, shardFd, &meta, candPages, pagesScanned,
                                   qQuant, internalK, proofPath, &tk) != 0) {
                fprintf(stderr, "[FAIL] Full verified rerank+proof failed\n");
                goto cleanup;
            }
        } else {
            if (velaPipeScanRerank(&vk, &ring, shardFd, &meta, qQuant, 1, internalK,
                                   2, true, &tk, NULL) != 0) {
                fprintf(stderr, "[FAIL] Full verified scan failed\n");
                goto cleanup;
            }
            pagesScanned = (uint32_t)meta.hdr.nPages;
        }
    }
    uint64_t tRun1 = nowMonoNs();

    char ancOut[65];
    velaHashToHex(meta.hdr.anchorHash, ancOut);
    printf("[PASS] velaQuery (%s, non-root uid=%u): dim=%u fmt=%s mode=%s pages=%u/%llu "
           "embed=%.2fms ivf=%.2fms rerank=%.2fms total=%.2fms\n",
           usedIvf ? "IVF+Rerank" : "FullScan", (unsigned)geteuid(),
           meta.hdr.dim, (meta.hdr.fmt == VELA_FMT_INT4) ? "int4" : "int8",
           (hasDocs && !chunkMode) ? "files" : (hasDocs ? "chunks" : "vecs"),
           pagesScanned, (unsigned long long)meta.hdr.nPages,
           (double)(tEmb1 - tEmb0) * 1e-6,
           (double)(tIvf1 - tIvf0) * 1e-6,
           (double)(tRun1 - tRun0) * 1e-6,
           (double)(tRun1 - tStart) * 1e-6);
    printf("anchor=%s\n", ancOut);
    if (proofPath) {
        printf("proof=%s (ivf=%s nProbe=%u k=%u)\n",
               proofPath, usedIvf ? "YES" : "NO", effProbe, tk.count);
    }

    if (hasDocs && !chunkMode) {
        /* Deduplicate by fileIdx keeping each distinct file's best-scoring chunk! */
        uint32_t seenFiles[VELA_MAX_TOPK];
        uint32_t shown = 0;
        for (uint32_t i = 0; i < tk.count && shown < topK; i++) {
            uint64_t origId = velaIndexOrigId(&idx, tk.items[i].docId);
            uint32_t fIdx = 0, sLine = 0, eLine = 0;
            const char *path = NULL, *snip = NULL;
            if (velaDocsGetChunk(&docs, origId, &fIdx, &path, &sLine, &eLine, &snip) != 0) continue;
            bool dup = false;
            for (uint32_t j = 0; j < shown; j++) {
                if (seenFiles[j] == fIdx) { dup = true; break; }
            }
            if (dup) continue;
            seenFiles[shown++] = fIdx;
            printf("  #%u  score=%6d  ", shown, tk.items[i].score); printSanitized(path); printf(":%u-%u  | ", sLine, eLine); printSanitized(snip); putchar('\n');
        }
    } else if (hasDocs) {
        uint32_t limit = (tk.count < topK) ? tk.count : (uint32_t)topK;
        for (uint32_t i = 0; i < limit; i++) {
            uint64_t origId = velaIndexOrigId(&idx, tk.items[i].docId);
            uint32_t fIdx = 0, sLine = 0, eLine = 0;
            const char *path = NULL, *snip = NULL;
            if (velaDocsGetChunk(&docs, origId, &fIdx, &path, &sLine, &eLine, &snip) != 0) continue;
            printf("  #%u  score=%6d  ", i + 1u, tk.items[i].score); printSanitized(path); printf(":%u-%u  | ", sLine, eLine); printSanitized(snip); putchar('\n');
        }
    } else {
        uint32_t limit = (tk.count < topK) ? tk.count : (uint32_t)topK;
        for (uint32_t i = 0; i < limit; i++) {
            uint64_t origId = velaIndexOrigId(&idx, tk.items[i].docId);
            printf("  #%u  score=%6d  origId=%llu (packedId=%llu)\n",
                   i + 1u, tk.items[i].score,
                   (unsigned long long)origId, (unsigned long long)tk.items[i].docId);
        }
    }

    rc = 0;

cleanup:
    free(candPages);
    velaTopKDestroy(&tk);
    velaVkDestroy(&vk);
    velaRingDestroy(&ctx, &ring);
    vkCtxDestroy(&ctx);
    if (shardFd >= 0) close(shardFd);
    velaDocsDestroy(&docs);
    velaIndexDestroy(&idx);
    velaMetaDestroy(&meta);
    return rc;
}
