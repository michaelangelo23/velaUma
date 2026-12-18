#define _GNU_SOURCE
#include "velaTopK.h"
#include "gateStats.h"
#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static bool cpuHasAvx2(void) {
#if defined(__x86_64__)
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (v >= 0) return v != 0;
    int ok = __builtin_cpu_supports("avx2") ? 1 : 0;
    __atomic_store_n(&cached, ok, __ATOMIC_RELAXED);
    return ok != 0;
#else
    return false;
#endif
}

static int writeAll(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t w = write(fd, p, len);
        if (w < 0) { if (errno == EINTR) continue; return -1; }
        if (w == 0) { errno = EIO; return -1; }
        p += (size_t)w; len -= (size_t)w;
    }
    return 0;
}

static int readAll(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    while (len > 0) {
        ssize_t r = read(fd, p, len);
        if (r < 0) { if (errno == EINTR) continue; return -1; }
        if (r == 0) return -1;
        p += (size_t)r; len -= (size_t)r;
    }
    return 0;
}

bool velaRankBetter(const RankItem *a, const RankItem *b) {
    return (a->score > b->score) || (a->score == b->score && a->docId < b->docId);
}

int velaTopKInit(VelaTopK *tk, uint32_t k) {
    if (!tk || k == 0 || k > VELA_MAX_TOPK) return -1;
    memset(tk, 0, sizeof(*tk));
    tk->items = calloc(k, sizeof(RankItem));
    if (!tk->items) return -1;
    tk->cap = k;
    return 0;
}

void velaTopKReset(VelaTopK *tk) { if (tk) tk->count = 0; }

void velaTopKDestroy(VelaTopK *tk) {
    if (!tk) return;
    free(tk->items);
    memset(tk, 0, sizeof(*tk));
}

void velaTopKPush(VelaTopK *tk, int32_t score, uint64_t docId) {
    if (!tk || !tk->items || tk->cap == 0) return;
    RankItem cand = { .score = score, .pad = 0, .docId = docId };
    if (tk->count == tk->cap && !velaRankBetter(&cand, &tk->items[tk->count - 1])) return;

    uint32_t pos = tk->count;
    if (tk->count < tk->cap) tk->count++;
    else pos = tk->cap - 1u;

    while (pos > 0 && velaRankBetter(&cand, &tk->items[pos - 1u])) {
        tk->items[pos] = tk->items[pos - 1u];
        pos--;
    }
    tk->items[pos] = cand;
}

void velaTopKMerge(VelaTopK *dst, const VelaTopK *src) {
    if (!dst || !src) return;
    for (uint32_t i = 0; i < src->count; i++) velaTopKPush(dst, src->items[i].score, src->items[i].docId);
}

bool velaTopKEqual(const VelaTopK *a, const VelaTopK *b) {
    if (!a || !b || a->count != b->count) return false;
    for (uint32_t i = 0; i < a->count; i++) {
        if (a->items[i].score != b->items[i].score || a->items[i].docId != b->items[i].docId) return false;
    }
    return true;
}

#if defined(__x86_64__)
__attribute__((target("avx2")))
static void scanContigAvx2(VelaTopK *tk, const int32_t *scores, uint32_t n, uint64_t baseDocId) {
    uint32_t i = 0;
    while (i < n && tk->count < tk->cap) {
        velaTopKPush(tk, scores[i], baseDocId + i);
        i++;
    }
    if (i >= n) return;

    int32_t thresh = tk->items[tk->cap - 1u].score;
    /* Check score >= thresh via !(thresh > score) == (score > thresh - 1), safe when thresh > INT32_MIN. */
    __m256i vThresh = _mm256_set1_epi32(thresh);
    for (; n >= 8u && i <= n - 8u; i += 8u) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(scores + i));
        __m256i lt = _mm256_cmpgt_epi32(vThresh, v); /* 1 iff v < thresh */
        int mask = _mm256_movemask_ps(_mm256_castsi256_ps(lt));
        if (mask != 0xFF) {
            int hitMask = (~mask) & 0xFF;
            while (hitMask) {
                int lane = __builtin_ctz((unsigned)hitMask);
                hitMask &= hitMask - 1;
                velaTopKPush(tk, scores[i + (uint32_t)lane], baseDocId + i + (uint64_t)lane);
            }
            int32_t newT = tk->items[tk->cap - 1u].score;
            if (newT != thresh) {
                thresh = newT;
                vThresh = _mm256_set1_epi32(thresh);
            }
        }
    }
    for (; i < n; i++) {
        if (scores[i] >= thresh) {
            velaTopKPush(tk, scores[i], baseDocId + i);
            thresh = tk->items[tk->cap - 1u].score;
        }
    }
}
#endif

void velaTopKScanContig(VelaTopK *tk, const int32_t *scores, uint32_t n, uint64_t baseDocId) {
    if (!tk || !scores || n == 0 || !tk->items || tk->cap == 0) return;
#if defined(__x86_64__)
    if (cpuHasAvx2()) {
        scanContigAvx2(tk, scores, n, baseDocId);
        return;
    }
#endif
    for (uint32_t i = 0; i < n; i++) velaTopKPush(tk, scores[i], baseDocId + i);
}

void velaTopKScanPages(VelaTopK *tk, const int32_t *scores, const uint64_t *pageIds,
                       uint32_t nPages, uint32_t vpp, uint64_t nVecsTotal) {
    if (!tk || !scores || !pageIds || nPages == 0 || vpp == 0) return;
    for (uint32_t p = 0; p < nPages; p++) {
        uint64_t baseId = pageIds[p] * (uint64_t)vpp;
        if (baseId >= nVecsTotal) continue;
        uint64_t valid = nVecsTotal - baseId;
        if (valid > vpp) valid = vpp;
        velaTopKScanContig(tk, scores + (size_t)p * vpp, (uint32_t)valid, baseId);
    }
}

#if defined(__x86_64__)
__attribute__((target("avx2")))
static int32_t dotInt4Avx2(const uint8_t *a, const uint8_t *b, uint32_t dim) {
    const __m256i maskLo = _mm256_set1_epi8(0x0F);
    const __m256i bias8  = _mm256_set1_epi8(0x08);
    __m256i acc = _mm256_setzero_si256();
    uint32_t half = dim / 2u;
    uint32_t i = 0;
    for (; i + 32u <= half; i += 32u) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));

        /* Decode signed 4-bit nibbles via ((n & 0xF) ^ 8) - 8 into int16 lanes cleanly. */
        __m256i aLo = _mm256_sub_epi8(_mm256_xor_si256(_mm256_and_si256(va, maskLo), bias8), bias8);
        __m256i bLo = _mm256_sub_epi8(_mm256_xor_si256(_mm256_and_si256(vb, maskLo), bias8), bias8);
        __m256i aHi = _mm256_sub_epi8(_mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(va, 4), maskLo), bias8), bias8);
        __m256i bHi = _mm256_sub_epi8(_mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(vb, 4), maskLo), bias8), bias8);

        /* Sign-extend low & high 128-bit halves to int16 and multiply-add to int32 (100% exact). */
        __m256i aLo0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(aLo));
        __m256i bLo0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(bLo));
        __m256i aLo1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(aLo, 1));
        __m256i bLo1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(bLo, 1));

        __m256i aHi0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(aHi));
        __m256i bHi0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(bHi));
        __m256i aHi1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(aHi, 1));
        __m256i bHi1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(bHi, 1));

        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(aLo0, bLo0));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(aLo1, bLo1));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(aHi0, bHi0));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(aHi1, bHi1));
    }
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    int32_t sum = _mm_cvtsi128_si32(s);
    for (; i < half; i++) {
        uint8_t ba = a[i], bb = b[i];
        int32_t a0 = (int32_t)((ba & 0x0Fu) ^ 0x08u) - 8;
        int32_t a1 = (int32_t)(((ba >> 4) & 0x0Fu) ^ 0x08u) - 8;
        int32_t b0 = (int32_t)((bb & 0x0Fu) ^ 0x08u) - 8;
        int32_t b1 = (int32_t)(((bb >> 4) & 0x0Fu) ^ 0x08u) - 8;
        sum += a0 * b0 + a1 * b1;
    }
    return sum;
}

__attribute__((target("avx2")))
static int32_t dotInt8Avx2(const int8_t *a, const int8_t *b, uint32_t dim) {
    __m256i acc = _mm256_setzero_si256();
    uint32_t i = 0;
    for (; i + 32u <= dim; i += 32u) {
        __m128i a0 = _mm_loadu_si128((const __m128i *)(a + i));
        __m128i b0 = _mm_loadu_si128((const __m128i *)(b + i));
        __m128i a1 = _mm_loadu_si128((const __m128i *)(a + i + 16));
        __m128i b1 = _mm_loadu_si128((const __m128i *)(b + i + 16));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(a0), _mm256_cvtepi8_epi16(b0)));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(a1), _mm256_cvtepi8_epi16(b1)));
    }
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    int32_t sum = _mm_cvtsi128_si32(s);
    for (; i < dim; i++) sum += (int32_t)a[i] * (int32_t)b[i];
    return sum;
}
#endif

int32_t velaCpuDotInt4Dim(const uint8_t *a, const uint8_t *b, uint32_t dim) {
#if defined(__x86_64__)
    if (cpuHasAvx2()) return dotInt4Avx2(a, b, dim);
#endif
    int32_t sum = 0;
    uint32_t half = dim / 2u;
    for (uint32_t i = 0; i < half; i++) {
        uint8_t ba = a[i], bb = b[i];
        int32_t a0 = (int32_t)((ba & 0x0Fu) ^ 0x08u) - 8;
        int32_t a1 = (int32_t)(((ba >> 4) & 0x0Fu) ^ 0x08u) - 8;
        int32_t b0 = (int32_t)((bb & 0x0Fu) ^ 0x08u) - 8;
        int32_t b1 = (int32_t)(((bb >> 4) & 0x0Fu) ^ 0x08u) - 8;
        sum += a0 * b0 + a1 * b1;
    }
    return sum;
}

int32_t velaCpuDotInt8Dim(const int8_t *a, const int8_t *b, uint32_t dim) {
#if defined(__x86_64__)
    if (cpuHasAvx2()) return dotInt8Avx2(a, b, dim);
#endif
    int32_t sum = 0;
    for (uint32_t i = 0; i < dim; i++) sum += (int32_t)a[i] * (int32_t)b[i];
    return sum;
}

int32_t velaCpuDotInt4(const uint8_t a[VELA_BYTES_VEC_INT4], const uint8_t b[VELA_BYTES_VEC_INT4]) {
    return velaCpuDotInt4Dim(a, b, VELA_VEC_DIM);
}

int32_t velaCpuDotInt8(const int8_t a[VELA_BYTES_VEC_INT8], const int8_t b[VELA_BYTES_VEC_INT8]) {
    return velaCpuDotInt8Dim(a, b, VELA_VEC_DIM);
}

void velaCpuScorePageDim(uint32_t fmt, uint32_t dim, const uint8_t page[VELA_PAGE_BYTES],
                         uint64_t pageIdx, uint64_t nVecsTotal,
                         const uint8_t *queries, uint32_t nQueries, VelaTopK *topKPerQ) {
    uint32_t vpp = velaVecsPerPage(fmt, dim);
    uint32_t vBytes = velaVecBytes(fmt, dim);
    if (vpp == 0 || vBytes == 0) return;
    uint64_t baseId = pageIdx * (uint64_t)vpp;
    if (baseId >= nVecsTotal) return;
    uint64_t valid = nVecsTotal - baseId;
    if (valid > vpp) valid = vpp;

    for (uint64_t r = 0; r < valid; r++) {
        const uint8_t *row = page + r * vBytes;
        uint64_t docId = baseId + r;
        for (uint32_t q = 0; q < nQueries; q++) {
            const uint8_t *qv = queries + (size_t)q * vBytes;
            int32_t s = (fmt == VELA_FMT_INT4)
                ? velaCpuDotInt4Dim(row, qv, dim)
                : velaCpuDotInt8Dim((const int8_t *)row, (const int8_t *)qv, dim);
            velaTopKPush(&topKPerQ[q], s, docId);
        }
    }
}

void velaCpuScorePage(uint32_t fmt, const uint8_t page[VELA_PAGE_BYTES], uint64_t pageIdx,
                      uint64_t nVecsTotal, const uint8_t *queries, uint32_t nQueries,
                      VelaTopK *topKPerQ) {
    velaCpuScorePageDim(fmt, VELA_VEC_DIM, page, pageIdx, nVecsTotal, queries, nQueries, topKPerQ);
}

int velaProofWriteEx(const char *path, const VelaMeta *meta,
                     const VelaIndex *idxOpt, uint32_t nProbeOpt,
                     const uint8_t *queryVec,
                     const uint64_t *sortedPages, const uint8_t (*pageData)[VELA_PAGE_BYTES],
                     uint32_t nCandPages, const VelaTopK *claimedTopK) {
    if (!path || !meta || !queryVec || !sortedPages || !pageData || !claimedTopK ||
        nCandPages == 0 || nCandPages > VELA_MAX_PROOF_PAGES ||
        claimedTopK->count == 0 || claimedTopK->count > VELA_MAX_TOPK) {
        return -1;
    }
    if ((idxOpt != NULL) != (nProbeOpt > 0)) return -1;

    uint8_t *rBuf = NULL;
    size_t rBytes = 0;
    uint32_t effProbe = 0;
    if (idxOpt) {
        if (!idxOpt->clusterPacked || !sha256Equal(idxOpt->routingHash, meta->hdr.idxHash)) return -1;
        effProbe = (nProbeOpt > idxOpt->hdr.nBuckets) ? idxOpt->hdr.nBuckets : nProbeOpt;
        rBytes = velaIndexRoutingBytes(idxOpt->hdr.nBuckets, idxOpt->hdr.dim);
        if (rBytes == 0 || rBytes > (size_t)UINT32_MAX) return -1;
        rBuf = malloc(rBytes);
        if (!rBuf || velaIndexSerializeRouting(idxOpt, rBuf, rBytes) != 0) {
            free(rBuf); return -1;
        }
    }

    for (uint32_t i = 0; i < nCandPages; i++) {
        if (sortedPages[i] >= meta->hdr.nPages) { free(rBuf); return -1; }
        if (i > 0 && sortedPages[i] <= sortedPages[i - 1]) { free(rBuf); return -1; }
    }

    static uint64_t tmpSeq = 0;
    uint64_t seq = __atomic_fetch_add(&tmpSeq, 1, __ATOMIC_RELAXED);
    char tmpPath[560];
    if (snprintf(tmpPath, sizeof(tmpPath), "%s.%ld.%llu.tmp",
                 path, (long)getpid(), (unsigned long long)seq) >= (int)sizeof(tmpPath)) {
        free(rBuf); return -1;
    }

    int fd = open(tmpPath, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (fd < 0) { free(rBuf); return -1; }

    VelaProofHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "VPRF", 4);
    hdr.version     = VELA_PROOF_VERSION;
    hdr.fmt         = meta->hdr.fmt;
    hdr.dim         = meta->hdr.dim;
    hdr.k           = claimedTopK->count;
    hdr.nCandPages  = nCandPages;
    hdr.nVecsTotal  = meta->hdr.nVecs;
    hdr.nPagesTotal = meta->hdr.nPages;
    hdr.scale       = meta->hdr.scale;
    hdr.nProbe      = effProbe;
    memcpy(hdr.rootHash,   meta->hdr.rootHash,   VELA_HASH_BYTES);
    memcpy(hdr.idxHash,    meta->hdr.idxHash,    VELA_HASH_BYTES);
    memcpy(hdr.docsHash,   meta->hdr.docsHash,   VELA_HASH_BYTES);
    memcpy(hdr.anchorHash, meta->hdr.anchorHash, VELA_HASH_BYTES);

    uint32_t vBytes = velaVecBytes(meta->hdr.fmt, meta->hdr.dim);
    int rc = 0;
    if (writeAll(fd, &hdr, sizeof(hdr)) != 0 ||
        writeAll(fd, queryVec, vBytes) != 0 ||
        writeAll(fd, claimedTopK->items, (size_t)claimedTopK->count * sizeof(RankItem)) != 0) {
        rc = -1;
    }
    if (rc == 0 && effProbe > 0) {
        uint32_t rMeta[2] = { (uint32_t)rBytes, 0u };
        if (writeAll(fd, rMeta, sizeof(rMeta)) != 0 || writeAll(fd, rBuf, rBytes) != 0) {
            rc = -1;
        }
    }
    free(rBuf);

    for (uint32_t i = 0; rc == 0 && i < nCandPages; i++) {
        MerkleProof pr;
        if (merkleExtractProof(&meta->tree, sortedPages[i], &pr) != 0) { rc = -1; break; }
        uint32_t metaPair[2] = { pr.len, 0u };
        if (writeAll(fd, &sortedPages[i], sizeof(uint64_t)) != 0 ||
            writeAll(fd, metaPair, sizeof(metaPair)) != 0 ||
            (pr.len > 0 && writeAll(fd, pr.siblings, (size_t)pr.len * VELA_HASH_BYTES) != 0) ||
            writeAll(fd, pageData[i], VELA_PAGE_BYTES) != 0) {
            rc = -1;
            break;
        }
    }

    if (rc == 0 && fdatasync(fd) != 0) rc = -1;
    if (close(fd) != 0) rc = -1;
    if (rc == 0 && rename(tmpPath, path) != 0) rc = -1;
    if (rc == 0) {
        char dBuf[560];
        const char *sl = strrchr(path, '/');
        if (!sl) strcpy(dBuf, ".");
        else if (sl == path) strcpy(dBuf, "/");
        else { size_t dn = (size_t)(sl - path); if (dn < sizeof(dBuf)) { memcpy(dBuf, path, dn); dBuf[dn] = '\0'; } else { dBuf[0] = '\0'; rc = -1; } }
        if (rc == 0 && dBuf[0]) {
            int dfd = open(dBuf, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            if (dfd < 0 || fsync(dfd) != 0) rc = -1;
            if (dfd >= 0) close(dfd);
        }
    }
    if (rc != 0) unlink(tmpPath);
    return rc;
}

int velaProofWrite(const char *path, const VelaMeta *meta, const uint8_t *queryVec,
                   const uint64_t *sortedPages, const uint8_t (*pageData)[VELA_PAGE_BYTES],
                   uint32_t nCandPages, const VelaTopK *claimedTopK) {
    return velaProofWriteEx(path, meta, NULL, 0, queryVec, sortedPages, pageData, nCandPages, claimedTopK);
}

int velaProofVerifyOffline(const char *path, const uint8_t pinnedAnchor[VELA_HASH_BYTES],
                           const uint8_t *expectedQueryOpt, size_t expectedQueryLen,
                           uint32_t expectedKOpt, VelaProofReport *outReport) {
    if (!path || !pinnedAnchor) return -1;
    uint64_t t0 = nowMonoNs();

    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -1;

    VelaProofHdr hdr;
    if (readAll(fd, &hdr, sizeof(hdr)) != 0) { close(fd); return -1; }

    uint8_t zeroRes[16] = {0};
    if (memcmp(hdr.magic, "VPRF", 4) != 0 ||
        hdr.version != VELA_PROOF_VERSION ||
        !velaDimValid(hdr.fmt, hdr.dim) ||
        hdr.k == 0 || hdr.k > VELA_MAX_TOPK ||
        hdr.nCandPages == 0 || hdr.nCandPages > VELA_MAX_PROOF_PAGES ||
        hdr.nVecsTotal == 0 || hdr.nPagesTotal == 0 ||
        hdr.nPagesTotal > VELA_MAX_MERKLE_PAGES ||
        !isfinite(hdr.scale) || hdr.scale <= 0.0f || hdr.nProbe > VELA_INDEX_MAX_BUCKETS ||
        memcmp(hdr.reserved, zeroRes, sizeof(zeroRes)) != 0) {
        close(fd); return -1;
    }

    uint32_t vpp = velaVecsPerPage(hdr.fmt, hdr.dim);
    uint32_t vBytes = velaVecBytes(hdr.fmt, hdr.dim);
    if (hdr.nPagesTotal != (hdr.nVecsTotal - 1ULL) / (uint64_t)vpp + 1ULL) {
        close(fd); return -1;
    }

    /* Reconstruct exact VelaMetaHdr[0..159] and verify SHA-256(0x02 || metaHdr[0..159]) == pinnedAnchor!
       This cryptographically binds fmt, dim, nVecsTotal, nPagesTotal, scale, rootHash, idxHash, docsHash! */
    VelaMetaHdr mHdr;
    memset(&mHdr, 0, sizeof(mHdr));
    memcpy(mHdr.magic, "VELA", 4);
    mHdr.version     = VELA_META_VERSION;
    mHdr.fmt         = hdr.fmt;
    mHdr.dim         = hdr.dim;
    mHdr.vecsPerPage = vpp;
    mHdr.flags       = 0;
    mHdr.nVecs       = hdr.nVecsTotal;
    mHdr.nPages      = hdr.nPagesTotal;
    mHdr.scale       = hdr.scale;
    memcpy(mHdr.rootHash, hdr.rootHash, VELA_HASH_BYTES);
    memcpy(mHdr.idxHash,  hdr.idxHash,  VELA_HASH_BYTES);
    memcpy(mHdr.docsHash, hdr.docsHash, VELA_HASH_BYTES);

    uint8_t expAnchor[VELA_HASH_BYTES];
    sha256AnchorHash(&mHdr, 160, expAnchor);
    if (!sha256Equal(expAnchor, hdr.anchorHash) || !sha256Equal(expAnchor, pinnedAnchor)) {
        close(fd); return -1;
    }

    uint8_t queryVec[VELA_MAX_DIM] = {0};
    if (readAll(fd, queryVec, vBytes) != 0) { close(fd); return -1; }
    if (expectedQueryOpt && (expectedQueryLen != (size_t)vBytes || memcmp(queryVec, expectedQueryOpt, vBytes) != 0)) {
        close(fd); return -1;
    }

    VelaTopK claimed = {0}, recomputed = {0};
    if (velaTopKInit(&claimed, hdr.k) != 0 || velaTopKInit(&recomputed, hdr.k) != 0) {
        velaTopKDestroy(&claimed); velaTopKDestroy(&recomputed); close(fd); return -1;
    }
    if (readAll(fd, claimed.items, (size_t)hdr.k * sizeof(RankItem)) != 0) {
        velaTopKDestroy(&claimed); velaTopKDestroy(&recomputed); close(fd); return -1;
    }
    claimed.count = hdr.k;
    for (uint32_t i = 0; i < hdr.k; i++) {
        if (claimed.items[i].pad != 0) {
            velaTopKDestroy(&claimed); velaTopKDestroy(&recomputed); close(fd); return -1;
        }
        if (i > 0 && !velaRankBetter(&claimed.items[i - 1], &claimed.items[i])) {
            velaTopKDestroy(&claimed); velaTopKDestroy(&recomputed); close(fd); return -1;
        }
    }

    /* If nProbe > 0, cryptographically authenticate IVF routing block against idxHash (bound in pinnedAnchor)
       and replay deterministic top-nProbe page selection so the prover cannot omit or swap clusters! */
    uint64_t *expPages = NULL;
    bool ivfOk = false;
    if (hdr.nProbe > 0) {
        uint8_t zeroH[VELA_HASH_BYTES] = {0};
        if (sha256Equal(hdr.idxHash, zeroH)) {
            velaTopKDestroy(&claimed); velaTopKDestroy(&recomputed); close(fd); return -1;
        }
        uint32_t rMeta[2] = {0, 0};
        size_t maxRBytes = velaIndexRoutingBytes(VELA_INDEX_MAX_BUCKETS, hdr.dim);
        if (readAll(fd, rMeta, sizeof(rMeta)) != 0 || rMeta[1] != 0 ||
            rMeta[0] < sizeof(VelaIdxHdr) || (size_t)rMeta[0] > maxRBytes) {
            velaTopKDestroy(&claimed); velaTopKDestroy(&recomputed); close(fd); return -1;
        }
        uint8_t *rBuf = malloc(rMeta[0]);
        if (!rBuf || readAll(fd, rBuf, rMeta[0]) != 0) {
            free(rBuf); velaTopKDestroy(&claimed); velaTopKDestroy(&recomputed); close(fd); return -1;
        }
        VelaIndex rIdx = {0};
        if (velaIndexParseRouting(rBuf, rMeta[0], hdr.idxHash, &rIdx) != 0 ||
            rIdx.hdr.fmt != hdr.fmt || rIdx.hdr.dim != hdr.dim ||
            rIdx.hdr.nVecs != hdr.nVecsTotal || rIdx.hdr.nPages != hdr.nPagesTotal ||
            hdr.nProbe > rIdx.hdr.nBuckets) {
            free(rBuf); velaIndexDestroy(&rIdx);
            velaTopKDestroy(&claimed); velaTopKDestroy(&recomputed); close(fd); return -1;
        }
        free(rBuf);

        uint32_t maxExp = (hdr.nPagesTotal < VELA_MAX_PROOF_PAGES)
            ? (uint32_t)hdr.nPagesTotal : (uint32_t)VELA_MAX_PROOF_PAGES;
        expPages = malloc((size_t)maxExp * sizeof(uint64_t));
        uint32_t expCnt = 0;
        if (!expPages ||
            velaIndexSelectPages(&rIdx, queryVec, hdr.nProbe, expPages, maxExp, &expCnt) != 0 ||
            expCnt != hdr.nCandPages) {
            free(expPages); velaIndexDestroy(&rIdx);
            velaTopKDestroy(&claimed); velaTopKDestroy(&recomputed); close(fd); return -1;
        }
        velaIndexDestroy(&rIdx);
        ivfOk = true;
    }

    uint8_t page[VELA_PAGE_BYTES];
    uint64_t prevIdx = 0;
    uint64_t vecsScored = 0;
    int bad = 0;

    for (uint32_t i = 0; i < hdr.nCandPages; i++) {
        uint64_t pageIdx = 0;
        uint32_t metaPair[2] = {0, 0};
        if (readAll(fd, &pageIdx, sizeof(pageIdx)) != 0 ||
            readAll(fd, metaPair, sizeof(metaPair)) != 0) {
            bad = 1; break;
        }
        if (pageIdx >= hdr.nPagesTotal || (i > 0 && pageIdx <= prevIdx) ||
            (expPages && pageIdx != expPages[i]) ||
            metaPair[0] > VELA_MAX_MERKLE_DEPTH || metaPair[1] != 0) {
            bad = 1; break;
        }
        prevIdx = pageIdx;

        MerkleProof pr;
        memset(&pr, 0, sizeof(pr));
        pr.leafIdx = pageIdx;
        pr.nPages  = hdr.nPagesTotal;
        pr.len     = metaPair[0];
        if ((pr.len > 0 && readAll(fd, pr.siblings, (size_t)pr.len * VELA_HASH_BYTES) != 0) ||
            readAll(fd, page, VELA_PAGE_BYTES) != 0) {
            bad = 1; break;
        }

        uint8_t leaf[VELA_HASH_BYTES];
        merkleLeafHash(pageIdx, page, leaf);
        if (!merkleVerifyProof(leaf, pageIdx, hdr.nPagesTotal, &pr, hdr.rootHash)) {
            bad = 1; break;
        }

        uint64_t baseId = pageIdx * (uint64_t)vpp;
        uint64_t valid = (baseId < hdr.nVecsTotal) ? (hdr.nVecsTotal - baseId) : 0;
        if (valid > vpp) valid = vpp;
        vecsScored += valid;

        velaCpuScorePageDim(hdr.fmt, hdr.dim, page, pageIdx, hdr.nVecsTotal, queryVec, 1, &recomputed);
    }

    uint8_t extra = 0;
    ssize_t tail;
    do { tail = read(fd, &extra, 1); } while (tail < 0 && errno == EINTR);
    if (tail != 0) bad = 1;
    close(fd);

    if (!bad && expectedKOpt > 0) {
        uint64_t expCount = (vecsScored < expectedKOpt) ? vecsScored : (uint64_t)expectedKOpt;
        if ((uint64_t)hdr.k != expCount) bad = 1;
    }
    if (!bad && !velaTopKEqual(&claimed, &recomputed)) bad = 1;

    uint64_t t1 = nowMonoNs();
    if (!bad && outReport) {
        outReport->fmt         = hdr.fmt;
        outReport->dim         = hdr.dim;
        outReport->k           = hdr.k;
        outReport->nProbe      = hdr.nProbe;
        outReport->nCandPages  = hdr.nCandPages;
        outReport->nVecsScored = vecsScored;
        outReport->ivfVerified = ivfOk;
        outReport->elapsedMs   = (double)(t1 - t0) * 1e-6;
    }

    free(expPages);
    velaTopKDestroy(&claimed);
    velaTopKDestroy(&recomputed);
    return bad ? -1 : 0;
}
