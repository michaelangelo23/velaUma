#define _GNU_SOURCE
#include "velaIndex.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void decodeVecFloat(uint32_t fmt, const uint8_t *src, float dst[VELA_VEC_DIM]) {
    if (fmt == VELA_FMT_INT4) {
        for (int i = 0; i < VELA_BYTES_VEC_INT4; i++) {
            uint8_t b = src[i];
            dst[2 * i]     = (float)((int)((b & 0x0Fu) ^ 0x08u) - 8);
            dst[2 * i + 1] = (float)((int)(((b >> 4) & 0x0Fu) ^ 0x08u) - 8);
        }
    } else {
        const int8_t *s8 = (const int8_t *)src;
        for (int i = 0; i < VELA_VEC_DIM; i++) dst[i] = (float)s8[i];
    }
}

static void pageMeanFloat(uint32_t fmt, const uint8_t page[VELA_PAGE_BYTES], uint64_t pageIdx,
                          uint64_t nVecs, float out[VELA_VEC_DIM]) {
    memset(out, 0, VELA_VEC_DIM * sizeof(float));
    uint32_t vpp = (fmt == VELA_FMT_INT4) ? VELA_ROWS_PAGE_INT4 : VELA_ROWS_PAGE_INT8;
    uint32_t vBytes = (fmt == VELA_FMT_INT4) ? VELA_BYTES_VEC_INT4 : VELA_BYTES_VEC_INT8;
    uint64_t baseId = pageIdx * (uint64_t)vpp;
    uint64_t valid = (baseId < nVecs) ? (nVecs - baseId) : 0;
    if (valid > vpp) valid = vpp;
    if (valid == 0) return;

    float v[VELA_VEC_DIM];
    for (uint64_t r = 0; r < valid; r++) {
        decodeVecFloat(fmt, page + r * vBytes, v);
        for (int d = 0; d < VELA_VEC_DIM; d++) out[d] += v[d];
    }
    float inv = 1.0f / (float)valid;
    for (int d = 0; d < VELA_VEC_DIM; d++) out[d] *= inv;
}

static inline float dotF32(const float a[VELA_VEC_DIM], const float b[VELA_VEC_DIM]) {
    float s = 0.0f;
    for (int d = 0; d < VELA_VEC_DIM; d++) s += a[d] * b[d];
    return s;
}

int velaIndexBuildFromShard(const char *shardPath, const VelaMeta *meta,
                            uint32_t nBuckets, VelaIndex *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!shardPath || !meta || meta->hdr.nPages == 0 ||
        meta->hdr.nPages > VELA_MAX_MERKLE_PAGES ||
        meta->hdr.nPages > (uint64_t)UINT32_MAX ||
        nBuckets == 0 || nBuckets > VELA_INDEX_MAX_BUCKETS) {
        return -1;
    }

    uint64_t nPages = meta->hdr.nPages;
    if (nPages > (uint64_t)SIZE_MAX / (VELA_VEC_DIM * sizeof(float))) return -1;
    if (nBuckets > nPages) nBuckets = (uint32_t)nPages;

    int fd = open(shardPath, O_RDONLY | O_CLOEXEC);
    if (fd < 0 || velaShardCheckFdSize(fd, meta) != 0) {
        if (fd >= 0) close(fd);
        return -1;
    }

    float *pageMeans = malloc((size_t)nPages * VELA_VEC_DIM * sizeof(float));
    uint32_t *assign = malloc((size_t)nPages * sizeof(uint32_t));
    uint32_t *counts = calloc(nBuckets, sizeof(uint32_t));
    float *seeds     = malloc((size_t)nBuckets * VELA_VEC_DIM * sizeof(float));
    float *centroids = calloc((size_t)nBuckets * VELA_VEC_DIM, sizeof(float));
    uint32_t *bOff   = calloc((size_t)nBuckets + 1u, sizeof(uint32_t));
    uint64_t *pIds   = malloc((size_t)nPages * sizeof(uint64_t));
    uint8_t *chunk   = malloc(64u * VELA_PAGE_BYTES);

    if (!pageMeans || !assign || !counts || !seeds || !centroids || !bOff || !pIds || !chunk) {
        free(pageMeans); free(assign); free(counts); free(seeds);
        free(centroids); free(bOff); free(pIds); free(chunk);
        close(fd);
        return -1;
    }

    int err = 0;
    for (uint64_t p0 = 0; p0 < nPages && !err; p0 += 64ULL) {
        uint64_t cnt = (nPages - p0 > 64ULL) ? 64ULL : (nPages - p0);
        size_t need = (size_t)cnt * VELA_PAGE_BYTES;
        size_t got = 0;
        while (got < need) {
            ssize_t r = read(fd, chunk + got, need - got);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) { err = 1; break; }
            got += (size_t)r;
        }
        if (err) break;
        for (uint64_t i = 0; i < cnt; i++) {
            pageMeanFloat(meta->hdr.fmt, chunk + i * VELA_PAGE_BYTES, p0 + i,
                          meta->hdr.nVecs, pageMeans + (p0 + i) * VELA_VEC_DIM);
        }
    }
    close(fd);
    free(chunk);

    if (err) {
        free(pageMeans); free(assign); free(counts); free(seeds);
        free(centroids); free(bOff); free(pIds);
        return -1;
    }

    for (uint32_t b = 0; b < nBuckets; b++) {
        uint64_t pIdx = (b * nPages) / (uint64_t)nBuckets;
        float *dst = seeds + (size_t)b * VELA_VEC_DIM;
        memcpy(dst, pageMeans + pIdx * VELA_VEC_DIM, VELA_VEC_DIM * sizeof(float));
        float nrm = sqrtf(dotF32(dst, dst));
        if (nrm > 1e-6f) {
            float inv = 1.0f / nrm;
            for (int d = 0; d < VELA_VEC_DIM; d++) dst[d] *= inv;
        }
    }

    for (uint64_t p = 0; p < nPages; p++) {
        const float *pm = pageMeans + p * VELA_VEC_DIM;
        uint32_t bestB = 0;
        float bestS = -1e30f;
        for (uint32_t b = 0; b < nBuckets; b++) {
            float s = dotF32(pm, seeds + (size_t)b * VELA_VEC_DIM);
            if (s > bestS) { bestS = s; bestB = b; }
        }
        assign[p] = bestB;
        counts[bestB]++;
        float *cb = centroids + (size_t)bestB * VELA_VEC_DIM;
        for (int d = 0; d < VELA_VEC_DIM; d++) cb[d] += pm[d];
    }

    for (uint32_t b = 0; b < nBuckets; b++) {
        if (counts[b] > 0) {
            float inv = 1.0f / (float)counts[b];
            float *cb = centroids + (size_t)b * VELA_VEC_DIM;
            for (int d = 0; d < VELA_VEC_DIM; d++) cb[d] *= inv;
        }
        bOff[b + 1u] = bOff[b] + counts[b];
    }

    uint32_t *cursor = calloc(nBuckets, sizeof(uint32_t));
    if (!cursor) {
        free(pageMeans); free(assign); free(counts); free(seeds);
        free(centroids); free(bOff); free(pIds);
        return -1;
    }
    for (uint64_t p = 0; p < nPages; p++) {
        uint32_t b = assign[p];
        pIds[bOff[b] + cursor[b]++] = p;
    }

    free(cursor);
    free(pageMeans);
    free(assign);
    free(counts);
    free(seeds);

    out->fmt       = meta->hdr.fmt;
    out->nBuckets  = nBuckets;
    out->nPages    = nPages;
    out->centroids = centroids;
    out->bucketOff = bOff;
    out->pageIds   = pIds;
    out->ramBytes  = (size_t)nBuckets * VELA_VEC_DIM * sizeof(float) +
                     ((size_t)nBuckets + 1u) * sizeof(uint32_t) +
                     (size_t)nPages * sizeof(uint64_t);
    return 0;
}

void velaIndexDestroy(VelaIndex *idx) {
    if (!idx) return;
    free(idx->centroids);
    free(idx->bucketOff);
    free(idx->pageIds);
    memset(idx, 0, sizeof(*idx));
}

typedef struct {
    float    score;
    uint32_t bucket;
} BucketScore;

static int cmpBucketDesc(const void *a, const void *b) {
    const BucketScore *ba = (const BucketScore *)a;
    const BucketScore *bb = (const BucketScore *)b;
    if (ba->score != bb->score) return (ba->score < bb->score) ? 1 : -1;
    return (ba->bucket > bb->bucket) - (ba->bucket < bb->bucket);
}

static int cmpU64Asc(const void *a, const void *b) {
    uint64_t pa = *(const uint64_t *)a;
    uint64_t pb = *(const uint64_t *)b;
    return (pa > pb) - (pa < pb);
}

int velaIndexSelectPages(const VelaIndex *idx, const uint8_t *queryVec, uint32_t nProbe,
                         uint64_t *outPages, uint32_t maxPages, uint32_t *outCount) {
    if (!idx || !idx->centroids || !idx->bucketOff || !idx->pageIds ||
        idx->nBuckets == 0 || idx->nBuckets > VELA_INDEX_MAX_BUCKETS ||
        idx->nPages == 0 || idx->nPages > VELA_MAX_MERKLE_PAGES || idx->nPages > (uint64_t)UINT32_MAX ||
        idx->bucketOff[idx->nBuckets] != (uint32_t)idx->nPages ||
        !queryVec || !outPages || !outCount || nProbe == 0 || maxPages == 0) {
        return -1;
    }

    float qf[VELA_VEC_DIM];
    decodeVecFloat(idx->fmt, queryVec, qf);

    /* Score ONLY non-empty buckets so empty buckets never displace populated negative-score buckets. */
    BucketScore scores[VELA_INDEX_MAX_BUCKETS];
    uint32_t nPop = 0;
    for (uint32_t b = 0; b < idx->nBuckets; b++) {
        uint32_t s = idx->bucketOff[b], e = idx->bucketOff[b + 1u];
        if (s > e || e > (uint32_t)idx->nPages) return -1;
        if (s == e) continue;
        scores[nPop].bucket = b;
        scores[nPop].score  = dotF32(qf, idx->centroids + (size_t)b * VELA_VEC_DIM);
        nPop++;
    }
    if (nPop == 0) return -1;
    if (nProbe > nPop) nProbe = nPop;

    qsort(scores, nPop, sizeof(BucketScore), cmpBucketDesc);

    uint32_t cnt = 0;
    for (uint32_t i = 0; i < nProbe; i++) {
        uint32_t b = scores[i].bucket;
        uint32_t len = idx->bucketOff[b + 1u] - idx->bucketOff[b];
        if (len > maxPages - cnt) return -ERANGE; /* refuse silent truncation */
        for (uint32_t pos = idx->bucketOff[b]; pos < idx->bucketOff[b + 1u]; pos++) {
            outPages[cnt++] = idx->pageIds[pos];
        }
    }
    qsort(outPages, cnt, sizeof(uint64_t), cmpU64Asc);
    *outCount = cnt;
    return (cnt > 0) ? 0 : -1;
}
