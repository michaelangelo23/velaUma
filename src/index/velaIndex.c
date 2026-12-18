#define _GNU_SOURCE
#include "velaIndex.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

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

static int fsyncParentDir(const char *path) {
    char dirBuf[560];
    const char *sl = strrchr(path, '/');
    if (!sl) {
        strcpy(dirBuf, ".");
    } else if (sl == path) {
        strcpy(dirBuf, "/");
    } else {
        size_t n = (size_t)(sl - path);
        if (n >= sizeof(dirBuf)) return -1;
        memcpy(dirBuf, path, n);
        dirBuf[n] = '\0';
    }
    int dfd = open(dirBuf, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) return -1;
    int rc = fsync(dfd);
    int crc = close(dfd);
    return (rc == 0 && crc == 0) ? 0 : -1;
}

static void decodeVecFloatDim(uint32_t fmt, uint32_t dim, const uint8_t *src, float *dst) {
    if (fmt == VELA_FMT_INT4) {
        uint32_t half = dim / 2u;
        for (uint32_t i = 0; i < half; i++) {
            uint8_t b = src[i];
            dst[2u * i]      = (float)((int)((b & 0x0Fu) ^ 0x08u) - 8);
            dst[2u * i + 1u] = (float)((int)(((b >> 4) & 0x0Fu) ^ 0x08u) - 8);
        }
    } else {
        const int8_t *s8 = (const int8_t *)src;
        for (uint32_t i = 0; i < dim; i++) dst[i] = (float)s8[i];
    }
}

static inline float dotF32Dim(const float *a, const float *b, uint32_t dim) {
    float s = 0.0f;
    for (uint32_t d = 0; d < dim; d++) s += a[d] * b[d];
    return s;
}

static inline float dist2F32Dim(const float *a, const float *b, uint32_t dim) {
    float s = 0.0f;
    for (uint32_t d = 0; d < dim; d++) {
        float diff = a[d] - b[d];
        s += diff * diff;
    }
    return s;
}

size_t velaIndexRoutingBytes(uint32_t nBuckets, uint32_t dim) {
    if (nBuckets == 0 || nBuckets > VELA_INDEX_MAX_BUCKETS || dim < 128u || dim > VELA_MAX_DIM) return 0;
    return sizeof(VelaIdxHdr)
         + (size_t)nBuckets * (size_t)dim * sizeof(float)
         + (size_t)nBuckets * sizeof(VelaBucketRange);
}

int velaIndexSerializeRouting(const VelaIndex *idx, uint8_t *outBuf, size_t bufBytes) {
    if (!idx || !idx->clusterPacked || !idx->centroids || !idx->ranges || !outBuf) return -1;
    size_t need = velaIndexRoutingBytes(idx->hdr.nBuckets, idx->hdr.dim);
    if (need == 0 || bufBytes < need) return -1;
    size_t cBytes = (size_t)idx->hdr.nBuckets * (size_t)idx->hdr.dim * sizeof(float);
    size_t rBytes = (size_t)idx->hdr.nBuckets * sizeof(VelaBucketRange);
    memcpy(outBuf, &idx->hdr, sizeof(VelaIdxHdr));
    memcpy(outBuf + sizeof(VelaIdxHdr), idx->centroids, cBytes);
    memcpy(outBuf + sizeof(VelaIdxHdr) + cBytes, idx->ranges, rBytes);
    return 0;
}

int velaIndexParseRouting(const uint8_t *buf, size_t bufBytes,
                          const uint8_t *expectedIdxHashOpt,
                          VelaIndex *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!buf || bufBytes < sizeof(VelaIdxHdr)) return -1;

    VelaIdxHdr hdr;
    memcpy(&hdr, buf, sizeof(hdr));
    uint8_t zeroRes[8] = {0};
    if (memcmp(hdr.magic, "VIDX", 4) != 0 ||
        hdr.version != VELA_IDX_VERSION ||
        !velaDimValid(hdr.fmt, hdr.dim) ||
        hdr.nBuckets == 0 || hdr.nBuckets > VELA_INDEX_MAX_BUCKETS ||
        hdr.metric != VELA_METRIC_L2 ||
        hdr.nVecs == 0 || hdr.nVecs > (uint64_t)UINT32_MAX ||
        hdr.nPages == 0 || hdr.nPages > VELA_MAX_MERKLE_PAGES ||
        memcmp(hdr.reserved, zeroRes, sizeof(zeroRes)) != 0) {
        return -1;
    }

    uint32_t vpp = velaVecsPerPage(hdr.fmt, hdr.dim);
    if (hdr.nPages != (hdr.nVecs - 1ULL) / (uint64_t)vpp + 1ULL) return -1;

    size_t need = velaIndexRoutingBytes(hdr.nBuckets, hdr.dim);
    if (need == 0 || bufBytes != need) return -1;

    uint8_t rHash[VELA_HASH_BYTES];
    sha256Hash(buf, need, rHash);
    if (expectedIdxHashOpt && !sha256Equal(rHash, expectedIdxHashOpt)) return -1;

    size_t cCount = (size_t)hdr.nBuckets * (size_t)hdr.dim;
    size_t cBytes = cCount * sizeof(float);
    size_t rBytes = (size_t)hdr.nBuckets * sizeof(VelaBucketRange);

    float *centroids = malloc(cBytes);
    VelaBucketRange *ranges = malloc(rBytes);
    if (!centroids || !ranges) {
        free(centroids); free(ranges);
        return -1;
    }
    memcpy(centroids, buf + sizeof(VelaIdxHdr), cBytes);
    memcpy(ranges, buf + sizeof(VelaIdxHdr) + cBytes, rBytes);

    for (size_t i = 0; i < cCount; i++) {
        if (!isfinite(centroids[i])) {
            free(centroids); free(ranges);
            return -1;
        }
    }
    uint32_t nonEmpty = 0;
    for (uint32_t b = 0; b < hdr.nBuckets; b++) {
        if (ranges[b].startPage > ranges[b].endPage ||
            (uint64_t)ranges[b].endPage > hdr.nPages) {
            free(centroids); free(ranges);
            return -1;
        }
        if (ranges[b].startPage < ranges[b].endPage) nonEmpty++;
    }
    if (nonEmpty == 0) {
        free(centroids); free(ranges);
        return -1;
    }

    out->hdr           = hdr;
    out->centroids     = centroids;
    out->ranges        = ranges;
    out->clusterPacked = true;
    memcpy(out->routingHash, rHash, VELA_HASH_BYTES);
    out->ramBytes      = need;
    return 0;
}

/* ---------- Multi-threaded Lloyd's k-means assignment worker ---------- */
typedef struct {
    const float *vecs;
    const float *centroids;
    uint32_t    *assign;
    double      *partialSums;  /* nBuckets * dim */
    uint32_t    *partialCnts;  /* nBuckets */
    uint64_t     startVec;
    uint64_t     endVec;
    uint32_t     dim;
    uint32_t     nBuckets;
} KMeansWorkerArg;

static void *kmeansAssignWorker(void *arg) {
    KMeansWorkerArg *a = (KMeansWorkerArg *)arg;
    uint32_t dim = a->dim;
    uint32_t K = a->nBuckets;
    memset(a->partialSums, 0, (size_t)K * dim * sizeof(double));
    memset(a->partialCnts, 0, (size_t)K * sizeof(uint32_t));

    for (uint64_t i = a->startVec; i < a->endVec; i++) {
        const float *v = a->vecs + i * (uint64_t)dim;
        uint32_t bestK = 0;
        float bestD = 3.4e38f;
        for (uint32_t k = 0; k < K; k++) {
            float d = dist2F32Dim(v, a->centroids + (size_t)k * dim, dim);
            if (d < bestD) { bestD = d; bestK = k; }
        }
        a->assign[i] = bestK;
        a->partialCnts[bestK]++;
        double *ps = a->partialSums + (size_t)bestK * dim;
        for (uint32_t d = 0; d < dim; d++) ps[d] += (double)v[d];
    }
    return NULL;
}

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

int velaIndexPackClusteredF32(const char *prefix, uint32_t fmt, uint32_t dim,
                              const float *vecs, uint64_t nVecs, float scaleOpt,
                              uint32_t nBuckets, uint32_t nIters,
                              const uint8_t *docsHashOpt,
                              VelaIndex *outIdxOpt, VelaPackStats *outStatsOpt) {
    if (!prefix || !vecs || !velaDimValid(fmt, dim) ||
        nVecs == 0 || nVecs > (uint64_t)UINT32_MAX ||
        nBuckets == 0 || nBuckets > VELA_INDEX_MAX_BUCKETS) {
        return -1;
    }

    uint32_t vpp = velaVecsPerPage(fmt, dim);
    uint64_t nPages = (nVecs - 1ULL) / (uint64_t)vpp + 1ULL;
    if (nPages > VELA_MAX_MERKLE_PAGES) return -1;

    for (uint64_t i = 0; i < nVecs * (uint64_t)dim; i++) {
        if (!isfinite(vecs[i])) return -1;
    }

    if (nBuckets > (uint32_t)nVecs) nBuckets = (uint32_t)nVecs;
    if (nIters == 0) nIters = 12;
    if (nIters > 32) nIters = 32;

    float scale = (isfinite(scaleOpt) && scaleOpt > 0.0f)
        ? scaleOpt : velaCalibrateScaleF32(vecs, nVecs, dim, fmt);
    if (!isfinite(scale) || scale <= 0.0f) return -1;

    if (nVecs > (uint64_t)SIZE_MAX / ((size_t)dim * sizeof(float)) ||
        nVecs > (uint64_t)SIZE_MAX / sizeof(uint32_t)) {
        return -1;
    }
    /* Run k-means on a subsample for very large nVecs to train centroids rapidly, then assign all vectors. */
    uint64_t trainN = (nVecs > 65536ULL) ? 65536ULL : nVecs;
    float *trainVecs = malloc((size_t)trainN * dim * sizeof(float));
    float *centroids = malloc((size_t)nBuckets * dim * sizeof(float));
    float *minD2     = malloc((size_t)trainN * sizeof(float));
    uint32_t *assign = malloc((size_t)nVecs * sizeof(uint32_t));
    if (!trainVecs || !centroids || !minD2 || !assign) {
        free(trainVecs); free(centroids); free(minD2); free(assign);
        return -1;
    }

    /* Deterministic uniform stride sampling for k-means training. */
    for (uint64_t i = 0; i < trainN; i++) {
        uint64_t srcIdx = (trainN == nVecs) ? i : ((i * nVecs) / trainN);
        memcpy(trainVecs + i * dim, vecs + srcIdx * dim, (size_t)dim * sizeof(float));
    }

    /* Deterministic k-means++ initialization on trainVecs. */
    uint64_t rng = 0x76656C61554D4132ULL ^ nVecs ^ ((uint64_t)dim << 16);
    uint64_t first = splitmix64(&rng) % trainN;
    memcpy(centroids, trainVecs + first * dim, (size_t)dim * sizeof(float));
    for (uint64_t i = 0; i < trainN; i++) {
        minD2[i] = dist2F32Dim(trainVecs + i * dim, centroids, dim);
    }
    for (uint32_t k = 1; k < nBuckets; k++) {
        double sumD = 0.0;
        for (uint64_t i = 0; i < trainN; i++) sumD += (double)minD2[i];
        uint64_t chosen = (k * trainN) / nBuckets;
        if (sumD > 1e-12) {
            double r = ((double)(splitmix64(&rng) >> 11) * (1.0 / 9007199254740992.0)) * sumD;
            double acc = 0.0;
            for (uint64_t i = 0; i < trainN; i++) {
                acc += (double)minD2[i];
                if (acc >= r) { chosen = i; break; }
            }
        }
        memcpy(centroids + (size_t)k * dim, trainVecs + chosen * dim, (size_t)dim * sizeof(float));
        for (uint64_t i = 0; i < trainN; i++) {
            float d = dist2F32Dim(trainVecs + i * dim, centroids + (size_t)k * dim, dim);
            if (d < minD2[i]) minD2[i] = d;
        }
    }
    free(minD2);

    /* Multi-threaded Lloyd's iterations on trainVecs (up to 4 threads). */
    int nTh = (trainN >= 4096ULL) ? 4 : 1;
    KMeansWorkerArg wArgs[4];
    memset(wArgs, 0, sizeof(wArgs));
    pthread_t th[4];
    int allocErr = 0;
    for (int t = 0; t < nTh; t++) {
        wArgs[t].partialSums = malloc((size_t)nBuckets * dim * sizeof(double));
        wArgs[t].partialCnts = malloc((size_t)nBuckets * sizeof(uint32_t));
        if (!wArgs[t].partialSums || !wArgs[t].partialCnts) allocErr = 1;
    }
    uint32_t *trainAssign = malloc((size_t)trainN * sizeof(uint32_t));
    double   *totSums     = malloc((size_t)nBuckets * dim * sizeof(double));
    uint32_t *totCnts     = malloc((size_t)nBuckets * sizeof(uint32_t));
    if (allocErr || !trainAssign || !totSums || !totCnts) {
        for (int t = 0; t < nTh; t++) { free(wArgs[t].partialSums); free(wArgs[t].partialCnts); }
        free(trainAssign); free(totSums); free(totCnts);
        free(trainVecs); free(centroids); free(assign);
        return -1;
    }

    for (uint32_t it = 0; it < nIters; it++) {
        for (int t = 0; t < nTh; t++) {
            wArgs[t].vecs      = trainVecs;
            wArgs[t].centroids = centroids;
            wArgs[t].assign    = trainAssign;
            wArgs[t].startVec  = ((uint64_t)t * trainN) / (uint64_t)nTh;
            wArgs[t].endVec    = ((uint64_t)(t + 1) * trainN) / (uint64_t)nTh;
            wArgs[t].dim       = dim;
            wArgs[t].nBuckets  = nBuckets;
        }
        if (nTh == 1) {
            kmeansAssignWorker(&wArgs[0]);
        } else {
            int created = 0, thErr = 0;
            for (int t = 0; t < nTh; t++) {
                if (pthread_create(&th[t], NULL, kmeansAssignWorker, &wArgs[t]) != 0) { thErr = 1; break; }
                created++;
            }
            for (int t = 0; t < created; t++) pthread_join(th[t], NULL);
            if (thErr) {
                for (int t = 0; t < nTh; t++) { free(wArgs[t].partialSums); free(wArgs[t].partialCnts); }
                free(trainAssign); free(totSums); free(totCnts);
                free(trainVecs); free(centroids); free(assign);
                return -1;
            }
        }

        memset(totSums, 0, (size_t)nBuckets * dim * sizeof(double));
        memset(totCnts, 0, (size_t)nBuckets * sizeof(uint32_t));
        for (int t = 0; t < nTh; t++) {
            for (uint32_t k = 0; k < nBuckets; k++) {
                totCnts[k] += wArgs[t].partialCnts[k];
                double *dst = totSums + (size_t)k * dim;
                const double *src = wArgs[t].partialSums + (size_t)k * dim;
                for (uint32_t d = 0; d < dim; d++) dst[d] += src[d];
            }
        }
        for (uint32_t k = 0; k < nBuckets; k++) {
            if (totCnts[k] > 0) {
                double inv = 1.0 / (double)totCnts[k];
                float *c = centroids + (size_t)k * dim;
                const double *s = totSums + (size_t)k * dim;
                for (uint32_t d = 0; d < dim; d++) c[d] = (float)(s[d] * inv);
            }
        }
    }
    free(trainVecs);
    free(trainAssign);

    /* Final full-corpus parallel assignment to trained centroids. */
    int nFullTh = (nVecs >= 4096ULL) ? 4 : 1;
    if (nFullTh > nTh) {
        for (int t = nTh; t < nFullTh; t++) {
            memset(&wArgs[t], 0, sizeof(wArgs[t]));
            wArgs[t].partialSums = malloc((size_t)nBuckets * dim * sizeof(double));
            wArgs[t].partialCnts = malloc((size_t)nBuckets * sizeof(uint32_t));
            if (!wArgs[t].partialSums || !wArgs[t].partialCnts) {
                for (int j = 0; j < nFullTh; j++) { free(wArgs[j].partialSums); free(wArgs[j].partialCnts); }
                free(totSums); free(totCnts); free(centroids); free(assign);
                return -1;
            }
        }
        nTh = nFullTh;
    }

    for (int t = 0; t < nFullTh; t++) {
        wArgs[t].vecs      = vecs;
        wArgs[t].centroids = centroids;
        wArgs[t].assign    = assign;
        wArgs[t].startVec  = ((uint64_t)t * nVecs) / (uint64_t)nFullTh;
        wArgs[t].endVec    = ((uint64_t)(t + 1) * nVecs) / (uint64_t)nFullTh;
        wArgs[t].dim       = dim;
        wArgs[t].nBuckets  = nBuckets;
    }
    if (nFullTh == 1) {
        kmeansAssignWorker(&wArgs[0]);
    } else {
        int created = 0, thErr = 0;
        for (int t = 0; t < nFullTh; t++) {
            if (pthread_create(&th[t], NULL, kmeansAssignWorker, &wArgs[t]) != 0) { thErr = 1; break; }
            created++;
        }
        for (int t = 0; t < created; t++) pthread_join(th[t], NULL);
        if (thErr) {
            for (int t = 0; t < nTh; t++) { free(wArgs[t].partialSums); free(wArgs[t].partialCnts); }
            free(totSums); free(totCnts); free(centroids); free(assign);
            return -1;
        }
    }

    memset(totSums, 0, (size_t)nBuckets * dim * sizeof(double));
    memset(totCnts, 0, (size_t)nBuckets * sizeof(uint32_t));
    for (int t = 0; t < nFullTh; t++) {
        for (uint32_t k = 0; k < nBuckets; k++) {
            totCnts[k] += wArgs[t].partialCnts[k];
            double *dst = totSums + (size_t)k * dim;
            const double *src = wArgs[t].partialSums + (size_t)k * dim;
            for (uint32_t d = 0; d < dim; d++) dst[d] += src[d];
        }
    }
    for (int t = 0; t < nTh; t++) { free(wArgs[t].partialSums); free(wArgs[t].partialCnts); }

    /* Convert cluster centroids into exact quantized coordinate space (c_real / scale)
       so query routing uses quantized queryVec with zero scale drift! */
    float invScale = (scale > 1e-12f) ? (1.0f / scale) : 1.0f;
    for (uint32_t k = 0; k < nBuckets; k++) {
        float *c = centroids + (size_t)k * dim;
        if (totCnts[k] > 0) {
            double inv = (double)invScale / (double)totCnts[k];
            const double *s = totSums + (size_t)k * dim;
            for (uint32_t d = 0; d < dim; d++) c[d] = (float)(s[d] * inv);
        } else {
            memset(c, 0, (size_t)dim * sizeof(float));
        }
    }
    free(totSums);

    /* Compute physically contiguous cluster offsets, origIds permutation, and page ranges! */
    uint32_t *bStart = calloc((size_t)nBuckets + 1u, sizeof(uint32_t));
    uint32_t *cursor = calloc(nBuckets, sizeof(uint32_t));
    VelaBucketRange *ranges = calloc(nBuckets, sizeof(VelaBucketRange));
    uint32_t *origIds = malloc((size_t)nVecs * sizeof(uint32_t));
    float *packedF32  = malloc((size_t)nVecs * dim * sizeof(float));
    if (!bStart || !cursor || !ranges || !origIds || !packedF32) {
        free(bStart); free(cursor); free(ranges); free(origIds); free(packedF32);
        free(totCnts); free(centroids); free(assign);
        return -1;
    }

    for (uint32_t k = 0; k < nBuckets; k++) {
        bStart[k + 1u] = bStart[k] + totCnts[k];
        if (totCnts[k] > 0) {
            uint64_t firstVec = (uint64_t)bStart[k];
            uint64_t lastVec  = (uint64_t)bStart[k + 1u] - 1ULL;
            ranges[k].startPage = (uint32_t)(firstVec / (uint64_t)vpp);
            ranges[k].endPage   = (uint32_t)(lastVec  / (uint64_t)vpp + 1ULL);
        } else {
            ranges[k].startPage = 0;
            ranges[k].endPage   = 0;
        }
    }
    for (uint64_t i = 0; i < nVecs; i++) {
        uint32_t k = assign[i];
        uint32_t dstPos = bStart[k] + cursor[k]++;
        origIds[dstPos] = (uint32_t)i;
        memcpy(packedF32 + (uint64_t)dstPos * dim, vecs + i * dim, (size_t)dim * sizeof(float));
    }
    free(bStart); free(cursor); free(totCnts); free(assign);

    /* Assemble .vidx v2 routing block + origIdsHash and write atomically. */
    VelaIdxHdr ihdr;
    memset(&ihdr, 0, sizeof(ihdr));
    memcpy(ihdr.magic, "VIDX", 4);
    ihdr.version  = VELA_IDX_VERSION;
    ihdr.fmt      = fmt;
    ihdr.dim      = dim;
    ihdr.nBuckets = nBuckets;
    ihdr.metric   = VELA_METRIC_L2;
    ihdr.nVecs    = nVecs;
    ihdr.nPages   = nPages;
    sha256Hash(origIds, (size_t)nVecs * sizeof(uint32_t), ihdr.origIdsHash);

    size_t rBytes = velaIndexRoutingBytes(nBuckets, dim);
    uint8_t *rBuf = malloc(rBytes);
    if (!rBuf) {
        free(ranges); free(origIds); free(packedF32); free(centroids);
        return -1;
    }
    size_t cBytes = (size_t)nBuckets * (size_t)dim * sizeof(float);
    memcpy(rBuf, &ihdr, sizeof(ihdr));
    memcpy(rBuf + sizeof(ihdr), centroids, cBytes);
    memcpy(rBuf + sizeof(ihdr) + cBytes, ranges, (size_t)nBuckets * sizeof(VelaBucketRange));

    uint8_t idxHash[VELA_HASH_BYTES];
    sha256Hash(rBuf, rBytes, idxHash);

    char idxPath[512], idxTmp[560];
    static uint64_t idxSeq = 0;
    uint64_t seq = __atomic_fetch_add(&idxSeq, 1, __ATOMIC_RELAXED);
    if (snprintf(idxPath, sizeof(idxPath), "%s.vidx", prefix) >= (int)sizeof(idxPath) ||
        snprintf(idxTmp, sizeof(idxTmp), "%s.%ld.%llu.tmp", idxPath, (long)getpid(),
                 (unsigned long long)seq) >= (int)sizeof(idxTmp)) {
        free(rBuf); free(ranges); free(origIds); free(packedF32); free(centroids);
        return -1;
    }

    int fd = open(idxTmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (fd < 0) {
        free(rBuf); free(ranges); free(origIds); free(packedF32); free(centroids);
        return -1;
    }
    int wrc = 0;
    if (writeAll(fd, rBuf, rBytes) != 0 ||
        writeAll(fd, origIds, (size_t)nVecs * sizeof(uint32_t)) != 0 ||
        fdatasync(fd) != 0) {
        wrc = -1;
    }
    if (close(fd) != 0) wrc = -1;
    if (wrc == 0 && (rename(idxTmp, idxPath) != 0 || fsyncParentDir(idxPath) != 0)) wrc = -1;
    if (wrc != 0) unlink(idxTmp);
    free(rBuf);

    if (wrc != 0) {
        free(ranges); free(origIds); free(packedF32); free(centroids);
        return -1;
    }

    /* Pack cluster-ordered vectors into .vshard + .vmeta binding idxHash & optional docsHash! */
    int prc = velaPackFromF32(prefix, fmt, dim, packedF32, nVecs, scale,
                              idxHash, docsHashOpt, outStatsOpt);
    free(packedF32);
    if (prc != 0) {
        free(ranges); free(origIds); free(centroids);
        return -1;
    }

    if (outIdxOpt) {
        memset(outIdxOpt, 0, sizeof(*outIdxOpt));
        outIdxOpt->hdr           = ihdr;
        outIdxOpt->centroids     = centroids;
        outIdxOpt->ranges        = ranges;
        outIdxOpt->origIds       = origIds;
        outIdxOpt->clusterPacked = true;
        memcpy(outIdxOpt->routingHash, idxHash, VELA_HASH_BYTES);
        outIdxOpt->ramBytes      = rBytes + (size_t)nVecs * sizeof(uint32_t);
    } else {
        free(ranges); free(origIds); free(centroids);
    }
    return 0;
}

int velaIndexLoad(const char *idxPath, const VelaMeta *meta, VelaIndex *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!idxPath || !meta) return -1;

    uint8_t zeroH[VELA_HASH_BYTES] = {0};
    if (sha256Equal(meta->hdr.idxHash, zeroH)) return -1;

    int fd = open(idxPath, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -1;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)sizeof(VelaIdxHdr)) {
        close(fd); return -1;
    }

    VelaIdxHdr hdr;
    if (readAll(fd, &hdr, sizeof(hdr)) != 0) { close(fd); return -1; }
    if (hdr.fmt != meta->hdr.fmt || hdr.dim != meta->hdr.dim ||
        hdr.nVecs != meta->hdr.nVecs || hdr.nPages != meta->hdr.nPages) {
        close(fd); return -1;
    }

    size_t rBytes = velaIndexRoutingBytes(hdr.nBuckets, hdr.dim);
    size_t oBytes = (size_t)hdr.nVecs * sizeof(uint32_t);
    if (rBytes == 0 || (uint64_t)st.st_size != (uint64_t)rBytes + (uint64_t)oBytes) {
        close(fd); return -1;
    }

    uint8_t *rBuf = malloc(rBytes);
    uint32_t *origIds = malloc(oBytes);
    if (!rBuf || !origIds) {
        free(rBuf); free(origIds); close(fd); return -1;
    }
    memcpy(rBuf, &hdr, sizeof(hdr));
    if (readAll(fd, rBuf + sizeof(hdr), rBytes - sizeof(hdr)) != 0 ||
        readAll(fd, origIds, oBytes) != 0) {
        free(rBuf); free(origIds); close(fd); return -1;
    }
    close(fd);

    if (velaIndexParseRouting(rBuf, rBytes, meta->hdr.idxHash, out) != 0) {
        free(rBuf); free(origIds); return -1;
    }
    free(rBuf);

    uint8_t oHash[VELA_HASH_BYTES];
    sha256Hash(origIds, oBytes, oHash);
    if (!sha256Equal(oHash, out->hdr.origIdsHash)) {
        free(origIds);
        velaIndexDestroy(out);
        return -1;
    }

    for (uint64_t i = 0; i < hdr.nVecs; i++) {
        if ((uint64_t)origIds[i] >= hdr.nVecs) {
            free(origIds);
            velaIndexDestroy(out);
            return -1;
        }
    }

    out->origIds = origIds;
    out->ramBytes += oBytes;
    return 0;
}

static void pageMeanFloatDim(uint32_t fmt, uint32_t dim, const uint8_t page[VELA_PAGE_BYTES],
                             uint64_t pageIdx, uint64_t nVecs, float *out) {
    memset(out, 0, (size_t)dim * sizeof(float));
    uint32_t vpp = velaVecsPerPage(fmt, dim);
    uint32_t vBytes = velaVecBytes(fmt, dim);
    uint64_t baseId = pageIdx * (uint64_t)vpp;
    uint64_t valid = (baseId < nVecs) ? (nVecs - baseId) : 0;
    if (valid > vpp) valid = vpp;
    if (valid == 0) return;

    float v[VELA_MAX_DIM];
    for (uint64_t r = 0; r < valid; r++) {
        decodeVecFloatDim(fmt, dim, page + r * vBytes, v);
        for (uint32_t d = 0; d < dim; d++) out[d] += v[d];
    }
    float inv = 1.0f / (float)valid;
    for (uint32_t d = 0; d < dim; d++) out[d] *= inv;
}

int velaIndexBuildFromShard(const char *shardPath, const VelaMeta *meta,
                            uint32_t nBuckets, VelaIndex *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!shardPath || !meta || !velaDimValid(meta->hdr.fmt, meta->hdr.dim) ||
        meta->hdr.nPages == 0 || meta->hdr.nPages > VELA_MAX_MERKLE_PAGES ||
        meta->hdr.nPages > (uint64_t)UINT32_MAX ||
        nBuckets == 0 || nBuckets > VELA_INDEX_MAX_BUCKETS) {
        return -1;
    }

    uint32_t dim = meta->hdr.dim;
    uint64_t nPages = meta->hdr.nPages;
    if (nPages > (uint64_t)SIZE_MAX / ((size_t)dim * sizeof(float))) return -1;
    if (nBuckets > nPages) nBuckets = (uint32_t)nPages;

    int fd = open(shardPath, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0 || velaShardCheckFdSize(fd, meta) != 0) {
        if (fd >= 0) close(fd);
        return -1;
    }

    float *pageMeans = malloc((size_t)nPages * dim * sizeof(float));
    uint32_t *assign = malloc((size_t)nPages * sizeof(uint32_t));
    uint32_t *counts = calloc(nBuckets, sizeof(uint32_t));
    float *seeds     = malloc((size_t)nBuckets * dim * sizeof(float));
    float *centroids = calloc((size_t)nBuckets * dim, sizeof(float));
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
        if (readAll(fd, chunk, need) != 0) { err = 1; break; }
        for (uint64_t i = 0; i < cnt; i++) {
            pageMeanFloatDim(meta->hdr.fmt, dim, chunk + i * VELA_PAGE_BYTES, p0 + i,
                             meta->hdr.nVecs, pageMeans + (p0 + i) * dim);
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
        float *dst = seeds + (size_t)b * dim;
        memcpy(dst, pageMeans + pIdx * dim, (size_t)dim * sizeof(float));
        float nrm = sqrtf(dotF32Dim(dst, dst, dim));
        if (nrm > 1e-6f) {
            float inv = 1.0f / nrm;
            for (uint32_t d = 0; d < dim; d++) dst[d] *= inv;
        }
    }

    for (uint64_t p = 0; p < nPages; p++) {
        const float *pm = pageMeans + p * dim;
        uint32_t bestB = 0;
        float bestS = -1e30f;
        for (uint32_t b = 0; b < nBuckets; b++) {
            float s = dotF32Dim(pm, seeds + (size_t)b * dim, dim);
            if (s > bestS) { bestS = s; bestB = b; }
        }
        assign[p] = bestB;
        counts[bestB]++;
        float *cb = centroids + (size_t)bestB * dim;
        for (uint32_t d = 0; d < dim; d++) cb[d] += pm[d];
    }

    for (uint32_t b = 0; b < nBuckets; b++) {
        if (counts[b] > 0) {
            float inv = 1.0f / (float)counts[b];
            float *cb = centroids + (size_t)b * dim;
            for (uint32_t d = 0; d < dim; d++) cb[d] *= inv;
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
    free(cursor); free(pageMeans); free(assign); free(counts); free(seeds);

    out->hdr.fmt       = meta->hdr.fmt;
    out->hdr.dim       = dim;
    out->hdr.nBuckets  = nBuckets;
    out->hdr.metric    = VELA_METRIC_L2;
    out->hdr.nVecs     = meta->hdr.nVecs;
    out->hdr.nPages    = nPages;
    out->centroids     = centroids;
    out->bucketOff     = bOff;
    out->pageIds       = pIds;
    out->clusterPacked = false;
    out->ramBytes      = (size_t)nBuckets * dim * sizeof(float) +
                         ((size_t)nBuckets + 1u) * sizeof(uint32_t) +
                         (size_t)nPages * sizeof(uint64_t);
    return 0;
}

void velaIndexDestroy(VelaIndex *idx) {
    if (!idx) return;
    free(idx->centroids);
    free(idx->ranges);
    free(idx->origIds);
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
    if (!idx || !idx->centroids || !velaDimValid(idx->hdr.fmt, idx->hdr.dim) ||
        idx->hdr.nBuckets == 0 || idx->hdr.nBuckets > VELA_INDEX_MAX_BUCKETS ||
        idx->hdr.nPages == 0 || idx->hdr.nPages > VELA_MAX_MERKLE_PAGES ||
        !queryVec || !outPages || !outCount || nProbe == 0 || maxPages == 0) {
        return -1;
    }

    uint32_t dim = idx->hdr.dim;
    float qf[VELA_MAX_DIM];
    decodeVecFloatDim(idx->hdr.fmt, dim, queryVec, qf);

    BucketScore scores[VELA_INDEX_MAX_BUCKETS];
    uint32_t nPop = 0;

    if (idx->clusterPacked) {
        if (!idx->ranges) return -1;
        for (uint32_t b = 0; b < idx->hdr.nBuckets; b++) {
            uint32_t s = idx->ranges[b].startPage;
            uint32_t e = idx->ranges[b].endPage;
            if (s > e || (uint64_t)e > idx->hdr.nPages) return -1;
            if (s == e) continue;
            scores[nPop].bucket = b;
            /* Higher score = closer centroid (-L2^2); works identically for unit-norm & SIFT-1M. */
            scores[nPop].score  = -dist2F32Dim(qf, idx->centroids + (size_t)b * dim, dim);
            nPop++;
        }
        if (nPop == 0) return -1;
        if (nProbe > nPop) nProbe = nPop;
        qsort(scores, nPop, sizeof(BucketScore), cmpBucketDesc);

        /* O(nPages/8) bitset deduplication: immune to overlapping-range alloc amplification and naturally sorted! */
        size_t bmBytes = (size_t)((idx->hdr.nPages + 7ULL) >> 3);
        uint8_t *bm = calloc(bmBytes, 1);
        if (!bm) return -1;
        uint32_t minP = (uint32_t)idx->hdr.nPages, maxP = 0;
        for (uint32_t i = 0; i < nProbe; i++) {
            uint32_t b = scores[i].bucket;
            uint32_t s = idx->ranges[b].startPage, e = idx->ranges[b].endPage;
            if (s < minP) minP = s;
            if (e > maxP) maxP = e;
            for (uint32_t p = s; p < e; p++) bm[p >> 3] |= (uint8_t)(1u << (p & 7u));
        }
        uint32_t uniq = 0;
        for (uint32_t p = minP; p < maxP; p++) {
            if (bm[p >> 3] & (uint8_t)(1u << (p & 7u))) {
                if (uniq >= maxPages) { free(bm); return -ERANGE; }
                outPages[uniq++] = (uint64_t)p;
            }
        }
        free(bm);
        *outCount = uniq;
        return (uniq > 0) ? 0 : -1;
    }

    /* Legacy non-clustered shard index path. */
    if (!idx->bucketOff || !idx->pageIds ||
        idx->hdr.nPages > (uint64_t)UINT32_MAX ||
        idx->bucketOff[idx->hdr.nBuckets] != (uint32_t)idx->hdr.nPages) {
        return -1;
    }
    for (uint32_t b = 0; b < idx->hdr.nBuckets; b++) {
        uint32_t s = idx->bucketOff[b], e = idx->bucketOff[b + 1u];
        if (s > e || e > (uint32_t)idx->hdr.nPages) return -1;
        if (s == e) continue;
        scores[nPop].bucket = b;
        scores[nPop].score  = dotF32Dim(qf, idx->centroids + (size_t)b * dim, dim);
        nPop++;
    }
    if (nPop == 0) return -1;
    if (nProbe > nPop) nProbe = nPop;
    qsort(scores, nPop, sizeof(BucketScore), cmpBucketDesc);

    uint32_t cnt = 0;
    for (uint32_t i = 0; i < nProbe; i++) {
        uint32_t b = scores[i].bucket;
        uint32_t len = idx->bucketOff[b + 1u] - idx->bucketOff[b];
        if (len > maxPages - cnt) return -ERANGE;
        for (uint32_t pos = idx->bucketOff[b]; pos < idx->bucketOff[b + 1u]; pos++) {
            outPages[cnt++] = idx->pageIds[pos];
        }
    }
    qsort(outPages, cnt, sizeof(uint64_t), cmpU64Asc);
    *outCount = cnt;
    return (cnt > 0) ? 0 : -1;
}

uint64_t velaIndexOrigId(const VelaIndex *idx, uint64_t packedId) {
    if (idx && idx->origIds && packedId < idx->hdr.nVecs) {
        return (uint64_t)idx->origIds[packedId];
    }
    return packedId;
}
