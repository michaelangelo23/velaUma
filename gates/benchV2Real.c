#define _GNU_SOURCE
#include "gateStats.h"
#include "velaDocs.h"
#include "velaFormat.h"
#include "velaIndex.h"
#include "velaPipe.h"
#include "velaRing.h"
#include "velaTopK.h"
#include "velaTypes.h"
#include "velaVk.h"
#include "vkCtx.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>

#ifndef VELA_SHADER_DIR
#define VELA_SHADER_DIR "shaders"
#endif

static int readAllFd(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    while (len > 0) {
        ssize_t r = read(fd, p, len);
        if (r < 0) { if (errno == EINTR) continue; return -1; }
        if (r == 0) return -1;
        p += (size_t)r; len -= (size_t)r;
    }
    return 0;
}

static int loadFvecs(const char *path, uint64_t maxN, uint32_t *outDim, uint64_t *outN, float **outVecs) {
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 8) { close(fd); return -1; }
    uint32_t dim = 0;
    if (readAllFd(fd, &dim, 4) != 0 || dim < 128u || dim > VELA_MAX_DIM) { close(fd); return -1; }
    size_t rec = 4u + (size_t)dim * 4u;
    if ((uint64_t)st.st_size % (uint64_t)rec != 0) { close(fd); return -1; }
    uint64_t n = (uint64_t)st.st_size / (uint64_t)rec;
    if (maxN > 0 && maxN < n) n = maxN;
    float *buf = malloc((size_t)n * dim * sizeof(float));
    if (!buf) { close(fd); return -1; }
    if (lseek(fd, 0, SEEK_SET) != 0) { free(buf); close(fd); return -1; }
    for (uint64_t i = 0; i < n; i++) {
        uint32_t d = 0;
        if (readAllFd(fd, &d, 4) != 0 || d != dim ||
            readAllFd(fd, buf + i * dim, (size_t)dim * 4u) != 0) {
            free(buf); close(fd); return -1;
        }
    }
    close(fd);
    *outDim = dim; *outN = n; *outVecs = buf;
    return 0;
}

static int loadIvecs(const char *path, uint64_t maxN, uint32_t *outK, uint64_t *outN, int32_t **outIds) {
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 8) { close(fd); return -1; }
    uint32_t k = 0;
    if (readAllFd(fd, &k, 4) != 0 || k < 10u || k > 1000u) { close(fd); return -1; }
    size_t rec = 4u + (size_t)k * 4u;
    if ((uint64_t)st.st_size % (uint64_t)rec != 0) { close(fd); return -1; }
    uint64_t n = (uint64_t)st.st_size / (uint64_t)rec;
    if (maxN > 0 && maxN < n) n = maxN;
    int32_t *buf = malloc((size_t)n * k * sizeof(int32_t));
    if (!buf) { close(fd); return -1; }
    if (lseek(fd, 0, SEEK_SET) != 0) { free(buf); close(fd); return -1; }
    for (uint64_t i = 0; i < n; i++) {
        uint32_t d = 0;
        if (readAllFd(fd, &d, 4) != 0 || d != k ||
            readAllFd(fd, buf + i * k, (size_t)k * 4u) != 0) {
            free(buf); close(fd); return -1;
        }
    }
    close(fd);
    *outK = k; *outN = n; *outIds = buf;
    return 0;
}

static int cmpDbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

typedef struct {
    uint32_t nProbe;
    double   recallAt10;
    double   meanMs;
    double   p95Ms;
    double   ivfMs;
    double   avgPages;
    double   replayMs;
    int      replayOk;
} ProbeRes;

static int evalSiftPrefix(VelaVkEngine *vk, VelaRing *ring, const char *prefix,
                          const float *queries, uint32_t nQ, uint32_t dim,
                          const int32_t *gtIds, uint32_t gtK,
                          const uint32_t *probes, uint32_t nProbes,
                          ProbeRes *outRes) {
    char sPath[256], mPath[256], iPath[256], prfPath[256];
    snprintf(sPath,   sizeof(sPath),   "%s.vshard", prefix);
    snprintf(mPath,   sizeof(mPath),   "%s.vmeta",  prefix);
    snprintf(iPath,   sizeof(iPath),   "%s.vidx",   prefix);
    snprintf(prfPath, sizeof(prfPath), "/tmp/sift_probe_%ld.vprf", (long)getpid());

    VelaMeta meta = {0};
    VelaIndex idx = {0};
    if (velaMetaLoad(mPath, NULL, &meta) != 0 || velaIndexLoad(iPath, &meta, &idx) != 0) {
        velaIndexDestroy(&idx); velaMetaDestroy(&meta); return -1;
    }

    int fd = open(sPath, O_RDONLY | O_DIRECT | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) fd = open(sPath, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0 || velaShardCheckFdSize(fd, &meta) != 0) {
        if (fd >= 0) close(fd);
        velaIndexDestroy(&idx); velaMetaDestroy(&meta); return -1;
    }

    uint64_t *candPages = malloc((size_t)meta.hdr.nPages * sizeof(uint64_t));
    double *latArr = malloc((size_t)nQ * sizeof(double));
    VelaTopK tk = {0};
    if (!candPages || !latArr || velaTopKInit(&tk, 10) != 0) {
        free(candPages); free(latArr); velaTopKDestroy(&tk);
        close(fd); velaIndexDestroy(&idx); velaMetaDestroy(&meta); return -1;
    }

    uint8_t qQuant[VELA_MAX_DIM];
    int rc = 0;

    for (uint32_t pi = 0; pi < nProbes && rc == 0; pi++) {
        uint32_t np = probes[pi];
        double totHits = 0.0, totIvfMs = 0.0, totPages = 0.0, sumMs = 0.0;
        double replayMs = 0.0;
        int replayOk = 0;

        /* Warmup 2 queries */
        for (uint32_t w = 0; w < 2 && w < nQ; w++) {
            if (meta.hdr.fmt == VELA_FMT_INT4) velaQuantizeF32ToInt4(queries + (size_t)w * dim, dim, meta.hdr.scale, qQuant);
            else velaQuantizeF32ToInt8(queries + (size_t)w * dim, dim, meta.hdr.scale, (int8_t *)qQuant);
            uint32_t nCand = 0;
            if (velaIndexSelectPages(&idx, qQuant, np, candPages, (uint32_t)meta.hdr.nPages, &nCand) != 0 ||
                velaPipeCandRerankEx(vk, ring, fd, &meta, NULL, 0, candPages, nCand, qQuant, 10, NULL, &tk) != 0) {
                rc = -1; break;
            }
        }
        if (rc != 0) break;

        for (uint32_t qi = 0; qi < nQ; qi++) {
            if (meta.hdr.fmt == VELA_FMT_INT4) velaQuantizeF32ToInt4(queries + (size_t)qi * dim, dim, meta.hdr.scale, qQuant);
            else velaQuantizeF32ToInt8(queries + (size_t)qi * dim, dim, meta.hdr.scale, (int8_t *)qQuant);

            uint64_t t0 = nowMonoNs();
            uint32_t nCand = 0;
            if (velaIndexSelectPages(&idx, qQuant, np, candPages, (uint32_t)meta.hdr.nPages, &nCand) != 0) { rc = -1; break; }
            uint64_t t1 = nowMonoNs();

            const char *pOut = (qi == 0) ? prfPath : NULL;
            if (velaPipeCandRerankEx(vk, ring, fd, &meta, pOut ? &idx : NULL, pOut ? np : 0,
                                     candPages, nCand, qQuant, 10, pOut, &tk) != 0) {
                if (pOut) unlink(pOut);
                rc = -1; break;
            }
            uint64_t t2 = nowMonoNs();

            if (qi == 0) {
                VelaProofReport rep = {0};
                if (velaProofVerifyOffline(prfPath, meta.hdr.anchorHash, qQuant,
                                           velaVecBytes(meta.hdr.fmt, dim), 10, &rep) == 0 &&
                    rep.ivfVerified && rep.nProbe == np) {
                    replayOk = 1;
                    replayMs = rep.elapsedMs;
                }
                unlink(prfPath);
            }

            /* Measure Recall@10 vs exact Euclidean SIFT-1M ground truth (gtIds[qi*gtK .. +9]). */
            uint32_t hits = 0;
            const int32_t *gtRow = gtIds + (size_t)qi * gtK;
            for (uint32_t j = 0; j < tk.count; j++) {
                int32_t origId = (int32_t)velaIndexOrigId(&idx, tk.items[j].docId);
                for (uint32_t g = 0; g < 10 && g < gtK; g++) {
                    if (origId == gtRow[g]) { hits++; break; }
                }
            }
            totHits  += (double)hits / 10.0;
            totIvfMs += (double)(t1 - t0) * 1e-6;
            totPages += (double)nCand;
            latArr[qi] = (double)(t2 - t0) * 1e-6;
            sumMs    += latArr[qi];
        }
        if (rc != 0) break;

        qsort(latArr, nQ, sizeof(double), cmpDbl);
        outRes[pi].nProbe     = np;
        outRes[pi].recallAt10 = (totHits / (double)nQ) * 100.0;
        outRes[pi].meanMs     = sumMs / (double)nQ;
        outRes[pi].p95Ms      = latArr[(size_t)((double)(nQ - 1) * 0.95)];
        outRes[pi].ivfMs      = totIvfMs / (double)nQ;
        outRes[pi].avgPages   = totPages / (double)nQ;
        outRes[pi].replayMs   = replayMs;
        outRes[pi].replayOk   = replayOk;
    }

    free(candPages); free(latArr); velaTopKDestroy(&tk);
    close(fd); velaIndexDestroy(&idx); velaMetaDestroy(&meta);
    return rc;
}

static void fwhtPow2(float *x, uint32_t n) {
    for (uint32_t len = 1u; len < n; len <<= 1u) {
        for (uint32_t i = 0u; i < n; i += (len << 1u)) {
            for (uint32_t j = 0u; j < len; j++) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    float invSqrt = 1.0f / sqrtf((float)n);
    for (uint32_t i = 0u; i < n; i++) x[i] *= invSqrt;
}

static void blockFwht(const float *in, float *out, uint32_t dim) {
    memcpy(out, in, (size_t)dim * sizeof(float));
    uint32_t state = 0x9E3779B9u;
    for (uint32_t i = 0u; i < dim; i++) {
        state ^= state << 13; state ^= state >> 17; state ^= state << 5;
        if (state & 1u) out[i] = -out[i];
    }
    uint32_t blk = (dim >= 256u && (dim % 256u) == 0u) ? 256u : ((dim >= 128u && (dim % 128u) == 0u) ? 128u : 0u);
    if (blk > 0u) {
        for (uint32_t off = 0u; off + blk <= dim; off += blk) {
            fwhtPow2(out + off, blk);
        }
    }
}

static int runFwhtAbCheck(const char *fvecsPath, uint32_t nBase, uint32_t nQ) {
    uint32_t dim = 0; uint64_t totalN = 0;
    float *all = NULL;
    if (loadFvecs(fvecsPath, (uint64_t)nBase + nQ, &dim, &totalN, &all) != 0 || totalN < (uint64_t)(nBase + nQ)) {
        fprintf(stderr, "[FAIL] Cannot load %u vectors from %s\n", nBase + nQ, fvecsPath);
        free(all);
        return 1;
    }
    float *rot = malloc((size_t)totalN * dim * sizeof(float));
    int8_t *qStdBase = malloc((size_t)nBase * dim);
    int8_t *qRotBase = malloc((size_t)nBase * dim);
    int8_t *qStdQ = malloc((size_t)nQ * dim);
    int8_t *qRotQ = malloc((size_t)nQ * dim);
    if (!rot || !qStdBase || !qRotBase || !qStdQ || !qRotQ) {
        free(all); free(rot); free(qStdBase); free(qRotBase); free(qStdQ); free(qRotQ);
        return 1;
    }

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    for (uint64_t i = 0; i < totalN; i++) {
        blockFwht(all + i * dim, rot + i * dim, dim);
    }
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double fwhtUsPerVec = ((double)(ts1.tv_sec - ts0.tv_sec) * 1e6 + (double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-3) / (double)totalN;

    float maxAbsStd = 0.0f, maxAbsRot = 0.0f;
    for (uint64_t i = 0; i < (uint64_t)nBase * dim; i++) {
        float a = fabsf(all[i]), b = fabsf(rot[i]);
        if (a > maxAbsStd) maxAbsStd = a;
        if (b > maxAbsRot) maxAbsRot = b;
    }
    float sStd = maxAbsStd > 0.0f ? (maxAbsStd / 7.0f) : 1.0f;
    float sRot = maxAbsRot > 0.0f ? (maxAbsRot / 7.0f) : 1.0f;
    for (uint64_t i = 0; i < nBase * dim; i++) {
        long q1 = lroundf(all[i] / sStd); if (q1 < -7) q1 = -7; if (q1 > 7) q1 = 7;
        long q2 = lroundf(rot[i] / sRot); if (q2 < -7) q2 = -7; if (q2 > 7) q2 = 7;
        qStdBase[i] = (int8_t)q1; qRotBase[i] = (int8_t)q2;
    }
    for (uint64_t i = 0; i < nQ * dim; i++) {
        const float *qs = all + (size_t)nBase * dim;
        const float *qr = rot + (size_t)nBase * dim;
        long q1 = lroundf(qs[i] / sStd); if (q1 < -7) q1 = -7; if (q1 > 7) q1 = 7;
        long q2 = lroundf(qr[i] / sRot); if (q2 < -7) q2 = -7; if (q2 > 7) q2 = 7;
        qStdQ[i] = (int8_t)q1; qRotQ[i] = (int8_t)q2;
    }

    uint32_t hitStd = 0, hitRot = 0;
    for (uint32_t qi = 0; qi < nQ; qi++) {
        const float *qf = all + (size_t)(nBase + qi) * dim;
        const int8_t *q1 = qStdQ + (size_t)qi * dim;
        const int8_t *q2 = qRotQ + (size_t)qi * dim;
        uint32_t topF[10] = {0}, top1[10] = {0}, top2[10] = {0};
        double bestF[10]; int32_t best1[10], best2[10];
        for (int k = 0; k < 10; k++) { bestF[k] = -1e30; best1[k] = INT32_MIN; best2[k] = INT32_MIN; }
        for (uint32_t bi = 0; bi < nBase; bi++) {
            const float *bf = all + (size_t)bi * dim;
            const int8_t *b1 = qStdBase + (size_t)bi * dim;
            const int8_t *b2 = qRotBase + (size_t)bi * dim;
            double df = 0.0; int32_t d1 = 0, d2 = 0;
            for (uint32_t d = 0; d < dim; d++) {
                df += (double)qf[d] * (double)bf[d];
                d1 += (int32_t)q1[d] * (int32_t)b1[d];
                d2 += (int32_t)q2[d] * (int32_t)b2[d];
            }
            for (int k = 0; k < 10; k++) {
                if (df > bestF[k]) { for (int m = 9; m > k; m--) { bestF[m] = bestF[m-1]; topF[m] = topF[m-1]; } bestF[k] = df; topF[k] = bi; break; }
            }
            for (int k = 0; k < 10; k++) {
                if (d1 > best1[k]) { for (int m = 9; m > k; m--) { best1[m] = best1[m-1]; top1[m] = top1[m-1]; } best1[k] = d1; top1[k] = bi; break; }
            }
            for (int k = 0; k < 10; k++) {
                if (d2 > best2[k]) { for (int m = 9; m > k; m--) { best2[m] = best2[m-1]; top2[m] = top2[m-1]; } best2[k] = d2; top2[k] = bi; break; }
            }
        }
        for (int a = 0; a < 10; a++) {
            for (int b = 0; b < 10; b++) {
                if (top1[a] == topF[b]) { hitStd++; break; }
            }
            for (int b = 0; b < 10; b++) {
                if (top2[a] == topF[b]) { hitRot++; break; }
            }
        }
    }
    double recStd = (100.0 * hitStd) / (double)(nQ * 10u);
    double recRot = (100.0 * hitRot) / (double)(nQ * 10u);
    printf("[FWHT-AB] file=%s dim=%u base=%u q=%u | maxAbs=%.4f->%.4f | fwht=%.2fus/vec | StdINT4_Recall@10=%.1f%% | BlockFWHT_INT4_Recall@10=%.1f%% (delta=%+.1f%%)\n",
           fvecsPath, dim, nBase, nQ, maxAbsStd, maxAbsRot, fwhtUsPerVec, recStd, recRot, recRot - recStd);
    free(all); free(rot); free(qStdBase); free(qRotBase); free(qStdQ); free(qRotQ);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 3 && strcmp(argv[1], "--fwht-ab") == 0) {
        return runFwhtAbCheck(argv[2], 1000u, 50u);
    }
    const char *baseFvecs  = "/mnt/hd1/velaCorpora/sift_base.fvecs";
    const char *queryFvecs = "/mnt/hd1/velaCorpora/sift_query.fvecs";
    const char *gtIvecs    = "/mnt/hd1/velaCorpora/sift_gt.ivecs";
    const char *preInt8    = "build/sift1mInt8";
    const char *preInt4    = "build/sift1mInt4";

    if (access(baseFvecs, R_OK) != 0 || access(queryFvecs, R_OK) != 0 || access(gtIvecs, R_OK) != 0) {
        fprintf(stderr, "[FAIL] Missing SIFT-1M files in /mnt/hd1/velaCorpora/\n");
        return 1;
    }

    struct utsname uts;
    uname(&uts);

    /* Build cluster-packed SIFT-1M INT8 & INT4 shards on NVMe (build/) for clean NVMe+Vega3 latency. */
    double buildInt8Sec = 0.0, buildInt4Sec = 0.0;
    bool need8 = (access("build/sift1mInt8.vmeta", R_OK) != 0 ||
                  access("build/sift1mInt8.vidx",  R_OK) != 0);
    bool need4 = (access("build/sift1mInt4.vmeta", R_OK) != 0 ||
                  access("build/sift1mInt4.vidx",  R_OK) != 0);

    if (need8 || need4) {
        uint32_t dim = 0; uint64_t nBase = 0; float *baseVecs = NULL;
        printf("[NOTE] Loading SIFT-1M base vectors (1,000,000 x 128) for cluster-packed Lloyd's k-means (K=256)...\n");
        if (loadFvecs(baseFvecs, 0, &dim, &nBase, &baseVecs) != 0 || dim != 128 || nBase == 0) {
            free(baseVecs);
            fprintf(stderr, "[FAIL] Failed loading %s\n", baseFvecs);
            return 1;
        }
        if (need8) {
            uint64_t t0 = nowMonoNs();
            VelaPackStats st8 = {0};
            if (velaIndexPackClusteredF32(preInt8, VELA_FMT_INT8, dim, baseVecs, nBase, 0.0f, 256, 12, NULL, NULL, &st8) != 0) {
                free(baseVecs); fprintf(stderr, "[FAIL] SIFT-1M INT8 cluster pack failed\n"); return 1;
            }
            buildInt8Sec = (double)(nowMonoNs() - t0) * 1e-9;
            printf("[PASS] Built cluster-packed SIFT-1M INT8 (K=256, pages=%llu, scale=%.4f) in %.2f s\n",
                   (unsigned long long)st8.nPages, st8.scale, buildInt8Sec);
        }
        if (need4) {
            uint64_t t0 = nowMonoNs();
            VelaPackStats st4 = {0};
            if (velaIndexPackClusteredF32(preInt4, VELA_FMT_INT4, dim, baseVecs, nBase, 0.0f, 256, 12, NULL, NULL, &st4) != 0) {
                free(baseVecs); fprintf(stderr, "[FAIL] SIFT-1M INT4 cluster pack failed\n"); return 1;
            }
            buildInt4Sec = (double)(nowMonoNs() - t0) * 1e-9;
            printf("[PASS] Built cluster-packed SIFT-1M INT4 (K=256, pages=%llu, scale=%.4f) in %.2f s\n",
                   (unsigned long long)st4.nPages, st4.scale, buildInt4Sec);
        }
        free(baseVecs);
    }

    uint32_t qDim = 0, gtK = 0;
    uint64_t nQ = 0, nGt = 0;
    float *qVecs = NULL;
    int32_t *gtIds = NULL;
    const uint32_t evalQ = 100;
    if (loadFvecs(queryFvecs, evalQ, &qDim, &nQ, &qVecs) != 0 ||
        loadIvecs(gtIvecs, evalQ, &gtK, &nGt, &gtIds) != 0 ||
        qDim != 128 || nQ != evalQ || nGt != evalQ) {
        fprintf(stderr, "[FAIL] Failed loading SIFT-1M queries/groundtruth\n");
        free(qVecs); free(gtIds);
        return 1;
    }

    VkCtx ctx = {0};
    VelaRing ring = VELA_RING_INIT;
    VelaVkEngine vk = {0};
    if (velaVkInitDevice(&ctx) != 0) { free(qVecs); free(gtIds); return 1; }
    VelaRingCfg rcfg = {
        .nSlabs = 2, .slabBytes = VELA_SLAB_BYTES, .pagesPerSlot = 64, .queueDepth = 64,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .sqPoll = false
    };
    if (velaRingInit(&ctx, &rcfg, &ring) != 0 ||
        velaVkInit(&ctx, VELA_SHADER_DIR, 64, &vk) != 0) {
        velaVkDestroy(&vk); velaRingDestroy(&ctx, &ring); vkCtxDestroy(&ctx);
        free(qVecs); free(gtIds); return 1;
    }

    const uint32_t probes[4] = { 4, 8, 16, 32 };
    ProbeRes res8[4] = {0}, res4[4] = {0};
    if (evalSiftPrefix(&vk, &ring, preInt8, qVecs, evalQ, 128, gtIds, gtK, probes, 4, res8) != 0 ||
        evalSiftPrefix(&vk, &ring, preInt4, qVecs, evalQ, 128, gtIds, gtK, probes, 4, res4) != 0) {
        fprintf(stderr, "[FAIL] SIFT-1M evaluation failed\n");
        velaVkDestroy(&vk); velaRingDestroy(&ctx, &ring); vkCtxDestroy(&ctx);
        free(qVecs); free(gtIds); return 1;
    }

    printf("\n=== Real SIFT-1M (1,000,000 x 128, K=256 cluster-packed IVF, %u queries, non-root uid=%u) ===\n",
           evalQ, (unsigned)geteuid());
    printf("INT8 (122.07 MiB shard, 7-bit non-neg SIFT precision):\n");
    for (int i = 0; i < 4; i++) {
        printf("  nProbe=%2u: Recall@10=%5.1f%% | mean=%6.2f ms (p95=%6.2f ms, ivf=%.2f ms) | avgPages=%6.1f | fullIvfReplay=%d/1 (%.2f ms)\n",
               res8[i].nProbe, res8[i].recallAt10, res8[i].meanMs, res8[i].p95Ms,
               res8[i].ivfMs, res8[i].avgPages, res8[i].replayOk, res8[i].replayMs);
    }
    printf("INT4 (61.04 MiB shard, 3-bit non-neg SIFT precision):\n");
    for (int i = 0; i < 4; i++) {
        printf("  nProbe=%2u: Recall@10=%5.1f%% | mean=%6.2f ms (p95=%6.2f ms, ivf=%.2f ms) | avgPages=%6.1f | fullIvfReplay=%d/1 (%.2f ms)\n",
               res4[i].nProbe, res4[i].recallAt10, res4[i].meanMs, res4[i].p95Ms,
               res4[i].ivfMs, res4[i].avgPages, res4[i].replayOk, res4[i].replayMs);
    }

    int allReplay = 1;
    for (int i = 0; i < 4; i++) if (!res8[i].replayOk || !res4[i].replayOk) allReplay = 0;
    int pass = (allReplay && res8[2].recallAt10 >= 80.0 && res8[3].recallAt10 >= 88.0);
    printf("\n[%s] SIFT-1M Real Benchmark: INT8 nProbe=16 Recall@10=%.1f%% (%.2f ms), nProbe=32 Recall@10=%.1f%% (%.2f ms), 8/8 full IVF proofs verified=%s\n",
           pass ? "PASS" : "FAIL",
           res8[2].recallAt10, res8[2].meanMs, res8[3].recallAt10, res8[3].meanMs,
           allReplay ? "YES" : "NO");

    int jOk = 0;
    FILE *jf = fopen("results/v2Sift1m.json", "w");
    if (jf) {
        fprintf(jf,
            "{\n"
            "  \"dataset\": \"SIFT-1M (1,000,000 x 128)\",\n"
            "  \"kernel\": \"%s\",\n"
            "  \"device\": \"%s\",\n"
            "  \"uid\": %u,\n"
            "  \"clusters\": 256,\n"
            "  \"evalQueries\": %u,\n"
            "  \"int8\": [\n",
            uts.release, ctx.devProps.deviceName, (unsigned)geteuid(), evalQ);
        for (int i = 0; i < 4; i++) {
            fprintf(jf, "    { \"nProbe\": %u, \"recallAt10Pct\": %.2f, \"meanMs\": %.3f, \"p95Ms\": %.3f, \"ivfMs\": %.3f, \"avgPages\": %.1f, \"fullIvfReplayOk\": %d, \"replayMs\": %.3f }%s\n",
                    res8[i].nProbe, res8[i].recallAt10, res8[i].meanMs, res8[i].p95Ms,
                    res8[i].ivfMs, res8[i].avgPages, res8[i].replayOk, res8[i].replayMs,
                    (i < 3) ? "," : "");
        }
        fprintf(jf, "  ],\n  \"int4\": [\n");
        for (int i = 0; i < 4; i++) {
            fprintf(jf, "    { \"nProbe\": %u, \"recallAt10Pct\": %.2f, \"meanMs\": %.3f, \"p95Ms\": %.3f, \"ivfMs\": %.3f, \"avgPages\": %.1f, \"fullIvfReplayOk\": %d, \"replayMs\": %.3f }%s\n",
                    res4[i].nProbe, res4[i].recallAt10, res4[i].meanMs, res4[i].p95Ms,
                    res4[i].ivfMs, res4[i].avgPages, res4[i].replayOk, res4[i].replayMs,
                    (i < 3) ? "," : "");
        }
        fprintf(jf, "  ],\n  \"verdict\": \"%s\"\n}\n", pass ? "PASS" : "FAIL");
        int fe = ferror(jf); if (fclose(jf) == 0 && fe == 0) jOk = 1;
    }
    if (!jOk) pass = 0;

    velaVkDestroy(&vk);
    velaRingDestroy(&ctx, &ring);
    vkCtxDestroy(&ctx);
    free(qVecs);
    free(gtIds);
    return pass ? 0 : 1;
}
