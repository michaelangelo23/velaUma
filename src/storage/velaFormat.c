#define _GNU_SOURCE
#include "velaFormat.h"
#include "gateStats.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int writeAll(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t w = write(fd, p, len);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) { errno = EIO; return -1; }
        p += (size_t)w;
        len -= (size_t)w;
    }
    return 0;
}

static int readAll(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    while (len > 0) {
        ssize_t r = read(fd, p, len);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        p += (size_t)r;
        len -= (size_t)r;
    }
    return 0;
}

static int fsyncParentDir(const char *path) {
    char dirBuf[560];
    const char *slash = strrchr(path, '/');
    if (!slash) {
        strcpy(dirBuf, ".");
    } else if (slash == path) {
        strcpy(dirBuf, "/");
    } else {
        size_t n = (size_t)(slash - path);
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

static inline uint64_t splitMix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

uint32_t velaVecBytes(uint32_t fmt, uint32_t dim) {
    if (fmt == VELA_FMT_INT4) return dim / 2u;
    if (fmt == VELA_FMT_INT8) return dim;
    return 0;
}

bool velaDimValid(uint32_t fmt, uint32_t dim) {
    if ((fmt != VELA_FMT_INT4 && fmt != VELA_FMT_INT8) ||
        dim < 128u || dim > VELA_MAX_DIM || (dim % 8u) != 0) {
        return false;
    }
    uint32_t vb = velaVecBytes(fmt, dim);
    return (vb > 0 && vb <= VELA_PAGE_BYTES);
}

uint32_t velaVecsPerPage(uint32_t fmt, uint32_t dim) {
    if (!velaDimValid(fmt, dim)) return 0;
    return VELA_PAGE_BYTES / velaVecBytes(fmt, dim);
}

void velaPackInt4VecDim(const int8_t *src, uint32_t dim, uint8_t *dst) {
    uint32_t half = dim / 2u;
    for (uint32_t i = 0; i < half; i++) {
        int v0 = src[2u * i];
        int v1 = src[2u * i + 1u];
        if (v0 < -8) v0 = -8; else if (v0 > 7) v0 = 7;
        if (v1 < -8) v1 = -8; else if (v1 > 7) v1 = 7;
        dst[i] = (uint8_t)(((uint32_t)v0 & 0x0Fu) | (((uint32_t)v1 & 0x0Fu) << 4));
    }
}

void velaUnpackInt4VecDim(const uint8_t *src, uint32_t dim, int8_t *dst) {
    uint32_t half = dim / 2u;
    for (uint32_t i = 0; i < half; i++) {
        uint8_t b = src[i];
        dst[2u * i]      = (int8_t)((int)((b & 0x0Fu) ^ 0x08u) - 8);
        dst[2u * i + 1u] = (int8_t)((int)(((b >> 4) & 0x0Fu) ^ 0x08u) - 8);
    }
}

void velaPackInt4Vec(const int8_t src[VELA_VEC_DIM], uint8_t dst[VELA_BYTES_VEC_INT4]) {
    velaPackInt4VecDim(src, VELA_VEC_DIM, dst);
}

void velaUnpackInt4Vec(const uint8_t src[VELA_BYTES_VEC_INT4], int8_t dst[VELA_VEC_DIM]) {
    velaUnpackInt4VecDim(src, VELA_VEC_DIM, dst);
}

static inline float clampF(float x, float lo, float hi) {
    if (!isfinite(x)) return 0.0f;
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

void velaQuantizeF32ToInt4(const float *src, uint32_t dim, float scale, uint8_t *dst) {
    float inv = (scale > 1e-12f) ? (1.0f / scale) : 1.0f;
    uint32_t half = dim / 2u;
    for (uint32_t i = 0; i < half; i++) {
        int v0 = (int)lrintf(clampF(src[2u * i] * inv, -8.0f, 7.0f));
        int v1 = (int)lrintf(clampF(src[2u * i + 1u] * inv, -8.0f, 7.0f));
        dst[i] = (uint8_t)(((uint32_t)v0 & 0x0Fu) | (((uint32_t)v1 & 0x0Fu) << 4));
    }
}

void velaQuantizeF32ToInt8(const float *src, uint32_t dim, float scale, int8_t *dst) {
    float inv = (scale > 1e-12f) ? (1.0f / scale) : 1.0f;
    for (uint32_t i = 0; i < dim; i++) {
        int v = (int)lrintf(clampF(src[i] * inv, -127.0f, 127.0f));
        dst[i] = (int8_t)v;
    }
}

float velaCalibrateScaleF32(const float *vecs, uint64_t nVecs, uint32_t dim, uint32_t fmt) {
    if (!vecs || nVecs == 0 || dim == 0) return (fmt == VELA_FMT_INT4) ? (1.0f / 7.0f) : (1.0f / 127.0f);
    double sumSq = 0.0;
    float maxAbs = 0.0f;
    uint64_t sample = (nVecs > 8192ULL) ? 8192ULL : nVecs;
    uint64_t step = nVecs / sample;
    if (step == 0) step = 1;
    uint64_t cnt = 0;
    for (uint64_t i = 0; i < nVecs && cnt < sample; i += step, cnt++) {
        const float *v = vecs + i * (uint64_t)dim;
        for (uint32_t d = 0; d < dim; d++) {
            float a = fabsf(v[d]);
            if (a > maxAbs) maxAbs = a;
            sumSq += (double)a * (double)a;
        }
    }
    float rms = (float)sqrt(sumSq / (double)(cnt * dim));
    /* Clip at 3.5 * RMS (caps rare outliers while preserving dynamic range) bounded by maxAbs. */
    float clip = rms * 3.5f;
    if (clip <= 1e-6f || clip > maxAbs) clip = maxAbs;
    if (clip <= 1e-6f) clip = 1.0f;
    return (fmt == VELA_FMT_INT4) ? (clip / 7.0f) : (clip / 127.0f);
}

void velaHashToHex(const uint8_t hash[VELA_HASH_BYTES], char out[65]) {
    static const char HEX[] = "0123456789abcdef";
    for (int i = 0; i < VELA_HASH_BYTES; i++) {
        out[2 * i]     = HEX[hash[i] >> 4];
        out[2 * i + 1] = HEX[hash[i] & 0x0Fu];
    }
    out[64] = '\0';
}

static int hexNibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

int velaHexToHash(const char *hex, uint8_t out[VELA_HASH_BYTES]) {
    if (!hex || !out || strlen(hex) != 64) return -1;
    for (int i = 0; i < VELA_HASH_BYTES; i++) {
        int hi = hexNibble(hex[2 * i]);
        int lo = hexNibble(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return -1;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return 0;
}

int velaHashFile(const char *path, uint8_t outHash[VELA_HASH_BYTES]) {
    if (!path || !outHash) return -1;
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -1;
    uint8_t buf[65536];
    Sha256Ctx ctx;
    sha256Init(&ctx, true);
    int rc = 0;
    for (;;) {
        ssize_t r = read(fd, buf, sizeof(buf));
        if (r < 0) {
            if (errno == EINTR) continue;
            rc = -1;
            break;
        }
        if (r == 0) break;
        sha256Update(&ctx, buf, (size_t)r);
    }
    close(fd);
    if (rc != 0 || sha256Final(&ctx, outHash) != 0) return -1;
    return 0;
}

static int writeMetaAndRename(const char *shardPath, const char *shardTmp,
                              const char *metaPath, const char *metaTmp,
                              uint32_t fmt, uint32_t dim, uint64_t nVecs, uint64_t nPages,
                              float scale, const uint8_t (*leaves)[VELA_HASH_BYTES],
                              const uint8_t *idxHashOpt, const uint8_t *docsHashOpt,
                              uint64_t t0, VelaPackStats *outStats) {
    MerkleTree tree = {0};
    if (merkleBuild(leaves, nPages, &tree) != 0) return -1;

    VelaMetaHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "VELA", 4);
    hdr.version     = VELA_META_VERSION;
    hdr.fmt         = fmt;
    hdr.dim         = dim;
    hdr.vecsPerPage = velaVecsPerPage(fmt, dim);
    hdr.flags       = 0;
    hdr.nVecs       = nVecs;
    hdr.nPages      = nPages;
    hdr.scale       = scale;
    memcpy(hdr.rootHash, tree.root, VELA_HASH_BYTES);
    if (idxHashOpt)  memcpy(hdr.idxHash,  idxHashOpt,  VELA_HASH_BYTES);
    if (docsHashOpt) memcpy(hdr.docsHash, docsHashOpt, VELA_HASH_BYTES);
    sha256AnchorHash(&hdr, 160, hdr.anchorHash);

    int mfd = open(metaTmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (mfd < 0) { merkleDestroy(&tree); return -1; }

    int rc = 0;
    if (writeAll(mfd, &hdr, sizeof(hdr)) != 0 ||
        writeAll(mfd, leaves, (size_t)nPages * VELA_HASH_BYTES) != 0 ||
        fdatasync(mfd) != 0) {
        rc = -1;
    }
    if (close(mfd) != 0) rc = -1;

    if (rc == 0) {
        if (rename(shardTmp, shardPath) != 0 || rename(metaTmp, metaPath) != 0 || fsyncParentDir(metaPath) != 0) {
            rc = -1;
        }
    }

    uint64_t t1 = nowMonoNs();
    if (rc == 0 && outStats) {
        outStats->nVecs      = nVecs;
        outStats->nPages     = nPages;
        outStats->shardBytes = nPages * (uint64_t)VELA_PAGE_BYTES;
        outStats->dim        = dim;
        outStats->scale      = scale;
        outStats->elapsedSec = (double)(t1 - t0) * 1e-9;
        outStats->packMiBS   = ((double)outStats->shardBytes / (1024.0 * 1024.0)) /
                               (outStats->elapsedSec > 1e-9 ? outStats->elapsedSec : 1e-9);
        memcpy(outStats->rootHash,   tree.root,      VELA_HASH_BYTES);
        memcpy(outStats->anchorHash, hdr.anchorHash, VELA_HASH_BYTES);
    }

    merkleDestroy(&tree);
    return rc;
}

int velaPackFromF32(const char *prefix, uint32_t fmt, uint32_t dim, const float *vecs,
                    uint64_t nVecs, float scaleOpt,
                    const uint8_t *idxHashOpt, const uint8_t *docsHashOpt,
                    VelaPackStats *outStats) {
    if (!prefix || !vecs || nVecs == 0 || !velaDimValid(fmt, dim)) return -1;
    uint32_t vpp = velaVecsPerPage(fmt, dim);
    uint32_t vBytes = velaVecBytes(fmt, dim);
    uint64_t nPages = (nVecs - 1ULL) / (uint64_t)vpp + 1ULL;
    if (nPages == 0 || nPages > VELA_MAX_MERKLE_PAGES ||
        nPages > (uint64_t)SIZE_MAX / VELA_HASH_BYTES ||
        nPages > UINT64_MAX / (uint64_t)VELA_PAGE_BYTES) {
        return -1;
    }

    for (uint64_t i = 0; i < nVecs * (uint64_t)dim; i++) {
        if (!isfinite(vecs[i])) return -1;
    }
    float scale = (isfinite(scaleOpt) && scaleOpt > 0.0f)
        ? scaleOpt : velaCalibrateScaleF32(vecs, nVecs, dim, fmt);

    static uint64_t tmpSeq = 0;
    uint64_t seq = __atomic_fetch_add(&tmpSeq, 1, __ATOMIC_RELAXED);
    char shardPath[512], metaPath[512], shardTmp[560], metaTmp[560];
    long pid = (long)getpid();
    if (snprintf(shardPath, sizeof(shardPath), "%s.vshard",              prefix) >= (int)sizeof(shardPath) ||
        snprintf(metaPath,  sizeof(metaPath),  "%s.vmeta",               prefix) >= (int)sizeof(metaPath)  ||
        snprintf(shardTmp,  sizeof(shardTmp),  "%s.vshard.%ld.%llu.tmp", prefix, pid, (unsigned long long)seq) >= (int)sizeof(shardTmp) ||
        snprintf(metaTmp,   sizeof(metaTmp),   "%s.vmeta.%ld.%llu.tmp",  prefix, pid, (unsigned long long)seq) >= (int)sizeof(metaTmp)) {
        return -1;
    }

    uint64_t t0 = nowMonoNs();
    uint8_t (*leaves)[VELA_HASH_BYTES] = malloc((size_t)nPages * VELA_HASH_BYTES);
    uint8_t *chunk = malloc(64u * VELA_PAGE_BYTES);
    if (!leaves || !chunk) { free(leaves); free(chunk); return -1; }

    int sfd = open(shardTmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (sfd < 0) { free(leaves); free(chunk); return -1; }

    int rc = 0;
    for (uint64_t p0 = 0; p0 < nPages; p0 += 64ULL) {
        uint64_t cnt = (nPages - p0 > 64ULL) ? 64ULL : (nPages - p0);
        for (uint64_t i = 0; i < cnt; i++) {
            uint64_t pIdx = p0 + i;
            uint8_t *pg = chunk + i * VELA_PAGE_BYTES;
            memset(pg, 0, VELA_PAGE_BYTES);
            uint64_t baseId = pIdx * (uint64_t)vpp;
            uint64_t valid = (baseId < nVecs) ? (nVecs - baseId) : 0;
            if (valid > vpp) valid = vpp;
            for (uint64_t r = 0; r < valid; r++) {
                const float *fv = vecs + (baseId + r) * (uint64_t)dim;
                if (fmt == VELA_FMT_INT4) velaQuantizeF32ToInt4(fv, dim, scale, pg + r * vBytes);
                else                      velaQuantizeF32ToInt8(fv, dim, scale, (int8_t *)(pg + r * vBytes));
            }
            merkleLeafHash(pIdx, pg, leaves[pIdx]);
        }
        if (writeAll(sfd, chunk, (size_t)cnt * VELA_PAGE_BYTES) != 0) { rc = -1; break; }
    }
    if (rc == 0 && fdatasync(sfd) != 0) rc = -1;
    if (close(sfd) != 0) rc = -1;
    free(chunk);

    if (rc == 0) {
        rc = writeMetaAndRename(shardPath, shardTmp, metaPath, metaTmp,
                                fmt, dim, nVecs, nPages, scale,
                                (const uint8_t (*)[VELA_HASH_BYTES])leaves,
                                idxHashOpt, docsHashOpt, t0, outStats);
    }
    free(leaves);
    if (rc != 0) { unlink(shardTmp); unlink(metaTmp); }
    return rc;
}

int velaPackFromFvecs(const char *fvecsPath, const char *outPrefix, uint32_t fmt,
                      uint64_t maxVecsOpt, VelaPackStats *outStats) {
    if (!fvecsPath || !outPrefix) return -1;
    int fd = open(fvecsPath, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -1;

    struct stat st;
    uint32_t dim = 0;
    if (fstat(fd, &st) != 0 || st.st_size < 8 || readAll(fd, &dim, sizeof(dim)) != 0 ||
        !velaDimValid(fmt, dim)) {
        close(fd); return -1;
    }
    size_t recBytes = sizeof(uint32_t) + (size_t)dim * sizeof(float);
    if (((uint64_t)st.st_size % (uint64_t)recBytes) != 0) { close(fd); return -1; }

    uint64_t nVecs = (uint64_t)st.st_size / (uint64_t)recBytes;
    if (maxVecsOpt > 0 && maxVecsOpt < nVecs) nVecs = maxVecsOpt;
    uint32_t vppChk = velaVecsPerPage(fmt, dim);
    if (nVecs == 0 || vppChk == 0 ||
        ((nVecs - 1ULL) / (uint64_t)vppChk + 1ULL) > VELA_MAX_MERKLE_PAGES ||
        nVecs > (uint64_t)SIZE_MAX / ((size_t)dim * sizeof(float))) {
        close(fd); return -1;
    }

    float *vecs = malloc((size_t)nVecs * (size_t)dim * sizeof(float));
    if (!vecs) { close(fd); return -1; }

    if (lseek(fd, 0, SEEK_SET) != 0) { free(vecs); close(fd); return -1; }
    int err = 0;
    for (uint64_t i = 0; i < nVecs; i++) {
        uint32_t d = 0;
        if (readAll(fd, &d, sizeof(d)) != 0 || d != dim ||
            readAll(fd, vecs + i * (uint64_t)dim, (size_t)dim * sizeof(float)) != 0) {
            err = 1;
            break;
        }
    }
    close(fd);
    if (err) { free(vecs); return -1; }

    int rc = velaPackFromF32(outPrefix, fmt, dim, vecs, nVecs, 0.0f, NULL, NULL, outStats);
    free(vecs);
    return rc;
}

static void fillPageDeterministic(uint8_t page[VELA_PAGE_BYTES], uint32_t fmt, uint32_t dim,
                                  uint64_t pageIdx, uint64_t nVecs, uint64_t seed) {
    memset(page, 0, VELA_PAGE_BYTES);
    uint32_t vpp = velaVecsPerPage(fmt, dim);
    uint32_t vBytes = velaVecBytes(fmt, dim);
    uint64_t baseId = pageIdx * (uint64_t)vpp;
    uint64_t valid = (baseId < nVecs) ? (nVecs - baseId) : 0;
    if (valid > vpp) valid = vpp;

    for (uint64_t r = 0; r < valid; r++) {
        uint64_t st = seed ^ ((baseId + r + 1ULL) * 0xD6E8FEB86659FD93ULL);
        uint8_t *dst = page + r * vBytes;
        for (uint32_t off = 0; off < vBytes; off += 8u) {
            uint64_t rnd = splitMix64(&st);
            uint32_t take = (vBytes - off >= 8u) ? 8u : (vBytes - off);
            memcpy(dst + off, &rnd, take);
        }
    }
}

int velaPackGenerateDim(const char *prefix, uint32_t fmt, uint32_t dim, uint64_t nVecs,
                        uint64_t seed, VelaPackStats *outStats) {
    if (!prefix || nVecs == 0 || !velaDimValid(fmt, dim)) return -1;

    uint32_t vpp = velaVecsPerPage(fmt, dim);
    uint64_t nPages = (nVecs - 1ULL) / (uint64_t)vpp + 1ULL;
    if (nPages == 0 || nPages > VELA_MAX_MERKLE_PAGES ||
        nPages > (uint64_t)SIZE_MAX / VELA_HASH_BYTES ||
        nPages > UINT64_MAX / (uint64_t)VELA_PAGE_BYTES) {
        return -1;
    }

    static uint64_t tmpSeq = 0;
    uint64_t seq = __atomic_fetch_add(&tmpSeq, 1, __ATOMIC_RELAXED);
    char shardPath[512], metaPath[512], shardTmp[560], metaTmp[560];
    long pid = (long)getpid();
    if (snprintf(shardPath, sizeof(shardPath), "%s.vshard",              prefix) >= (int)sizeof(shardPath) ||
        snprintf(metaPath,  sizeof(metaPath),  "%s.vmeta",               prefix) >= (int)sizeof(metaPath)  ||
        snprintf(shardTmp,  sizeof(shardTmp),  "%s.vshard.%ld.%llu.tmp", prefix, pid, (unsigned long long)seq) >= (int)sizeof(shardTmp) ||
        snprintf(metaTmp,   sizeof(metaTmp),   "%s.vmeta.%ld.%llu.tmp",  prefix, pid, (unsigned long long)seq) >= (int)sizeof(metaTmp)) {
        return -1;
    }

    uint64_t t0 = nowMonoNs();
    uint8_t (*leaves)[VELA_HASH_BYTES] = malloc((size_t)nPages * VELA_HASH_BYTES);
    uint8_t *chunk = malloc(64u * VELA_PAGE_BYTES);
    if (!leaves || !chunk) { free(leaves); free(chunk); return -1; }

    int sfd = open(shardTmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (sfd < 0) { free(leaves); free(chunk); return -1; }

    int rc = 0;
    for (uint64_t p0 = 0; p0 < nPages; p0 += 64ULL) {
        uint64_t cnt = (nPages - p0 > 64ULL) ? 64ULL : (nPages - p0);
        for (uint64_t i = 0; i < cnt; i++) {
            uint8_t *pg = chunk + i * VELA_PAGE_BYTES;
            fillPageDeterministic(pg, fmt, dim, p0 + i, nVecs, seed);
            merkleLeafHash(p0 + i, pg, leaves[p0 + i]);
        }
        if (writeAll(sfd, chunk, (size_t)cnt * VELA_PAGE_BYTES) != 0) { rc = -1; break; }
    }
    if (rc == 0 && fdatasync(sfd) != 0) rc = -1;
    if (close(sfd) != 0) rc = -1;
    free(chunk);

    if (rc == 0) {
        float scale = (fmt == VELA_FMT_INT4) ? (1.0f / 7.0f) : (1.0f / 127.0f);
        rc = writeMetaAndRename(shardPath, shardTmp, metaPath, metaTmp,
                                fmt, dim, nVecs, nPages, scale,
                                (const uint8_t (*)[VELA_HASH_BYTES])leaves,
                                NULL, NULL, t0, outStats);
    }
    free(leaves);
    if (rc != 0) { unlink(shardTmp); unlink(metaTmp); }
    return rc;
}

int velaPackGenerate(const char *prefix, uint32_t fmt, uint64_t nVecs, uint64_t seed,
                     VelaPackStats *outStats) {
    return velaPackGenerateDim(prefix, fmt, VELA_VEC_DIM, nVecs, seed, outStats);
}

int velaMetaLoad(const char *metaPath, const uint8_t *expectedAnchorOpt, VelaMeta *out) {
    if (!metaPath || !out) return -1;
    memset(out, 0, sizeof(*out));

    int fd = open(metaPath, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -1;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(VelaMetaHdr)) {
        close(fd); return -1;
    }

    VelaMetaHdr hdr;
    if (readAll(fd, &hdr, sizeof(hdr)) != 0) { close(fd); return -1; }

    uint8_t zeroRes[16] = {0};
    if (memcmp(hdr.magic, "VELA", 4) != 0 ||
        hdr.version != VELA_META_VERSION ||
        !velaDimValid(hdr.fmt, hdr.dim) ||
        hdr.flags != 0 || hdr.pad0 != 0 ||
        memcmp(hdr.reserved, zeroRes, sizeof(zeroRes)) != 0 ||
        hdr.nVecs == 0 || hdr.nPages == 0 || hdr.nPages > VELA_MAX_MERKLE_PAGES ||
        !isfinite(hdr.scale) || hdr.scale <= 0.0f) {
        close(fd); return -1;
    }

    uint32_t expVpp = velaVecsPerPage(hdr.fmt, hdr.dim);
    uint64_t expPages = (hdr.nVecs - 1ULL) / (uint64_t)expVpp + 1ULL;
    if (hdr.vecsPerPage != expVpp || hdr.nPages != expPages) {
        close(fd); return -1;
    }

    uint8_t expAnchor[VELA_HASH_BYTES];
    sha256AnchorHash(&hdr, 160, expAnchor);
    if (!sha256Equal(expAnchor, hdr.anchorHash)) {
        close(fd); return -1;
    }
    if (expectedAnchorOpt && !sha256Equal(hdr.anchorHash, expectedAnchorOpt)) {
        close(fd); return -1;
    }

    if (hdr.nPages > (UINT64_MAX - (uint64_t)sizeof(VelaMetaHdr)) / (uint64_t)VELA_HASH_BYTES ||
        hdr.nPages > (uint64_t)SIZE_MAX / VELA_HASH_BYTES) {
        close(fd); return -1;
    }
    uint64_t expSize = (uint64_t)sizeof(VelaMetaHdr) + hdr.nPages * (uint64_t)VELA_HASH_BYTES;
    if ((uint64_t)st.st_size != expSize) { close(fd); return -1; }

    uint8_t (*leaves)[VELA_HASH_BYTES] = malloc((size_t)hdr.nPages * VELA_HASH_BYTES);
    if (!leaves) { close(fd); return -1; }
    if (readAll(fd, leaves, (size_t)hdr.nPages * VELA_HASH_BYTES) != 0) {
        free(leaves); close(fd); return -1;
    }
    close(fd);

    if (merkleBuild((const uint8_t (*)[VELA_HASH_BYTES])leaves, hdr.nPages, &out->tree) != 0) {
        free(leaves); return -1;
    }
    free(leaves);

    if (!sha256Equal(out->tree.root, hdr.rootHash)) {
        merkleDestroy(&out->tree);
        return -1;
    }
    out->hdr = hdr;
    return 0;
}

int velaMetaBindSidecars(const char *metaPath, const uint8_t *idxHashOpt,
                         const uint8_t *docsHashOpt, uint8_t outAnchor[VELA_HASH_BYTES]) {
    if (!metaPath) return -1;
    VelaMeta meta = {0};
    if (velaMetaLoad(metaPath, NULL, &meta) != 0) return -1;

    VelaMetaHdr hdr = meta.hdr;
    if (idxHashOpt)  memcpy(hdr.idxHash,  idxHashOpt,  VELA_HASH_BYTES);
    if (docsHashOpt) memcpy(hdr.docsHash, docsHashOpt, VELA_HASH_BYTES);
    sha256AnchorHash(&hdr, 160, hdr.anchorHash);

    static uint64_t tmpSeq = 0;
    uint64_t seq = __atomic_fetch_add(&tmpSeq, 1, __ATOMIC_RELAXED);
    char tmpPath[560];
    if (snprintf(tmpPath, sizeof(tmpPath), "%s.%ld.%llu.tmp",
                 metaPath, (long)getpid(), (unsigned long long)seq) >= (int)sizeof(tmpPath)) {
        velaMetaDestroy(&meta);
        return -1;
    }

    int fd = open(tmpPath, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (fd < 0) { velaMetaDestroy(&meta); return -1; }
    int rc = 0;
    if (writeAll(fd, &hdr, sizeof(hdr)) != 0 ||
        writeAll(fd, meta.tree.levels[0], (size_t)hdr.nPages * VELA_HASH_BYTES) != 0 ||
        fdatasync(fd) != 0) {
        rc = -1;
    }
    if (close(fd) != 0) rc = -1;
    if (rc == 0) {
        if (rename(tmpPath, metaPath) != 0 || fsyncParentDir(metaPath) != 0) rc = -1;
    }
    if (rc != 0) unlink(tmpPath);
    if (rc == 0 && outAnchor) memcpy(outAnchor, hdr.anchorHash, VELA_HASH_BYTES);
    velaMetaDestroy(&meta);
    return rc;
}

void velaMetaDestroy(VelaMeta *meta) {
    if (!meta) return;
    merkleDestroy(&meta->tree);
    memset(&meta->hdr, 0, sizeof(meta->hdr));
}

int velaShardCheckFdSize(int shardFd, const VelaMeta *meta) {
    if (shardFd < 0 || !meta || meta->hdr.nPages == 0 ||
        meta->hdr.nPages > UINT64_MAX / (uint64_t)VELA_PAGE_BYTES) {
        return -1;
    }
    struct stat st;
    if (fstat(shardFd, &st) != 0 || st.st_size < 0) return -1;
    uint64_t expBytes = meta->hdr.nPages * (uint64_t)VELA_PAGE_BYTES;
    return ((uint64_t)st.st_size == expBytes) ? 0 : -1;
}

int velaShardCheckSize(const char *shardPath, const VelaMeta *meta) {
    if (!shardPath || !meta) return -1;
    int fd = open(shardPath, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -1;
    int rc = velaShardCheckFdSize(fd, meta);
    close(fd);
    return rc;
}
