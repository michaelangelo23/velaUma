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
        if (w == 0) {
            errno = EIO;
            return -1;
        }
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

static inline uint64_t splitMix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void velaPackInt4Vec(const int8_t src[VELA_VEC_DIM], uint8_t dst[VELA_BYTES_VEC_INT4]) {
    for (int i = 0; i < VELA_BYTES_VEC_INT4; i++) {
        int v0 = src[2 * i];
        int v1 = src[2 * i + 1];
        if (v0 < -8) v0 = -8; else if (v0 > 7) v0 = 7;
        if (v1 < -8) v1 = -8; else if (v1 > 7) v1 = 7;
        dst[i] = (uint8_t)(((uint32_t)v0 & 0x0Fu) | (((uint32_t)v1 & 0x0Fu) << 4));
    }
}

void velaUnpackInt4Vec(const uint8_t src[VELA_BYTES_VEC_INT4], int8_t dst[VELA_VEC_DIM]) {
    for (int i = 0; i < VELA_BYTES_VEC_INT4; i++) {
        uint8_t b = src[i];
        dst[2 * i]     = (int8_t)((int)((b & 0x0Fu) ^ 0x08u) - 8);
        dst[2 * i + 1] = (int8_t)((int)(((b >> 4) & 0x0Fu) ^ 0x08u) - 8);
    }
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

static void fillPageDeterministic(uint8_t page[VELA_PAGE_BYTES], uint32_t fmt,
                                  uint64_t pageIdx, uint64_t nVecs, uint64_t seed) {
    memset(page, 0, VELA_PAGE_BYTES);
    uint32_t vpp = (fmt == VELA_FMT_INT4) ? VELA_ROWS_PAGE_INT4 : VELA_ROWS_PAGE_INT8;
    uint64_t baseId = pageIdx * (uint64_t)vpp;
    uint64_t valid = (baseId < nVecs) ? (nVecs - baseId) : 0;
    if (valid > vpp) valid = vpp;

    for (uint64_t r = 0; r < valid; r++) {
        uint64_t st = seed ^ ((baseId + r + 1ULL) * 0xD6E8FEB86659FD93ULL);
        if (fmt == VELA_FMT_INT4) {
            uint8_t *dst = page + r * VELA_BYTES_VEC_INT4;
            for (int w = 0; w < 8; w++) {
                uint64_t rnd = splitMix64(&st);
                memcpy(dst + w * 8, &rnd, 8);
            }
        } else {
            uint8_t *dst = page + r * VELA_BYTES_VEC_INT8;
            for (int w = 0; w < 16; w++) {
                uint64_t rnd = splitMix64(&st);
                memcpy(dst + w * 8, &rnd, 8);
            }
        }
    }
}

int velaPackGenerate(const char *prefix, uint32_t fmt, uint64_t nVecs, uint64_t seed,
                     VelaPackStats *outStats) {
    if (!prefix || nVecs == 0 || (fmt != VELA_FMT_INT4 && fmt != VELA_FMT_INT8)) return -1;

    uint32_t vpp = (fmt == VELA_FMT_INT4) ? VELA_ROWS_PAGE_INT4 : VELA_ROWS_PAGE_INT8;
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
    if (snprintf(shardPath, sizeof(shardPath), "%s.vshard",               prefix)                             >= (int)sizeof(shardPath) ||
        snprintf(metaPath,  sizeof(metaPath),  "%s.vmeta",                prefix)                             >= (int)sizeof(metaPath)  ||
        snprintf(shardTmp,  sizeof(shardTmp),  "%s.vshard.%ld.%llu.tmp",  prefix, pid, (unsigned long long)seq) >= (int)sizeof(shardTmp) ||
        snprintf(metaTmp,   sizeof(metaTmp),   "%s.vmeta.%ld.%llu.tmp",   prefix, pid, (unsigned long long)seq) >= (int)sizeof(metaTmp)) {
        return -1;
    }

    uint64_t t0 = nowMonoNs();
    uint8_t (*leaves)[VELA_HASH_BYTES] = malloc((size_t)nPages * VELA_HASH_BYTES);
    uint8_t *chunk = malloc(64u * VELA_PAGE_BYTES);
    if (!leaves || !chunk) {
        free(leaves); free(chunk); return -1;
    }

    int sfd = open(shardTmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (sfd < 0) {
        free(leaves); free(chunk); return -1;
    }

    int rc = 0;
    for (uint64_t p0 = 0; p0 < nPages; p0 += 64ULL) {
        uint64_t cnt = (nPages - p0 > 64ULL) ? 64ULL : (nPages - p0);
        for (uint64_t i = 0; i < cnt; i++) {
            uint8_t *pg = chunk + i * VELA_PAGE_BYTES;
            fillPageDeterministic(pg, fmt, p0 + i, nVecs, seed);
            merkleLeafHash(p0 + i, pg, leaves[p0 + i]);
        }
        if (writeAll(sfd, chunk, (size_t)cnt * VELA_PAGE_BYTES) != 0) {
            rc = -1;
            break;
        }
    }
    if (rc == 0 && fdatasync(sfd) != 0) rc = -1;
    if (close(sfd) != 0) rc = -1;
    free(chunk);

    if (rc != 0) {
        free(leaves); unlink(shardTmp); return -1;
    }

    MerkleTree tree = {0};
    if (merkleBuild((const uint8_t (*)[VELA_HASH_BYTES])leaves, nPages, &tree) != 0) {
        free(leaves); unlink(shardTmp); return -1;
    }

    VelaMetaHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "VELA", 4);
    hdr.version     = VELA_META_VERSION;
    hdr.fmt         = fmt;
    hdr.dim         = VELA_VEC_DIM;
    hdr.vecsPerPage = vpp;
    hdr.flags       = 0;
    hdr.nVecs       = nVecs;
    hdr.nPages      = nPages;
    hdr.scale       = (fmt == VELA_FMT_INT4) ? (1.0f / 7.0f) : (1.0f / 127.0f);
    memcpy(hdr.rootHash, tree.root, VELA_HASH_BYTES);
    sha256Hash(&hdr, 96, hdr.hdrHash);

    int mfd = open(metaTmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (mfd < 0) {
        merkleDestroy(&tree); free(leaves); unlink(shardTmp); return -1;
    }
    if (writeAll(mfd, &hdr, sizeof(hdr)) != 0 ||
        writeAll(mfd, leaves, (size_t)nPages * VELA_HASH_BYTES) != 0 ||
        fdatasync(mfd) != 0) {
        rc = -1;
    }
    if (close(mfd) != 0) rc = -1;

    if (rc == 0) {
        if (rename(shardTmp, shardPath) != 0 || rename(metaTmp, metaPath) != 0) rc = -1;
    }

    uint64_t t1 = nowMonoNs();
    if (rc == 0 && outStats) {
        outStats->nVecs      = nVecs;
        outStats->nPages     = nPages;
        outStats->shardBytes = nPages * (uint64_t)VELA_PAGE_BYTES;
        outStats->elapsedSec = (double)(t1 - t0) * 1e-9;
        outStats->packMiBS   = ((double)outStats->shardBytes / (1024.0 * 1024.0)) /
                               (outStats->elapsedSec > 1e-9 ? outStats->elapsedSec : 1e-9);
        memcpy(outStats->rootHash, tree.root, VELA_HASH_BYTES);
    }

    merkleDestroy(&tree);
    free(leaves);
    if (rc != 0) { unlink(shardTmp); unlink(metaTmp); }
    return rc;
}

int velaMetaLoad(const char *metaPath, const uint8_t *expectedRootOpt, VelaMeta *out) {
    if (!metaPath || !out) return -1;
    memset(out, 0, sizeof(*out));

    int fd = open(metaPath, O_RDONLY | O_CLOEXEC);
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
        (hdr.fmt != VELA_FMT_INT4 && hdr.fmt != VELA_FMT_INT8) ||
        hdr.dim != VELA_VEC_DIM ||
        hdr.flags != 0 || hdr.pad0 != 0 ||
        memcmp(hdr.reserved, zeroRes, sizeof(zeroRes)) != 0 ||
        hdr.nVecs == 0 || hdr.nPages == 0 || hdr.nPages > VELA_MAX_MERKLE_PAGES ||
        !isfinite(hdr.scale) || hdr.scale <= 0.0f) {
        close(fd); return -1;
    }

    uint32_t expVpp = (hdr.fmt == VELA_FMT_INT4) ? VELA_ROWS_PAGE_INT4 : VELA_ROWS_PAGE_INT8;
    uint64_t expPages = (hdr.nVecs - 1ULL) / (uint64_t)expVpp + 1ULL;
    if (hdr.vecsPerPage != expVpp || hdr.nPages != expPages) {
        close(fd); return -1;
    }

    uint8_t expHdrHash[VELA_HASH_BYTES];
    sha256Hash(&hdr, 96, expHdrHash);
    if (!sha256Equal(expHdrHash, hdr.hdrHash)) {
        close(fd); return -1;
    }
    if (expectedRootOpt && !sha256Equal(hdr.rootHash, expectedRootOpt)) {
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
    int fd = open(shardPath, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    int rc = velaShardCheckFdSize(fd, meta);
    close(fd);
    return rc;
}
