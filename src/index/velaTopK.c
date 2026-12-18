#define _GNU_SOURCE
#include "velaTopK.h"
#include "gateStats.h"
#include <errno.h>
#include <fcntl.h>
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

void velaTopKReset(VelaTopK *tk) {
    if (!tk) return;
    tk->count = 0;
}

void velaTopKDestroy(VelaTopK *tk) {
    if (!tk) return;
    free(tk->items);
    memset(tk, 0, sizeof(*tk));
}

void velaTopKPush(VelaTopK *tk, int32_t score, uint64_t docId) {
    if (!tk || !tk->items || tk->cap == 0) return;
    RankItem cand = { .score = score, .pad = 0, .docId = docId };
    if (tk->count == tk->cap && !velaRankBetter(&cand, &tk->items[tk->count - 1])) {
        return;
    }

    uint32_t pos = tk->count;
    if (tk->count < tk->cap) {
        tk->count++;
    } else {
        pos = tk->cap - 1u;
    }
    while (pos > 0 && velaRankBetter(&cand, &tk->items[pos - 1u])) {
        tk->items[pos] = tk->items[pos - 1u];
        pos--;
    }
    tk->items[pos] = cand;
}

void velaTopKMerge(VelaTopK *dst, const VelaTopK *src) {
    if (!dst || !src) return;
    for (uint32_t i = 0; i < src->count; i++) {
        velaTopKPush(dst, src->items[i].score, src->items[i].docId);
    }
}

bool velaTopKEqual(const VelaTopK *a, const VelaTopK *b) {
    if (!a || !b || a->count != b->count) return false;
    for (uint32_t i = 0; i < a->count; i++) {
        if (a->items[i].score != b->items[i].score ||
            a->items[i].docId != b->items[i].docId) {
            return false;
        }
    }
    return true;
}

int32_t velaCpuDotInt4(const uint8_t a[VELA_BYTES_VEC_INT4], const uint8_t b[VELA_BYTES_VEC_INT4]) {
    int32_t sum = 0;
    for (int i = 0; i < VELA_BYTES_VEC_INT4; i++) {
        uint8_t ba = a[i], bb = b[i];
        int32_t a0 = (int32_t)((ba & 0x0Fu) ^ 0x08u) - 8;
        int32_t a1 = (int32_t)(((ba >> 4) & 0x0Fu) ^ 0x08u) - 8;
        int32_t b0 = (int32_t)((bb & 0x0Fu) ^ 0x08u) - 8;
        int32_t b1 = (int32_t)(((bb >> 4) & 0x0Fu) ^ 0x08u) - 8;
        sum += a0 * b0 + a1 * b1;
    }
    return sum;
}

int32_t velaCpuDotInt8(const int8_t a[VELA_BYTES_VEC_INT8], const int8_t b[VELA_BYTES_VEC_INT8]) {
    int32_t sum = 0;
    for (int i = 0; i < VELA_BYTES_VEC_INT8; i++) {
        sum += (int32_t)a[i] * (int32_t)b[i];
    }
    return sum;
}

void velaCpuScorePage(uint32_t fmt, const uint8_t page[VELA_PAGE_BYTES], uint64_t pageIdx,
                      uint64_t nVecsTotal, const uint8_t *queries, uint32_t nQueries,
                      VelaTopK *topKPerQ) {
    uint32_t vpp = (fmt == VELA_FMT_INT4) ? VELA_ROWS_PAGE_INT4 : VELA_ROWS_PAGE_INT8;
    uint32_t vBytes = (fmt == VELA_FMT_INT4) ? VELA_BYTES_VEC_INT4 : VELA_BYTES_VEC_INT8;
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
                ? velaCpuDotInt4(row, qv)
                : velaCpuDotInt8((const int8_t *)row, (const int8_t *)qv);
            velaTopKPush(&topKPerQ[q], s, docId);
        }
    }
}

int velaProofWrite(const char *path, const VelaMeta *meta, const uint8_t *queryVec,
                   const uint64_t *sortedPages, const uint8_t (*pageData)[VELA_PAGE_BYTES],
                   uint32_t nCandPages, const VelaTopK *claimedTopK) {
    if (!path || !meta || !queryVec || !sortedPages || !pageData || !claimedTopK ||
        nCandPages == 0 || nCandPages > VELA_MAX_PROOF_PAGES ||
        claimedTopK->count == 0 || claimedTopK->count > VELA_MAX_TOPK) {
        return -1;
    }

    for (uint32_t i = 0; i < nCandPages; i++) {
        if (sortedPages[i] >= meta->hdr.nPages) return -1;
        if (i > 0 && sortedPages[i] <= sortedPages[i - 1]) return -1;
    }

    static uint64_t tmpSeq = 0;
    uint64_t seq = __atomic_fetch_add(&tmpSeq, 1, __ATOMIC_RELAXED);
    char tmpPath[560];
    if (snprintf(tmpPath, sizeof(tmpPath), "%s.%ld.%llu.tmp",
                 path, (long)getpid(), (unsigned long long)seq) >= (int)sizeof(tmpPath)) {
        return -1;
    }

    int fd = open(tmpPath, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (fd < 0) return -1;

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
    memcpy(hdr.rootHash, meta->hdr.rootHash, VELA_HASH_BYTES);
    sha256Hash(&hdr, 96, hdr.hdrHash);

    uint32_t vBytes = (meta->hdr.fmt == VELA_FMT_INT4) ? VELA_BYTES_VEC_INT4 : VELA_BYTES_VEC_INT8;
    int rc = 0;
    if (writeAll(fd, &hdr, sizeof(hdr)) != 0 ||
        writeAll(fd, queryVec, vBytes) != 0 ||
        writeAll(fd, claimedTopK->items, (size_t)claimedTopK->count * sizeof(RankItem)) != 0) {
        rc = -1;
    }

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
    if (rc != 0) unlink(tmpPath);
    return rc;
}

int velaProofVerifyOffline(const char *path, const uint8_t pinnedRoot[VELA_HASH_BYTES],
                           const uint8_t *expectedQueryOpt, size_t expectedQueryLen,
                           uint32_t expectedKOpt, VelaProofReport *outReport) {
    if (!path || !pinnedRoot) return -1;
    uint64_t t0 = nowMonoNs();

    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;

    VelaProofHdr hdr;
    if (readAll(fd, &hdr, sizeof(hdr)) != 0) { close(fd); return -1; }

    uint8_t zeroRes[24] = {0};
    if (memcmp(hdr.magic, "VPRF", 4) != 0 ||
        hdr.version != VELA_PROOF_VERSION ||
        (hdr.fmt != VELA_FMT_INT4 && hdr.fmt != VELA_FMT_INT8) ||
        hdr.dim != VELA_VEC_DIM ||
        hdr.k == 0 || hdr.k > VELA_MAX_TOPK ||
        hdr.nCandPages == 0 || hdr.nCandPages > VELA_MAX_PROOF_PAGES ||
        hdr.nVecsTotal == 0 || hdr.nPagesTotal == 0 ||
        hdr.nPagesTotal > VELA_MAX_MERKLE_PAGES ||
        memcmp(hdr.reserved, zeroRes, sizeof(zeroRes)) != 0) {
        close(fd); return -1;
    }

    uint32_t vpp = (hdr.fmt == VELA_FMT_INT4) ? VELA_ROWS_PAGE_INT4 : VELA_ROWS_PAGE_INT8;
    uint32_t vBytes = (hdr.fmt == VELA_FMT_INT4) ? VELA_BYTES_VEC_INT4 : VELA_BYTES_VEC_INT8;
    if (hdr.nPagesTotal != (hdr.nVecsTotal - 1ULL) / (uint64_t)vpp + 1ULL) {
        close(fd); return -1;
    }

    uint8_t expHdrHash[VELA_HASH_BYTES];
    sha256Hash(&hdr, 96, expHdrHash);
    if (!sha256Equal(expHdrHash, hdr.hdrHash) ||
        !sha256Equal(hdr.rootHash, pinnedRoot)) {
        close(fd); return -1;
    }

    uint8_t queryVec[VELA_BYTES_VEC_INT8] = {0};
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
        if (!merkleVerifyProof(leaf, pageIdx, hdr.nPagesTotal, &pr, pinnedRoot)) {
            bad = 1; break;
        }

        uint64_t baseId = pageIdx * (uint64_t)vpp;
        uint64_t valid = (baseId < hdr.nVecsTotal) ? (hdr.nVecsTotal - baseId) : 0;
        if (valid > vpp) valid = vpp;
        vecsScored += valid;

        velaCpuScorePage(hdr.fmt, page, pageIdx, hdr.nVecsTotal, queryVec, 1, &recomputed);
    }

    /* Require exact EOF with EINTR retry. */
    uint8_t extra = 0;
    ssize_t tail;
    do {
        tail = read(fd, &extra, 1);
    } while (tail < 0 && errno == EINTR);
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
        outReport->k           = hdr.k;
        outReport->nCandPages  = hdr.nCandPages;
        outReport->nVecsScored = vecsScored;
        outReport->elapsedMs   = (double)(t1 - t0) * 1e-6;
    }

    velaTopKDestroy(&claimed);
    velaTopKDestroy(&recomputed);
    return bad ? -1 : 0;
}
