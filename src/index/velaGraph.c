#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "velaGraph.h"
#include "velaShaNi.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <libgen.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

const char *velaGraphEdgeTag(uint8_t kind) {
    switch (kind) {
        case VELA_EDGE_INCLUDE: return "INC";
        case VELA_EDGE_LINK:    return "LINK";
        case VELA_EDGE_PART:    return "PART";
        default:                return "REF";
    }
}

static int writeAllG(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, p + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        off += (size_t)w;
    }
    return 0;
}

static int readAllG(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t off = 0;
    while (off < len) {
        ssize_t r = read(fd, p + off, len - off);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        off += (size_t)r;
    }
    return 0;
}

static int computeGraphDigest(const VelaGraphHdr *hdr, const uint32_t *nodeStart,
                              const VelaGraphEdge *edges, uint8_t outDigest[VELA_HASH_BYTES]) {
    VelaGraphHdr canon = *hdr;
    memset(canon.payloadHash, 0, sizeof(canon.payloadHash));
    Sha256Ctx ctx;
    sha256Init(&ctx, true);
    sha256Update(&ctx, "VGRP_V2", 7u);
    sha256Update(&ctx, &canon, sizeof(canon));
    if (hdr->nFiles > 0u) {
        sha256Update(&ctx, nodeStart, ((size_t)hdr->nFiles + 1u) * sizeof(uint32_t));
    }
    if (hdr->nEdges > 0u) {
        sha256Update(&ctx, edges, (size_t)hdr->nEdges * sizeof(VelaGraphEdge));
    }
    return sha256Final(&ctx, outDigest);
}

static void fsyncDirG(const char *path) {
    char *cp = strdup(path);
    if (!cp) return;
    const char *d = dirname(cp);
    int dfd = open(d, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) { (void)fsync(dfd); close(dfd); }
    free(cp);
}

typedef struct {
    uint32_t dst;
    uint8_t  kind;
    uint8_t  weight;
    char     evidence[16];
} CandEdge;

typedef struct {
    CandEdge items[VELA_GRAPH_MAX_DEGREE];
    uint32_t count;
} AdjRow;

static void setEvidence(char dst[16], const char *ev, size_t evLen) {
    memset(dst, 0, 16);
    if (!ev || evLen == 0u) return;
    if (evLen > 15u) evLen = 15u;
    memcpy(dst, ev, evLen);
    dst[evLen] = '\0';
}

/* Bounded top-K insertion: keeps highest-weight edges even for hub files */
static void addAdjEdge(AdjRow *rows, uint32_t nFiles, uint32_t src, uint32_t dst,
                       uint8_t kind, uint8_t w, const char *ev, size_t evLen) {
    if (src >= nFiles || dst >= nFiles || src == dst) return;
    AdjRow *r = &rows[src];
    for (uint32_t i = 0; i < r->count; i++) {
        if (r->items[i].dst == dst) {
            if (kind == VELA_EDGE_PART && r->items[i].kind == VELA_EDGE_PART) {
                uint32_t sum = (uint32_t)r->items[i].weight + (uint32_t)(w / 3u);
                r->items[i].weight = (sum > 95u) ? 95u : (uint8_t)sum;
                return;
            }
            if (w > r->items[i].weight) {
                r->items[i].weight = w;
                r->items[i].kind = kind;
                setEvidence(r->items[i].evidence, ev, evLen);
            }
            return;
        }
    }
    if (r->count < VELA_GRAPH_MAX_DEGREE) {
        CandEdge *e = &r->items[r->count++];
        e->dst = dst; e->kind = kind; e->weight = w;
        setEvidence(e->evidence, ev, evLen);
        return;
    }
    /* Replace lowest-weight entry if new edge is strictly stronger */
    uint32_t minIdx = 0;
    for (uint32_t i = 1; i < VELA_GRAPH_MAX_DEGREE; i++) {
        if (r->items[i].weight < r->items[minIdx].weight) minIdx = i;
    }
    if (w > r->items[minIdx].weight) {
        CandEdge *e = &r->items[minIdx];
        e->dst = dst; e->kind = kind; e->weight = w;
        setEvidence(e->evidence, ev, evLen);
    }
}

static int cmpCandEdgeDesc(const void *a, const void *b) {
    const CandEdge *ea = (const CandEdge *)a;
    const CandEdge *eb = (const CandEdge *)b;
    if (ea->weight != eb->weight) return (int)eb->weight - (int)ea->weight;
    if (ea->kind != eb->kind) return (int)ea->kind - (int)eb->kind;
    return (ea->dst < eb->dst) ? -1 : (ea->dst > eb->dst ? 1 : 0);
}

static const char *baseOfPath(const char *p) {
    if (!p) return "";
    const char *s = strrchr(p, '/');
    return s ? s + 1 : p;
}

static uint64_t fnvLower64(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)tolower((unsigned char)s[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

typedef struct {
    uint64_t baseHash;
    uint32_t fileIdx[16];
    uint16_t count;
} BaseBucket;

typedef struct {
    BaseBucket *buckets;
    uint32_t    cap; /* power of 2 */
} BaseIndex;

static int buildBaseIndex(const VelaDocs *docs, BaseIndex *bi) {
    uint32_t n = docs->hdr.nFiles;
    uint32_t cap = 1024u;
    while (cap < n * 2u) cap <<= 1u;
    bi->buckets = calloc(cap, sizeof(BaseBucket));
    if (!bi->buckets) return -1;
    bi->cap = cap;

    uint32_t mask = cap - 1u;
    for (uint32_t fi = 0; fi < n; fi++) {
        const char *fp = docs->strPool + docs->filePathOff[fi];
        const char *fb = baseOfPath(fp);
        size_t bl = strlen(fb);
        if (bl < 3u) continue;
        uint64_t h = fnvLower64(fb, bl);
        uint32_t sl = (uint32_t)(h & mask);
        while (bi->buckets[sl].count > 0u) {
            uint32_t firstF = bi->buckets[sl].fileIdx[0];
            const char *ob = baseOfPath(docs->strPool + docs->filePathOff[firstF]);
            if (bi->buckets[sl].baseHash == h && strlen(ob) == bl && strncasecmp(ob, fb, bl) == 0) {
                break;
            }
            sl = (sl + 1u) & mask;
        }
        BaseBucket *bk = &bi->buckets[sl];
        if (bk->count == 0u) bk->baseHash = h;
        if (bk->count < 16u) bk->fileIdx[bk->count] = fi;
        bk->count++;
    }
    return 0;
}

static size_t commonSuffixMatchLen(const char *fullPath, const char *ref, size_t refLen) {
    size_t fpLen = strlen(fullPath);
    if (fpLen < refLen) return 0;
    size_t match = 0;
    while (match < refLen) {
        char a = fullPath[fpLen - 1u - match];
        char b = ref[refLen - 1u - match];
        if (a == '\\') a = '/';
        if (b == '\\') b = '/';
        if (tolower((unsigned char)a) != tolower((unsigned char)b)) break;
        match++;
    }
    if (match == refLen && (fpLen == refLen || fullPath[fpLen - refLen - 1u] == '/')) {
        return match;
    }
    return 0;
}

/* O(1) basename lookup with same-dir / suffix disambiguation; rejects ambiguous ties */
static uint32_t resolveBaseRefFast(const VelaDocs *docs, const BaseIndex *bi,
                                   const char *ref, size_t refLen, uint32_t srcFile,
                                   uint16_t *outInDegHint) {
    if (!docs || !bi || !ref || refLen < 3u || refLen > 128u) return UINT32_MAX;
    const char *slash = NULL;
    for (size_t i = refLen; i > 0u; i--) {
        if (ref[i - 1u] == '/' || ref[i - 1u] == '\\') { slash = ref + i; break; }
    }
    const char *bRef = slash ? slash : ref;
    size_t bLen = slash ? (size_t)((ref + refLen) - slash) : refLen;
    if (bLen < 3u) return UINT32_MAX;

    uint32_t mask = bi->cap - 1u;
    uint64_t h = fnvLower64(bRef, bLen);
    uint32_t sl = (uint32_t)(h & mask);
    const BaseBucket *bk = NULL;
    while (bi->buckets[sl].count > 0u) {
        uint32_t f0 = bi->buckets[sl].fileIdx[0];
        const char *ob = baseOfPath(docs->strPool + docs->filePathOff[f0]);
        if (bi->buckets[sl].baseHash == h && strlen(ob) == bLen && strncasecmp(ob, bRef, bLen) == 0) {
            bk = &bi->buckets[sl];
            break;
        }
        sl = (sl + 1u) & mask;
    }
    if (!bk || bk->count == 0u) return UINT32_MAX;
    if (outInDegHint) *outInDegHint = bk->count;

    const char *srcPath = docs->strPool + docs->filePathOff[srcFile];
    const char *srcBase = baseOfPath(srcPath);
    size_t srcDirLen = (size_t)(srcBase - srcPath);

    uint32_t limit = bk->count < 16u ? bk->count : 16u;
    uint32_t best = UINT32_MAX;
    int bestRank = -1;
    int ties = 0;

    for (uint32_t idx = 0; idx < limit; idx++) {
        uint32_t fi = bk->fileIdx[idx];
        if (fi == srcFile) continue;
        const char *fp = docs->strPool + docs->filePathOff[fi];
        int rank = 1;
        if (slash && commonSuffixMatchLen(fp, ref, refLen) > 0u) {
            rank = 4; /* Exact path suffix match */
        } else {
            const char *fb = baseOfPath(fp);
            size_t dLen = (size_t)(fb - fp);
            if (dLen == srcDirLen && strncmp(fp, srcPath, srcDirLen) == 0) {
                rank = 3; /* Same directory */
            }
        }
        if (rank > bestRank) {
            bestRank = rank;
            best = fi;
            ties = 1;
        } else if (rank == bestRank) {
            ties++;
        }
    }
    /* Reject unresolved ambiguity (e.g. 2+ notes.md in different dirs without explicit suffix) */
    if (ties > 1 && bestRank < 3) return UINT32_MAX;
    if (bk->count > 16u && bestRank < 4) return UINT32_MAX;
    return best;
}

int velaGraphBuildAndWrite(const VelaDocs *docs, const VelaLex *lex,
                           const char *graphPath,
                           const uint8_t anchorHash[VELA_HASH_BYTES],
                           const uint8_t docsHash[VELA_HASH_BYTES]) {
    if (!docs || !lex || !graphPath || !anchorHash || !docsHash) return -1;
    uint32_t nFiles = docs->hdr.nFiles;
    if (nFiles > VELA_DOCS_MAX_FILES) return -1;

    AdjRow *rows = nFiles ? calloc(nFiles, sizeof(AdjRow)) : NULL;
    if (nFiles && !rows) return -1;

    BaseIndex bi = {0};
    if (nFiles > 0u && buildBaseIndex(docs, &bi) != 0) {
        free(rows);
        return -1;
    }

    /* 1. Extract explicit #include and path/file mentions in O(1) basename time */
    for (uint32_t ci = 0; ci < docs->hdr.nChunks; ci++) {
        uint32_t srcFile = docs->chunks[ci].fileIdx;
        if (srcFile >= nFiles) continue;
        char *body = NULL;
        size_t blen = 0;
        if (velaLexGetBody(lex, ci, &body, &blen) != 0) {
            free(bi.buckets);
            free(rows);
            return -1;
        }
        if (!body) continue;

        size_t i = 0;
        while (i < blen) {
            if (i + 10u < blen && strncmp(body + i, "#include", 8u) == 0) {
                size_t j = i + 8u;
                while (j < blen && (body[j] == ' ' || body[j] == '\t')) j++;
                if (j < blen && body[j] == '"') {
                    size_t rs = ++j;
                    while (j < blen && body[j] != '"' && body[j] != '\n') j++;
                    if (j < blen && body[j] == '"' && j > rs) {
                        uint16_t degHint = 1u;
                        uint32_t dst = resolveBaseRefFast(docs, &bi, body + rs, j - rs, srcFile, &degHint);
                        if (dst != UINT32_MAX) {
                            const char *ev = baseOfPath(docs->strPool + docs->filePathOff[dst]);
                            uint8_t revW = (degHint > 1u) ? (uint8_t)(90u / (1u + (uint8_t)log2((double)degHint))) : 90u;
                            addAdjEdge(rows, nFiles, srcFile, dst, VELA_EDGE_INCLUDE, 100u, ev, strlen(ev));
                            const char *sev = baseOfPath(docs->strPool + docs->filePathOff[srcFile]);
                            addAdjEdge(rows, nFiles, dst, srcFile, VELA_EDGE_INCLUDE, revW, sev, strlen(sev));
                        }
                        i = j + 1u;
                        continue;
                    }
                }
            }
            if (body[i] == '.' && i + 2u < blen && isalpha((unsigned char)body[i + 1u])) {
                size_t es = i + 1u;
                while (es < blen && isalpha((unsigned char)body[es]) && es - i <= 6u) es++;
                size_t extLen = es - i;
                bool knownExt = (extLen == 2u && (strncasecmp(body + i, ".c", 2u) == 0 || strncasecmp(body + i, ".h", 2u) == 0)) ||
                                (extLen == 3u && (strncasecmp(body + i, ".md", 3u) == 0 || strncasecmp(body + i, ".py", 3u) == 0 || strncasecmp(body + i, ".sh", 3u) == 0)) ||
                                (extLen == 4u && strncasecmp(body + i, ".pdf", 4u) == 0) ||
                                (extLen == 5u && strncasecmp(body + i, ".comp", 5u) == 0);
                if (knownExt && (es == blen || !isalnum((unsigned char)body[es]))) {
                    size_t rs = i;
                    while (rs > 0u && i - rs < 96u) {
                        unsigned char c = (unsigned char)body[rs - 1u];
                        if (isalnum(c) || c == '_' || c == '-' || c == '/' || c == '\\' || c == '.') rs--;
                        else break;
                    }
                    if (i > rs + 1u) {
                        uint16_t degHint = 1u;
                        uint32_t dst = resolveBaseRefFast(docs, &bi, body + rs, es - rs, srcFile, &degHint);
                        if (dst != UINT32_MAX) {
                            const char *ev = baseOfPath(docs->strPool + docs->filePathOff[dst]);
                            uint8_t revW = (degHint > 1u) ? (uint8_t)(70u / (1u + (uint8_t)log2((double)degHint))) : 70u;
                            addAdjEdge(rows, nFiles, srcFile, dst, VELA_EDGE_LINK, 80u, ev, strlen(ev));
                            const char *sev = baseOfPath(docs->strPool + docs->filePathOff[srcFile]);
                            addAdjEdge(rows, nFiles, dst, srcFile, VELA_EDGE_LINK, revW, sev, strlen(sev));
                        }
                    }
                    i = es;
                    continue;
                }
            }
            i++;
        }
        free(body);
    }
    free(bi.buckets);

    /* 2. Distinctive shared SYM tokens across files (df 2..8 files, excluding trivial/generic symbols) */
    for (uint32_t ti = 0; ti < lex->hdr.nTerms; ti++) {
        const VelaLexTerm *tm = &lex->terms[ti];
        if (!(tm->flags & VELA_EXACT_SYM) || tm->nPost < 2u || tm->nPost > 24u) continue;
        const char *ts = lex->strPool + tm->strOff;
        size_t tsl = strlen(ts);
        if (tsl < 5u) continue;
        uint32_t files[24];
        uint32_t nf = 0;
        for (uint32_t p = 0; p < tm->nPost && nf < 24u; p++) {
            uint32_t d = lex->posts[tm->postOff + p].docId;
            if (d >= docs->hdr.nChunks || lex->posts[tm->postOff + p].tf[VELA_FIELD_SYM] == 0u) continue;
            uint32_t fi = docs->chunks[d].fileIdx;
            if (fi >= nFiles) continue;
            bool seen = false;
            for (uint32_t k = 0; k < nf; k++) {
                if (files[k] == fi) { seen = true; break; }
            }
            if (!seen) files[nf++] = fi;
        }
        if (nf >= 2u && nf <= 8u) {
            uint8_t w = (uint8_t)(56u - nf * 5u);
            for (uint32_t a = 0; a < nf; a++) {
                for (uint32_t b = a + 1u; b < nf; b++) {
                    addAdjEdge(rows, nFiles, files[a], files[b], VELA_EDGE_PART, w, ts, tsl);
                    addAdjEdge(rows, nFiles, files[b], files[a], VELA_EDGE_PART, w, ts, tsl);
                }
            }
        }
    }

    uint32_t *nodeStart = calloc((size_t)nFiles + 1u, sizeof(uint32_t));
    if (!nodeStart) { free(rows); return -1; }

    uint64_t totalEdges = 0;
    for (uint32_t i = 0; i < nFiles; i++) {
        if (rows[i].count > 1u) {
            qsort(rows[i].items, rows[i].count, sizeof(CandEdge), cmpCandEdgeDesc);
        }
        nodeStart[i] = (uint32_t)totalEdges;
        totalEdges += rows[i].count;
    }
    nodeStart[nFiles] = (uint32_t)totalEdges;

    uint64_t totalFileBytes = (uint64_t)sizeof(VelaGraphHdr)
        + (nFiles ? ((uint64_t)nFiles + 1u) * sizeof(uint32_t) : 0ULL)
        + totalEdges * sizeof(VelaGraphEdge);
    if (totalEdges > (uint64_t)UINT32_MAX || totalFileBytes > (uint64_t)VELA_GRAPH_MAX_FILE_BYTES) {
        free(nodeStart);
        free(rows);
        return -1;
    }

    VelaGraphEdge *edges = totalEdges ? calloc((size_t)totalEdges, sizeof(VelaGraphEdge)) : NULL;
    if (totalEdges && !edges) {
        free(nodeStart);
        free(rows);
        return -1;
    }

    for (uint32_t i = 0; i < nFiles; i++) {
        for (uint32_t j = 0; j < rows[i].count; j++) {
            VelaGraphEdge *ge = &edges[nodeStart[i] + j];
            ge->dstFileIdx = rows[i].items[j].dst;
            ge->kind       = rows[i].items[j].kind;
            ge->weight     = rows[i].items[j].weight;
            memcpy(ge->evidence, rows[i].items[j].evidence, 16);
        }
    }
    free(rows);

    VelaGraphHdr hdr = {0};
    memcpy(hdr.magic, "VGRP", 4);
    hdr.version = VELA_GRAPH_VERSION;
    hdr.nFiles  = nFiles;
    hdr.nEdges  = (uint32_t)totalEdges;
    memcpy(hdr.anchorHash, anchorHash, VELA_HASH_BYTES);
    memcpy(hdr.docsHash, docsHash, VELA_HASH_BYTES);
    memcpy(hdr.lexHash, lex->hdr.payloadHash, VELA_HASH_BYTES);

    if (computeGraphDigest(&hdr, nodeStart, edges, hdr.payloadHash) != 0) {
        free(nodeStart); free(edges);
        return -1;
    }

    char tmpPath[PATH_MAX];
    if (snprintf(tmpPath, sizeof(tmpPath), "%s.tmp.XXXXXX", graphPath) >= (int)sizeof(tmpPath)) {
        free(nodeStart); free(edges);
        return -1;
    }
    int fd = mkostemp(tmpPath, O_CLOEXEC);
    if (fd < 0) {
        free(nodeStart); free(edges);
        return -1;
    }
    (void)fchmod(fd, 0600);

    int wrc = writeAllG(fd, &hdr, sizeof(hdr));
    if (wrc == 0 && nFiles > 0u)     wrc = writeAllG(fd, nodeStart, ((size_t)nFiles + 1u) * sizeof(uint32_t));
    if (wrc == 0 && totalEdges > 0u) wrc = writeAllG(fd, edges, (size_t)totalEdges * sizeof(VelaGraphEdge));
    if (wrc == 0 && fsync(fd) != 0)  wrc = -1;
    close(fd);

    free(nodeStart);
    free(edges);

    if (wrc != 0 || rename(tmpPath, graphPath) != 0) {
        unlink(tmpPath);
        return -1;
    }
    fsyncDirG(graphPath);
    return 0;
}

int velaGraphLoad(const char *graphPath,
                  const uint8_t expectedAnchorOpt[VELA_HASH_BYTES],
                  const uint8_t expectedDocsOpt[VELA_HASH_BYTES],
                  const uint8_t expectedLexHashOpt[VELA_HASH_BYTES],
                  uint32_t expectedFilesOpt,
                  VelaGraph *out) {
    if (!graphPath || !out) return -1;
    memset(out, 0, sizeof(*out));

    int fd = open(graphPath, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return -1;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size < (off_t)sizeof(VelaGraphHdr) || st.st_size > (off_t)VELA_GRAPH_MAX_FILE_BYTES) {
        close(fd);
        errno = EBADMSG;
        return -1;
    }

    VelaGraphHdr hdr;
    if (readAllG(fd, &hdr, sizeof(hdr)) != 0 ||
        memcmp(hdr.magic, "VGRP", 4) != 0 ||
        hdr.version != VELA_GRAPH_VERSION) {
        close(fd);
        errno = EBADMSG;
        return -1;
    }
    for (size_t r = 0; r < sizeof(hdr.reserved); r++) {
        if (hdr.reserved[r] != 0u) { close(fd); errno = EBADMSG; return -1; }
    }
    if (hdr.nFiles > VELA_DOCS_MAX_FILES ||
        (expectedFilesOpt > 0u && hdr.nFiles != expectedFilesOpt)) {
        close(fd);
        errno = EBADMSG;
        return -1;
    }
    if ((expectedAnchorOpt && !sha256Equal(hdr.anchorHash, expectedAnchorOpt)) ||
        (expectedDocsOpt && !sha256Equal(hdr.docsHash, expectedDocsOpt)) ||
        (expectedLexHashOpt && !sha256Equal(hdr.lexHash, expectedLexHashOpt))) {
        close(fd);
        errno = EBADMSG;
        return -1;
    }

    uint64_t nodeBytes = hdr.nFiles ? ((uint64_t)hdr.nFiles + 1u) * sizeof(uint32_t) : 0ULL;
    uint64_t edgeBytes = (uint64_t)hdr.nEdges * sizeof(VelaGraphEdge);
    uint64_t payloadAvail = (uint64_t)st.st_size - (uint64_t)sizeof(hdr);
    if (nodeBytes > payloadAvail || edgeBytes != payloadAvail - nodeBytes) {
        close(fd);
        errno = EBADMSG;
        return -1;
    }

    out->hdr = hdr;
    out->nodeStart = nodeBytes ? malloc((size_t)nodeBytes) : NULL;
    out->edges     = edgeBytes ? malloc((size_t)edgeBytes) : NULL;
    if ((nodeBytes && !out->nodeStart) || (edgeBytes && !out->edges)) {
        close(fd);
        velaGraphDestroy(out);
        errno = ENOMEM;
        return -1;
    }
    if ((nodeBytes && readAllG(fd, out->nodeStart, (size_t)nodeBytes) != 0) ||
        (edgeBytes && readAllG(fd, out->edges, (size_t)edgeBytes) != 0)) {
        close(fd);
        velaGraphDestroy(out);
        errno = EBADMSG;
        return -1;
    }
    close(fd);

    uint8_t digest[VELA_HASH_BYTES];
    if (computeGraphDigest(&hdr, out->nodeStart, out->edges, digest) != 0 ||
        !sha256Equal(digest, hdr.payloadHash)) {
        velaGraphDestroy(out);
        errno = EBADMSG;
        return -1;
    }

    if (hdr.nFiles > 0u) {
        if (out->nodeStart[0] != 0u || out->nodeStart[hdr.nFiles] != hdr.nEdges) {
            velaGraphDestroy(out);
            errno = EBADMSG;
            return -1;
        }
        for (uint32_t i = 0; i < hdr.nFiles; i++) {
            if (out->nodeStart[i] > out->nodeStart[i + 1u]) {
                velaGraphDestroy(out);
                errno = EBADMSG;
                return -1;
            }
        }
    }
    for (uint32_t fi = 0; fi < hdr.nFiles; fi++) {
        for (uint32_t ei = out->nodeStart[fi]; ei < out->nodeStart[fi + 1u]; ei++) {
            if (out->edges[ei].dstFileIdx >= hdr.nFiles ||
                out->edges[ei].dstFileIdx == fi ||
                out->edges[ei].kind > VELA_EDGE_PART) {
                velaGraphDestroy(out);
                errno = EBADMSG;
                return -1;
            }
            out->edges[ei].evidence[15] = '\0';
        }
    }
    return 0;
}

void velaGraphDestroy(VelaGraph *g) {
    if (!g) return;
    free(g->nodeStart);
    free(g->edges);
    memset(g, 0, sizeof(*g));
}

uint32_t velaGraphGetNeighbors(const VelaGraph *g, uint32_t srcFileIdx,
                               VelaGraphEdge *outEdges, uint32_t maxEdges,
                               uint32_t *outTotalOpt) {
    if (outTotalOpt) *outTotalOpt = 0;
    if (!g || !outEdges || maxEdges == 0u || srcFileIdx >= g->hdr.nFiles || !g->nodeStart) return 0;
    uint32_t s = g->nodeStart[srcFileIdx];
    uint32_t e = g->nodeStart[srcFileIdx + 1u];
    if (outTotalOpt) *outTotalOpt = e - s;
    uint32_t n = 0;
    for (uint32_t i = s; i < e && n < maxEdges; i++) {
        outEdges[n++] = g->edges[i];
    }
    return n;
}
