#define _GNU_SOURCE
#include "velaDocs.h"
#include "velaShaNi.h"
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
    if (!sl) strcpy(dirBuf, ".");
    else if (sl == path) strcpy(dirBuf, "/");
    else {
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

void velaDocsBuilderInit(VelaDocsBuilder *b) {
    if (b) memset(b, 0, sizeof(*b));
}

void velaDocsBuilderDestroy(VelaDocsBuilder *b) {
    if (!b) return;
    free(b->filePathOff);
    free(b->chunks);
    free(b->strPool);
    memset(b, 0, sizeof(*b));
}

static int appendStr(VelaDocsBuilder *b, const char *s, uint32_t *outOff) {
    size_t slen = strlen(s);
    if (slen >= (size_t)(256u * 1024u * 1024u)) return -1;
    size_t len = slen + 1u;
    if (b->strBytes > (size_t)(256u * 1024u * 1024u) - len) return -1;
    if (b->strBytes + len > b->strCap) {
        size_t newCap = b->strCap ? b->strCap * 2u : 4096u;
        while (newCap < b->strBytes + len) {
            if (newCap > (size_t)(256u * 1024u * 1024u)) { newCap = b->strBytes + len; break; }
            newCap *= 2u;
        }
        char *nb = realloc(b->strPool, newCap);
        if (!nb) return -1;
        b->strPool = nb;
        b->strCap  = newCap;
    }
    *outOff = (uint32_t)b->strBytes;
    memcpy(b->strPool + b->strBytes, s, len);
    b->strBytes += len;
    return 0;
}

int velaDocsBuilderAddFile(VelaDocsBuilder *b, const char *path, uint32_t *outFileIdx) {
    if (!b || !path || !outFileIdx || b->nFiles >= VELA_DOCS_MAX_FILES) return -1;
    if (b->nFiles == b->fileCap) {
        uint32_t nc = b->fileCap ? b->fileCap * 2u : 64u;
        uint32_t *np = realloc(b->filePathOff, (size_t)nc * sizeof(uint32_t));
        if (!np) return -1;
        b->filePathOff = np;
        b->fileCap = nc;
    }
    uint32_t off = 0;
    if (appendStr(b, path, &off) != 0) return -1;
    *outFileIdx = b->nFiles;
    b->filePathOff[b->nFiles++] = off;
    return 0;
}

int velaDocsBuilderAddChunk(VelaDocsBuilder *b, uint32_t fileIdx,
                            uint32_t startLine, uint32_t endLine, const char *snippet) {
    if (!b || fileIdx >= b->nFiles || !snippet || b->nChunks >= VELA_DOCS_MAX_CHUNKS) return -1;
    if (b->nChunks == b->chunkCap) {
        uint32_t nc = b->chunkCap ? b->chunkCap * 2u : 256u;
        VelaChunkRec *nr = realloc(b->chunks, (size_t)nc * sizeof(VelaChunkRec));
        if (!nr) return -1;
        b->chunks = nr;
        b->chunkCap = nc;
    }
    uint32_t off = 0;
    if (appendStr(b, snippet, &off) != 0) return -1;
    b->chunks[b->nChunks++] = (VelaChunkRec){
        .fileIdx    = fileIdx,
        .startLine  = startLine,
        .endLine    = endLine,
        .snippetOff = off
    };
    return 0;
}

int velaDocsBuilderWrite(const VelaDocsBuilder *b, const char *docsPath,
                         uint8_t outHash[VELA_HASH_BYTES]) {
    if (!b || !docsPath || !outHash || b->nFiles == 0 || b->nChunks == 0 || b->strBytes == 0) {
        return -1;
    }

    VelaDocsHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "VDOC", 4);
    hdr.version      = VELA_DOCS_VERSION;
    hdr.nFiles       = b->nFiles;
    hdr.nChunks      = b->nChunks;
    hdr.strPoolBytes = (uint64_t)b->strBytes;

    uint64_t fBytes64 = (uint64_t)b->nFiles * sizeof(uint32_t);
    uint64_t cBytes64 = (uint64_t)b->nChunks * sizeof(VelaChunkRec);
    uint64_t total64  = (uint64_t)sizeof(hdr) + fBytes64 + cBytes64 + (uint64_t)b->strBytes;
    if (total64 > (512ULL * 1024ULL * 1024ULL)) return -1;
    size_t fBytes = (size_t)fBytes64;
    size_t cBytes = (size_t)cBytes64;
    size_t total  = (size_t)total64;

    uint8_t *flat = malloc(total);
    if (!flat) return -1;
    memcpy(flat, &hdr, sizeof(hdr));
    memcpy(flat + sizeof(hdr), b->filePathOff, fBytes);
    memcpy(flat + sizeof(hdr) + fBytes, b->chunks, cBytes);
    memcpy(flat + sizeof(hdr) + fBytes + cBytes, b->strPool, b->strBytes);

    sha256Hash(flat, total, outHash);

    static uint64_t seqCnt = 0;
    uint64_t seq = __atomic_fetch_add(&seqCnt, 1, __ATOMIC_RELAXED);
    char tmpPath[560];
    if (snprintf(tmpPath, sizeof(tmpPath), "%s.%ld.%llu.tmp",
                 docsPath, (long)getpid(), (unsigned long long)seq) >= (int)sizeof(tmpPath)) {
        free(flat); return -1;
    }

    int fd = open(tmpPath, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (fd < 0) { free(flat); return -1; }
    int rc = 0;
    if (writeAll(fd, flat, total) != 0 || fdatasync(fd) != 0) rc = -1;
    if (close(fd) != 0) rc = -1;
    if (rc == 0 && (rename(tmpPath, docsPath) != 0 || fsyncParentDir(docsPath) != 0)) rc = -1;
    if (rc != 0) unlink(tmpPath);
    free(flat);
    return rc;
}

int velaDocsLoad(const char *docsPath, const uint8_t *expectedDocsHashOpt, VelaDocs *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!docsPath) return -1;

    int fd = open(docsPath, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -1;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)sizeof(VelaDocsHdr) ||
        st.st_size > (off_t)(512ULL * 1024ULL * 1024ULL)) {
        close(fd); return -1;
    }

    size_t total = (size_t)st.st_size;
    uint8_t *raw = malloc(total);
    if (!raw) { close(fd); return -1; }
    if (readAll(fd, raw, total) != 0) { free(raw); close(fd); return -1; }
    close(fd);

    uint8_t hash[VELA_HASH_BYTES];
    sha256Hash(raw, total, hash);
    if (expectedDocsHashOpt && !sha256Equal(hash, expectedDocsHashOpt)) {
        free(raw); return -1;
    }

    VelaDocsHdr hdr;
    memcpy(&hdr, raw, sizeof(hdr));
    uint8_t zeroRes[8] = {0};
    if (memcmp(hdr.magic, "VDOC", 4) != 0 ||
        hdr.version != VELA_DOCS_VERSION ||
        hdr.nFiles == 0 || hdr.nFiles > VELA_DOCS_MAX_FILES ||
        hdr.nChunks == 0 || hdr.nChunks > VELA_DOCS_MAX_CHUNKS ||
        hdr.strPoolBytes == 0 ||
        memcmp(hdr.reserved, zeroRes, sizeof(zeroRes)) != 0) {
        free(raw); return -1;
    }

    uint64_t fBytes = (uint64_t)hdr.nFiles * sizeof(uint32_t);
    uint64_t cBytes = (uint64_t)hdr.nChunks * sizeof(VelaChunkRec);
    uint64_t rem = (uint64_t)total - (uint64_t)sizeof(hdr);
    if (fBytes > rem || cBytes > rem - fBytes || hdr.strPoolBytes != rem - fBytes - cBytes) {
        free(raw); return -1;
    }

    uint32_t *fOff = malloc((size_t)fBytes);
    VelaChunkRec *chunks = malloc((size_t)cBytes);
    char *pool = malloc((size_t)hdr.strPoolBytes);
    if (!fOff || !chunks || !pool) {
        free(fOff); free(chunks); free(pool); free(raw);
        return -1;
    }
    memcpy(fOff, raw + sizeof(hdr), (size_t)fBytes);
    memcpy(chunks, raw + sizeof(hdr) + (size_t)fBytes, (size_t)cBytes);
    memcpy(pool, raw + sizeof(hdr) + (size_t)fBytes + (size_t)cBytes, (size_t)hdr.strPoolBytes);
    free(raw);

    /* Guarantee string pool ends with NUL and every offset is strictly in-bounds. */
    if (pool[hdr.strPoolBytes - 1u] != '\0') {
        free(fOff); free(chunks); free(pool); return -1;
    }
    for (uint32_t i = 0; i < hdr.nFiles; i++) {
        if ((uint64_t)fOff[i] >= hdr.strPoolBytes) {
            free(fOff); free(chunks); free(pool); return -1;
        }
    }
    for (uint32_t i = 0; i < hdr.nChunks; i++) {
        if (chunks[i].fileIdx >= hdr.nFiles || (uint64_t)chunks[i].snippetOff >= hdr.strPoolBytes) {
            free(fOff); free(chunks); free(pool); return -1;
        }
    }

    out->hdr         = hdr;
    out->filePathOff = fOff;
    out->chunks      = chunks;
    out->strPool     = pool;
    memcpy(out->docsHash, hash, VELA_HASH_BYTES);
    return 0;
}

void velaDocsDestroy(VelaDocs *d) {
    if (!d) return;
    free(d->filePathOff);
    free(d->chunks);
    free(d->strPool);
    memset(d, 0, sizeof(*d));
}

int velaDocsGetChunk(const VelaDocs *d, uint64_t chunkId,
                     uint32_t *outFileIdx, const char **outPath,
                     uint32_t *outStartLine, uint32_t *outEndLine,
                     const char **outSnippet) {
    if (!d || !d->chunks || !d->filePathOff || !d->strPool || chunkId >= d->hdr.nChunks) return -1;
    const VelaChunkRec *c = &d->chunks[chunkId];
    if (outFileIdx)   *outFileIdx   = c->fileIdx;
    if (outPath)      *outPath      = d->strPool + d->filePathOff[c->fileIdx];
    if (outStartLine) *outStartLine = c->startLine;
    if (outEndLine)   *outEndLine   = c->endLine;
    if (outSnippet)   *outSnippet   = d->strPool + c->snippetOff;
    return 0;
}
