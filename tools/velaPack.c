#define _GNU_SOURCE
#include "velaDocs.h"
#include "velaEmbed.h"
#include "velaFormat.h"
#include "velaIndex.h"
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void usage(void) {
    fprintf(stderr,
        "usage:\n"
        "  velaPack build  --fmt int4|int8 [--dim 128..768] --vecs N --seed S --out PREFIX\n"
        "  velaPack import --fvecs FILE --fmt int4|int8 [--clusters K] [--iters N] [--max-vecs N] --out PREFIX\n"
        "  velaPack ingest --dir DIR --fmt int4|int8 [--clusters K] [--chunk-lines N] [--overlap N]\n"
        "                  [--dim 768] [--embed-url URL] [--model GGUF] [--llama-server BIN] --out PREFIX\n"
        "  velaPack verify --prefix PREFIX [--anchor HEX64]\n");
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

static int cmdBuild(int argc, char **argv) {
    uint32_t fmt = VELA_FMT_INT4, dim = VELA_VEC_DIM;
    uint64_t nVecs = 0, seed = 42, dimU = 128;
    const char *outPrefix = NULL;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--fmt") == 0 && i + 1 < argc) {
            i++;
            if (strcmp(argv[i], "int4") == 0) fmt = VELA_FMT_INT4;
            else if (strcmp(argv[i], "int8") == 0) fmt = VELA_FMT_INT8;
            else { usage(); return 1; }
        } else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) {
            if (parseU64Strict(argv[++i], &dimU) != 0 || dimU > VELA_MAX_DIM) { usage(); return 1; }
            dim = (uint32_t)dimU;
        } else if (strcmp(argv[i], "--vecs") == 0 && i + 1 < argc) {
            if (parseU64Strict(argv[++i], &nVecs) != 0) { usage(); return 1; }
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            if (parseU64Strict(argv[++i], &seed) != 0) { usage(); return 1; }
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            outPrefix = argv[++i];
        } else { usage(); return 1; }
    }
    if (!outPrefix || nVecs == 0 || !velaDimValid(fmt, dim)) { usage(); return 1; }

    VelaPackStats st;
    if (velaPackGenerateDim(outPrefix, fmt, dim, nVecs, seed, &st) != 0) {
        fprintf(stderr, "[FAIL] velaPackGenerateDim failed\n");
        return 1;
    }
    char ancHex[65];
    velaHashToHex(st.anchorHash, ancHex);
    printf("[PASS] velaPack build: fmt=%s dim=%u vecs=%llu pages=%llu rate=%.1f MiB/s anchor=%s\n",
           (fmt == VELA_FMT_INT4) ? "int4" : "int8", dim,
           (unsigned long long)st.nVecs, (unsigned long long)st.nPages, st.packMiBS, ancHex);
    return 0;
}

static int loadFvecsFile(const char *path, uint64_t maxVecsOpt,
                         uint32_t *outDim, uint64_t *outNVecs, float **outVecs) {
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 8) { close(fd); return -1; }

    uint32_t dim = 0;
    if (readAllFd(fd, &dim, sizeof(dim)) != 0 || dim < 128u || dim > VELA_MAX_DIM || (dim % 8u) != 0) {
        close(fd); return -1;
    }
    size_t recBytes = sizeof(uint32_t) + (size_t)dim * sizeof(float);
    if ((uint64_t)st.st_size % (uint64_t)recBytes != 0) { close(fd); return -1; }

    uint64_t nVecs = (uint64_t)st.st_size / (uint64_t)recBytes;
    if (maxVecsOpt > 0 && maxVecsOpt < nVecs) nVecs = maxVecsOpt;
    if (nVecs == 0 || nVecs > (uint64_t)UINT32_MAX ||
        nVecs > (uint64_t)SIZE_MAX / ((size_t)dim * sizeof(float))) {
        close(fd); return -1;
    }

    float *vecs = malloc((size_t)nVecs * (size_t)dim * sizeof(float));
    if (!vecs) { close(fd); return -1; }

    if (lseek(fd, 0, SEEK_SET) != 0) { free(vecs); close(fd); return -1; }
    for (uint64_t i = 0; i < nVecs; i++) {
        uint32_t d = 0;
        if (readAllFd(fd, &d, sizeof(d)) != 0 || d != dim ||
            readAllFd(fd, vecs + i * (uint64_t)dim, (size_t)dim * sizeof(float)) != 0) {
            free(vecs); close(fd); return -1;
        }
    }
    close(fd);
    *outDim   = dim;
    *outNVecs = nVecs;
    *outVecs  = vecs;
    return 0;
}

static int cmdImport(int argc, char **argv) {
    uint32_t fmt = VELA_FMT_INT4;
    uint64_t maxVecs = 0, clusters = 0, iters = 12;
    const char *fvecsPath = NULL, *outPrefix = NULL;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--fvecs") == 0 && i + 1 < argc) fvecsPath = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) outPrefix = argv[++i];
        else if (strcmp(argv[i], "--max-vecs") == 0 && i + 1 < argc) {
            if (parseU64Strict(argv[++i], &maxVecs) != 0) { usage(); return 1; }
        } else if (strcmp(argv[i], "--clusters") == 0 && i + 1 < argc) {
            if (parseU64Strict(argv[++i], &clusters) != 0 || clusters > VELA_INDEX_MAX_BUCKETS) { usage(); return 1; }
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            if (parseU64Strict(argv[++i], &iters) != 0 || iters == 0 || iters > 32) { usage(); return 1; }
        } else if (strcmp(argv[i], "--fmt") == 0 && i + 1 < argc) {
            i++;
            if (strcmp(argv[i], "int4") == 0) fmt = VELA_FMT_INT4;
            else if (strcmp(argv[i], "int8") == 0) fmt = VELA_FMT_INT8;
            else { usage(); return 1; }
        } else { usage(); return 1; }
    }
    if (!fvecsPath || !outPrefix) { usage(); return 1; }

    VelaPackStats st = {0};
    if (clusters == 0) {
        if (velaPackFromFvecs(fvecsPath, outPrefix, fmt, maxVecs, &st) != 0) {
            fprintf(stderr, "[FAIL] velaPackFromFvecs failed on %s\n", fvecsPath);
            return 1;
        }
    } else {
        uint32_t dim = 0;
        uint64_t nVecs = 0;
        float *vecs = NULL;
        if (loadFvecsFile(fvecsPath, maxVecs, &dim, &nVecs, &vecs) != 0) {
            fprintf(stderr, "[FAIL] Failed reading .fvecs %s\n", fvecsPath);
            return 1;
        }
        int rc = velaIndexPackClusteredF32(outPrefix, fmt, dim, vecs, nVecs, 0.0f,
                                           (uint32_t)clusters, (uint32_t)iters,
                                           NULL, NULL, &st);
        free(vecs);
        if (rc != 0) {
            fprintf(stderr, "[FAIL] velaIndexPackClusteredF32 failed on %s\n", fvecsPath);
            return 1;
        }
    }
    char ancHex[65];
    velaHashToHex(st.anchorHash, ancHex);
    printf("[PASS] velaPack import: fmt=%s dim=%u vecs=%llu pages=%llu clusters=%llu scale=%.6f rate=%.1f MiB/s anchor=%s\n",
           (fmt == VELA_FMT_INT4) ? "int4" : "int8", st.dim,
           (unsigned long long)st.nVecs, (unsigned long long)st.nPages,
           (unsigned long long)clusters, st.scale, st.packMiBS, ancHex);
    return 0;
}

/* ---------- File scanner + line chunker for velaPack ingest ---------- */
typedef struct {
    char **paths;
    size_t count;
    size_t cap;
} FileList;

static int cmpStrPtr(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

static bool skipDirName(const char *name) {
    if (name[0] == '.') return true;
    return (strcmp(name, "build") == 0 || strcmp(name, "node_modules") == 0 ||
            strcmp(name, "target") == 0 || strcmp(name, "__pycache__") == 0 ||
            strcmp(name, "results") == 0);
}

static bool hasAllowedTextExt(const char *name) {
    if (strcmp(name, "CMakeLists.txt") == 0 || strcmp(name, "Makefile") == 0 ||
        strcmp(name, "LICENSE") == 0 || strcmp(name, "README") == 0) return true;
    const char *dot = strrchr(name, '.');
    if (!dot) return false;
    static const char *exts[] = {
        ".c", ".h", ".cc", ".cpp", ".hpp", ".comp", ".glsl",
        ".md", ".txt", ".rst", ".py", ".sh", ".json", ".yaml", ".yml",
        ".toml", ".cmake", ".rs", ".go", ".js", ".ts", ".s", ".S", ".asm"
    };
    for (size_t i = 0; i < sizeof(exts) / sizeof(exts[0]); i++) {
        if (strcasecmp(dot, exts[i]) == 0) return true;
    }
    return false;
}

static int scanDirFd(int dirFd, const char *relSub, FileList *fl) {
    int dupFd = dup(dirFd);
    if (dupFd < 0) return -1;
    DIR *dp = fdopendir(dupFd);
    if (!dp) { close(dupFd); return -1; }

    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        if (de->d_name[0] == '.') continue; /* skip hidden dirs & dotfiles (e.g. .git, .env) */

        char childRel[1024];
        if (relSub[0]) {
            if (snprintf(childRel, sizeof(childRel), "%s/%s", relSub, de->d_name) >= (int)sizeof(childRel)) continue;
        } else {
            if (snprintf(childRel, sizeof(childRel), "%s", de->d_name) >= (int)sizeof(childRel)) continue;
        }

        struct stat st;
        if (fstatat(dirFd, de->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0) continue;
        if (S_ISLNK(st.st_mode)) continue;
        if (S_ISDIR(st.st_mode)) {
            if (skipDirName(de->d_name)) continue;
            int subFd = openat(dirFd, de->d_name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
            if (subFd < 0) continue;
            int subRc = scanDirFd(subFd, childRel, fl);
            close(subFd);
            if (subRc != 0) { closedir(dp); return -1; }
        } else if (S_ISREG(st.st_mode)) {
            if (st.st_size == 0 || st.st_size > (off_t)(4 * 1024 * 1024)) continue;
            if (!hasAllowedTextExt(de->d_name)) continue;
            if (fl->count == fl->cap) {
                size_t nc = fl->cap ? fl->cap * 2u : 64u;
                char **np = realloc(fl->paths, nc * sizeof(char *));
                if (!np) { closedir(dp); return -1; }
                fl->paths = np;
                fl->cap = nc;
            }
            fl->paths[fl->count] = strdup(childRel);
            if (!fl->paths[fl->count]) { closedir(dp); return -1; }
            fl->count++;
        }
    }
    closedir(dp);
    return 0;
}

static int openRelNoFollow(int rootFd, const char *relPath) {
    char copy[1024];
    if (strlen(relPath) >= sizeof(copy)) return -1;
    strcpy(copy, relPath);
    int curFd = dup(rootFd);
    if (curFd < 0) return -1;
    char *p = copy;
    for (;;) {
        char *sl = strchr(p, '/');
        if (!sl) {
            int f = openat(curFd, p, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
            close(curFd);
            return f;
        }
        *sl = '\0';
        int nextFd = openat(curFd, p, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        close(curFd);
        if (nextFd < 0) return -1;
        curFd = nextFd;
        p = sl + 1;
    }
}

static void makeSnippet(const char *txt, size_t txtLen, char out[144]) {
    size_t o = 0;
    bool prevSp = true;
    for (size_t i = 0; i < txtLen && o < 138; i++) {
        unsigned char c = (unsigned char)txt[i];
        if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
            if (!prevSp) { out[o++] = ' '; prevSp = true; }
        } else if (c >= 0x20u && c < 0x7Fu) {
            out[o++] = (char)c;
            prevSp = false;
        }
    }
    while (o > 0 && out[o - 1] == ' ') o--;
    out[o] = '\0';
}

typedef struct {
    char **texts;
    size_t count;
    size_t cap;
} ChunkTexts;

static int pushChunkText(ChunkTexts *ct, char *owned) {
    if (ct->count == ct->cap) {
        size_t nc = ct->cap ? ct->cap * 2u : 256u;
        char **nt = realloc(ct->texts, nc * sizeof(char *));
        if (!nt) return -1;
        ct->texts = nt;
        ct->cap = nc;
    }
    ct->texts[ct->count++] = owned;
    return 0;
}

static int chunkFile(int rootFd, const char *relPath, uint32_t chunkLines, uint32_t overlap,
                     VelaDocsBuilder *db, ChunkTexts *ct) {
    int fd = openRelNoFollow(rootFd, relPath);
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 || st.st_size > 4 * 1024 * 1024) {
        close(fd); return 0;
    }
    size_t sz = (size_t)st.st_size;
    char *buf = malloc(sz + 1u);
    if (!buf) { close(fd); return -1; }
    if (readAllFd(fd, buf, sz) != 0) { free(buf); close(fd); return 0; }
    close(fd);
    buf[sz] = '\0';

    /* Reject binary files containing NUL bytes. */
    if (memchr(buf, '\0', sz) != NULL) { free(buf); return 0; }

    /* Collect line offsets. */
    size_t lineCap = 128, nLines = 0;
    size_t *lineOff = malloc(lineCap * sizeof(size_t));
    if (!lineOff) { free(buf); return -1; }
    lineOff[nLines++] = 0;
    for (size_t i = 0; i < sz; i++) {
        if (buf[i] == '\n' && i + 1 < sz) {
            if (nLines == lineCap) {
                lineCap *= 2u;
                size_t *nl = realloc(lineOff, lineCap * sizeof(size_t));
                if (!nl) { free(lineOff); free(buf); return -1; }
                lineOff = nl;
            }
            lineOff[nLines++] = i + 1;
        }
    }

    uint32_t fileIdx = UINT32_MAX;
    uint32_t step = (chunkLines > overlap) ? (chunkLines - overlap) : 1u;

    for (size_t l0 = 0; l0 < nLines; l0 += step) {
        size_t l1 = l0 + chunkLines;
        if (l1 > nLines) l1 = nLines;
        size_t b0 = lineOff[l0];
        size_t b1 = (l1 < nLines) ? lineOff[l1] : sz;
        size_t rawLen = b1 - b0;
        if (rawLen > 1024u) {
            rawLen = 1024u;
            /* Never split a multi-byte UTF-8 continuation sequence at the cut boundary. */
            while (rawLen > 0 && ((unsigned char)buf[b0 + rawLen] & 0xC0u) == 0x80u) rawLen--;
        }

        /* Skip whitespace-only chunks. */
        bool hasNonWs = false;
        for (size_t i = 0; i < rawLen; i++) {
            if (!isspace((unsigned char)buf[b0 + i])) { hasNonWs = true; break; }
        }
        if (!hasNonWs) {
            if (l1 == nLines) break;
            continue;
        }

        if (fileIdx == UINT32_MAX) {
            if (velaDocsBuilderAddFile(db, relPath, &fileIdx) != 0) {
                free(lineOff); free(buf); return -1;
            }
        }

        char snip[144];
        makeSnippet(buf + b0, rawLen, snip);
        if (velaDocsBuilderAddChunk(db, fileIdx, (uint32_t)(l0 + 1u), (uint32_t)l1, snip) != 0) {
            free(lineOff); free(buf); return -1;
        }

        /* Prefix with nomic-embed asymmetric document retrieval prompt + relative file path. */
        size_t hdrLen = strlen("search_document: ") + strlen(relPath) + 2u;
        char *embTxt = malloc(hdrLen + rawLen + 1u);
        if (!embTxt) { free(lineOff); free(buf); return -1; }
        memcpy(embTxt, "search_document: ", 17);
        size_t p = 17;
        memcpy(embTxt + p, relPath, strlen(relPath)); p += strlen(relPath);
        embTxt[p++] = '\n';
        memcpy(embTxt + p, buf + b0, rawLen); p += rawLen;
        embTxt[p] = '\0';
        if (pushChunkText(ct, embTxt) != 0) { free(embTxt); free(lineOff); free(buf); return -1; }

        if (l1 == nLines) break;
    }

    free(lineOff);
    free(buf);
    return 0;
}

static int cmdIngest(int argc, char **argv) {
    const char *dirPath = NULL, *outPrefix = NULL;
    const char *embedUrl = NULL, *modelPath = NULL, *serverBin = NULL;
    uint32_t fmt = VELA_FMT_INT4, dim = 768;
    uint64_t clusters = 0, chunkLines = 24, overlap = 6, dimU = 768;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) dirPath = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) outPrefix = argv[++i];
        else if (strcmp(argv[i], "--embed-url") == 0 && i + 1 < argc) embedUrl = argv[++i];
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) modelPath = argv[++i];
        else if (strcmp(argv[i], "--llama-server") == 0 && i + 1 < argc) serverBin = argv[++i];
        else if (strcmp(argv[i], "--fmt") == 0 && i + 1 < argc) {
            i++;
            if (strcmp(argv[i], "int4") == 0) fmt = VELA_FMT_INT4;
            else if (strcmp(argv[i], "int8") == 0) fmt = VELA_FMT_INT8;
            else { usage(); return 1; }
        } else if (strcmp(argv[i], "--clusters") == 0 && i + 1 < argc) {
            if (parseU64Strict(argv[++i], &clusters) != 0 || clusters > VELA_INDEX_MAX_BUCKETS) { usage(); return 1; }
        } else if (strcmp(argv[i], "--chunk-lines") == 0 && i + 1 < argc) {
            if (parseU64Strict(argv[++i], &chunkLines) != 0 || chunkLines < 4 || chunkLines > 200) { usage(); return 1; }
        } else if (strcmp(argv[i], "--overlap") == 0 && i + 1 < argc) {
            if (parseU64Strict(argv[++i], &overlap) != 0) { usage(); return 1; }
        } else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) {
            if (parseU64Strict(argv[++i], &dimU) != 0 || dimU > VELA_MAX_DIM) { usage(); return 1; }
            dim = (uint32_t)dimU;
        } else { usage(); return 1; }
    }
    if (!dirPath || !outPrefix || !velaDimValid(fmt, dim) || overlap >= chunkLines) { usage(); return 1; }

    int rootFd = open(dirPath, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (rootFd < 0) {
        fprintf(stderr, "[FAIL] Cannot open directory %s\n", dirPath);
        return 1;
    }
    FileList fl = {0};
    if (scanDirFd(rootFd, "", &fl) != 0 || fl.count == 0) {
        fprintf(stderr, "[FAIL] No indexable text files found in %s\n", dirPath);
        close(rootFd);
        for (size_t i = 0; i < fl.count; i++) free(fl.paths[i]);
        free(fl.paths);
        return 1;
    }
    qsort(fl.paths, fl.count, sizeof(char *), cmpStrPtr);

    VelaDocsBuilder db;
    velaDocsBuilderInit(&db);
    ChunkTexts ct = {0};
    for (size_t i = 0; i < fl.count; i++) {
        if (chunkFile(rootFd, fl.paths[i], (uint32_t)chunkLines, (uint32_t)overlap, &db, &ct) != 0) {
            close(rootFd);
            fprintf(stderr, "[FAIL] Error chunking %s\n", fl.paths[i]);
            for (size_t j = 0; j < fl.count; j++) free(fl.paths[j]);
            free(fl.paths);
            for (size_t j = 0; j < ct.count; j++) free(ct.texts[j]);
            free(ct.texts);
            velaDocsBuilderDestroy(&db);
            return 1;
        }
    }
    close(rootFd);
    for (size_t i = 0; i < fl.count; i++) free(fl.paths[i]);
    free(fl.paths);

    if (ct.count == 0 || ct.count != db.nChunks) {
        fprintf(stderr, "[FAIL] No non-empty text chunks extracted from %s\n", dirPath);
        for (size_t j = 0; j < ct.count; j++) free(ct.texts[j]);
        free(ct.texts);
        velaDocsBuilderDestroy(&db);
        return 1;
    }

    VelaEmbedClient emb = {0};
    if (velaEmbedOpen(embedUrl, modelPath, serverBin, &emb) != 0) {
        fprintf(stderr, "[FAIL] Could not open local embedding server\n");
        for (size_t j = 0; j < ct.count; j++) free(ct.texts[j]);
        free(ct.texts);
        velaDocsBuilderDestroy(&db);
        return 1;
    }

    float *vecs = malloc(ct.count * (size_t)dim * sizeof(float));
    if (!vecs) {
        velaEmbedClose(&emb);
        for (size_t j = 0; j < ct.count; j++) free(ct.texts[j]);
        free(ct.texts);
        velaDocsBuilderDestroy(&db);
        return 1;
    }

    int embErr = 0;
    const size_t batchSz = 4;
    for (size_t base = 0; base < ct.count; base += batchSz) {
        uint32_t cnt = (ct.count - base > batchSz) ? (uint32_t)batchSz : (uint32_t)(ct.count - base);
        if (velaEmbedBatch(&emb, (const char *const *)(ct.texts + base), cnt, dim,
                           vecs + base * (size_t)dim) != 0) {
            fprintf(stderr, "[FAIL] Embedding failed at chunk %zu..%zu\n", base, base + cnt - 1);
            embErr = 1;
            break;
        }
    }
    velaEmbedClose(&emb);
    for (size_t j = 0; j < ct.count; j++) free(ct.texts[j]);
    free(ct.texts);

    if (embErr) {
        free(vecs);
        velaDocsBuilderDestroy(&db);
        return 1;
    }

    char docsPath[512];
    if (snprintf(docsPath, sizeof(docsPath), "%s.vdocs", outPrefix) >= (int)sizeof(docsPath)) {
        free(vecs); velaDocsBuilderDestroy(&db); return 1;
    }
    uint8_t docsHash[VELA_HASH_BYTES];
    if (velaDocsBuilderWrite(&db, docsPath, docsHash) != 0) {
        fprintf(stderr, "[FAIL] Failed writing %s\n", docsPath);
        free(vecs); velaDocsBuilderDestroy(&db); return 1;
    }

    uint32_t nFiles = db.nFiles;
    uint32_t nChunks = db.nChunks;
    velaDocsBuilderDestroy(&db);

    uint32_t kClusters = (uint32_t)clusters;
    if (kClusters == 0) {
        double sq = sqrt((double)nChunks);
        kClusters = (uint32_t)(sq + 0.5);
        if (kClusters < 4u) kClusters = 4u;
        if (kClusters > 256u) kClusters = 256u;
        if (kClusters > nChunks) kClusters = nChunks;
    }

    VelaPackStats st = {0};
    int prc = velaIndexPackClusteredF32(outPrefix, fmt, dim, vecs, (uint64_t)nChunks, 0.0f,
                                        kClusters, 12, docsHash, NULL, &st);
    free(vecs);
    if (prc != 0) {
        fprintf(stderr, "[FAIL] Cluster-packed index build failed\n");
        return 1;
    }

    char ancHex[65];
    velaHashToHex(st.anchorHash, ancHex);
    printf("[PASS] velaPack ingest: files=%u chunks=%u dim=%u pages=%llu clusters=%u fmt=%s scale=%.6f anchor=%s\n",
           nFiles, nChunks, st.dim, (unsigned long long)st.nPages, kClusters,
           (fmt == VELA_FMT_INT4) ? "int4" : "int8", st.scale, ancHex);
    return 0;
}

static int cmdVerify(int argc, char **argv) {
    const char *prefix = NULL;
    const char *ancHex = NULL;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--prefix") == 0 && i + 1 < argc) prefix = argv[++i];
        else if ((strcmp(argv[i], "--anchor") == 0 || strcmp(argv[i], "--root") == 0) && i + 1 < argc) ancHex = argv[++i];
        else { usage(); return 1; }
    }
    if (!prefix) { usage(); return 1; }

    uint8_t pinned[VELA_HASH_BYTES];
    const uint8_t *pinPtr = NULL;
    if (ancHex) {
        if (velaHexToHash(ancHex, pinned) != 0) { fprintf(stderr, "[FAIL] Invalid --anchor hex\n"); return 1; }
        pinPtr = pinned;
    }

    char shardPath[512], metaPath[512], idxPath[512], docsPath[512];
    if (snprintf(shardPath, sizeof(shardPath), "%s.vshard", prefix) >= (int)sizeof(shardPath) ||
        snprintf(metaPath,  sizeof(metaPath),  "%s.vmeta",  prefix) >= (int)sizeof(metaPath) ||
        snprintf(idxPath,   sizeof(idxPath),   "%s.vidx",   prefix) >= (int)sizeof(idxPath) ||
        snprintf(docsPath,  sizeof(docsPath),  "%s.vdocs",  prefix) >= (int)sizeof(docsPath)) return 1;

    VelaMeta meta;
    if (velaMetaLoad(metaPath, pinPtr, &meta) != 0) {
        fprintf(stderr, "[FAIL] velaMetaLoad failed on %s\n", metaPath);
        return 1;
    }
    int fd = open(shardPath, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0 || velaShardCheckFdSize(fd, &meta) != 0) {
        fprintf(stderr, "[FAIL] shard open/size check failed on %s\n", shardPath);
        if (fd >= 0) close(fd);
        velaMetaDestroy(&meta);
        return 1;
    }

    uint8_t page[VELA_PAGE_BYTES];
    int bad = 0;
    for (uint64_t p = 0; p < meta.hdr.nPages; p++) {
        if (readAllFd(fd, page, VELA_PAGE_BYTES) != 0) { bad = 1; break; }
        uint8_t leaf[VELA_HASH_BYTES];
        merkleLeafHash(p, page, leaf);
        MerkleProof proof;
        if (merkleExtractProof(&meta.tree, p, &proof) != 0 ||
            !merkleVerifyProof(leaf, p, meta.hdr.nPages, &proof, meta.hdr.rootHash)) {
            fprintf(stderr, "[FAIL] Merkle mismatch at page %llu\n", (unsigned long long)p);
            bad = 1;
            break;
        }
    }
    close(fd);

    uint8_t zeroH[VELA_HASH_BYTES] = {0};
    bool hasIdx = !sha256Equal(meta.hdr.idxHash, zeroH);
    bool hasDocs = !sha256Equal(meta.hdr.docsHash, zeroH);
    if (!bad && hasIdx) {
        VelaIndex idx = {0};
        if (velaIndexLoad(idxPath, &meta, &idx) != 0) {
            fprintf(stderr, "[FAIL] .vidx authentication failed on %s\n", idxPath);
            bad = 1;
        }
        velaIndexDestroy(&idx);
    }
    if (!bad && hasDocs) {
        VelaDocs docs = {0};
        if (velaDocsLoad(docsPath, meta.hdr.docsHash, &docs) != 0 ||
            (uint64_t)docs.hdr.nChunks != meta.hdr.nVecs) {
            fprintf(stderr, "[FAIL] .vdocs authentication failed on %s\n", docsPath);
            bad = 1;
        }
        velaDocsDestroy(&docs);
    }

    char hex[65];
    velaHashToHex(meta.hdr.anchorHash, hex);
    if (!bad) {
        printf("[PASS] velaPack verify: dim=%u %llu/%llu pages verified (idx=%s docs=%s pinned=%s anchor=%s)\n",
               meta.hdr.dim, (unsigned long long)meta.hdr.nPages, (unsigned long long)meta.hdr.nPages,
               hasIdx ? "OK" : "NONE", hasDocs ? "OK" : "NONE",
               pinPtr ? "YES" : "NO", hex);
    }
    velaMetaDestroy(&meta);
    return bad ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { usage(); return 1; }
    if (strcmp(argv[1], "build")  == 0) return cmdBuild(argc, argv);
    if (strcmp(argv[1], "import") == 0) return cmdImport(argc, argv);
    if (strcmp(argv[1], "ingest") == 0) return cmdIngest(argc, argv);
    if (strcmp(argv[1], "verify") == 0) return cmdVerify(argc, argv);
    usage();
    return 1;
}
