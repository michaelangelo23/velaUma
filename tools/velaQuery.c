#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "gateStats.h"
#include "velaDocs.h"
#include "velaEmbed.h"
#include "velaFormat.h"
#include "velaIndex.h"
#include "velaPipe.h"
#include "velaRing.h"
#include "velaTopK.h"
#include "velaVk.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifndef VELA_SHADER_DIR
#define VELA_SHADER_DIR "shaders"
#endif

enum {
    proofPathCap = 512,
    previewCap   = 4096,
    replLineCap  = 65536,
    replReadCap  = 4096,
    displayCap   = 4096,
    dirFlags     = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
    fileFlags    = O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC
};

static volatile sig_atomic_t gCancel = 0;
static volatile sig_atomic_t gSigIntCnt = 0;
static volatile sig_atomic_t gSigTerm = 0;
static sigset_t gStopSet;

typedef struct {
    const char *prefix;
    const char *anchor;
    const char *rootDir;
    const char *text;
    const char *fvec;
    const char *proof;
    const char *url;
    const char *model;
    const char *server;
    uint64_t    qIdx;
    uint32_t    top;
    uint32_t    nProbe;
    bool        chunks;
    bool        full;
    bool        interactive;
    bool        verbose;
    bool        hasQIdx;
} Options;

typedef struct {
    int32_t     score;
    uint64_t    origId;
    uint64_t    packedId;
    uint32_t    fileIdx;
    uint32_t    startLine;
    uint32_t    endLine;
    const char *path;
    const char *snippet;
} DisplayHit;

typedef struct {
    VelaTopK   tk;
    uint8_t    query[VELA_MAX_DIM];
    uint32_t   nProbe;
    uint32_t   nPages;
    uint32_t   nHits;
    DisplayHit hits[VELA_MAX_TOPK];
    double     ivfMs;
    double     rerankMs;
} QueryResult;

typedef struct {
    Options         opt;
    VelaMeta        meta;
    VelaIndex       idx;
    VelaDocs        docs;
    VelaEmbedClient emb;
    VkCtx           ctx;
    VelaRing        ring;
    VelaVkEngine    vk;
    int             shardFd;
    int             rootFd;
    char            realRoot[PATH_MAX];
    bool            hasIdx;
    bool            hasDocs;
    uint64_t       *pages;
    uint32_t        pageCap;
    QueryResult     last;
    uint64_t        queries;
    uint64_t        verifiedPages;
} QuerySession;

typedef struct {
    unsigned char data[replReadCap];
    size_t        pos;
    size_t        len;
    bool          discard;
    bool          tty;
} ReplInput;

typedef struct {
    char dir[proofPathCap];
    char path[proofPathCap];
    int  parentFd;
    bool created;
} PrivateProof;

static void onSigInt(int sig) {
    (void)sig;
    if (gSigIntCnt < 2) gSigIntCnt++;
    gCancel = 1;
}

static void onSigTerm(int sig) {
    (void)sig;
    gSigTerm = 1;
    gCancel = 1;
}

static int installStopSignals(void) {
    if (sigemptyset(&gStopSet) != 0 ||
        sigaddset(&gStopSet, SIGINT) != 0 ||
        sigaddset(&gStopSet, SIGTERM) != 0)
        return -1;

    struct sigaction sa = {0};
    sa.sa_mask = gStopSet;
    sa.sa_flags = 0;

    sa.sa_handler = onSigInt;
    if (sigaction(SIGINT, &sa, NULL) != 0) return -1;

    sa.sa_handler = onSigTerm;
    if (sigaction(SIGTERM, &sa, NULL) != 0) return -1;

    sa.sa_handler = SIG_IGN;
    if (sigaction(SIGPIPE, &sa, NULL) != 0) return -1;

    return pthread_sigmask(SIG_UNBLOCK, &gStopSet, NULL) == 0 ? 0 : -1;
}

static void usage(void) {
    fprintf(stderr,
        "usage: velaQuery --index PREFIX [--anchor HEX64] [--root-dir DIR]\n"
        "         [--text \"query\" | --fvec-file FILE.fvecs [--qidx N] | --interactive]\n"
        "         [--embed-url URL] [--model GGUF] [--llama-server BIN]\n"
        "         [--top K] [--nprobe P] [--chunks] [--full-scan] [--verbose] [--proof OUT.vprf]\n"
        "  (omitting --text and --fvec-file enters conversational prompt mode)\n");
}

static int parseU64Strict(const char *s, uint64_t *out) {
    if (!s || *s < '0' || *s > '9') return -1;

    uint64_t v = 0;
    while (*s) {
        if (*s < '0' || *s > '9') return -1;
        uint64_t d = (uint64_t)(*s++ - '0');
        if (v > (UINT64_MAX - d) / 10u) return -1;
        v = v * 10u + d;
    }

    *out = v;
    return 0;
}

static bool cleanPath(const char *s, size_t cap) {
    if (!s || !*s || strnlen(s, cap) >= cap) return false;

    const unsigned char *p = (const unsigned char *)s;
    for (; *p; p++) {
        if (*p < 0x20u || *p == 0x7fu) return false;
    }
    return true;
}

static bool validProofPath(const char *path) {
    if (!cleanPath(path, proofPathCap)) return false;

    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;

    if (!*base || strcmp(base, ".") == 0 || strcmp(base, "..") == 0)
        return false;

    /* velaProofWriteEx appends .PID.SEQUENCE.tmp before rename. */
    return strlen(base) + 36u <= NAME_MAX;
}

static int parseOptions(int argc, char **argv, Options *o) {
    *o = (Options){
        .top = 5,
        .nProbe = 8
    };

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];

        if (strcmp(arg, "--chunks") == 0) {
            o->chunks = true;
        } else if (strcmp(arg, "--full-scan") == 0) {
            o->full = true;
        } else if (strcmp(arg, "--interactive") == 0 ||
                   strcmp(arg, "-i") == 0) {
            o->interactive = true;
        } else if (strcmp(arg, "--verbose") == 0 ||
                   strcmp(arg, "-v") == 0) {
            o->verbose = true;
        } else {
            if (i + 1 >= argc) return -1;
            const char *value = argv[++i];
            uint64_t n;

            if (strcmp(arg, "--index") == 0) {
                if (o->prefix) return -1;
                o->prefix = value;
            } else if (strcmp(arg, "--anchor") == 0 ||
                       strcmp(arg, "--root") == 0) {
                if (o->anchor) return -1;
                o->anchor = value;
            } else if (strcmp(arg, "--root-dir") == 0) {
                if (o->rootDir || !cleanPath(value, PATH_MAX)) return -1;
                o->rootDir = value;
            } else if (strcmp(arg, "--text") == 0) {
                if (o->text || !*value) return -1;
                o->text = value;
            } else if (strcmp(arg, "--fvec-file") == 0) {
                if (o->fvec || !*value) return -1;
                o->fvec = value;
            } else if (strcmp(arg, "--qidx") == 0) {
                if (o->hasQIdx || parseU64Strict(value, &o->qIdx) != 0)
                    return -1;
                o->hasQIdx = true;
            } else if (strcmp(arg, "--top") == 0) {
                if (parseU64Strict(value, &n) != 0 ||
                    n == 0 || n > VELA_MAX_TOPK)
                    return -1;
                o->top = (uint32_t)n;
            } else if (strcmp(arg, "--nprobe") == 0) {
                if (parseU64Strict(value, &n) != 0 ||
                    n == 0 || n > VELA_INDEX_MAX_BUCKETS)
                    return -1;
                o->nProbe = (uint32_t)n;
            } else if (strcmp(arg, "--proof") == 0) {
                if (o->proof || !validProofPath(value)) return -1;
                o->proof = value;
            } else if (strcmp(arg, "--embed-url") == 0) {
                if (o->url || !*value) return -1;
                o->url = value;
            } else if (strcmp(arg, "--model") == 0) {
                if (o->model || !*value) return -1;
                o->model = value;
            } else if (strcmp(arg, "--llama-server") == 0) {
                if (o->server || !*value) return -1;
                o->server = value;
            } else {
                return -1;
            }
        }
    }

    if (!cleanPath(o->prefix, PATH_MAX) ||
        (o->text && o->fvec) ||
        (o->interactive && (o->text || o->fvec)) ||
        (o->hasQIdx && !o->fvec))
        return -1;

    if (!o->text && !o->fvec) o->interactive = true;
    if (o->interactive && o->proof) return -1;

    return 0;
}

static void printSanitized(const char *s) {
    if (!s) return;

    size_t n = 0;
    const unsigned char *p = (const unsigned char *)s;

    while (*p && n < displayCap) {
        putchar(*p >= 0x20u && *p <= 0x7eu ? (int)*p : ' ');
        p++;
        n++;
    }

    if (*p) fputs(" [truncated]", stdout);
}

static int makePath(char *out, size_t cap, const char *prefix,
                    const char *suffix) {
    int n = snprintf(out, cap, "%s%s", prefix, suffix);
    return n > 0 && (size_t)n < cap ? 0 : -1;
}

static int preadExact(int fd, void *buf, size_t len, off_t off) {
    unsigned char *p = buf;

    while (len != 0) {
        if (gCancel) return -2;

        ssize_t n = pread(fd, p, len, off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;

        p += (size_t)n;
        off += (off_t)n;
        len -= (size_t)n;
    }

    return 0;
}

static int readQueryFromFvecs(const char *path, uint64_t qIdx,
                              uint32_t dim, float *out) {
    if (!path || !out || !dim || dim > VELA_MAX_DIM) return -1;
    if (gCancel) return -2;

    int fd = open(path, fileFlags);
    if (fd < 0) return gCancel ? -2 : -1;

    int rc = -1;
    struct stat st;
    uint64_t recBytes = sizeof(uint32_t) + (uint64_t)dim * sizeof(float);

    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size <= 0 || (uint64_t)st.st_size % recBytes != 0)
        goto done;

    if (qIdx >= (uint64_t)st.st_size / recBytes) goto done;

    off_t off = (off_t)(qIdx * recBytes);
    uint32_t actualDim = 0;

    rc = preadExact(fd, &actualDim, sizeof(actualDim), off);
    if (rc != 0) goto done;
    if (actualDim != dim) {
        rc = -1;
        goto done;
    }

    rc = preadExact(fd, out, (size_t)dim * sizeof(float),
                    off + (off_t)sizeof(actualDim));
    if (rc != 0) goto done;

    for (uint32_t i = 0; i < dim; i++) {
        if (!isfinite(out[i])) {
            rc = -1;
            goto done;
        }
    }

done:
    close(fd);
    return gCancel ? -2 : rc;
}

/* The walk consumes its starting descriptor on every path. */
static int walkPath(int fd, const char *relative, bool directory) {
    if (fd < 0) return -1;

    int result = -1;

    if (!relative || !*relative || *relative == '/') goto done;

    const char *p = relative;

    for (;;) {
        if (gCancel) goto done;

        const char *slash = strchr(p, '/');
        size_t n = slash ? (size_t)(slash - p) : strlen(p);

        if (n == 0 || n > NAME_MAX ||
            (n == 1 && p[0] == '.') ||
            (n == 2 && p[0] == '.' && p[1] == '.'))
            goto done;

        char component[NAME_MAX + 1];
        for (size_t i = 0; i < n; i++) {
            unsigned char c = (unsigned char)p[i];
            if (c < 0x20u || c == 0x7fu) goto done;
            component[i] = (char)c;
        }
        component[n] = '\0';

        int flags = slash || directory ? dirFlags : fileFlags;
        int next = openat(fd, component, flags);
        if (next < 0) goto done;

        close(fd);
        fd = next;

        if (!slash) {
            result = fd;
            fd = -1;
            break;
        }

        p = slash + 1;
        if (!*p) goto done;
    }

done:
    if (fd >= 0) close(fd);
    return result;
}

static int initRoot(QuerySession *qs) {
    if (!qs->opt.rootDir) return 0;

    if (!realpath(qs->opt.rootDir, qs->realRoot) ||
        !cleanPath(qs->realRoot, sizeof(qs->realRoot)) ||
        qs->realRoot[0] != '/')
        return -1;

    int fd = open(qs->realRoot, dirFlags);
    if (fd < 0) return -1;

    /* Recheck canonical ancestors without following a raced symlink. */
    int checkFd = open("/", dirFlags);
    if (checkFd >= 0 && qs->realRoot[1])
        checkFd = walkPath(checkFd, qs->realRoot + 1, true);

    struct stat a, b;
    if (checkFd < 0 || fstat(fd, &a) != 0 ||
        fstat(checkFd, &b) != 0 ||
        a.st_dev != b.st_dev || a.st_ino != b.st_ino) {
        if (checkFd >= 0) close(checkFd);
        close(fd);
        return -1;
    }

    close(checkFd);
    qs->rootFd = fd;
    return 0;
}

/* Require the path to occupy a complete string-pool record.
   The v2 builder stores file paths and snippets consecutively. */
static bool validHitPath(const QuerySession *qs, const DisplayHit *h) {
    const VelaDocs *docs = &qs->docs;

    if (!docs->strPool || !docs->filePathOff || !docs->chunks ||
        h->fileIdx >= docs->hdr.nFiles)
        return false;

    uint64_t off = docs->filePathOff[h->fileIdx];
    uint64_t poolBytes = docs->hdr.strPoolBytes;

    if (off >= poolBytes || h->path != docs->strPool + off)
        return false;
    if (off != 0 && docs->strPool[off - 1u] != '\0')
        return false;

    size_t available = (size_t)(poolBytes - off);
    size_t limit = available < PATH_MAX ? available : PATH_MAX;
    const char *nul = memchr(h->path, '\0', limit);

    if (!nul || nul == h->path || !cleanPath(h->path, PATH_MAX))
        return false;

    uint64_t next = off + (uint64_t)(nul - h->path) + 1u;
    bool boundary = next == poolBytes;

    for (uint32_t i = 0; i < docs->hdr.nFiles; i++) {
        if ((i & 4095u) == 0 && gCancel) return false;
        uint64_t at = docs->filePathOff[i];
        if (at > off && at < next) return false;
        if (at == next) boundary = true;
    }

    for (uint32_t i = 0; i < docs->hdr.nChunks; i++) {
        if ((i & 4095u) == 0 && gCancel) return false;
        uint64_t at = docs->chunks[i].snippetOff;
        if (at > off && at < next) return false;
        if (at == next) boundary = true;
    }

    return boundary;
}

static int openHitFile(const QuerySession *qs, const DisplayHit *h) {
    if (!validHitPath(qs, h)) return -1;

    const char *path = h->path;
    const char *rel = path;
    int base;

    if (qs->opt.rootDir) {
        if (qs->rootFd < 0) return -1;

        if (*path == '/') {
            size_t n = strlen(qs->realRoot);

            if (n == 1u && qs->realRoot[0] == '/') {
                rel = path + 1;
            } else {
                if (strncmp(path, qs->realRoot, n) != 0 ||
                    path[n] != '/')
                    return -1;
                rel = path + n + 1u;
            }
        }

        base = fcntl(qs->rootFd, F_DUPFD_CLOEXEC, 3);
    } else if (*path == '/') {
        base = open("/", dirFlags);
        rel = path + 1;
    } else {
        base = open(".", dirFlags);
    }

    return walkPath(base, rel, false);
}

static int previewLines(FILE *fp, uint64_t bytes,
                        uint32_t start, uint32_t end) {
    char line[previewCap];
    uint32_t ln = 0;

    while (bytes != 0 && ln < end) {
        if (gCancel) return -2;

        size_t want = bytes < sizeof(line) - 1u
            ? (size_t)bytes : sizeof(line) - 1u;

        if (!fgets(line, (int)want + 1, fp)) {
            if (gCancel) return -2;
            return ferror(fp) || bytes != 0 ? -1 : 0;
        }

        size_t n = strlen(line);
        bool newline = n != 0 && line[n - 1u] == '\n';

        /* A short non-newline read indicates NUL or a changed file. */
        if (n == 0 || n > want || (!newline && n != want))
            return -1;

        bytes -= n;
        bool truncated = false;

        if (!newline && bytes != 0) {
            while (bytes != 0) {
                if (gCancel) return -2;

                int c = fgetc(fp);
                if (c == EOF) return gCancel ? -2 : -1;
                bytes--;

                if (c == '\n') break;
                if (c == '\0') return -1;
                truncated = true;
            }
        }

        ln++;
        if (ln < start) continue;

        while (n && (line[n - 1u] == '\n' || line[n - 1u] == '\r'))
            line[--n] = '\0';

        printf("%5u | ", ln);
        printSanitized(line);
        if (truncated) fputs(" [truncated]", stdout);
        putchar('\n');

        if (ferror(stdout)) return -1;
    }

    return ferror(fp) ? -1 : 0;
}

static void previewHitFile(const QuerySession *qs, uint32_t index) {
    if (!qs->hasDocs || !qs->last.tk.items ||
        !index || index > qs->last.nHits) {
        printf("No result #%u to open (run a query first).\n", index);
        return;
    }

    const DisplayHit *h = &qs->last.hits[index - 1u];
    int fd = openHitFile(qs, h);
    if (fd < 0) {
        if (!gCancel) printf("[FAIL] Cannot open or unsafe path\n");
        return;
    }

    const char *ext = strrchr(h->path, '.');
    bool csv = ext && (strcasecmp(ext, ".csv") == 0 ||
                       strcasecmp(ext, ".tsv") == 0);
    bool extracted = ext && (strcasecmp(ext, ".pdf") == 0 ||
                             strcasecmp(ext, ".docx") == 0 ||
                             strcasecmp(ext, ".pptx") == 0);

    uint64_t limit = extracted ? (512u * 1024u * 1024u)
                   : (csv ? (64u * 1024u * 1024u) : (4u * 1024u * 1024u));
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size < 0 || (uint64_t)st.st_size > limit) {
        close(fd);
        printf("[FAIL] Preview requires a regular file within the size limit\n");
        return;
    }

    printf("--- ");
    printSanitized(h->path);
    if (h->startLine)
        printf(":%u-%u", h->startLine, h->endLine);
    printf(" ---\n");

    if (extracted || !h->startLine) {
        close(fd);
        printf("  ");
        printSanitized(h->snippet);
        printf("\n--- end ---\n");
        return;
    }

    if (h->endLine < h->startLine) {
        close(fd);
        printf("[FAIL] Invalid preview line range\n--- end ---\n");
        return;
    }

    uint32_t maxEnd = h->endLine;
    uint32_t capEnd = h->startLine <= UINT32_MAX - 39u
        ? h->startLine + 39u : UINT32_MAX;
    if (maxEnd > capEnd) maxEnd = capEnd;

    FILE *fp = fdopen(fd, "r");
    if (!fp) {
        close(fd);
        printf("[FAIL] Cannot read preview\n--- end ---\n");
        return;
    }

    int rc = previewLines(fp, (uint64_t)st.st_size, h->startLine, maxEnd);
    if (fclose(fp) != 0 && rc == 0) rc = -1;

    if (rc == -1 && !gCancel)
        printf("[FAIL] Invalid, changed, or unreadable preview file\n");

    printf("--- end ---\n");
}

static int openEmbedding(QuerySession *qs) {
    if (qs->emb.initialized) return gCancel ? -2 : 0;

    return velaEmbedOpenEx(qs->opt.url, qs->opt.model,
                           qs->opt.server, &gCancel, &qs->emb);
}

static int embedText(QuerySession *qs, const char *text, float *vec) {
    static const char prefix[] = "search_query: ";

    if (!text || !*text) return -1;
    if (gCancel) return -2;

    int rc = openEmbedding(qs);
    if (rc != 0) return rc;

    size_t len = strnlen(text, 64u * 1024u * 1024u);
    if (len >= 64u * 1024u * 1024u ||
        len > SIZE_MAX - sizeof(prefix))
        return -1;

    char *input = malloc(len + sizeof(prefix));
    if (!input) return -1;

    memcpy(input, prefix, sizeof(prefix) - 1u);
    memcpy(input + sizeof(prefix) - 1u, text, len + 1u);

    const char *texts[] = { input };
    rc = velaEmbedBatch(&qs->emb, texts, 1, qs->meta.hdr.dim, vec);

    free(input);
    return gCancel ? -2 : rc;
}

static int quantizeQuery(const QuerySession *qs, const float *vec,
                         uint8_t *out) {
    const VelaMetaHdr *h = &qs->meta.hdr;

    if (!velaDimValid(h->fmt, h->dim) ||
        !isfinite(h->scale) || h->scale <= 0.0f)
        return -1;

    float inv = h->scale > 1e-12f ? 1.0f / h->scale : 1.0f;
    if (!isfinite(inv)) return -1;

    for (uint32_t i = 0; i < h->dim; i++) {
        if (!isfinite(vec[i]) || !isfinite(vec[i] * inv))
            return -1;
    }

    if (h->fmt == VELA_FMT_INT4)
        velaQuantizeF32ToInt4(vec, h->dim, h->scale, out);
    else
        velaQuantizeF32ToInt8(vec, h->dim, h->scale, (int8_t *)out);

    return gCancel ? -2 : 0;
}

static uint32_t internalK(const QuerySession *qs) {
    uint64_t k = qs->opt.top;

    if (qs->hasDocs && !qs->opt.chunks) k *= 8u;
    if (k > VELA_MAX_TOPK) k = VELA_MAX_TOPK;
    if (k > qs->meta.hdr.nVecs) k = qs->meta.hdr.nVecs;

    return (uint32_t)k;
}

/* Pipeline workers inherit a blocked stop-signal mask as early as possible. */
static void workerEnter(uint32_t tid, int role, void *ctx) {
    (void)tid;
    (void)ctx;
    if (role != 0)
        (void)pthread_sigmask(SIG_BLOCK, &gStopSet, NULL);
}

static int rerank(QuerySession *qs, QueryResult *r, uint32_t k,
                  const char *proof) {
    if (gCancel) return -2;
    if (!k || k > VELA_MAX_TOPK || !qs->pages) return -1;

    if (velaTopKInit(&r->tk, k) != 0) return -1;

    uint64_t t0 = nowMonoNs();
    int rc = -1;

    if (r->nProbe != 0) {
        if (!qs->hasIdx || r->nProbe > qs->idx.hdr.nBuckets ||
            velaIndexSelectPages(&qs->idx, r->query, r->nProbe,
                                 qs->pages, qs->pageCap, &r->nPages) != 0 ||
            r->nPages == 0 || r->nPages > qs->pageCap)
            return gCancel ? -2 : -1;
    } else {
        if (qs->meta.hdr.nPages > UINT32_MAX) return -1;
        r->nPages = (uint32_t)qs->meta.hdr.nPages;

        if (proof) {
            if (r->nPages > qs->pageCap) {
                fprintf(stderr,
                        "[FAIL] --proof exceeds %u page cap in full-scan mode\n",
                        (unsigned)VELA_MAX_PROOF_PAGES);
                return -1;
            }

            for (uint32_t i = 0; i < r->nPages; i++)
                qs->pages[i] = i;
        }
    }

    uint64_t t1 = nowMonoNs();
    if (gCancel) return -2;

    if (r->nProbe != 0) {
        rc = velaPipeCandRerankEx(&qs->vk, &qs->ring, qs->shardFd,
                                  &qs->meta, proof ? &qs->idx : NULL,
                                  proof ? r->nProbe : 0,
                                  qs->pages, r->nPages, r->query,
                                  k, proof, &r->tk);
    } else if (proof) {
        rc = velaPipeCandRerank(&qs->vk, &qs->ring, qs->shardFd,
                                &qs->meta, qs->pages, r->nPages,
                                r->query, k, proof, &r->tk);
    } else {
        const VelaPipeHooks hooks = {
            .onThreadEnter = workerEnter
        };

        rc = velaPipeScanRerankEx(&qs->vk, &qs->ring, qs->shardFd,
                                  &qs->meta, r->query, 1, k,
                                  2, true, &hooks, &r->tk, NULL);
    }

    uint64_t t2 = nowMonoNs();

    if (gCancel) return -2;

    if (rc != 0 || !r->tk.items || r->tk.count == 0 ||
        r->tk.count > r->tk.cap || r->tk.cap != k)
        return -1;

    r->ivfMs = (double)(t1 - t0) * 1e-6;
    r->rerankMs = (double)(t2 - t1) * 1e-6;

    return 0;
}

static int collectHits(const QuerySession *qs, QueryResult *r) {
    for (uint32_t i = 0; i < r->tk.count && r->nHits < qs->opt.top; i++) {
        if (gCancel) return -2;

        const RankItem *item = &r->tk.items[i];
        if (item->docId >= qs->meta.hdr.nVecs) return -1;

        DisplayHit hit = {
            .score = item->score,
            .packedId = item->docId,
            .origId = velaIndexOrigId(&qs->idx, item->docId)
        };

        if (hit.origId >= qs->meta.hdr.nVecs) return -1;

        if (qs->hasDocs) {
            if (velaDocsGetChunk(&qs->docs, hit.origId, &hit.fileIdx,
                                 &hit.path, &hit.startLine, &hit.endLine,
                                 &hit.snippet) != 0 ||
                !hit.path || !hit.snippet ||
                hit.fileIdx >= qs->docs.hdr.nFiles)
                return -1;

            if (!qs->opt.chunks) {
                bool duplicate = false;

                for (uint32_t j = 0; j < r->nHits; j++) {
                    if (r->hits[j].fileIdx == hit.fileIdx) {
                        duplicate = true;
                        break;
                    }
                }

                if (duplicate) continue;
            }
        }

        r->hits[r->nHits++] = hit;
    }

    return r->nHits ? 0 : -1;
}

static const char *formatName(const QuerySession *qs) {
    return qs->meta.hdr.fmt == VELA_FMT_INT4 ? "int4" : "int8";
}

static const char *modeName(const QuerySession *qs) {
    if (!qs->hasDocs) return "vecs";
    return qs->opt.chunks ? "chunks" : "files";
}

static void displayResults(const QuerySession *qs, double embedMs,
                           const char *proof, bool interactive) {
    const QueryResult *r = &qs->last;
    const VelaMetaHdr *h = &qs->meta.hdr;
    const char *method = r->nProbe ? "IVF+Rerank" : "FullScan";
    double totalMs = embedMs + r->ivfMs + r->rerankMs;

    if (interactive && !qs->opt.verbose) {
        putchar('\n');

        for (uint32_t i = 0; i < r->nHits; i++) {
            if (gCancel) return;
            const DisplayHit *hit = &r->hits[i];

            if (qs->hasDocs) {
                printf("  %u. ", i + 1u);
                printSanitized(hit->path);
                if (hit->startLine)
                    printf(":%u-%u", hit->startLine, hit->endLine);
                printf("\n     ");
                printSanitized(hit->snippet);
                putchar('\n');
            } else {
                printf("  %u. id=%llu (score=%d)\n",
                       i + 1u, (unsigned long long)hit->origId, hit->score);
            }
        }

        printf("  (%u %s in %.0f ms | rerank %.1f ms | /open N, /proof)\n",
               r->nHits, qs->hasDocs ? modeName(qs) : "results",
               totalMs, r->rerankMs);
        return;
    }

    if (!interactive) {
        char anchor[65];
        velaHashToHex(h->anchorHash, anchor);

        printf("[PASS] velaQuery (%s, non-root uid=%u): dim=%u fmt=%s mode=%s pages=%u/%llu "
               "embed=%.2fms ivf=%.2fms rerank=%.2fms total=%.2fms\n",
               method, (unsigned)geteuid(), h->dim, formatName(qs),
               modeName(qs), r->nPages, (unsigned long long)h->nPages,
               embedMs, r->ivfMs, r->rerankMs, totalMs);
        printf("anchor=%s\n", anchor);

        if (proof) {
            printf("proof=");
            printSanitized(proof);
            printf(" (ivf=%s nProbe=%u k=%u)\n",
                   r->nProbe ? "YES" : "NO", r->nProbe, r->tk.count);
        }
    } else {
        printf("[%s | mode=%s | pages=%u/%llu | embed=%.1fms ivf=%.2fms rerank=%.2fms total=%.1fms]\n",
               method, modeName(qs), r->nPages,
               (unsigned long long)h->nPages,
               embedMs, r->ivfMs, r->rerankMs, totalMs);
    }

    for (uint32_t i = 0; i < r->nHits; i++) {
        if (gCancel) return;

        const DisplayHit *hit = &r->hits[i];
        if (qs->hasDocs) {
            printf("  #%u  score=%6d  ", i + 1u, hit->score);
            printSanitized(hit->path);
            printf(":%u-%u  | ", hit->startLine, hit->endLine);
            printSanitized(hit->snippet);
            putchar('\n');
        } else {
            printf("  #%u  score=%6d  origId=%llu (packedId=%llu)\n",
                   i + 1u, hit->score,
                   (unsigned long long)hit->origId,
                   (unsigned long long)hit->packedId);
        }
    }
}

static int runQuantizedQuery(QuerySession *qs, const uint8_t *query,
                             double embedMs, const char *proof,
                             bool interactive) {
    if (gCancel) return -2;

    QueryResult r = {0};
    uint32_t bytes = velaVecBytes(qs->meta.hdr.fmt, qs->meta.hdr.dim);

    if (!bytes || bytes > sizeof(r.query)) return -1;
    memcpy(r.query, query, bytes);

    if (qs->hasIdx && !qs->opt.full) {
        r.nProbe = qs->opt.nProbe;
        if (r.nProbe > qs->idx.hdr.nBuckets)
            r.nProbe = qs->idx.hdr.nBuckets;
        if (!r.nProbe) return -1;
    }

    int rc = rerank(qs, &r, internalK(qs), proof);
    if (rc == 0) rc = collectHits(qs, &r);

    if (rc != 0 || gCancel) {
        velaTopKDestroy(&r.tk);
        return gCancel ? -2 : rc;
    }

    if (qs->queries == UINT64_MAX ||
        qs->verifiedPages > UINT64_MAX - r.nPages) {
        velaTopKDestroy(&r.tk);
        return -1;
    }

    velaTopKDestroy(&qs->last.tk);
    qs->last = r;
    qs->queries++;
    qs->verifiedPages += r.nPages;

    if (gCancel) return -2;
    displayResults(qs, embedMs, proof, interactive);

    if (gCancel) return -2;
    return ferror(stdout) ? -1 : 0;
}

static int removePrivateProof(PrivateProof *tmp) {
    int rc = 0;

    if (tmp->created) {
        if (tmp->path[0]) {
            int ur;
            do {
                ur = unlink(tmp->path);
            } while (ur < 0 && errno == EINTR);

            if (ur < 0 && errno != ENOENT) rc = -1;
        }

        int dr;
        do {
            dr = rmdir(tmp->dir);
        } while (dr < 0 && errno == EINTR);

        if (dr < 0) rc = -1;
        tmp->created = false;
    }

    if (tmp->parentFd >= 0) {
        close(tmp->parentFd);
        tmp->parentFd = -1;
    }

    return rc;
}

static int createPrivateProof(PrivateProof *tmp) {
    *tmp = (PrivateProof){ .parentFd = -1 };

    const char *runtime = getenv("XDG_RUNTIME_DIR");

    if (runtime && runtime[0] == '/' && cleanPath(runtime, PATH_MAX)) {
        int fd = open(runtime, dirFlags);
        if (fd >= 0) {
            struct stat st;

            if (fstat(fd, &st) == 0 && S_ISDIR(st.st_mode) &&
                st.st_uid == geteuid() &&
                (st.st_mode & (S_IWGRP | S_IWOTH)) == 0) {
                /* Pin the runtime directory across all proof operations. */
                int n = snprintf(tmp->dir, sizeof(tmp->dir),
                                 "/proc/self/fd/%d/vela_proof_XXXXXX", fd);
                if (n > 0 && (size_t)n < sizeof(tmp->dir) &&
                    mkdtemp(tmp->dir)) {
                    tmp->parentFd = fd;
                    tmp->created = true;
                }
            }

            if (!tmp->created) close(fd);
        }
    }

    if (!tmp->created) {
        static const char pattern[] = "/tmp/vela_proof_XXXXXX";
        memcpy(tmp->dir, pattern, sizeof(pattern));
        if (!mkdtemp(tmp->dir)) return -1;
        tmp->created = true;
    }

    if (chmod(tmp->dir, 0700) != 0) goto fail;

    struct stat st;
    if (lstat(tmp->dir, &st) != 0 || !S_ISDIR(st.st_mode) ||
        st.st_uid != geteuid() || (st.st_mode & 0777) != 0700)
        goto fail;

    int n = snprintf(tmp->path, sizeof(tmp->path),
                     "%s/proof.vprf", tmp->dir);
    if (n <= 0 || (size_t)n >= sizeof(tmp->path)) {
        tmp->path[0] = '\0';
        goto fail;
    }

    return 0;

fail:
    if (removePrivateProof(tmp) != 0)
        fprintf(stderr, "[WARNING] Private proof cleanup failed\n");
    return -1;
}

static void verifyLastQueryProof(QuerySession *qs, const char *savePath) {
    PrivateProof tmp = { .parentFd = -1 };
    QueryResult replay = {0};
    const QueryResult *last = &qs->last;
    const char *path = savePath;

    if (savePath && !validProofPath(savePath)) {
        printf("[FAIL] Invalid or excessively long proof path\n");
        return;
    }

    if (!last->tk.items || !last->tk.count) {
        printf("Run a query first before /proof.\n");
        return;
    }

    if (gCancel) return;

    if (!savePath) {
        if (createPrivateProof(&tmp) != 0) {
            printf("[FAIL] Cannot create private proof directory\n");
            return;
        }
        path = tmp.path;
    }

    uint32_t bytes = velaVecBytes(qs->meta.hdr.fmt, qs->meta.hdr.dim);
    if (!bytes || bytes > sizeof(replay.query)) {
        printf("[FAIL] Invalid proof query dimension\n");
        goto cleanup;
    }

    memcpy(replay.query, last->query, bytes);
    replay.nProbe = last->nProbe;

    int rc = rerank(qs, &replay, last->tk.cap, path);
    if (rc == -2 || gCancel) goto cleanup;

    if (rc != 0 || replay.nPages != last->nPages ||
        !velaTopKEqual(&replay.tk, &last->tk)) {
        printf("[FAIL] Proof generation failed or original ranking changed\n");
        goto cleanup;
    }

    VelaProofReport report = {0};
    rc = velaProofVerifyOffline(path, qs->meta.hdr.anchorHash,
                                last->query, bytes, last->tk.cap, &report);
    if (gCancel) goto cleanup;

    bool valid = rc == 0 &&
                 report.fmt == qs->meta.hdr.fmt &&
                 report.dim == qs->meta.hdr.dim &&
                 report.k == last->tk.count &&
                 report.nCandPages == last->nPages &&
                 report.nProbe == last->nProbe &&
                 report.ivfVerified == (last->nProbe != 0);

    if (!last->nProbe &&
        ((uint64_t)report.nCandPages != qs->meta.hdr.nPages ||
         report.nVecsScored != qs->meta.hdr.nVecs))
        valid = false;

    if (valid) {
        printf("[PASS] Verified bit-identical offline (no GPU) in %.2f ms | ivf=%s nProbe=%u pages=%u",
               report.elapsedMs, report.ivfVerified ? "YES" : "NO",
               report.nProbe, report.nCandPages);
        if (savePath) {
            printf(" | saved=");
            printSanitized(savePath);
        }
        putchar('\n');
    } else {
        printf("[FAIL] Offline proof verification FAILED\n");
    }

cleanup:
    velaTopKDestroy(&replay.tk);

    if (removePrivateProof(&tmp) != 0)
        fprintf(stderr, "[WARNING] Private proof cleanup failed\n");
}

static void printReplHelp(void) {
    printf("  <anything>       ask in natural language\n"
           "  /open N          preview source lines for result #N\n"
           "  /proof [FILE]    verify last result offline (no GPU)\n"
           "  /files | /chunks rank distinct files or individual chunks\n"
           "  /top N           set result count (1..256)\n"
           "  /nprobe N        set IVF cluster probes (or /full for full scan)\n"
           "  /verbose         toggle detailed timing & scores\n"
           "  /stats           show index & session details\n"
           "  /quit            exit (or press Ctrl+C twice)\n");
}

static void printStats(const QuerySession *qs) {
    char anchor[65];
    velaHashToHex(qs->meta.hdr.anchorHash, anchor);

    printf("index=");
    printSanitized(qs->opt.prefix);
    printf("\nanchor=%s\n", anchor);

    printf("dim=%u fmt=%s vecs=%llu pages=%llu mode=%s top=%u nprobe=%u fullScan=%s\n",
           qs->meta.hdr.dim, formatName(qs),
           (unsigned long long)qs->meta.hdr.nVecs,
           (unsigned long long)qs->meta.hdr.nPages,
           modeName(qs), qs->opt.top, qs->opt.nProbe,
           qs->opt.full ? "YES" : "NO");

    printf("session: queries=%llu verifiedPages=%llu\n",
           (unsigned long long)qs->queries,
           (unsigned long long)qs->verifiedPages);
}

static void printBanner(const QuerySession *qs) {
    if (qs->opt.verbose) {
        char anchor[65];
        velaHashToHex(qs->meta.hdr.anchorHash, anchor);

        printf("velaUma v2.1 interactive search (non-root uid=%u | Vega 3 zero-copy + SHA-NI)\n",
               (unsigned)geteuid());
        printf("index=");
        printSanitized(qs->opt.prefix);

        printf(" | dim=%u fmt=%s vecs=%llu pages=%llu",
               qs->meta.hdr.dim, formatName(qs),
               (unsigned long long)qs->meta.hdr.nVecs,
               (unsigned long long)qs->meta.hdr.nPages);
        if (qs->hasIdx) printf(" clusters=%u", qs->idx.hdr.nBuckets);
        if (qs->hasDocs) printf(" files=%u", qs->docs.hdr.nFiles);
        printf("\nanchor=%s\n", anchor);
    } else {
        printf("vela (");
        if (qs->hasDocs) printf("%u files, ", qs->docs.hdr.nFiles);
        printf("%llu chunks | %s %u-d | Vega 3 zero-copy)\n",
               (unsigned long long)qs->meta.hdr.nVecs,
               formatName(qs), qs->meta.hdr.dim);
    }

    printf("Ask anything, or /help. Ctrl+C cancels, Ctrl+C twice exits.\n");
    fflush(stdout);
}

/* Check flags with both signals blocked. ppoll atomically restores the
   previous mask while waiting. All input buffering belongs to this reader. */
static int fillReplInput(int fd, ReplInput *in) {
    for (;;) {
        sigset_t old;
        if (pthread_sigmask(SIG_BLOCK, &gStopSet, &old) != 0)
            return -1;

        int pr = 0;
        int saved = 0;
        struct pollfd pfd = {
            .fd = fd,
            .events = POLLIN
        };

        if (!gCancel) {
            const struct timespec slice = {
                .tv_sec = 0,
                .tv_nsec = 50000000L
            };
            pr = ppoll(&pfd, 1, &slice, &old);
            saved = errno;
        }

        if (pthread_sigmask(SIG_SETMASK, &old, NULL) != 0)
            return -1;

        if (gCancel) return -2;
        if (pr < 0) {
            if (saved == EINTR) continue;
            return -1;
        }
        if (pr == 0) continue;

        if (pfd.revents & POLLNVAL) return -1;
        if (!(pfd.revents & (POLLIN | POLLHUP | POLLERR))) continue;

        ssize_t n = read(fd, in->data, sizeof(in->data));
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
                continue;
            return -1;
        }

        in->pos = 0;
        in->len = (size_t)n;

        if (gCancel) return -2;
        return n == 0 ? 0 : 1;
    }
}

/* 1 = line, 0 = EOF, -1 = I/O error, -2 = signal, -3 = invalid line. */
static int readReplLine(int fd, ReplInput *in, char *line, size_t cap) {
    size_t n = 0;
    bool invalid = false;

    for (;;) {
        if (gCancel) {
            if (!in->tty && (n || invalid)) in->discard = true;
            return -2;
        }

        if (in->pos == in->len) {
            int rc = fillReplInput(fd, in);

            if (rc == -2) {
                if (!in->tty && (n || invalid)) in->discard = true;
                return -2;
            }
            if (rc < 0) return -1;

            if (rc == 0) {
                if (in->discard) {
                    in->discard = false;
                    return 0;
                }
                if (invalid) return -3;
                if (!n) return 0;
                line[n] = '\0';
                return 1;
            }
        }

        unsigned char c = in->data[in->pos++];

        if (in->discard) {
            if (c == '\n') in->discard = false;
            continue;
        }

        if (c == '\n') {
            if (invalid) return -3;
            if (n && line[n - 1u] == '\r') n--;
            line[n] = '\0';
            return 1;
        }

        if (invalid) continue;

        if (c == '\0' || c == 0x7fu ||
            (c < 0x20u && c != '\t' && c != '\r') ||
            n + 1u >= cap || (n && line[n - 1u] == '\r')) {
            invalid = true;
            continue;
        }

        line[n++] = (char)c;
    }
}

/* 0 = normal, 1 = cancelled, 2 = clean exit, -1 = mask failure. */
static int consumeStops(uint64_t *lastCancelMs, bool aborted) {
    sigset_t old;
    if (pthread_sigmask(SIG_BLOCK, &gStopSet, &old) != 0)
        return -1;

    sig_atomic_t count = gSigIntCnt;
    bool term = gSigTerm != 0;

    if (!term) {
        gSigIntCnt = 0;
        gCancel = 0;
    }

    if (pthread_sigmask(SIG_SETMASK, &old, NULL) != 0)
        return -1;

    if (term || gSigTerm) return 2;
    if (!count && !aborted) return 0;

    uint64_t now = nowMonoNs() / 1000000ULL;
    if (count >= 2 ||
        (*lastCancelMs != 0 && now >= *lastCancelMs &&
         now - *lastCancelMs <= 1500ULL)) {
        printf("\nExiting cleanly.\n");
        fflush(stdout);
        return 2;
    }

    *lastCancelMs = now;
    printf("\n[cancelled] (press Ctrl+C again to exit)\n");
    fflush(stdout);
    return 1;
}

static char *skipSpaces(char *p) {
    while (*p == ' ' || *p == '\t') p++;
    return p;
}

static void trimEnd(char *s) {
    size_t n = strlen(s);
    while (n && (s[n - 1u] == ' ' || s[n - 1u] == '\t' ||
                 s[n - 1u] == '\r'))
        s[--n] = '\0';
}

static bool commandArg(char *cmd, const char *name, char **out) {
    size_t n = strlen(name);
    if (strncmp(cmd, name, n) != 0 ||
        (cmd[n] != ' ' && cmd[n] != '\t'))
        return false;

    *out = skipSpaces(cmd + n);
    return true;
}

static int processCommand(QuerySession *qs, char *cmd) {
    char *arg = NULL;
    uint64_t value;

    /* Preserve the distinction between bare /proof and an empty argument. */
    if (commandArg(cmd, "/proof", &arg)) {
        trimEnd(arg);
        if (!*arg || !validProofPath(arg))
            printf("[FAIL] Invalid or excessively long proof path\n");
        else
            verifyLastQueryProof(qs, arg);
        return 0;
    }

    trimEnd(cmd);

    if (strcmp(cmd, "/quit") == 0 || strcmp(cmd, "/exit") == 0 ||
        strcmp(cmd, "exit") == 0) {
        return 1;
    } else if (strcmp(cmd, "/help") == 0 || strcmp(cmd, "?") == 0) {
        printReplHelp();
    } else if (strcmp(cmd, "/files") == 0) {
        qs->opt.chunks = false;
        printf("Mode: files (top %u)\n", qs->opt.top);
    } else if (strcmp(cmd, "/chunks") == 0) {
        qs->opt.chunks = true;
        printf("Mode: chunks (top %u)\n", qs->opt.top);
    } else if (strcmp(cmd, "/full") == 0) {
        qs->opt.full = !qs->opt.full;
        printf("Full scan: %s\n", qs->opt.full ? "ON" : "OFF (IVF)");
    } else if (strcmp(cmd, "/verbose") == 0) {
        qs->opt.verbose = !qs->opt.verbose;
        printf("Verbose output: %s\n", qs->opt.verbose ? "ON" : "OFF");
    } else if (commandArg(cmd, "/top", &arg) ||
               strcmp(cmd, "/top") == 0) {
        if (arg && parseU64Strict(arg, &value) == 0 &&
            value >= 1 && value <= VELA_MAX_TOPK) {
            qs->opt.top = (uint32_t)value;
            printf("top=%u\n", qs->opt.top);
        } else {
            printf("Usage: /top N (1..%u)\n", (unsigned)VELA_MAX_TOPK);
        }
    } else if (commandArg(cmd, "/nprobe", &arg) ||
               strcmp(cmd, "/nprobe") == 0) {
        if (arg && parseU64Strict(arg, &value) == 0 &&
            value >= 1 && value <= VELA_INDEX_MAX_BUCKETS) {
            qs->opt.nProbe = (uint32_t)value;
            qs->opt.full = false;
            printf("nProbe=%u\n", qs->opt.nProbe);
        } else {
            printf("Usage: /nprobe N (1..%u)\n",
                   (unsigned)VELA_INDEX_MAX_BUCKETS);
        }
    } else if (commandArg(cmd, "/open", &arg) ||
               commandArg(cmd, "/show", &arg) ||
               strcmp(cmd, "/open") == 0 ||
               strcmp(cmd, "/show") == 0) {
        if (arg && parseU64Strict(arg, &value) == 0 &&
            value >= 1 && value <= VELA_MAX_TOPK)
            previewHitFile(qs, (uint32_t)value);
        else
            printf("Usage: /open N (1..%u)\n", qs->last.nHits);
    } else if (strcmp(cmd, "/proof") == 0 ||
               strcmp(cmd, "/verify") == 0) {
        verifyLastQueryProof(qs, NULL);
    } else if (strcmp(cmd, "/stats") == 0) {
        printStats(qs);
    } else {
        printf("Unknown command (type /help)\n");
    }

    return 0;
}

static int runInteractiveRepl(QuerySession *qs, bool startupCancelled) {
    ReplInput input = { .tty = isatty(STDIN_FILENO) != 0 };
    char line[replLineCap + 1];
    uint64_t lastCancelMs = 0;
    bool aborted = startupCancelled;
    int rc = 0;

    printBanner(qs);

    for (;;) {
        int action = consumeStops(&lastCancelMs, aborted);
        aborted = false;

        if (action < 0) {
            rc = 1;
            break;
        }
        if (action == 2) break;
        if (gCancel) continue;

        if (ferror(stdout)) {
            rc = 1;
            break;
        }

        if (input.tty) {
            printf("\nvela> ");
            if (fflush(stdout) != 0) {
                rc = 1;
                break;
            }
        }

        int lr = readReplLine(STDIN_FILENO, &input, line, sizeof(line));

        if (lr == -2 || gCancel) {
            aborted = lr == -2;
            continue;
        }

        if (lr == 0) {
            if (input.tty) {
                putchar('\n');
                fflush(stdout);
            }
            break;
        }

        if (lr == -3) {
            printf("[FAIL] Invalid or excessively long input line\n");
            continue;
        }

        if (lr < 0) {
            fprintf(stderr, "[FAIL] REPL input error\n");
            rc = 1;
            break;
        }

        char *cmd = skipSpaces(line);
        if (!*cmd) continue;

        if (*cmd == '/') {
            lastCancelMs = 0;
            if (processCommand(qs, cmd) != 0) break;
            fflush(stdout);
            continue;
        }

        trimEnd(cmd);
        if (!*cmd) continue;

        if (strcmp(cmd, "exit") == 0) break;
        if (strcmp(cmd, "?") == 0) {
            lastCancelMs = 0;
            printReplHelp();
            continue;
        }

        /* Consume pending events without clearing a newly delivered signal. */
        action = consumeStops(&lastCancelMs, false);
        if (action < 0) {
            rc = 1;
            break;
        }
        if (action == 2) break;
        if (action == 1 || gCancel) continue;

        lastCancelMs = 0;

        float vec[VELA_MAX_DIM];
        uint8_t query[VELA_MAX_DIM] = {0};

        uint64_t t0 = nowMonoNs();
        int erc = embedText(qs, cmd, vec);
        uint64_t t1 = nowMonoNs();

        if (erc == -2 || gCancel) {
            aborted = true;
            continue;
        }

        if (erc != 0) {
            printf("[FAIL] Query embedding failed\n");
            continue;
        }

        erc = quantizeQuery(qs, vec, query);
        if (erc == -2 || gCancel) {
            aborted = true;
            continue;
        }

        if (erc != 0) {
            printf("[FAIL] Invalid query vector\n");
            continue;
        }

        erc = runQuantizedQuery(qs, query, (double)(t1 - t0) * 1e-6,
                                NULL, true);

        if (erc == -2 || gCancel) {
            aborted = true;
            continue;
        }

        if (erc != 0) printf("[FAIL] Verified query failed\n");
        fflush(stdout);
    }

    return gSigTerm ? 143 : rc;
}

static int loadIndex(QuerySession *qs) {
    char shard[PATH_MAX], meta[PATH_MAX], idx[PATH_MAX], docs[PATH_MAX];
    const char *prefix = qs->opt.prefix;

    if (makePath(shard, sizeof(shard), prefix, ".vshard") != 0 ||
        makePath(meta, sizeof(meta), prefix, ".vmeta") != 0 ||
        makePath(idx, sizeof(idx), prefix, ".vidx") != 0 ||
        makePath(docs, sizeof(docs), prefix, ".vdocs") != 0) {
        fprintf(stderr, "[FAIL] Index prefix too long\n");
        return -1;
    }

    uint8_t pinned[VELA_HASH_BYTES];
    const uint8_t *pin = NULL;

    if (qs->opt.anchor) {
        if (velaHexToHash(qs->opt.anchor, pinned) != 0) {
            fprintf(stderr, "[FAIL] Invalid --anchor hex\n");
            return -1;
        }
        pin = pinned;
    }

    if (velaMetaLoad(meta, pin, &qs->meta) != 0) {
        if (!gCancel)
            fprintf(stderr, "[FAIL] Failed to load/authenticate %s\n", meta);
        return -1;
    }

    const VelaMetaHdr *h = &qs->meta.hdr;
    const uint8_t zero[VELA_HASH_BYTES] = {0};

    if (!velaDimValid(h->fmt, h->dim) ||
        !isfinite(h->scale) || h->scale <= 0.0f ||
        !h->nVecs || !h->nPages || h->nPages > VELA_MAX_MERKLE_PAGES)
        return -1;

    qs->hasIdx = !sha256Equal(h->idxHash, zero);
    qs->hasDocs = !sha256Equal(h->docsHash, zero);

    if (qs->hasIdx && velaIndexLoad(idx, &qs->meta, &qs->idx) != 0) {
        if (!gCancel)
            fprintf(stderr, "[FAIL] Failed to authenticate %s against meta.idxHash\n",
                    idx);
        return -1;
    }

    if (qs->hasDocs &&
        (velaDocsLoad(docs, h->docsHash, &qs->docs) != 0 ||
         (uint64_t)qs->docs.hdr.nChunks != h->nVecs)) {
        if (!gCancel)
            fprintf(stderr, "[FAIL] Failed to authenticate %s against meta.docsHash\n",
                    docs);
        return -1;
    }

    if (initRoot(qs) != 0) {
        if (!gCancel)
            fprintf(stderr, "[FAIL] Cannot resolve or safely open --root-dir\n");
        return -1;
    }

    qs->shardFd = open(shard, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_DIRECT);
    if (qs->shardFd < 0)
        qs->shardFd = open(shard, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);

    struct stat st;
    if (qs->shardFd < 0 || fstat(qs->shardFd, &st) != 0 ||
        !S_ISREG(st.st_mode) ||
        velaShardCheckFdSize(qs->shardFd, &qs->meta) != 0) {
        if (!gCancel)
            fprintf(stderr, "[FAIL] Failed opening/checking shard %s\n", shard);
        return -1;
    }

    qs->pageCap = h->nPages < VELA_MAX_PROOF_PAGES
        ? (uint32_t)h->nPages : (uint32_t)VELA_MAX_PROOF_PAGES;

    qs->pages = malloc((size_t)qs->pageCap * sizeof(*qs->pages));
    if (!qs->pages) {
        fprintf(stderr, "[FAIL] Candidate page allocation failed\n");
        return -1;
    }

    return 0;
}

static int initGpu(QuerySession *qs) {
    VelaRingCfg cfg = {
        .nSlabs = 1,
        .slabBytes = 8u * 1024u * 1024u,
        .pagesPerSlot = 64,
        .queueDepth = 32,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .sqPoll = false
    };

    /* Keep stop signals on the main thread when driver workers start. */
    sigset_t old;
    if (pthread_sigmask(SIG_BLOCK, &gStopSet, &old) != 0)
        return -1;

    int rc = 0;

    if (velaVkInitDevice(&qs->ctx) != 0) {
        fprintf(stderr, "[FAIL] Vulkan device init failed\n");
        rc = -1;
    } else if (velaRingInit(&qs->ctx, &cfg, &qs->ring) != 0 ||
               velaVkInit(&qs->ctx, VELA_SHADER_DIR,
                          cfg.pagesPerSlot, &qs->vk) != 0) {
        fprintf(stderr, "[FAIL] Zero-copy VelaRing/VelaVk init failed\n");
        rc = -1;
    }

    if (pthread_sigmask(SIG_SETMASK, &old, NULL) != 0)
        return -1;

    return rc;
}

static void destroySession(QuerySession *qs) {
    velaEmbedClose(&qs->emb);
    velaTopKDestroy(&qs->last.tk);
    free(qs->pages);
    velaVkDestroy(&qs->vk);
    velaRingDestroy(&qs->ctx, &qs->ring);
    vkCtxDestroy(&qs->ctx);

    if (qs->shardFd >= 0) close(qs->shardFd);
    if (qs->rootFd >= 0) close(qs->rootFd);

    velaDocsDestroy(&qs->docs);
    velaIndexDestroy(&qs->idx);
    velaMetaDestroy(&qs->meta);
}

int main(int argc, char **argv) {
    if (setvbuf(stdout, NULL, _IOLBF, 0) != 0) return 1;

    QuerySession qs = {
        .ring = VELA_RING_INIT,
        .shardFd = -1,
        .rootFd = -1,
        .emb = { .serverPid = -1 }
    };

    if (parseOptions(argc, argv, &qs.opt) != 0) {
        usage();
        return 1;
    }

    if (installStopSignals() != 0) {
        fprintf(stderr, "[FAIL] Signal setup failed\n");
        return 1;
    }

    int rc = 1;
    int erc = 0;
    bool startupCancelled = false;

    if (loadIndex(&qs) != 0) goto cleanup;
    if (gSigTerm || (!qs.opt.interactive && gCancel)) goto cleanup;

    if (qs.opt.interactive || qs.opt.text) {
        erc = openEmbedding(&qs);

        if (gSigTerm) goto cleanup;

        if (erc == -2 || gSigIntCnt > 0) {
            if (!qs.opt.interactive) goto cleanup;
            startupCancelled = true;
        } else if (erc != 0) {
            fprintf(stderr,
                    "[FAIL] Could not connect to or start local embedding server\n");
            goto cleanup;
        }
    }

    if (gSigTerm || (!qs.opt.interactive && gCancel)) goto cleanup;

    if (initGpu(&qs) != 0) goto cleanup;
    if (gSigTerm || (!qs.opt.interactive && gCancel)) goto cleanup;

    if (qs.opt.interactive) {
        rc = runInteractiveRepl(&qs, startupCancelled);
        goto cleanup;
    }

    float vec[VELA_MAX_DIM];
    uint8_t query[VELA_MAX_DIM] = {0};

    uint64_t t0 = nowMonoNs();

    if (qs.opt.text) {
        erc = embedText(&qs, qs.opt.text, vec);
    } else {
        erc = readQueryFromFvecs(qs.opt.fvec, qs.opt.qIdx,
                                 qs.meta.hdr.dim, vec);
    }

    uint64_t t1 = nowMonoNs();

    if (gSigTerm || gSigIntCnt > 0 || erc == -2) goto cleanup;

    if (erc != 0) {
        if (qs.opt.text) {
            fprintf(stderr, "[FAIL] Query embedding failed (dim=%u)\n",
                    qs.meta.hdr.dim);
        } else {
            fprintf(stderr, "[FAIL] Failed reading query %llu from %s\n",
                    (unsigned long long)qs.opt.qIdx, qs.opt.fvec);
        }
        goto cleanup;
    }

    erc = quantizeQuery(&qs, vec, query);
    if (gSigTerm || gSigIntCnt > 0 || erc == -2) goto cleanup;
    if (erc != 0) {
        fprintf(stderr, "[FAIL] Invalid query vector\n");
        goto cleanup;
    }

    erc = runQuantizedQuery(&qs, query, (double)(t1 - t0) * 1e-6,
                            qs.opt.proof, false);

    if (gSigTerm || gSigIntCnt > 0 || erc == -2) goto cleanup;

    if (erc != 0) {
        fprintf(stderr, "[FAIL] Verified query failed\n");
        goto cleanup;
    }

    rc = 0;

cleanup:
    destroySession(&qs);

    if (gSigTerm) return 143;

    if (!qs.opt.interactive && (gSigIntCnt > 0 || erc == -2)) {
        fprintf(stderr, "[cancelled]\n");
        return 130;
    }

    if (fflush(stdout) != 0 && rc == 0) rc = 1;
    return rc;
}
