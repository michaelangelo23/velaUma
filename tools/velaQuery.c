#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "gateStats.h"
#include "velaBundle.h"
#include "velaBundleOps.h"
#include "velaDocs.h"
#include "velaEmbed.h"
#include "velaFormat.h"
#include "velaIndex.h"
#include "velaLex.h"
#include "velaGraph.h"
#include "velaPipe.h"
#include "velaRing.h"
#include "velaTopK.h"
#include "velaVisQuery.h"
#include "velaVk.h"

#include <ctype.h>
#include <dirent.h>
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
    const char *bundlePath;
    const char *bundleHash;
    const char *textModelIdHex;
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
    uint32_t    figures;
    uint32_t    rrfK;
    int         visCenterMode; /* 0=auto, 1=on, 2=off */
    bool        rrf;
    bool        noVisual;
    bool        reportClamp;
    bool        chunks;
    bool        full;
    bool        interactive;
    bool        verbose;
    bool        compact;
    bool        hasQIdx;
    bool        denseOnly;
    bool        hybrid;
    bool        explain;
    bool        jsonOut;
    bool        plain;
    const char *filterExt;
    const char *filterPath;
    const char *filterKind;
    const char *filterNewer;
} Options;

typedef struct {
    int32_t     score;
    float       cosEst;
    float       rrfScore;
    uint64_t    origId;
    uint64_t    packedId;
    uint32_t    fileIdx;
    uint32_t    startLine;
    uint32_t    endLine;
    bool        isVis;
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
    VelaTopK   tk;
    uint8_t    query[VELA_MAX_DIM];
    float      queryScale;
    uint32_t   clampedDims;
    uint32_t   nProbe;
    uint32_t   nPages;
    uint32_t   nAll;
    uint32_t   nPass;
    DisplayHit allHits[VELA_MAX_TOPK];
    uint32_t   passIdx[VELA_MAX_TOPK];
    double     ivfMs;
    double     rerankMs;
    bool       ran;
} VisQueryResult;

typedef struct {
    Options         opt;
    VelaBundleHdr   bundle;
    bool            isBundle;
    uint8_t         expectedModelId[VELA_HASH_BYTES];
    bool            hasExpectedModelId;
    VelaMeta        meta;
    VelaIndex       idx;
    VelaDocs        docs;
    VelaLex         lex;
    bool            hasLex;
    VelaGraph       graph;
    bool            hasGraph;
    bool            graphTried;
    char            graphPath[PATH_MAX];
    VelaMeta        visMeta;
    VelaIndex       visIdx;
    VelaDocs        visDocs;
    VelaEmbedClient emb;
    VkCtx           ctx;
    VelaRing        ring;
    VelaVkEngine    vk;
    int             shardFd;
    int             visShardFd;
    int             rootFd;
    char            realRoot[PATH_MAX];
    bool            hasIdx;
    bool            hasDocs;
    bool            hasVis;
    bool            visHasIdx;
    bool            visHasDocs;
    uint64_t       *pages;
    uint32_t        pageCap;
    uint64_t       *visPages;
    uint32_t        visPageCap;
    QueryResult     last;
    VisQueryResult  lastVis;
    DisplayHit      rrfHits[VELA_MAX_TOPK];
    uint32_t        nRrfHits;
    VelaLexSearchRes lastLex;
    VelaFusedHit    fusedHits[VELA_MAX_TOPK];
    uint32_t        nFusedHits;
    char            lastQueryText[4096];
    VelaLexFilter   activeFilter;
    VelaFuseStats   fuseStats;
    bool            filterRelaxed;
    char            relaxedNote[128];
    uint32_t        nShownFigs;
    uint64_t        lastOpenedOrigId;
    const char     *lastOpenedPath;
    uint8_t         lastOpenedKind;
    bool            hasLastOpened;
    uint64_t        lastHddReadBytes;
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
    char visPath[proofPathCap];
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
        "usage: velaQuery (--index PREFIX [--anchor HEX64] | --bundle FILE.vbundle [--bundle-hash HEX64])\n"
        "         [--root-dir DIR | --source-root DIR] [--text-model-id HEX64]\n"
        "         [--text \"query\" | --fvec-file FILE.fvecs [--qidx N] | --interactive]\n"
        "         [--embed-url URL] [--model GGUF] [--llama-server BIN]\n"
        "         [--top K] [--nprobe P] [--figures N] [--rrf|--fuse] [--rrf-k K]\n"
        "         [--visual-center auto|on|off] [--no-visual] [--report-clamp]\n"
        "         [--chunks] [--full-scan] [--hybrid|--dense-only] [--explain] [--json] [--plain]\n"
        "         [--ext EXT] [--path SUB] [--kind src|md|pdf|csv|doc|img] [--newer YYYY-MM-DD]\n"
        "         [--compact] [--verbose] [--proof OUT.vprf]\n"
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
    /* Reserve 4 bytes for optional ".vis" sibling proof suffix (S-M9). */
    if (!cleanPath(path, proofPathCap - 4u)) return false;

    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;

    if (!*base || strcmp(base, ".") == 0 || strcmp(base, "..") == 0)
        return false;

    /* velaProofWriteEx appends .vis + .PID.SEQUENCE.tmp before rename. */
    return strlen(base) + 40u <= NAME_MAX;
}

static int parseOptions(int argc, char **argv, Options *o) {
    *o = (Options){
        .top = 5,
        .nProbe = 8,
        .figures = 3,
        .rrfK = 60,
        .visCenterMode = 0
    };

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];

        if (strcmp(arg, "--chunks") == 0) {
            o->chunks = true;
        } else if (strcmp(arg, "--full-scan") == 0) {
            o->full = true;
        } else if (strcmp(arg, "--rrf") == 0 || strcmp(arg, "--fuse") == 0) {
            o->rrf = true;
        } else if (strcmp(arg, "--no-visual") == 0) {
            o->noVisual = true;
        } else if (strcmp(arg, "--report-clamp") == 0) {
            o->reportClamp = true;
        } else if (strcmp(arg, "--interactive") == 0 ||
                   strcmp(arg, "-i") == 0) {
            o->interactive = true;
        } else if (strcmp(arg, "--compact") == 0) {
            o->compact = true;
        } else if (strcmp(arg, "--verbose") == 0 ||
                   strcmp(arg, "-v") == 0) {
            o->verbose = true;
        } else if (strcmp(arg, "--hybrid") == 0) {
            o->hybrid = true;
        } else if (strcmp(arg, "--dense-only") == 0) {
            o->denseOnly = true;
        } else if (strcmp(arg, "--explain") == 0) {
            o->explain = true;
        } else if (strcmp(arg, "--json") == 0) {
            o->jsonOut = true;
        } else if (strcmp(arg, "--plain") == 0) {
            o->plain = true;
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
            } else if (strcmp(arg, "--bundle") == 0) {
                if (o->bundlePath || !cleanPath(value, PATH_MAX)) return -1;
                o->bundlePath = value;
            } else if (strcmp(arg, "--bundle-hash") == 0) {
                if (o->bundleHash || !*value) return -1;
                o->bundleHash = value;
            } else if (strcmp(arg, "--text-model-id") == 0) {
                if (o->textModelIdHex || !*value) return -1;
                o->textModelIdHex = value;
            } else if (strcmp(arg, "--root-dir") == 0 ||
                       strcmp(arg, "--source-root") == 0) {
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
            } else if (strcmp(arg, "--figures") == 0) {
                if (parseU64Strict(value, &n) != 0 || n > 32u)
                    return -1;
                o->figures = (uint32_t)n;
            } else if (strcmp(arg, "--rrf-k") == 0) {
                if (parseU64Strict(value, &n) != 0 || n == 0 || n > 10000u)
                    return -1;
                o->rrfK = (uint32_t)n;
            } else if (strcmp(arg, "--visual-center") == 0) {
                if (strcmp(value, "auto") == 0) o->visCenterMode = 0;
                else if (strcmp(value, "on") == 0) o->visCenterMode = 1;
                else if (strcmp(value, "off") == 0) o->visCenterMode = 2;
                else return -1;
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
            } else if (strcmp(arg, "--ext") == 0) {
                if (!*value) return -1;
                o->filterExt = value;
            } else if (strcmp(arg, "--path") == 0 || strcmp(arg, "--dir") == 0) {
                if (!*value) return -1;
                o->filterPath = value;
            } else if (strcmp(arg, "--kind") == 0) {
                if (!*value) return -1;
                o->filterKind = value;
            } else if (strcmp(arg, "--newer") == 0) {
                if (!*value) return -1;
                o->filterNewer = value;
            } else {
                return -1;
            }
        }
    }

    if (o->hybrid && o->denseOnly) {
        fprintf(stderr, "[FAIL] Cannot combine --hybrid and --dense-only\n");
        return -1;
    }
    if (o->jsonOut && o->denseOnly) {
        fprintf(stderr, "[FAIL] --json requires hybrid mode (cannot combine with --dense-only)\n");
        return -1;
    }
    bool hasIdxArg = (o->prefix != NULL);
    bool hasBdlArg = (o->bundlePath != NULL);
    if (hasIdxArg == hasBdlArg) return -1;
    if (hasIdxArg && (!cleanPath(o->prefix, PATH_MAX) || o->bundleHash)) return -1;
    if (hasBdlArg && o->anchor) return -1;
    if ((o->text && o->fvec) ||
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

static void printSnippetStripped(const char *s) {
    if (!s) return;
    char disp[displayCap];
    velaStripProvenance(s, disp, sizeof(disp), NULL, NULL);
    printSanitized(disp);
}

static int makePath(char *out, size_t cap, const char *prefix,
                    const char *suffix) {
    size_t lp = strlen(prefix);
    size_t ls = strlen(suffix);
    if (lp >= cap || ls >= cap - lp) return -1;
    memcpy(out, prefix, lp);
    memcpy(out + lp, suffix, ls + 1u);
    return 0;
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
static bool validHitPathInDocs(const VelaDocs *docs, const DisplayHit *h) {
    if (!docs || !docs->strPool || !docs->filePathOff || !docs->chunks ||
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

static int openHitFileInDocs(const QuerySession *qs, const VelaDocs *docs,
                             const DisplayHit *h) {
    if (!validHitPathInDocs(docs, h)) return -1;

    const char *path = h->path;
    const char *rel = path;
    int base;

    if (qs->opt.rootDir) {
        if (qs->rootFd < 0) {
            if (initRoot((QuerySession *)qs) != 0) return -1;
        }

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

static void previewSingleHit(const QuerySession *qs, const VelaDocs *docs,
                             const DisplayHit *h) {
    int fd = openHitFileInDocs(qs, docs, h);
    if (fd < 0) {
        if (!gCancel) printf("[FAIL] Cannot open or unsafe path\n");
        return;
    }

    const char *ext = strrchr(h->path, '.');
    bool isPdf = ext && strcasecmp(ext, ".pdf") == 0;
    bool isImg = ext && (strcasecmp(ext, ".png") == 0 ||
                         strcasecmp(ext, ".jpg") == 0 ||
                         strcasecmp(ext, ".jpeg") == 0 ||
                         strcasecmp(ext, ".webp") == 0);
    bool csv = ext && (strcasecmp(ext, ".csv") == 0 ||
                       strcasecmp(ext, ".tsv") == 0);
    bool extracted = isPdf || (ext && (strcasecmp(ext, ".docx") == 0 ||
                                       strcasecmp(ext, ".pptx") == 0));

    uint64_t limit = extracted ? (512u * 1024u * 1024u)
                   : (isImg || csv) ? (64u * 1024u * 1024u)
                   : (4u * 1024u * 1024u);
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size < 0 || (uint64_t)st.st_size > limit) {
        close(fd);
        printf("[FAIL] Preview requires a regular file within the size limit\n");
        return;
    }

    printf("--- ");
    printSanitized(h->path);
    if (h->startLine) {
        if (isPdf && h->startLine == h->endLine)
            printf(" (page %u)", h->startLine);
        else
            printf(":%u-%u", h->startLine, h->endLine);
    }
    printf(" ---\n");

    if (h->isVis) {
        int vrc = velaOpenVisualVerifyFd(fd, h->startLine, h->snippet, &gCancel, stdout);
        close(fd);
        if (vrc == -1 && !gCancel)
            printf("[FAIL] Visual provenance verification failed\n");
        printf("--- end ---\n");
        return;
    }

    if (isPdf && h->startLine >= 1u && h->startLine == h->endLine) {
        int prc = velaOpenPdfPageFd(fd, h->startLine, &gCancel, stdout);
        close(fd);
        if (prc == -1 && !gCancel) {
            printf("  ");
            printSnippetStripped(h->snippet);
            putchar('\n');
        }
        printf("--- end ---\n");
        return;
    }

    if (extracted || !h->startLine) {
        close(fd);
        printf("  ");
        printSnippetStripped(h->snippet);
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

static bool useHybridMode(const QuerySession *qs);

static void previewHitSource(const QuerySession *qs, uint32_t index) {
    if (useHybridMode(qs) && qs->nFusedHits > 0u) {
        if (!index || index > qs->nFusedHits) {
            printf("No result #%u (1..%u).\n", index, qs->nFusedHits);
            return;
        }
        const VelaFusedHit *fh = &qs->fusedHits[index - 1u];
        DisplayHit h = {
            .origId = fh->origId, .fileIdx = fh->fileIdx,
            .startLine = fh->startLine, .endLine = fh->endLine,
            .isVis = fh->isVis, .path = fh->path, .snippet = fh->snippet
        };
        previewSingleHit(qs, fh->isVis ? &qs->visDocs : &qs->docs, &h);
        return;
    }
    if (qs->opt.rrf && qs->nRrfHits > 0u) {
        if (!index || index > qs->nRrfHits) {
            printf("No RRF result #%u to open (1..%u).\n", index, qs->nRrfHits);
            return;
        }
        const DisplayHit *h = &qs->rrfHits[index - 1u];
        previewSingleHit(qs, h->isVis ? &qs->visDocs : &qs->docs, h);
        return;
    }
    if (!qs->hasDocs || !qs->last.tk.items || !index || index > qs->last.nHits) {
        printf("No result #%u to open (run a query first).\n", index);
        return;
    }
    previewSingleHit(qs, &qs->docs, &qs->last.hits[index - 1u]);
}

static bool parseStrictIsoDate(const char *s, size_t len, uint64_t *outEpoch) {
    if (!s || len != 10u || s[4] != '-' || s[7] != '-') return false;
    for (size_t i = 0; i < 10u; i++) {
        if (i == 4u || i == 7u) continue;
        if (!isdigit((unsigned char)s[i])) return false;
    }
    int yr = (s[0]-'0')*1000 + (s[1]-'0')*100 + (s[2]-'0')*10 + (s[3]-'0');
    int mo = (s[5]-'0')*10 + (s[6]-'0');
    int dy = (s[8]-'0')*10 + (s[9]-'0');
    if (yr < 1970 || yr > 2100 || mo < 1 || mo > 12 || dy < 1) return false;
    static const int kDim[12] = { 31,28,31,30,31,30,31,31,30,31,30,31 };
    int maxD = kDim[mo - 1];
    if (mo == 2 && ((yr % 4 == 0 && yr % 100 != 0) || (yr % 400 == 0))) maxD = 29;
    if (dy > maxD) return false;
    struct tm tmv = {0};
    tmv.tm_year = yr - 1900;
    tmv.tm_mon  = mo - 1;
    tmv.tm_mday = dy;
    time_t ep = timegm(&tmv);
    if (ep < 0) return false;
    *outEpoch = (uint64_t)ep;
    return true;
}

static int8_t parseKindToken(const char *s) {
    if (!s || !*s) return -1;
    if (strcasecmp(s, "src") == 0 || strcasecmp(s, "code") == 0 || strcasecmp(s, "text") == 0)
        return (int8_t)VELA_LEX_KIND_TEXT;
    if (strcasecmp(s, "md") == 0 || strcasecmp(s, "markdown") == 0)
        return (int8_t)VELA_LEX_KIND_MD;
    if (strcasecmp(s, "pdf") == 0)
        return (int8_t)VELA_LEX_KIND_PDF;
    if (strcasecmp(s, "csv") == 0 || strcasecmp(s, "tsv") == 0)
        return (int8_t)VELA_LEX_KIND_CSV;
    if (strcasecmp(s, "doc") == 0 || strcasecmp(s, "docx") == 0 || strcasecmp(s, "pptx") == 0)
        return (int8_t)VELA_LEX_KIND_DOCX;
    if (strcasecmp(s, "img") == 0 || strcasecmp(s, "fig") == 0 || strcasecmp(s, "image") == 0)
        return (int8_t)VELA_LEX_KIND_IMG;
    return -1;
}

static bool filterActive(const VelaLexFilter *flt) {
    return flt && (flt->ext[0] != '\0' || flt->pathSub[0] != '\0' || flt->kind >= 0 || flt->hasNewer || flt->nNeg > 0u);
}

static bool parseQueryFilters(const char *rawQuery, const Options *opt,
                              VelaLexFilter *outFlt, char *cleanQuery, size_t cleanCap) {
    memset(outFlt, 0, sizeof(*outFlt));
    outFlt->kind = -1;
    if (opt->filterExt)  snprintf(outFlt->ext, sizeof(outFlt->ext), "%s", opt->filterExt);
    if (opt->filterPath) {
        if (strlen(opt->filterPath) >= sizeof(outFlt->pathSub)) {
            fprintf(stderr, "[FAIL] --path is longer than %zu bytes\n",
                    sizeof(outFlt->pathSub) - 1u);
            return false;
        }
        snprintf(outFlt->pathSub, sizeof(outFlt->pathSub), "%s", opt->filterPath);
    }
    if (opt->filterKind) {
        outFlt->kind = parseKindToken(opt->filterKind);
        if (outFlt->kind < 0) {
            fprintf(stderr, "[FAIL] Invalid --kind (expected src|md|pdf|csv|doc|img): %s\n", opt->filterKind);
            return false;
        }
    }
    if (opt->filterNewer) {
        if (!parseStrictIsoDate(opt->filterNewer, strlen(opt->filterNewer), &outFlt->newerThan)) {
            fprintf(stderr, "[FAIL] Invalid --newer date (expected YYYY-MM-DD): %s\n", opt->filterNewer);
            return false;
        }
        outFlt->hasNewer = true;
    }

    if (!rawQuery) { cleanQuery[0] = '\0'; return true; }
    size_t pos = 0;
    cleanQuery[0] = '\0';
    size_t i = 0, len = strlen(rawQuery);
    bool inQuote = false;
    while (i < len) {
        while (i < len && isspace((unsigned char)rawQuery[i])) i++;
        if (i >= len) break;
        size_t s = i;
        while (i < len) {
            if (rawQuery[i] == '"') inQuote = !inQuote;
            else if (!inQuote && isspace((unsigned char)rawQuery[i])) break;
            i++;
        }
        size_t tl = i - s;
        if (tl == 0u) continue;
        bool consumed = false;
        if (rawQuery[s] != '"') {
            if (tl > 4u && strncasecmp(rawQuery + s, "ext:", 4u) == 0) {
                size_t vl = tl - 4u;
                if (vl < sizeof(outFlt->ext)) {
                    memcpy(outFlt->ext, rawQuery + s + 4u, vl);
                    outFlt->ext[vl] = '\0';
                    consumed = true;
                }
            } else if (tl > 5u && strncasecmp(rawQuery + s, "path:", 5u) == 0) {
                size_t vl = tl - 5u;
                if (vl >= sizeof(outFlt->pathSub)) {
                    fprintf(stderr, "[FAIL] path: filter is longer than %zu bytes\n",
                            sizeof(outFlt->pathSub) - 1u);
                    return false;
                }
                memcpy(outFlt->pathSub, rawQuery + s + 5u, vl);
                outFlt->pathSub[vl] = '\0';
                consumed = true;
            } else if (tl > 4u && strncasecmp(rawQuery + s, "dir:", 4u) == 0) {
                size_t vl = tl - 4u;
                if (vl >= sizeof(outFlt->pathSub)) {
                    fprintf(stderr, "[FAIL] dir: filter is longer than %zu bytes\n",
                            sizeof(outFlt->pathSub) - 1u);
                    return false;
                }
                memcpy(outFlt->pathSub, rawQuery + s + 4u, vl);
                outFlt->pathSub[vl] = '\0';
                consumed = true;
            } else if (tl > 5u && strncasecmp(rawQuery + s, "kind:", 5u) == 0) {
                char kb[32];
                size_t vl = tl - 5u;
                if (vl < sizeof(kb)) {
                    memcpy(kb, rawQuery + s + 5u, vl);
                    kb[vl] = '\0';
                    int8_t kv = parseKindToken(kb);
                    if (kv < 0) {
                        fprintf(stderr, "[FAIL] Invalid kind:%s (expected src|md|pdf|csv|doc|img)\n", kb);
                        return false;
                    }
                    outFlt->kind = kv;
                    consumed = true;
                }
            } else if (tl >= 6u && strncasecmp(rawQuery + s, "newer:", 6u) == 0) {
                if (!parseStrictIsoDate(rawQuery + s + 6u, tl - 6u, &outFlt->newerThan)) {
                    fprintf(stderr, "[FAIL] Invalid newer:YYYY-MM-DD date token\n");
                    return false;
                }
                outFlt->hasNewer = true;
                consumed = true;
            } else if (rawQuery[s] == '-' && tl >= 3u && rawQuery[s + 1u] != '-' && outFlt->nNeg < 8u) {
                size_t vl = tl - 1u;
                bool allDigits = true;
                for (size_t k = 0; k < vl; k++) {
                    if (!isdigit((unsigned char)rawQuery[s + 1u + k])) { allDigits = false; break; }
                }
                if (!allDigits && vl < VELA_LEX_TERM_CAP) {
                    for (size_t k = 0; k < vl; k++) {
                        outFlt->negTerms[outFlt->nNeg][k] = (char)tolower((unsigned char)rawQuery[s + 1u + k]);
                    }
                    outFlt->negTerms[outFlt->nNeg][vl] = '\0';
                    outFlt->nNeg++;
                    consumed = true;
                }
            }
        }
        if (!consumed) {
            if (pos > 0u && pos + 1u < cleanCap) cleanQuery[pos++] = ' ';
            size_t cp = (tl < cleanCap - pos - 1u) ? tl : (cleanCap - pos - 1u);
            memcpy(cleanQuery + pos, rawQuery + s, cp);
            pos += cp;
            cleanQuery[pos] = '\0';
        }
    }
    if (cleanQuery[0] == '\0') {
        fprintf(stderr, "[FAIL] Query contains only filters; provide search terms\n");
        return false;
    }
    return true;
}

static void printBodySanitized(const char *s, size_t len, bool preserveNewlines) {
    for (size_t i = 0; i < len;) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\n') { putchar(preserveNewlines ? '\n' : ' '); i++; }
        else if (c == '\r') { i++; }
        else if (c == '\t') { putchar(' '); i++; }
        else if (c < 0x20u || c == 0x7fu) { i++; }
        else if (c < 0x80u) { putchar((char)c); i++; }
        else if ((c & 0xE0u) == 0xC0u && c >= 0xC2u && i + 1u < len &&
                 ((unsigned char)s[i + 1u] & 0xC0u) == 0x80u) {
            if (!(c == 0xC2u && (unsigned char)s[i + 1u] <= 0x9Fu)) {
                putchar((char)c); putchar((char)s[i + 1u]);
            }
            i += 2u;
        } else if ((c & 0xF0u) == 0xE0u && i + 2u < len &&
                   ((unsigned char)s[i + 1u] & 0xC0u) == 0x80u &&
                   ((unsigned char)s[i + 2u] & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(c & 0x0Fu) << 12) | ((uint32_t)((unsigned char)s[i + 1u] & 0x3Fu) << 6) |
                          (uint32_t)((unsigned char)s[i + 2u] & 0x3Fu);
            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                fwrite(s + i, 1u, 3u, stdout);
            }
            i += 3u;
        } else if ((c & 0xF8u) == 0xF0u && c <= 0xF4u && i + 3u < len &&
                   ((unsigned char)s[i + 1u] & 0xC0u) == 0x80u &&
                   ((unsigned char)s[i + 2u] & 0xC0u) == 0x80u &&
                   ((unsigned char)s[i + 3u] & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(c & 0x07u) << 18) | ((uint32_t)((unsigned char)s[i + 1u] & 0x3Fu) << 12) |
                          ((uint32_t)((unsigned char)s[i + 2u] & 0x3Fu) << 6) | (uint32_t)((unsigned char)s[i + 3u] & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                fwrite(s + i, 1u, 4u, stdout);
            }
            i += 4u;
        } else {
            i++;
        }
    }
}

static void renderNvmeCachedChunk(const QuerySession *qs, uint64_t origId,
                                  const char *path, uint8_t kind,
                                  uint32_t startLine, uint32_t endLine,
                                  const uint64_t *extraIds, uint32_t extraCount,
                                  uint32_t indexOpt) {
    char *body = NULL;
    size_t blen = 0;
    if (velaLexGetBody(&qs->lex, (uint32_t)origId, &body, &blen) != 0 || !body) {
        printf("[NOTE] Chunk origId=%llu not in NVMe text cache.\n", (unsigned long long)origId);
        return;
    }
    bool tty = !qs->opt.plain && isatty(STDOUT_FILENO) != 0;
    bool plainBr = qs->opt.plain || !tty;

    printf("--- [NVMe cache] ");
    printSanitized(path ? path : "");
    if (kind == VELA_LEX_KIND_PDF && startLine) printf(" (page %u)", startLine);
    else if (startLine) printf(":%u-%u", startLine, endLine);
    printf(" ---\n");

    uint32_t ln = startLine ? startLine : 1u;
    bool lineMode = (kind == VELA_LEX_KIND_TEXT || kind == VELA_LEX_KIND_MD || kind == VELA_LEX_KIND_CSV);
    const VelaLexSearchRes *lr = (qs->lastLex.nQTerms > 0u) ? &qs->lastLex : NULL;
    if (lineMode) {
        size_t i = 0;
        while (i < blen) {
            size_t ls = i;
            while (i < blen && body[i] != '\n') i++;
            size_t ll = i - ls;
            while (ll > 0u && body[ls + ll - 1u] == '\r') ll--;
            char hbuf[2048];
            velaLexHighlightLine(body + ls, ll, lr, tty, plainBr, hbuf, sizeof(hbuf));
            printf("%5u | %s\n", ln++, hbuf);
            if (i < blen && body[i] == '\n') i++;
        }
    } else {
        char hbuf[4096];
        size_t show = blen < 3800u ? blen : 3800u;
        velaLexHighlightLine(body, show, lr, tty, plainBr, hbuf, sizeof(hbuf));
        printf("%s%s\n", hbuf, blen > show ? "..." : "");
    }
    free(body);

    for (uint32_t e = 0; e < extraCount; e++) {
        uint64_t eid = extraIds[e];
        char *eb = NULL; size_t ebl = 0;
        uint32_t es = 0, ee = 0;
        (void)velaDocsGetChunk(&qs->docs, eid, NULL, NULL, &es, &ee, NULL);
        if (velaLexGetBody(&qs->lex, (uint32_t)eid, &eb, &ebl) == 0 && eb) {
            printf("--- [+hit %s%u] ---\n", kind == VELA_LEX_KIND_PDF ? "p." : "L", es);
            printBodySanitized(eb, ebl, true);
            putchar('\n');
            free(eb);
        }
    }
    if (indexOpt > 0u) {
        printf("--- end (/next, /prev in file | /source %u for raw file on disk) ---\n", indexOpt);
    } else {
        printf("--- end (/next, /prev in file) ---\n");
    }
}

static void previewHitFile(QuerySession *qs, uint32_t index) {
    if (useHybridMode(qs) && qs->nFusedHits > 0u) {
        if (!index || index > qs->nFusedHits) {
            printf("No result #%u (1..%u).\n", index, qs->nFusedHits);
            return;
        }
        const VelaFusedHit *fh = &qs->fusedHits[index - 1u];
        if (fh->isVis) {
            printf("--- [NVMe figure cache] ");
            printSanitized(fh->path ? fh->path : "");
            if (fh->startLine) printf(" (page %u)", fh->startLine);
            printf(" [cos=%.3f] ---\n  ", (double)fh->cosEst);
            printSnippetStripped(fh->snippet ? fh->snippet : "");
            printf("\n--- end (use /source %u to verify raw figure on disk) ---\n", index);
            return;
        }
        if (qs->hasLex) {
            renderNvmeCachedChunk(qs, fh->origId, fh->path, fh->kind,
                                  fh->startLine, fh->endLine,
                                  fh->extraChunkIds, fh->extraCount, index);
            qs->lastOpenedOrigId = fh->origId;
            qs->lastOpenedPath   = fh->path;
            qs->lastOpenedKind   = fh->kind;
            qs->hasLastOpened    = (fh->path != NULL);
            return;
        }
        printf("[NOTE] Result #%u not in NVMe text cache (use /source %u to read raw file on disk).\n",
               index, index);
        return;
    }
    const DisplayHit *dh = NULL;
    if (qs->opt.rrf && qs->nRrfHits > 0u) {
        if (!index || index > qs->nRrfHits) {
            printf("No RRF result #%u to open (1..%u).\n", index, qs->nRrfHits);
            return;
        }
        dh = &qs->rrfHits[index - 1u];
    } else {
        if (!qs->hasDocs || !qs->last.tk.items || !index || index > qs->last.nHits) {
            printf("No result #%u to open (run a query first).\n", index);
            return;
        }
        dh = &qs->last.hits[index - 1u];
    }
    if (dh && !dh->isVis && qs->hasLex) {
        uint8_t knd = (dh->origId < qs->lex.hdr.nChunks)
            ? qs->lex.docs[dh->origId].kind
            : (uint8_t)velaLexInferKind(dh->path, dh->startLine, dh->endLine);
        renderNvmeCachedChunk(qs, dh->origId, dh->path, knd,
                              dh->startLine, dh->endLine, NULL, 0u, index);
        qs->lastOpenedOrigId = dh->origId;
        qs->lastOpenedPath   = dh->path;
        qs->lastOpenedKind   = knd;
        qs->hasLastOpened    = (dh->path != NULL);
        return;
    }
    printf("[NOTE] Result #%u not in NVMe text cache (use /source %u to read raw file on disk).\n",
           index, index);
}

static void stepOpenedChunk(QuerySession *qs, int delta) {
    if (!qs->hasLastOpened || !qs->lastOpenedPath || !qs->hasDocs || !qs->hasLex) {
        printf("Open a text result with /open N first before /next or /prev.\n");
        return;
    }
    if ((delta < 0 && qs->lastOpenedOrigId == 0u) ||
        (delta > 0 && qs->lastOpenedOrigId + 1u >= qs->docs.hdr.nChunks)) {
        printf("At boundary of file (no further chunk).\n");
        return;
    }
    uint64_t nextId = (delta < 0) ? (qs->lastOpenedOrigId - 1u) : (qs->lastOpenedOrigId + 1u);
    const char *np = NULL;
    uint32_t ns = 0, ne = 0;
    if (velaDocsGetChunk(&qs->docs, nextId, NULL, &np, &ns, &ne, NULL) != 0 ||
        !np || strcmp(np, qs->lastOpenedPath) != 0) {
        printf("At %s of file ", delta < 0 ? "start" : "end");
        printSanitized(qs->lastOpenedPath);
        putchar('\n');
        return;
    }
    renderNvmeCachedChunk(qs, nextId, np, qs->lastOpenedKind, ns, ne, NULL, 0u, 0u);
    qs->lastOpenedOrigId = nextId;
}

static void previewFigureHit(const QuerySession *qs, uint32_t figIndex) {
    if (!qs->hasVis || !qs->visHasDocs || !qs->lastVis.ran ||
        !figIndex || figIndex > qs->nShownFigs) {
        printf("No figure F%u displayed (1..%u).\n", figIndex, qs->nShownFigs);
        return;
    }
    const DisplayHit *h = &qs->lastVis.allHits[qs->lastVis.passIdx[figIndex - 1u]];
    previewSingleHit(qs, &qs->visDocs, h);
}

static int openEmbedding(QuerySession *qs) {
    if (qs->emb.initialized) return gCancel ? -2 : 0;

    int rc = velaEmbedOpenEx(qs->opt.url, qs->opt.model,
                             qs->opt.server, &gCancel, &qs->emb);
    if (rc != 0) return rc;

    if (qs->hasExpectedModelId) {
        uint8_t liveId[VELA_HASH_BYTES];
        int frc = velaEmbedFingerprint(&qs->emb, qs->meta.hdr.dim, liveId);
        if (frc == -2 || gCancel) {
            velaEmbedClose(&qs->emb);
            return -2;
        }
        if (frc != 0 || !sha256Equal(liveId, qs->expectedModelId)) {
            fprintf(stderr,
                    "[FAIL] Query embedder modelId mismatch against pinned bundle textModelId\n");
            velaEmbedClose(&qs->emb);
            return -1;
        }
    }
    return 0;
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

    if (qs->hasDocs && (!qs->opt.chunks || filterActive(&qs->activeFilter))) k *= 8u;
    if (filterActive(&qs->activeFilter)) k = VELA_MAX_TOPK;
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

            if (filterActive(&qs->activeFilter)) {
                bool known = qs->hasLex && hit.origId < qs->lex.hdr.nChunks;
                uint8_t kind = known ? qs->lex.docs[hit.origId].kind : UINT8_MAX;
                if (!velaLexMatchFilter(known ? &qs->lex : NULL, &qs->docs, hit.origId, false,
                                        kind, hit.path, &qs->activeFilter)) {
                    continue;
                }
            }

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

    /* Zero hits is fine when a filter is active */
    return (r->nHits || filterActive(&qs->activeFilter)) ? 0 : -1;
}

static const char *formatName(const QuerySession *qs) {
    return qs->meta.hdr.fmt == VELA_FMT_INT4 ? "int4" : "int8";
}

static const char *modeName(const QuerySession *qs) {
    if (!qs->hasDocs) return "vecs";
    return qs->opt.chunks ? "chunks" : "files";
}

static int rerankVis(QuerySession *qs, VisQueryResult *vr, uint32_t k,
                     const char *proof) {
    if (gCancel) return -2;
    if (!qs->hasVis || !k || k > VELA_MAX_TOPK || !qs->visPages) return -1;

    if (velaTopKInit(&vr->tk, k) != 0) return -1;

    uint64_t t0 = nowMonoNs();
    int rc = -1;

    if (vr->nProbe != 0u) {
        if (!qs->visHasIdx || vr->nProbe > qs->visIdx.hdr.nBuckets ||
            velaIndexSelectPages(&qs->visIdx, vr->query, vr->nProbe,
                                 qs->visPages, qs->visPageCap, &vr->nPages) != 0 ||
            vr->nPages == 0u || vr->nPages > qs->visPageCap)
            return gCancel ? -2 : -1;
    } else {
        if (qs->visMeta.hdr.nPages > UINT32_MAX) return -1;
        vr->nPages = (uint32_t)qs->visMeta.hdr.nPages;
        if (proof) {
            if (vr->nPages > qs->visPageCap) return -1;
            for (uint32_t i = 0; i < vr->nPages; i++) qs->visPages[i] = i;
        }
    }

    uint64_t t1 = nowMonoNs();
    if (gCancel) return -2;

    if (vr->nProbe != 0u) {
        rc = velaPipeCandRerankEx(&qs->vk, &qs->ring, qs->visShardFd,
                                  &qs->visMeta, proof ? &qs->visIdx : NULL,
                                  proof ? vr->nProbe : 0u,
                                  qs->visPages, vr->nPages, vr->query,
                                  k, proof, &vr->tk);
    } else if (proof) {
        rc = velaPipeCandRerank(&qs->vk, &qs->ring, qs->visShardFd,
                                &qs->visMeta, qs->visPages, vr->nPages,
                                vr->query, k, proof, &vr->tk);
    } else {
        const VelaPipeHooks hooks = { .onThreadEnter = workerEnter };
        rc = velaPipeScanRerankEx(&qs->vk, &qs->ring, qs->visShardFd,
                                  &qs->visMeta, vr->query, 1u, k,
                                  2, true, &hooks, &vr->tk, NULL);
    }

    uint64_t t2 = nowMonoNs();
    if (gCancel) return -2;
    if (rc != 0 || !vr->tk.items || vr->tk.count == 0u ||
        vr->tk.count > vr->tk.cap || vr->tk.cap != k)
        return -1;

    vr->ivfMs = (double)(t1 - t0) * 1e-6;
    vr->rerankMs = (double)(t2 - t1) * 1e-6;
    return 0;
}

static int collectVisHits(const QuerySession *qs, VisQueryResult *vr) {
    float tau = qs->isBundle ? qs->bundle.visCosTau : -1.0f;
    for (uint32_t i = 0; i < vr->tk.count && vr->nAll < VELA_MAX_TOPK; i++) {
        if (gCancel) return -2;
        const RankItem *item = &vr->tk.items[i];
        if (item->docId >= qs->visMeta.hdr.nVecs) return -1;

        DisplayHit hit = {
            .score = item->score,
            .cosEst = velaVisCosEst(item->score, vr->queryScale, qs->visMeta.hdr.scale),
            .packedId = item->docId,
            .origId = velaIndexOrigId(&qs->visIdx, item->docId),
            .isVis = true
        };
        if (hit.origId >= qs->visMeta.hdr.nVecs) return -1;

        if (qs->visHasDocs) {
            if (velaDocsGetChunk(&qs->visDocs, hit.origId, &hit.fileIdx,
                                 &hit.path, &hit.startLine, &hit.endLine,
                                 &hit.snippet) != 0 ||
                !hit.path || !hit.snippet ||
                hit.fileIdx >= qs->visDocs.hdr.nFiles)
                return -1;
            if (!velaLexPathMatches(hit.path, qs->activeFilter.pathSub,
                                    qs->activeFilter.pathPrefix)) {
                continue;
            }
        }
        uint32_t pos = vr->nAll++;
        vr->allHits[pos] = hit;
        if (isfinite(hit.cosEst) && hit.cosEst >= tau - 1e-6f) {
            vr->passIdx[vr->nPass++] = pos;
        }
    }
    return 0;
}

static uint64_t rrfPageKey(const char *path, uint32_t page) {
    if (!path || !path[0]) return 0u;
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)path; *p; p++) {
        h ^= (uint64_t)*p;
        h *= 1099511628211ULL;
    }
    h ^= 0xffULL;
    h *= 1099511628211ULL;
    h ^= (uint64_t)page;
    h *= 1099511628211ULL;
    return h ? h : 1u;
}

static void buildRrfDisplay(QuerySession *qs) {
    qs->nRrfHits = 0u;
    if (!qs->opt.rrf || !qs->lastVis.ran) return;

    uint64_t tIds[VELA_MAX_TOPK], vIds[VELA_MAX_TOPK];
    uint64_t tKeys[VELA_MAX_TOPK], vKeys[VELA_MAX_TOPK];
    float vCos[VELA_MAX_TOPK];
    for (uint32_t i = 0; i < qs->last.nHits; i++) {
        tIds[i] = qs->last.hits[i].origId;
        tKeys[i] = rrfPageKey(qs->last.hits[i].path, qs->last.hits[i].startLine);
    }
    for (uint32_t i = 0; i < qs->lastVis.nAll; i++) {
        vIds[i] = qs->lastVis.allHits[i].origId;
        vKeys[i] = rrfPageKey(qs->lastVis.allHits[i].path, qs->lastVis.allHits[i].startLine);
        vCos[i] = qs->lastVis.allHits[i].cosEst;
    }

    /* Fuse matching (path, page) additively and weight standalone tau-passing visual hits (S-M2). */
    VelaRrfItem fused[VELA_MAX_TOPK];
    uint32_t nf = velaRrfFuseKeyed(tIds, tKeys, qs->last.nHits,
                                   vIds, vKeys, vCos, qs->lastVis.nAll,
                                   qs->bundle.visCosTau, qs->opt.rrfK,
                                   1.0f, 0.96f, fused, qs->opt.top);
    for (uint32_t i = 0; i < nf; i++) {
        DisplayHit h = fused[i].isVis
            ? qs->lastVis.allHits[fused[i].index]
            : qs->last.hits[fused[i].index];
        h.rrfScore = fused[i].rrfScore;
        if (fused[i].cosEst > h.cosEst) h.cosEst = fused[i].cosEst;
        qs->rrfHits[qs->nRrfHits++] = h;
    }
}


static uint64_t readHddReadBytes(void) {
    uint64_t totalSectors = 0;
    DIR *dir = opendir("/sys/block");
    if (!dir) return 0ULL;
    struct dirent *ent;
    while ((ent = readdir(dir)) != NULL) {
        const char *name = ent->d_name;
        if (name[0] == '.' || strncmp(name, "loop", 4) == 0 ||
            strncmp(name, "ram", 3) == 0 || strncmp(name, "nvme", 4) == 0) {
            continue;
        }
        char rotPath[PATH_MAX], statPath[PATH_MAX];
        if (snprintf(rotPath, sizeof(rotPath), "/sys/block/%s/queue/rotational", name) >= (int)sizeof(rotPath) ||
            snprintf(statPath, sizeof(statPath), "/sys/block/%s/stat", name) >= (int)sizeof(statPath)) {
            continue;
        }
        int rfd = open(rotPath, O_RDONLY | O_CLOEXEC);
        if (rfd < 0) continue;
        char rbuf[16];
        ssize_t rn = read(rfd, rbuf, sizeof(rbuf) - 1u);
        close(rfd);
        if (rn <= 0 || rbuf[0] != '1') continue;

        int sfd = open(statPath, O_RDONLY | O_CLOEXEC);
        if (sfd < 0) continue;
        char sbuf[512];
        ssize_t sn = read(sfd, sbuf, sizeof(sbuf) - 1u);
        close(sfd);
        if (sn <= 0) continue;
        sbuf[sn] = '\0';
        unsigned long long rIos = 0, rMrg = 0, rSec = 0;
        if (sscanf(sbuf, " %llu %llu %llu", &rIos, &rMrg, &rSec) == 3) {
            totalSectors += (uint64_t)rSec;
        }
    }
    closedir(dir);
    return totalSectors * 512ULL;
}

static void printJsonEscaped(const char *s) {
    if (!s) { fputs("null", stdout); return; }
    putchar('"');
    const unsigned char *p = (const unsigned char *)s;
    while (*p) {
        unsigned char c = *p;
        if (c == '"' || c == '\\') { putchar('\\'); putchar((char)c); p++; }
        else if (c == '\n') { fputs("\\n", stdout); p++; }
        else if (c == '\r') { fputs("\\r", stdout); p++; }
        else if (c == '\t') { fputs("\\t", stdout); p++; }
        else if (c < 0x20u || c == 0x7fu) { printf("\\u%04x", (unsigned)c); p++; }
        else if (c < 0x80u) { putchar((char)c); p++; }
        else {
            size_t seq = 0;
            if ((c & 0xE0u) == 0xC0u && c >= 0xC2u && p[1] && (p[1] & 0xC0u) == 0x80u) seq = 2u;
            else if ((c & 0xF0u) == 0xE0u && p[1] && p[2] && (p[1] & 0xC0u) == 0x80u && (p[2] & 0xC0u) == 0x80u) {
                uint32_t cp = ((uint32_t)(c & 0x0Fu) << 12) | ((uint32_t)(p[1] & 0x3Fu) << 6) | (uint32_t)(p[2] & 0x3Fu);
                if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) seq = 3u;
            } else if ((c & 0xF8u) == 0xF0u && c <= 0xF4u &&
                       p[1] && p[2] && p[3] && (p[1] & 0xC0u) == 0x80u && (p[2] & 0xC0u) == 0x80u && (p[3] & 0xC0u) == 0x80u) {
                uint32_t cp = ((uint32_t)(c & 0x07u) << 18) | ((uint32_t)(p[1] & 0x3Fu) << 12) |
                              ((uint32_t)(p[2] & 0x3Fu) << 6) | (uint32_t)(p[3] & 0x3Fu);
                if (cp >= 0x10000u && cp <= 0x10FFFFu) seq = 4u;
            }
            if (seq > 0u) {
                fwrite(p, 1u, seq, stdout);
                p += seq;
            } else {
                fputs("\\uFFFD", stdout);
                p++;
            }
        }
    }
    putchar('"');
}

static bool useHybridMode(const QuerySession *qs) {
    if (!qs->hasLex || qs->opt.denseOnly) return false;
    if (qs->lastQueryText[0] == '\0') return false;
    /* Filters need hybrid mode, dense-only compact cannot filter before ranking */
    if (!qs->opt.interactive && qs->opt.compact && !qs->opt.hybrid && !qs->opt.jsonOut &&
        !qs->opt.explain && !filterActive(&qs->activeFilter)) {
        return false;
    }
    return true;
}

static void printHybridJson(const QuerySession *qs, double embedMs) {
    double visMs = qs->lastVis.ran ? (qs->lastVis.ivfMs + qs->lastVis.rerankMs) : 0.0;
    double totalMs = embedMs + qs->last.ivfMs + qs->last.rerankMs + qs->lastLex.elapsedMs +
                     visMs + qs->fuseStats.fuseMs;
    printf("{\"query\":");
    printJsonEscaped(qs->lastQueryText);
    printf(",\"query_class\":\"%s\",\"missed_exact\":%s,\"low_confidence\":%s,"
           "\"relaxed\":%s,\"grouped\":%s,\"near_dups_collapsed\":%u,"
           "\"embed_ms\":%.2f,\"lex_ms\":%.2f,\"ivf_ms\":%.2f,\"rerank_ms\":%.2f,"
           "\"vis_ms\":%.2f,\"fuse_ms\":%.2f,\"total_ms\":%.2f,"
           "\"timing\":{\"embed_ms\":%.2f,\"lex_ms\":%.2f,\"ivf_ms\":%.2f,"
           "\"rerank_ms\":%.2f,\"vis_ms\":%.2f,\"fuse_ms\":%.2f,\"total_ms\":%.2f},"
           "\"hdd_read_bytes\":%llu,\"results\":[",
           velaLexQueryClassName(qs->lastLex.qClass),
           qs->lastLex.missedExact ? "true" : "false",
           qs->fuseStats.lowConfidence ? "true" : "false",
           qs->filterRelaxed ? "true" : "false",
           qs->opt.chunks ? "false" : "true",
           qs->fuseStats.nNearDupsCollapsed,
           embedMs, qs->lastLex.elapsedMs, qs->last.ivfMs, qs->last.rerankMs,
           visMs, qs->fuseStats.fuseMs, totalMs,
           embedMs, qs->lastLex.elapsedMs, qs->last.ivfMs, qs->last.rerankMs,
           visMs, qs->fuseStats.fuseMs, totalMs,
           (unsigned long long)qs->lastHddReadBytes);

    for (uint32_t i = 0; i < qs->nFusedHits; i++) {
        const VelaFusedHit *h = &qs->fusedHits[i];
        if (i > 0u) putchar(',');
        char *body = NULL;
        size_t blen = 0;
        char win[2048] = {0};
        if (!h->isVis && qs->hasLex && velaLexGetBody(&qs->lex, (uint32_t)h->origId, &body, &blen) == 0 && body) {
            velaLexFormatWindow(body, blen, h->kind, h->startLine, &qs->lastLex, false, true, win, sizeof(win));
            free(body);
        } else if (h->snippet) {
            snprintf(win, sizeof(win), "%s", h->snippet);
        }
        printf("{\"rank\":%u,\"orig_id\":%llu,\"path\":", i + 1u, (unsigned long long)h->origId);
        printJsonEscaped(h->path);
        printf(",\"kind\":\"%s\",\"start_line\":%u,\"end_line\":%u,"
               "\"exact\":%s,\"exact_mask\":%u,\"more_in_file\":%u,\"near_dups\":%u,",
               velaLexKindTag(h->kind), h->startLine, h->endLine,
               h->isExact ? "true" : "false", (unsigned)h->exactMask, h->moreInFile, h->nDups);
        if (h->mtime > 0ULL) printf("\"mtime\":%llu,", (unsigned long long)h->mtime);
        else fputs("\"mtime\":null,", stdout);
        printf("\"scores\":{\"rrf\":%.5f,\"bm25f\":%.3f,\"dense_score\":%d,\"vis_cos\":%.4f,"
               "\"dense_rank\":%u,\"lex_rank\":%u,\"vis_rank\":%u},"
               "\"window\":",
               (double)h->rrfScore, (double)h->bm25f, h->denseScore, (double)h->cosEst,
               h->denseRank, h->lexRank, h->visRank);
        printJsonEscaped(win);
        putchar('}');
    }
    printf("]}\n");
}

static void ensureGraphLoaded(QuerySession *qs) {
    if (qs->graphTried || !qs->hasLex || !qs->hasDocs || !qs->graphPath[0]) return;
    qs->graphTried = true;
    if (velaGraphLoad(qs->graphPath, qs->meta.hdr.anchorHash, qs->meta.hdr.docsHash,
                      qs->lex.hdr.payloadHash, qs->docs.hdr.nFiles, &qs->graph) == 0) {
        qs->hasGraph = true;
    } else if (errno != ENOENT) {
        fprintf(stderr, "[WARNING] .vgraph sidecar ignored (corrupt or stale): %s\n", qs->graphPath);
    }
}

static void showRelatedFiles(QuerySession *qs, uint32_t idx) {
    ensureGraphLoaded(qs);
    if (!qs->hasGraph || !qs->hasDocs) {
        printf("Cross-file graph (.vgraph) is unavailable for this index.\n");
        return;
    }
    uint32_t fidx = UINT32_MAX;
    const char *srcPath = NULL;
    if (useHybridMode(qs) && qs->nFusedHits > 0u) {
        if (!idx || idx > qs->nFusedHits) { printf("Usage: /related N (1..%u)\n", qs->nFusedHits); return; }
        const VelaFusedHit *fh = &qs->fusedHits[idx - 1u];
        srcPath = fh->path;
        if (fh->isVis) {
            if (srcPath) {
                for (uint32_t fi = 0; fi < qs->docs.hdr.nFiles; fi++) {
                    const char *dp = qs->docs.strPool + qs->docs.filePathOff[fi];
                    if (strcmp(dp, srcPath) == 0) { fidx = fi; break; }
                }
            }
            if (fidx == UINT32_MAX) {
                printf("No text-graph links for visual-only hit #%u.\n", idx);
                return;
            }
        } else {
            fidx = fh->fileIdx;
        }
    } else if (qs->last.tk.items && qs->last.nHits > 0u) {
        if (!idx || idx > qs->last.nHits) { printf("Usage: /related N (1..%u)\n", qs->last.nHits); return; }
        fidx = qs->last.hits[idx - 1u].fileIdx;
        srcPath = qs->last.hits[idx - 1u].path;
    } else {
        printf("Run a query first before /related N.\n");
        return;
    }
    VelaGraphEdge edges[16];
    uint32_t totalN = 0;
    uint32_t n = velaGraphGetNeighbors(&qs->graph, fidx, edges, 16u, &totalN);
    printf("[RELATED #%u] ", idx);
    printSanitized(srcPath ? srcPath : "(no-path)");
    if (totalN > n) printf(" (showing %u/%u links)\n", n, totalN);
    else printf(" (%u links)\n", totalN);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t df = edges[i].dstFileIdx;
        const char *dp = (df < qs->docs.hdr.nFiles) ? (qs->docs.strPool + qs->docs.filePathOff[df]) : "(unknown)";
        printf("  [%s w=%u", velaGraphEdgeTag(edges[i].kind), (unsigned)edges[i].weight);
        if (edges[i].evidence[0]) {
            printf(" ");
            printSanitized(edges[i].evidence);
        }
        printf("] ");
        printSanitized(dp);
        putchar('\n');
    }
}

static void explainHit(const QuerySession *qs, uint32_t idx) {
    if (!useHybridMode(qs) || qs->nFusedHits == 0u) {
        printf("Run a hybrid text query first before /why.\n");
        return;
    }
    if (!idx || idx > qs->nFusedHits) {
        printf("Usage: /why N (1..%u)\n", qs->nFusedHits);
        return;
    }
    const VelaFusedHit *h = &qs->fusedHits[idx - 1u];
    printf("[WHY #%u] ", idx);
    printSanitized(h->path ? h->path : "(no-path)");
    if (h->kind == VELA_LEX_KIND_PDF && h->startLine) printf(" (p.%u)", h->startLine);
    else if (h->startLine) printf(":%u-%u", h->startLine, h->endLine);
    printf("\n  queryClass=%s | origId=%llu | exact=%s (mask=0x%x: %s%s%s%s)\n",
           velaLexQueryClassName(qs->lastLex.qClass),
           (unsigned long long)h->origId,
           h->isExact ? "YES" : "NO", (unsigned)h->exactMask,
           (h->exactMask & VELA_EXACT_SYM) ? "SYM " : "",
           (h->exactMask & VELA_EXACT_BASE) ? "BASE " : "",
           (h->exactMask & VELA_EXACT_PATH) ? "PATH " : "",
           (h->exactMask & VELA_EXACT_PHRASE) ? "PHRASE" : "");
    printf("  ranks: dense=#%u (dot=%d) | lex=#%u (bm25f=%.3f) | vis=#%u (cos=%.3f) | rrf=%.5f\n",
           h->denseRank, h->denseScore, h->lexRank, (double)h->bm25f,
           h->visRank, (double)h->cosEst, (double)h->rrfScore);
    printf("  bm25f fields: body=%.2f sym=%.2f basename=%.2f dir=%.2f\n",
           (double)h->fieldScore[VELA_FIELD_BODY],
           (double)h->fieldScore[VELA_FIELD_SYM],
           (double)h->fieldScore[VELA_FIELD_BASE],
           (double)h->fieldScore[VELA_FIELD_DIR]);
    if (h->mtime > 0ULL) {
        time_t mt = (time_t)h->mtime;
        struct tm tmb;
        if (gmtime_r(&mt, &tmb)) {
            printf("  mtime=%04d-%02d-%02d (%llu)\n",
                   tmb.tm_year + 1900, tmb.tm_mon + 1, tmb.tm_mday,
                   (unsigned long long)h->mtime);
        }
    }
    if (h->moreInFile > 0u || h->nDups > 0u) {
        printf("  grouped: +%u more chunks in file, +%u near-duplicate copies collapsed\n",
               h->moreInFile, h->nDups);
    }
    printf("  proofNote: /proof verifies dense vector routing+rerank; lexical BM25F/RRF is sidecar fusion.\n");
}

static void displayHybridResults(const QuerySession *qs, double embedMs,
                                 const char *proof, bool interactive) {
    if (!interactive && qs->opt.jsonOut) {
        printHybridJson(qs, embedMs);
        return;
    }

    double visMs = qs->lastVis.ran ? (qs->lastVis.ivfMs + qs->lastVis.rerankMs) : 0.0;
    double totalMs = embedMs + qs->last.ivfMs + qs->last.rerankMs + qs->lastLex.elapsedMs +
                     visMs + qs->fuseStats.fuseMs;
    bool tty = !qs->opt.plain && isatty(STDOUT_FILENO) != 0;
    bool plainBr = qs->opt.plain || !tty;

    if (qs->nFusedHits == 0u && qs->activeFilter.pathSub[0]) {
        fprintf(stderr, "[NOTE] No matches inside '%s'.\n", qs->activeFilter.pathSub);
    }
    /* Keep the plain refs layout when a filter switched it to hybrid */
    if (!interactive && qs->opt.compact && !qs->opt.hybrid) {
        for (uint32_t i = 0; i < qs->nFusedHits; i++) {
            const VelaFusedHit *h = &qs->fusedHits[i];
            printf("%s%u | rrf=%.5f | ", h->isVis ? "F" : "", i + 1u, (double)h->rrfScore);
            if (h->path) printSanitized(h->path);
            if (h->isVis) {
                if (h->startLine) printf(":%u", h->startLine);
                else printf(":img");
            } else if (h->startLine) {
                printf(":%u-%u", h->startLine, h->endLine);
            }
            printf(" | ");
            printSnippetStripped(h->snippet ? h->snippet : "");
            putchar('\n');
        }
        return;
    }
    if (qs->lastLex.missedExact) {
        printf("[NOTE] No exact match for '%s' (%s); showing hybrid semantic hits.\n",
               qs->lastQueryText, velaLexQueryClassName(qs->lastLex.qClass));
    }
    if (qs->filterRelaxed) {
        printf("[NOTE] Filter relaxed (%s) to satisfy top-%u results.\n",
               qs->relaxedNote, qs->opt.top);
    }
    if (qs->fuseStats.lowConfidence) {
        printf("[LOW CONFIDENCE] Weak lexical/semantic match — verify query terms or broaden filters.\n");
    }

    if (!interactive && qs->opt.compact) {
        for (uint32_t i = 0; i < qs->nFusedHits; i++) {
            const VelaFusedHit *h = &qs->fusedHits[i];
            printf("%u | rrf=%.5f bm25=%.2f | %s | ", i + 1u,
                   (double)h->rrfScore, (double)h->bm25f,
                   h->isExact ? "EXACT" : (h->isVis ? "FIG" : "HYBRID"));
            if (h->path) {
                printSanitized(h->path);
                if (h->kind == VELA_LEX_KIND_PDF && h->startLine) printf(":p.%u", h->startLine);
                else if (h->startLine) printf(":%u-%u", h->startLine, h->endLine);
            }
            printf(" | ");
            printSnippetStripped(h->snippet ? h->snippet : "");
            putchar('\n');
        }
        return;
    }

    if (!interactive || qs->opt.verbose) {
        printf("[PASS] velaQuery (hybrid | q=%s | lex=%.2fms embed=%.2fms ivf=%.2fms rerank=%.2fms vis=%.2fms fuse=%.2fms total=%.2fms | dedup=%u | hdd=%lluB)\n",
               velaLexQueryClassName(qs->lastLex.qClass),
               qs->lastLex.elapsedMs, embedMs, qs->last.ivfMs, qs->last.rerankMs,
               visMs, qs->fuseStats.fuseMs, totalMs,
               qs->fuseStats.nNearDupsCollapsed,
               (unsigned long long)qs->lastHddReadBytes);
        if (proof) {
            printf("proof=%s (dense vector proof; lexical/RRF sidecar unproved)\n", proof);
        }
    } else {
        putchar('\n');
    }

    for (uint32_t i = 0; i < qs->nFusedHits; i++) {
        if (gCancel) return;
        const VelaFusedHit *h = &qs->fusedHits[i];
        const char *tag = h->isExact ? "EXACT"
                        : (h->isVis ? "FIG"
                        : ((h->lexRank && h->denseRank) ? "HYBRID"
                        : (h->lexRank ? "LEX" : "SEM")));
        const char *kTag = velaLexKindTag(h->kind);

        if (tty) {
            printf("  \x1b[1;37m%u.\x1b[0m [\x1b[1;33m%s\x1b[0m|%s] ", i + 1u, tag, kTag);
        } else {
            printf("  %u. [%s|%s] ", i + 1u, tag, kTag);
        }
        if (h->path) printSanitized(h->path);
        else printf("origId=%llu", (unsigned long long)h->origId);

        if (h->kind == VELA_LEX_KIND_PDF && h->startLine) {
            printf(" (p.%u)", h->startLine);
        } else if (h->startLine) {
            printf(":%u-%u", h->startLine, h->endLine);
        }
        if (h->moreInFile > 0u) {
            printf(" (+%u more)", h->moreInFile);
        }
        if (h->nDups > 0u) {
            printf(" (+%u near-dup)", h->nDups);
        }
        printf("  [rrf=%.4f", (double)h->rrfScore);
        if (h->bm25f > 0.0f) printf(" bm25=%.1f", (double)h->bm25f);
        if (h->denseRank > 0u) printf(" vec#%u", h->denseRank);
        if (h->lexRank > 0u) printf(" lex#%u", h->lexRank);
        if (h->visRank > 0u) printf(" vis=%.3f", (double)h->cosEst);
        printf("]\n");

        if (!h->isVis && qs->hasLex) {
            char *body = NULL;
            size_t blen = 0;
            if (velaLexGetBody(&qs->lex, (uint32_t)h->origId, &body, &blen) == 0 && body) {
                char win[2048];
                velaLexFormatWindow(body, blen, h->kind, h->startLine,
                                    &qs->lastLex, tty, plainBr, win, sizeof(win));
                free(body);
                if (win[0]) {
                    printf("%s\n", win);
                    if (qs->opt.explain) explainHit(qs, i + 1u);
                    continue;
                }
            }
        }
        printf("     ");
        printSnippetStripped(h->snippet ? h->snippet : "");
        putchar('\n');
        if (qs->opt.explain) explainHit(qs, i + 1u);
    }

    if (interactive && !qs->opt.verbose) {
        printf("  (%u %s | q=%s | %.0f ms | hdd=%lluB | /why N, /open N, /chunks, /proof)\n",
               qs->nFusedHits, qs->opt.chunks ? "chunks" : "files",
               velaLexQueryClassName(qs->lastLex.qClass), totalMs,
               (unsigned long long)qs->lastHddReadBytes);
    }
}

static void displayFiguresSection(const QuerySession *qs, bool interactive) {
    if (!qs->lastVis.ran || qs->opt.figures == 0u || qs->lastVis.nPass == 0u) return;

    uint32_t show = qs->lastVis.nPass < qs->opt.figures ? qs->lastVis.nPass : qs->opt.figures;
    ((QuerySession *)qs)->nShownFigs = show;
    if (!interactive && qs->opt.compact) {
        for (uint32_t i = 0; i < show; i++) {
            if (gCancel) return;
            const DisplayHit *h = &qs->lastVis.allHits[qs->lastVis.passIdx[i]];
            printf("F%u | cos=%.4f | ", i + 1u, (double)h->cosEst);
            if (qs->visHasDocs) {
                printSanitized(h->path);
                if (h->startLine) printf(":%u | ", h->startLine);
                else printf(":img | ");
                printSnippetStripped(h->snippet);
            } else {
                printf("origId=%llu", (unsigned long long)h->origId);
            }
            putchar('\n');
        }
        return;
    }
    printf("Figures (cos >= %.3f | visRerank %.1f ms | /open FN):\n",
           (double)qs->bundle.visCosTau, qs->lastVis.rerankMs);
    for (uint32_t i = 0; i < show; i++) {
        if (gCancel) return;
        const DisplayHit *h = &qs->lastVis.allHits[qs->lastVis.passIdx[i]];
        if (interactive && !qs->opt.verbose) {
            printf("  F%u. [cos=%.3f] ", i + 1u, (double)h->cosEst);
            if (qs->visHasDocs) {
                printSanitized(h->path);
                if (h->startLine) printf(" (p.%u)\n      ", h->startLine);
                else printf(" (img)\n      ");
                printSnippetStripped(h->snippet);
            } else {
                printf("origId=%llu score=%d", (unsigned long long)h->origId, h->score);
            }
            putchar('\n');
        } else {
            printf("  #F%u cos=%.4f score=%6d ", i + 1u, (double)h->cosEst, h->score);
            if (qs->visHasDocs) {
                printSanitized(h->path);
                if (h->startLine) printf(":%u | ", h->startLine);
                else printf(":img | ");
                printSnippetStripped(h->snippet);
            } else {
                printf("origId=%llu", (unsigned long long)h->origId);
            }
            putchar('\n');
        }
    }
}

static void displayResults(const QuerySession *qs, double embedMs,
                           const char *proof, bool interactive) {
    const QueryResult *r = &qs->last;
    const VelaMetaHdr *h = &qs->meta.hdr;
    const char *method = r->nProbe ? "IVF+Rerank" : "FullScan";
    double totalMs = embedMs + r->ivfMs + r->rerankMs +
                     (qs->lastVis.ran ? (qs->lastVis.ivfMs + qs->lastVis.rerankMs) : 0.0);

    if (qs->opt.reportClamp && qs->lastVis.ran) {
        printf("[NOTE] visClamp: clamped=%u/%u qScale=%.6f docScale=%.6f\n",
               qs->lastVis.clampedDims, qs->visMeta.hdr.dim,
               (double)qs->lastVis.queryScale, (double)qs->visMeta.hdr.scale);
    }

    if (!interactive && qs->opt.compact) {
        if (qs->opt.rrf && qs->lastVis.ran) {
            for (uint32_t i = 0; i < qs->nRrfHits; i++) {
                if (gCancel) return;
                const DisplayHit *hit = &qs->rrfHits[i];
                if (hit->isVis) {
                    printf("%u | rrf=%.5f cos=%.3f | ", i + 1u,
                           (double)hit->rrfScore, (double)hit->cosEst);
                } else {
                    printf("%u | rrf=%.5f | ", i + 1u, (double)hit->rrfScore);
                }
                if (hit->path) {
                    printSanitized(hit->path);
                    if (hit->startLine) printf(":%u", hit->startLine);
                    else if (hit->isVis) printf(":img");
                    printf(" | ");
                    printSnippetStripped(hit->snippet);
                } else {
                    printf("origId=%llu | score=%d", (unsigned long long)hit->origId, hit->score);
                }
                putchar('\n');
            }
            return;
        }
        for (uint32_t i = 0; i < r->nHits; i++) {
            if (gCancel) return;
            const DisplayHit *hit = &r->hits[i];
            if (qs->hasDocs) {
                printf("%u | %d | ", i + 1u, hit->score);
                printSanitized(hit->path);
                if (hit->startLine) printf(":%u-%u", hit->startLine, hit->endLine);
                printf(" | ");
                printSnippetStripped(hit->snippet);
                putchar('\n');
            } else {
                printf("%u | %d | origId=%llu\n", i + 1u, hit->score,
                       (unsigned long long)hit->origId);
            }
        }
        displayFiguresSection(qs, false);
        return;
    }

    if (qs->opt.rrf && qs->lastVis.ran) {
        if (!interactive) {
            char bHex[65];
            velaHashToHex(qs->bundle.bundleHash, bHex);
            printf("[PASS] velaQuery (RRF k=%u, non-root uid=%u): textPages=%u/%llu visPages=%u/%llu "
                   "embed=%.2fms rerank=%.2fms visRerank=%.2fms total=%.2fms\n",
                   qs->opt.rrfK, (unsigned)geteuid(),
                   r->nPages, (unsigned long long)h->nPages,
                   qs->lastVis.nPages, (unsigned long long)qs->visMeta.hdr.nPages,
                   embedMs, r->rerankMs, qs->lastVis.rerankMs, totalMs);
            printf("bundleHash=%s\n", bHex);
        } else {
            putchar('\n');
        }
        for (uint32_t i = 0; i < qs->nRrfHits; i++) {
            const DisplayHit *hit = &qs->rrfHits[i];
            if (hit->isVis) {
                printf("  %u. [FIG rrf=%.5f cos=%.3f] ", i + 1u,
                       (double)hit->rrfScore, (double)hit->cosEst);
            } else {
                printf("  %u. [TXT rrf=%.5f] ", i + 1u, (double)hit->rrfScore);
            }
            if (hit->path) {
                printSanitized(hit->path);
                if (hit->startLine) printf(":%u", hit->startLine);
                printf("\n     ");
                printSnippetStripped(hit->snippet);
            } else {
                printf("origId=%llu score=%d", (unsigned long long)hit->origId, hit->score);
            }
            putchar('\n');
        }
        if (interactive) {
            printf("  (%u RRF hits in %.0f ms | /open N, /proof)\n", qs->nRrfHits, totalMs);
        }
        return;
    }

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
                printSnippetStripped(hit->snippet);
                putchar('\n');
            } else {
                printf("  %u. id=%llu (score=%d)\n",
                       i + 1u, (unsigned long long)hit->origId, hit->score);
            }
        }

        displayFiguresSection(qs, true);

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
        if (qs->isBundle) {
            char bHex[65];
            velaHashToHex(qs->bundle.bundleHash, bHex);
            printf("bundleHash=%s\n", bHex);
        }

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
            printSnippetStripped(hit->snippet);
            putchar('\n');
        } else {
            printf("  #%u  score=%6d  origId=%llu (packedId=%llu)\n",
                   i + 1u, hit->score,
                   (unsigned long long)hit->origId,
                   (unsigned long long)hit->packedId);
        }
    }

    displayFiguresSection(qs, false);
}

static bool docsHavePath(const VelaDocs *docs, const char *want, bool prefix) {
    uint32_t prevFile = UINT32_MAX;
    for (uint64_t i = 0; i < docs->hdr.nChunks; i++) {
        uint32_t fileIdx = 0;
        const char *path = NULL;
        if (velaDocsGetChunk(docs, i, &fileIdx, &path, NULL, NULL, NULL) != 0) continue;
        if (fileIdx == prevFile) continue;
        prevFile = fileIdx;
        if (velaLexPathMatches(path, want, prefix)) return true;
    }
    return false;
}

static bool sessionHasPath(const QuerySession *qs, const char *want, bool prefix) {
    if (qs->hasDocs && docsHavePath(&qs->docs, want, prefix)) return true;
    return qs->visHasDocs && docsHavePath(&qs->visDocs, want, prefix);
}

/* Fall back to name prefixes only when no whole name matches */
static void resolvePathFilter(QuerySession *qs) {
    VelaLexFilter *flt = &qs->activeFilter;
    flt->pathPrefix = false;
    if (!flt->pathSub[0] || sessionHasPath(qs, flt->pathSub, false)) return;
    if (!sessionHasPath(qs, flt->pathSub, true)) return;

    flt->pathPrefix = true;
    fprintf(stderr, "[NOTE] No exact name '%s', matching names that start with it.\n",
            flt->pathSub);
}

static int runFloatQuery(QuerySession *qs, const float *rawVec,
                         double embedMs, uint64_t hddBytes0, const char *proof,
                         bool interactive, const char *queryTextOpt) {
    if (queryTextOpt) {
        snprintf(qs->lastQueryText, sizeof(qs->lastQueryText), "%s", queryTextOpt);
    } else {
        qs->lastQueryText[0] = '\0';
    }
    if (gCancel) return -2;

    uint8_t textQ[VELA_MAX_DIM] = {0};
    int rc = quantizeQuery(qs, rawVec, textQ);
    if (rc != 0) return rc;

    QueryResult r = {0};
    uint32_t bytes = velaVecBytes(qs->meta.hdr.fmt, qs->meta.hdr.dim);
    if (!bytes || bytes > sizeof(r.query)) return -1;
    memcpy(r.query, textQ, bytes);

    resolvePathFilter(qs);
    if (qs->hasIdx && !qs->opt.full) {
        r.nProbe = qs->opt.nProbe;
        if (r.nProbe > qs->idx.hdr.nBuckets)
            r.nProbe = qs->idx.hdr.nBuckets;
        if (!r.nProbe) return -1;
    }

    rc = rerank(qs, &r, internalK(qs), proof);
    if (rc == 0) rc = collectHits(qs, &r);
    if (rc != 0 || gCancel) {
        velaTopKDestroy(&r.tk);
        return gCancel ? -2 : rc;
    }

    VisQueryResult vr = {0};
    if (qs->hasVis) {
        float visVec[VELA_MAX_DIM];
        bool doCenter = (qs->opt.visCenterMode == 1) ||
                        (qs->opt.visCenterMode == 0 &&
                         qs->isBundle &&
                         (qs->bundle.flags & (uint32_t)VELA_BUNDLE_CENTER_VIS) != 0u);
        if (doCenter) {
            rc = velaVisCenterQuery(rawVec, qs->visMeta.hdr.dim, visVec);
        } else {
            memcpy(visVec, rawVec, (size_t)qs->visMeta.hdr.dim * sizeof(float));
            rc = 0;
        }
        if (rc == 0) {
            rc = velaVisQuantizeQuery(visVec, qs->visMeta.hdr.dim,
                                      qs->visMeta.hdr.scale,
                                      (int8_t *)vr.query,
                                      &vr.queryScale, &vr.clampedDims);
        }
        if (rc == 0) {
            /* Fall back to full visual scan when B1 dynamic rescale shifts queryScale above docScale (S-M3). */
            bool dynRescaled = (vr.queryScale > qs->visMeta.hdr.scale + 1e-12f);
            if (qs->visHasIdx && !qs->opt.full && !dynRescaled) {
                vr.nProbe = qs->opt.nProbe;
                if (vr.nProbe > qs->visIdx.hdr.nBuckets)
                    vr.nProbe = qs->visIdx.hdr.nBuckets;
            } else {
                vr.nProbe = 0u;
            }
            uint32_t visK = qs->opt.top > 20u ? qs->opt.top : 20u;
            if (visK < qs->opt.figures) visK = qs->opt.figures;
            if (visK > VELA_MAX_TOPK) visK = VELA_MAX_TOPK;
            if ((uint64_t)visK > qs->visMeta.hdr.nVecs)
                visK = (uint32_t)qs->visMeta.hdr.nVecs;

            char visProofBuf[proofPathCap];
            const char *visProof = NULL;
            if (proof) {
                if (makePath(visProofBuf, sizeof(visProofBuf), proof, ".vis") != 0) {
                    rc = -1;
                } else {
                    visProof = visProofBuf;
                }
            }
            if (rc == 0) rc = rerankVis(qs, &vr, visK, visProof);
            if (rc == 0) rc = collectVisHits(qs, &vr);
            if (rc == 0) vr.ran = true;
        }
        if (rc != 0 || gCancel) {
            if (proof) {
                int ur;
                do { ur = unlink(proof); } while (ur < 0 && errno == EINTR);
            }
            velaTopKDestroy(&vr.tk);
            velaTopKDestroy(&r.tk);
            return gCancel ? -2 : rc;
        }
    }

    uint64_t addPages = (uint64_t)r.nPages + (vr.ran ? (uint64_t)vr.nPages : 0ULL);
    if (qs->queries == UINT64_MAX ||
        qs->verifiedPages > UINT64_MAX - addPages) {
        velaTopKDestroy(&vr.tk);
        velaTopKDestroy(&r.tk);
        return -1;
    }

    velaTopKDestroy(&qs->last.tk);
    velaTopKDestroy(&qs->lastVis.tk);
    qs->last = r;
    qs->lastVis = vr;
    qs->queries++;
    qs->verifiedPages += addPages;

    buildRrfDisplay(qs);

    qs->nShownFigs = 0u;
    qs->filterRelaxed = false;
    qs->relaxedNote[0] = '\0';
    memset(&qs->fuseStats, 0, sizeof(qs->fuseStats));
    memset(&qs->lastLex, 0, sizeof(qs->lastLex));
    qs->nFusedHits = 0u;
    if (useHybridMode(qs)) {
        uint32_t lexK = internalK(qs);
        if (lexK < 128u) lexK = 128u;
        if (filterActive(&qs->activeFilter) && lexK < VELA_MAX_TOPK) lexK = VELA_MAX_TOPK;
        VelaLexFilter runFlt = qs->activeFilter;
        bool hasFlt = filterActive(&runFlt);
        if (velaLexSearchFiltered(&qs->lex, &qs->docs, qs->lastQueryText, lexK,
                                  hasFlt ? &runFlt : NULL, &qs->lastLex) != 0) {
            velaTopKDestroy(&qs->last.tk);
            return -1;
        }
        VelaVisCand visCands[VELA_MAX_TOPK];
        uint32_t nVis = 0;
        if (qs->lastVis.ran) {
            for (uint32_t i = 0; i < qs->lastVis.nAll && nVis < VELA_MAX_TOPK; i++) {
                const DisplayHit *vh = &qs->lastVis.allHits[i];
                visCands[nVis++] = (VelaVisCand){
                    .score = vh->score, .cosEst = vh->cosEst, .origId = vh->origId,
                    .fileIdx = vh->fileIdx, .startLine = vh->startLine, .endLine = vh->endLine,
                    .path = vh->path, .snippet = vh->snippet
                };
            }
        }
        float visTau = qs->isBundle ? qs->bundle.visCosTau : -1.0f;
        double lexMsAcc = qs->lastLex.elapsedMs;
        qs->nFusedHits = velaHybridFuseEx(&qs->lex, &qs->docs,
                                          &qs->last.tk, qs->hasIdx ? &qs->idx : NULL,
                                          &qs->lastLex, visCands, nVis, visTau,
                                          qs->opt.rrfK, qs->opt.top,
                                          !qs->opt.chunks,
                                          hasFlt ? &runFlt : NULL,
                                          &qs->fuseStats,
                                          qs->fusedHits);
        double fuseMsAcc = qs->fuseStats.fuseMs;
        /* Relax ext/kind when they starve results (keep path and -negTerms!). */
        if (hasFlt && qs->nFusedHits == 0u && (runFlt.ext[0] != '\0' || runFlt.kind >= 0)) {
            VelaLexFilter relFlt = runFlt;
            relFlt.ext[0] = '\0';
            relFlt.kind = -1;
            const VelaLexFilter *relOpt = filterActive(&relFlt) ? &relFlt : NULL;
            if (velaLexSearchFiltered(&qs->lex, &qs->docs, qs->lastQueryText, lexK,
                                      relOpt, &qs->lastLex) == 0) {
                lexMsAcc += qs->lastLex.elapsedMs;
                qs->nFusedHits = velaHybridFuseEx(&qs->lex, &qs->docs,
                                                  &qs->last.tk, qs->hasIdx ? &qs->idx : NULL,
                                                  &qs->lastLex, visCands, nVis, visTau,
                                                  qs->opt.rrfK, qs->opt.top,
                                                  !qs->opt.chunks, relOpt,
                                                  &qs->fuseStats, qs->fusedHits);
                fuseMsAcc += qs->fuseStats.fuseMs;
                if (qs->nFusedHits > 0u) {
                    qs->filterRelaxed = true;
                    snprintf(qs->relaxedNote, sizeof(qs->relaxedNote), "%s",
                             runFlt.pathSub[0] ? "dropped ext/kind, kept path" : "dropped ext/kind");
                }
            }
        }
        qs->lastLex.elapsedMs = lexMsAcc;
        qs->fuseStats.fuseMs = fuseMsAcc;
    }
    uint64_t hddBytes1 = readHddReadBytes();
    qs->lastHddReadBytes = (hddBytes1 >= hddBytes0) ? (hddBytes1 - hddBytes0) : 0ULL;

    if (gCancel) return -2;
    if (useHybridMode(qs)) {
        displayHybridResults(qs, embedMs, proof, interactive);
    } else {
        displayResults(qs, embedMs, proof, interactive);
    }

    if (gCancel) return -2;
    return ferror(stdout) ? -1 : 0;
}

static int removePrivateProof(PrivateProof *tmp) {
    int rc = 0;

    if (tmp->created) {
        if (tmp->visPath[0]) {
            int vr;
            do {
                vr = unlink(tmp->visPath);
            } while (vr < 0 && errno == EINTR);
            if (vr < 0 && errno != ENOENT) rc = -1;
        }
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

    if (valid && qs->lastVis.ran && !gCancel) {
        char visPath[proofPathCap];
        const char *vp = NULL;
        if (savePath) {
            if (makePath(visPath, sizeof(visPath), savePath, ".vis") == 0) vp = visPath;
        } else {
            if (makePath(tmp.visPath, sizeof(tmp.visPath), tmp.dir, "/vis_proof.vprf") == 0) {
                vp = tmp.visPath;
            }
        }

        VisQueryResult vReplay = {0};
        uint32_t vBytes = velaVecBytes(qs->visMeta.hdr.fmt, qs->visMeta.hdr.dim);
        if (!vp || !vBytes || vBytes > sizeof(vReplay.query)) {
            printf("[FAIL] Invalid visual proof configuration\n");
        } else {
            memcpy(vReplay.query, qs->lastVis.query, vBytes);
            vReplay.nProbe = qs->lastVis.nProbe;
            int vrc = rerankVis(qs, &vReplay, qs->lastVis.tk.cap, vp);
            if (vrc == 0 && !gCancel &&
                vReplay.nPages == qs->lastVis.nPages &&
                velaTopKEqual(&vReplay.tk, &qs->lastVis.tk)) {
                VelaProofReport vrep = {0};
                int ov = velaProofVerifyOffline(vp, qs->visMeta.hdr.anchorHash,
                                                qs->lastVis.query, vBytes,
                                                qs->lastVis.tk.cap, &vrep);
                bool vOk = (ov == 0 &&
                            vrep.fmt == qs->visMeta.hdr.fmt &&
                            vrep.dim == qs->visMeta.hdr.dim &&
                            vrep.k == qs->lastVis.tk.count &&
                            vrep.nCandPages == qs->lastVis.nPages &&
                            vrep.nProbe == qs->lastVis.nProbe &&
                            vrep.ivfVerified == (qs->lastVis.nProbe != 0u));
                if (!qs->lastVis.nProbe &&
                    ((uint64_t)vrep.nCandPages != qs->visMeta.hdr.nPages ||
                     vrep.nVecsScored != qs->visMeta.hdr.nVecs))
                    vOk = false;
                if (vOk) {
                    printf("[PASS] Verified visual proof bit-identical offline (no GPU) in %.2f ms | ivf=%s nProbe=%u pages=%u\n",
                           vrep.elapsedMs, vrep.ivfVerified ? "YES" : "NO",
                           vrep.nProbe, vrep.nCandPages);
                } else {
                    printf("[FAIL] Offline visual proof verification FAILED\n");
                }
            } else if (!gCancel) {
                printf("[FAIL] Visual proof generation failed or ranking changed\n");
            }
            if (!savePath && vp) {
                int ur;
                do { ur = unlink(vp); } while (ur < 0 && errno == EINTR);
            }
        }
        velaTopKDestroy(&vReplay.tk);
    }

cleanup:
    velaTopKDestroy(&replay.tk);

    if (removePrivateProof(&tmp) != 0)
        fprintf(stderr, "[WARNING] Private proof cleanup failed\n");
}

static void printReplHelp(void) {
    printf("  <anything>       ask in natural language\n"
           "  <query>          search (supports ext:c, path:dir, kind:pdf, -exclude)\n"
           "  /open N          preview NVMe cached chunk (with highlights) for #N\n"
           "  /next | /prev    step forward/backward through NVMe cached chunks in file\n"
           "  /source N        read raw source file from disk for result #N\n"
           "  /why N           show exact/BM25F/dense/visual score breakdown for #N\n"
           "  /related N       show cross-linked files (.vgraph) for result #N\n"
           "  /hybrid          toggle hybrid BM25F+Dense mode (default ON)\n"
           "  /open FN         verify & display figure #N from Figures section\n"
           "  /proof [FILE]    verify last text (+ visual) result offline (no GPU)\n"
           "  /files | /chunks rank distinct files or individual chunks\n"
           "  /rrf             toggle weighted RRF multimodal fusion\n"
           "  /figures N       set max visual figures shown (0..32)\n"
           "  /top N           set result count (1..256)\n"
           "  /nprobe N        set IVF cluster probes (or /full for full scan)\n"
           "  /verbose         toggle detailed timing & scores\n"
           "  /stats           show index/bundle & session details\n"
           "  /quit            exit (or press Ctrl+C twice)\n");
}

static void printStats(const QuerySession *qs) {
    char anchor[65];
    velaHashToHex(qs->meta.hdr.anchorHash, anchor);

    if (qs->isBundle) {
        char bHex[65];
        velaHashToHex(qs->bundle.bundleHash, bHex);
        printf("bundle=");
        printSanitized(qs->opt.bundlePath);
        printf("\nbundleHash=%s\ntextAnchor=%s\n", bHex, anchor);
        if (qs->hasVis) {
            char vHex[65];
            velaHashToHex(qs->visMeta.hdr.anchorHash, vHex);
            printf("visAnchor=%s (vecs=%llu pages=%llu tau=%.4f center=%s)\n",
                   vHex, (unsigned long long)qs->visMeta.hdr.nVecs,
                   (unsigned long long)qs->visMeta.hdr.nPages,
                   (double)qs->bundle.visCosTau,
                   (qs->bundle.flags & VELA_BUNDLE_CENTER_VIS) ? "YES" : "NO");
        }
    } else {
        printf("index=");
        printSanitized(qs->opt.prefix);
        printf("\nanchor=%s\n", anchor);
    }

    printf("dim=%u fmt=%s vecs=%llu pages=%llu mode=%s top=%u nprobe=%u fullScan=%s rrf=%s figures=%u\n",
           qs->meta.hdr.dim, formatName(qs),
           (unsigned long long)qs->meta.hdr.nVecs,
           (unsigned long long)qs->meta.hdr.nPages,
           modeName(qs), qs->opt.top, qs->opt.nProbe,
           qs->opt.full ? "YES" : "NO",
           qs->opt.rrf ? "YES" : "NO",
           qs->opt.figures);

    printf("session: queries=%llu verifiedPages=%llu\n",
           (unsigned long long)qs->queries,
           (unsigned long long)qs->verifiedPages);
}

static void printBanner(const QuerySession *qs) {
    if (qs->opt.verbose) {
        char anchor[65];
        velaHashToHex(qs->meta.hdr.anchorHash, anchor);

        printf("velaUma v2.2 interactive search (non-root uid=%u | Vega 3 zero-copy + SHA-NI)\n",
               (unsigned)geteuid());
        printf("%s=", qs->isBundle ? "bundle" : "index");
        printSanitized(qs->isBundle ? qs->opt.bundlePath : qs->opt.prefix);

        printf(" | dim=%u fmt=%s vecs=%llu pages=%llu",
               qs->meta.hdr.dim, formatName(qs),
               (unsigned long long)qs->meta.hdr.nVecs,
               (unsigned long long)qs->meta.hdr.nPages);
        if (qs->hasIdx) printf(" clusters=%u", qs->idx.hdr.nBuckets);
        if (qs->hasDocs) printf(" files=%u", qs->docs.hdr.nFiles);
        if (qs->hasVis) printf(" visFigs=%llu", (unsigned long long)qs->visMeta.hdr.nVecs);
        printf("\nanchor=%s\n", anchor);
        if (qs->isBundle) {
            char bHex[65];
            velaHashToHex(qs->bundle.bundleHash, bHex);
            printf("bundleHash=%s\n", bHex);
        }
    } else {
        printf("vela (");
        if (qs->hasDocs) printf("%u files, ", qs->docs.hdr.nFiles);
        printf("%llu chunks", (unsigned long long)qs->meta.hdr.nVecs);
        if (qs->hasVis) printf(", %llu figures", (unsigned long long)qs->visMeta.hdr.nVecs);
        if (qs->hasLex) printf(", BM25F+exact");
        printf(" | %s %u-d | Vega 3 zero-copy)\n",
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
    } else if (strcmp(cmd, "/rrf") == 0 || strcmp(cmd, "/fuse") == 0) {
        qs->opt.rrf = !qs->opt.rrf;
        buildRrfDisplay(qs);
        printf("RRF fusion: %s (k=%u)\n", qs->opt.rrf ? "ON" : "OFF", qs->opt.rrfK);
    } else if (commandArg(cmd, "/figures", &arg) ||
               strcmp(cmd, "/figures") == 0) {
        if (arg && parseU64Strict(arg, &value) == 0 && value <= 32u) {
            qs->opt.figures = (uint32_t)value;
            printf("figures=%u\n", qs->opt.figures);
        } else {
            printf("Usage: /figures N (0..32)\n");
        }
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
    } else if (strcmp(cmd, "/next") == 0) {
        stepOpenedChunk(qs, +1);
    } else if (strcmp(cmd, "/prev") == 0) {
        stepOpenedChunk(qs, -1);
    } else if (strcmp(cmd, "/hybrid") == 0) {
        qs->opt.denseOnly = !qs->opt.denseOnly;
        printf("Hybrid BM25F+Dense: %s\n", qs->opt.denseOnly ? "OFF (dense-only)" : "ON");
    } else if (commandArg(cmd, "/related", &arg) || strcmp(cmd, "/related") == 0) {
        uint32_t maxR = (useHybridMode(qs) && qs->nFusedHits > 0u) ? qs->nFusedHits : qs->last.nHits;
        if (arg && parseU64Strict(arg, &value) == 0 && value >= 1 && value <= VELA_MAX_TOPK) {
            showRelatedFiles(qs, (uint32_t)value);
        } else if (maxR > 0u) {
            printf("Usage: /related N (1..%u)\n", maxR);
        } else {
            printf("Usage: /related N (run a query first)\n");
        }
    } else if (commandArg(cmd, "/why", &arg) || strcmp(cmd, "/why") == 0) {
        if (arg && parseU64Strict(arg, &value) == 0 && value >= 1) {
            explainHit(qs, (uint32_t)value);
        } else {
            printf("Usage: /why N (1..%u)\n", qs->nFusedHits);
        }
    } else if (commandArg(cmd, "/source", &arg) || strcmp(cmd, "/source") == 0) {
        if (arg && parseU64Strict(arg, &value) == 0 && value >= 1 && value <= VELA_MAX_TOPK) {
            previewHitSource(qs, (uint32_t)value);
        } else {
            printf("Usage: /source N\n");
        }
    } else if (commandArg(cmd, "/open", &arg) ||
               commandArg(cmd, "/show", &arg) ||
               strcmp(cmd, "/open") == 0 ||
               strcmp(cmd, "/show") == 0) {
        if (arg && (arg[0] == 'F' || arg[0] == 'f') &&
            parseU64Strict(arg + 1, &value) == 0 && value >= 1 && value <= 32u) {
            previewFigureHit(qs, (uint32_t)value);
        } else if (arg && parseU64Strict(arg, &value) == 0 &&
                   value >= 1 && value <= VELA_MAX_TOPK) {
            previewHitFile(qs, (uint32_t)value);
        } else {
            printf("Usage: /open N (1..%u) or /open FN\n", qs->last.nHits);
        }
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

        char cleanCmd[4096];
        if (!parseQueryFilters(cmd, &qs->opt, &qs->activeFilter, cleanCmd, sizeof(cleanCmd))) continue;
        uint64_t hddBytes0 = readHddReadBytes();
        uint64_t t0 = nowMonoNs();
        int erc = embedText(qs, cleanCmd, vec);
        uint64_t t1 = nowMonoNs();

        if (erc == -2 || gCancel) {
            aborted = true;
            continue;
        }

        if (erc != 0) {
            printf("[FAIL] Query embedding failed\n");
            continue;
        }

        erc = runFloatQuery(qs, vec, (double)(t1 - t0) * 1e-6, hddBytes0, NULL, true, cleanCmd);

        if (erc == -2 || gCancel) {
            aborted = true;
            continue;
        }

        if (erc != 0) printf("[FAIL] Verified query failed\n");
        fflush(stdout);
    }

    return gSigTerm ? 143 : rc;
}

static int loadOneSubindex(const char *prefix, const uint8_t *pin,
                           VelaMeta *outMeta, VelaIndex *outIdx, VelaDocs *outDocs,
                           bool *outHasIdx, bool *outHasDocs, int *outShardFd,
                           uint64_t **outPages, uint32_t *outPageCap) {
    char shard[PATH_MAX], meta[PATH_MAX], idx[PATH_MAX], docs[PATH_MAX];
    if (makePath(shard, sizeof(shard), prefix, ".vshard") != 0 ||
        makePath(meta, sizeof(meta), prefix, ".vmeta") != 0 ||
        makePath(idx, sizeof(idx), prefix, ".vidx") != 0 ||
        makePath(docs, sizeof(docs), prefix, ".vdocs") != 0) {
        fprintf(stderr, "[FAIL] Index prefix too long\n");
        return -1;
    }

    if (velaMetaLoad(meta, pin, outMeta) != 0) {
        if (!gCancel)
            fprintf(stderr, "[FAIL] Failed to load/authenticate %s\n", meta);
        return -1;
    }

    const VelaMetaHdr *h = &outMeta->hdr;
    const uint8_t zero[VELA_HASH_BYTES] = {0};

    if (!velaDimValid(h->fmt, h->dim) ||
        !isfinite(h->scale) || h->scale <= 0.0f ||
        !h->nVecs || !h->nPages || h->nPages > VELA_MAX_MERKLE_PAGES)
        return -1;

    *outHasIdx = !sha256Equal(h->idxHash, zero);
    *outHasDocs = !sha256Equal(h->docsHash, zero);

    if (*outHasIdx && velaIndexLoad(idx, outMeta, outIdx) != 0) {
        if (!gCancel)
            fprintf(stderr, "[FAIL] Failed to authenticate %s against meta.idxHash\n",
                    idx);
        return -1;
    }

    if (*outHasDocs &&
        (velaDocsLoad(docs, h->docsHash, outDocs) != 0 ||
         (uint64_t)outDocs->hdr.nChunks != h->nVecs)) {
        if (!gCancel)
            fprintf(stderr, "[FAIL] Failed to authenticate %s against meta.docsHash\n",
                    docs);
        return -1;
    }

    *outShardFd = open(shard, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_DIRECT);
    if (*outShardFd < 0)
        *outShardFd = open(shard, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);

    struct stat st;
    if (*outShardFd < 0 || fstat(*outShardFd, &st) != 0 ||
        !S_ISREG(st.st_mode) ||
        velaShardCheckFdSize(*outShardFd, outMeta) != 0) {
        if (!gCancel)
            fprintf(stderr, "[FAIL] Failed opening/checking shard %s\n", shard);
        return -1;
    }

    *outPageCap = h->nPages < VELA_MAX_PROOF_PAGES
        ? (uint32_t)h->nPages : (uint32_t)VELA_MAX_PROOF_PAGES;
    *outPages = malloc((size_t)(*outPageCap) * sizeof(**outPages));
    if (!*outPages) {
        fprintf(stderr, "[FAIL] Candidate page allocation failed\n");
        return -1;
    }
    return 0;
}

static int loadIndex(QuerySession *qs) {
    if (qs->opt.textModelIdHex) {
        if (velaHexToHash(qs->opt.textModelIdHex, qs->expectedModelId) != 0) {
            fprintf(stderr, "[FAIL] Invalid --text-model-id hex\n");
            return -1;
        }
        qs->hasExpectedModelId = true;
    }

    if (qs->opt.bundlePath) {
        uint8_t bPin[VELA_HASH_BYTES];
        const uint8_t *bPinPtr = NULL;
        if (qs->opt.bundleHash) {
            if (velaHexToHash(qs->opt.bundleHash, bPin) != 0) {
                fprintf(stderr, "[FAIL] Invalid --bundle-hash hex\n");
                return -1;
            }
            bPinPtr = bPin;
        }

        int lockFd = velaBundleLockShared(qs->opt.bundlePath);
        if (lockFd < 0 && errno != EROFS && errno != EACCES) {
            fprintf(stderr, "[FAIL] Failed locking bundle %s\n", qs->opt.bundlePath);
            return -1;
        }

        if (velaBundleLoad(qs->opt.bundlePath, bPinPtr, &qs->bundle) != 0) {
            if (lockFd >= 0) close(lockFd);
            fprintf(stderr, "[FAIL] Failed to load/authenticate bundle %s\n",
                    qs->opt.bundlePath);
            return -1;
        }

        qs->isBundle = true;
        if (qs->hasExpectedModelId) {
            if (!sha256Equal(qs->expectedModelId, qs->bundle.textModelId)) {
                if (lockFd >= 0) close(lockFd);
                fprintf(stderr, "[FAIL] --text-model-id does not match bundle textModelId\n");
                return -1;
            }
        } else {
            memcpy(qs->expectedModelId, qs->bundle.textModelId, VELA_HASH_BYTES);
            qs->hasExpectedModelId = true;
        }

        char textPfx[PATH_MAX];
        if (velaBundleResolveSubindex(qs->opt.bundlePath, "text",
                                      qs->bundle.textAnchor,
                                      textPfx, sizeof(textPfx)) != 0 ||
            loadOneSubindex(textPfx, qs->bundle.textAnchor,
                            &qs->meta, &qs->idx, &qs->docs,
                            &qs->hasIdx, &qs->hasDocs, &qs->shardFd,
                            &qs->pages, &qs->pageCap) != 0) {
            if (lockFd >= 0) close(lockFd);
            return -1;
        }
        {
            char lexPath[PATH_MAX];
            if (snprintf(lexPath, sizeof(lexPath), "%s.vlex", textPfx) >= (int)sizeof(lexPath)) {
                if (lockFd >= 0) close(lockFd);
                return -1;
            }
            if (velaLexLoad(lexPath, qs->meta.hdr.anchorHash, qs->meta.hdr.docsHash,
                            qs->meta.hdr.nVecs, qs->docs.hdr.nFiles, &qs->lex) == 0) {
                qs->hasLex = true;
            } else if (errno != ENOENT) {
                fprintf(stderr, "[FAIL] Corrupt or mismatched .vlex sidecar %s\n", lexPath);
                if (lockFd >= 0) close(lockFd);
                return -1;
            } else if (qs->opt.hybrid || qs->opt.jsonOut) {
                fprintf(stderr, "[FAIL] Missing .vlex sidecar required for --hybrid/--json: %s\n", lexPath);
                if (lockFd >= 0) close(lockFd);
                return -1;
            }
        }
        if (snprintf(qs->graphPath, sizeof(qs->graphPath), "%s.vgraph", textPfx) >= (int)sizeof(qs->graphPath)) qs->graphPath[0] = '\0';

        if ((qs->bundle.flags & (uint32_t)VELA_BUNDLE_HAS_VIS) != 0u &&
            !qs->opt.noVisual) {
            char visPfx[PATH_MAX];
            if (velaBundleResolveSubindex(qs->opt.bundlePath, "vis",
                                          qs->bundle.visAnchor,
                                          visPfx, sizeof(visPfx)) != 0 ||
                loadOneSubindex(visPfx, qs->bundle.visAnchor,
                                &qs->visMeta, &qs->visIdx, &qs->visDocs,
                                &qs->visHasIdx, &qs->visHasDocs, &qs->visShardFd,
                                &qs->visPages, &qs->visPageCap) != 0) {
                if (lockFd >= 0) close(lockFd);
                return -1;
            }
            if (qs->visMeta.hdr.fmt != VELA_FMT_INT8 ||
                qs->visMeta.hdr.dim != qs->meta.hdr.dim) {
                if (lockFd >= 0) close(lockFd);
                fprintf(stderr, "[FAIL] Visual subindex must be INT8 matching text dim\n");
                return -1;
            }
            qs->hasVis = true;
        }

        if (lockFd >= 0) close(lockFd);
    } else {
        uint8_t pinned[VELA_HASH_BYTES];
        const uint8_t *pin = NULL;
        if (qs->opt.anchor) {
            if (velaHexToHash(qs->opt.anchor, pinned) != 0) {
                fprintf(stderr, "[FAIL] Invalid --anchor hex\n");
                return -1;
            }
            pin = pinned;
        }
        if (loadOneSubindex(qs->opt.prefix, pin,
                            &qs->meta, &qs->idx, &qs->docs,
                            &qs->hasIdx, &qs->hasDocs, &qs->shardFd,
                            &qs->pages, &qs->pageCap) != 0) {
            return -1;
        }
        {
            char lexPath[PATH_MAX];
            if (snprintf(lexPath, sizeof(lexPath), "%s.vlex", qs->opt.prefix) >= (int)sizeof(lexPath)) {
                return -1;
            }
            if (velaLexLoad(lexPath, qs->meta.hdr.anchorHash, qs->meta.hdr.docsHash,
                            qs->meta.hdr.nVecs, qs->docs.hdr.nFiles, &qs->lex) == 0) {
                qs->hasLex = true;
            } else if (errno != ENOENT) {
                fprintf(stderr, "[FAIL] Corrupt or mismatched .vlex sidecar %s\n", lexPath);
                return -1;
            } else if (qs->opt.hybrid || qs->opt.jsonOut) {
                fprintf(stderr, "[FAIL] Missing .vlex sidecar required for --hybrid/--json: %s\n", lexPath);
                return -1;
            }
        }
        if (snprintf(qs->graphPath, sizeof(qs->graphPath), "%s.vgraph", qs->opt.prefix) >= (int)sizeof(qs->graphPath)) qs->graphPath[0] = '\0';
    }

    /* Defer initRoot() until /open or /source needs raw HDD access (zero-wake startup). */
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
    velaTopKDestroy(&qs->lastVis.tk);
    free(qs->pages);
    free(qs->visPages);
    velaVkDestroy(&qs->vk);
    velaRingDestroy(&qs->ctx, &qs->ring);
    vkCtxDestroy(&qs->ctx);

    if (qs->shardFd >= 0) close(qs->shardFd);
    if (qs->visShardFd >= 0) close(qs->visShardFd);
    if (qs->rootFd >= 0) close(qs->rootFd);

    velaDocsDestroy(&qs->visDocs);
    velaIndexDestroy(&qs->visIdx);
    velaMetaDestroy(&qs->visMeta);
    velaGraphDestroy(&qs->graph);
    velaLexDestroy(&qs->lex);
    velaDocsDestroy(&qs->docs);
    velaIndexDestroy(&qs->idx);
    velaMetaDestroy(&qs->meta);
}

int main(int argc, char **argv) {
    if (setvbuf(stdout, NULL, _IOLBF, 0) != 0) return 1;

    QuerySession qs = {
        .ring = VELA_RING_INIT,
        .shardFd = -1,
        .visShardFd = -1,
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

    char cleanText[4096];
    const char *queryForRun = qs.opt.text;
    if (qs.opt.text) {
        if (!parseQueryFilters(qs.opt.text, &qs.opt, &qs.activeFilter, cleanText, sizeof(cleanText))) goto cleanup;
        queryForRun = cleanText;
    } else {
        if (!parseQueryFilters(NULL, &qs.opt, &qs.activeFilter, cleanText, sizeof(cleanText))) goto cleanup;
    }
    uint64_t hddBytes0 = readHddReadBytes();
    uint64_t t0 = nowMonoNs();

    if (qs.opt.text) {
        erc = embedText(&qs, queryForRun, vec);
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

    erc = runFloatQuery(&qs, vec, (double)(t1 - t0) * 1e-6, hddBytes0,
                        qs.opt.proof, false, queryForRun);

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
