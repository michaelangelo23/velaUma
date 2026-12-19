#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "velaDocs.h"
#include "velaEmbed.h"
#include "velaFormat.h"
#include "velaIndex.h"
#include "velaShaNi.h"
#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <endian.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef VELA_EXTRACT_DEADLINE_MS
#define VELA_EXTRACT_DEADLINE_MS 180000ULL
#endif

static volatile sig_atomic_t gPackStop = 0;
static volatile sig_atomic_t gPackSig  = 0;

static void onPackSig(int sig) {
    gPackStop = 1;
    if (gPackSig == 0 || sig == SIGTERM) gPackSig = sig;
}

static uint64_t packMonoMs(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
}

static void ensureStdFds(void) {
    for (int i = 0; i < 3; i++) {
        if (fcntl(i, F_GETFD) < 0 && errno == EBADF) {
            int fd = open("/dev/null", O_RDWR);
            if (fd >= 0 && fd > 2) close(fd);
        }
    }
}

static void usage(void) {
    fprintf(stderr,
        "usage:\n"
        "  velaPack build  --fmt int4|int8 [--dim 128..768] --vecs N --seed S --out PREFIX\n"
        "  velaPack import --fvecs FILE --fmt int4|int8 [--clusters K] [--iters N] [--max-vecs N] --out PREFIX\n"
        "  velaPack ingest --dir DIR [--dir DIR2 ...] [--abs-paths] [--pdfs] --fmt int4|int8\n"
        "                  [--clusters K] [--chunk-lines N] [--overlap N] [--dim 768]\n"
        "                  [--embed-url URL] [--model GGUF] [--llama-server BIN] --out PREFIX\n"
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

static int writeAllFd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t w = write(fd, p, len);
        if (w < 0) { if (errno == EINTR) continue; return -1; }
        if (w == 0) { errno = EIO; return -1; }
        p += (size_t)w; len -= (size_t)w;
    }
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

static int fsyncParentDir(const char *path) {
    char dirBuf[PATH_MAX];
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
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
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

/* ---------- Hardened VMAN v2 incremental manifest (O(1) hash lookup + modelId + SHA-256) ---------- */
enum {
    VELA_MAN_VERSION     = 2,
    VELA_MAN_HDR_BYTES   = 56,
    VELA_MAN_MAX_CHUNKS  = 100000u,
    VELA_MAN_MAX_ENTRIES = 1048576u,
    VELA_BACKEND_CPU     = 0u,
    VELA_BACKEND_VK      = 1u,
    VELA_BACKEND_EXT     = 2u
};

typedef struct {
    uint8_t  magic[4];
    uint32_t version;
    uint32_t dim;
    uint32_t count;
    uint32_t embedBackend;
    uint32_t reserved0;
    uint8_t  modelId[VELA_HASH_BYTES];
} VelaManHdr;

_Static_assert(sizeof(VelaManHdr) == VELA_MAN_HDR_BYTES, "VelaManHdr must be 56B");

typedef struct {
    uint8_t  hash[VELA_HASH_BYTES];
    uint32_t nChunks;
    bool     used;
    float   *vecs; /* nChunks * dim */
} ManEntry;

typedef struct {
    uint32_t  dim;
    uint32_t  embedBackend;
    uint8_t   modelId[VELA_HASH_BYTES];
    ManEntry *entries;
    size_t    count;
    size_t    cap;
    size_t   *buckets; /* open-addressing table storing entry index + 1 (0 = empty) */
    size_t    bucketCap;
} VelaManifest;

static uint64_t manSlotHash(const uint8_t hash[VELA_HASH_BYTES], uint32_t nChunks) {
    uint64_t h = 0;
    memcpy(&h, hash, sizeof(h));
    h ^= (uint64_t)nChunks * 0x9e3779b97f4a7c15ULL;
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    return h;
}

static void manDestroy(VelaManifest *m) {
    if (!m) return;
    for (size_t i = 0; i < m->count; i++) free(m->entries[i].vecs);
    free(m->entries);
    free(m->buckets);
    memset(m, 0, sizeof(*m));
}

static int manRehash(VelaManifest *m, size_t newBucketCap) {
    size_t *nb = calloc(newBucketCap, sizeof(size_t));
    if (!nb) return -1;
    size_t mask = newBucketCap - 1u;
    for (size_t i = 0; i < m->count; i++) {
        size_t pos = (size_t)manSlotHash(m->entries[i].hash, m->entries[i].nChunks) & mask;
        while (nb[pos] != 0) pos = (pos + 1u) & mask;
        nb[pos] = i + 1u;
    }
    free(m->buckets);
    m->buckets = nb;
    m->bucketCap = newBucketCap;
    return 0;
}

static int manFind(const VelaManifest *m, const uint8_t hash[VELA_HASH_BYTES], uint32_t nChunks) {
    if (!m || m->count == 0 || !m->buckets || m->bucketCap == 0) return -1;
    size_t mask = m->bucketCap - 1u;
    size_t pos = (size_t)manSlotHash(hash, nChunks) & mask;
    for (;;) {
        size_t slot = m->buckets[pos];
        if (slot == 0) return -1;
        size_t idx = slot - 1u;
        if (m->entries[idx].nChunks == nChunks && sha256Equal(m->entries[idx].hash, hash)) {
            return (int)idx;
        }
        pos = (pos + 1u) & mask;
    }
}

static int manPut(VelaManifest *m, const uint8_t hash[VELA_HASH_BYTES],
                  uint32_t nChunks, const float *vecs, bool markUsed) {
    if (!m || nChunks == 0 || nChunks > VELA_MAN_MAX_CHUNKS || !vecs || m->dim == 0) return -1;
    size_t stride = (size_t)m->dim * sizeof(float);
    if ((size_t)nChunks > SIZE_MAX / stride) return -1;
    size_t bytes = (size_t)nChunks * stride;

    int idx = manFind(m, hash, nChunks);
    if (idx >= 0) {
        memcpy(m->entries[idx].vecs, vecs, bytes);
        if (markUsed) m->entries[idx].used = true;
        return 0;
    }
    if (m->count >= VELA_MAN_MAX_ENTRIES) return -1;

    if (m->count == m->cap) {
        size_t nc = m->cap ? m->cap * 2u : 64u;
        if (nc > VELA_MAN_MAX_ENTRIES) nc = VELA_MAN_MAX_ENTRIES;
        ManEntry *ne = realloc(m->entries, nc * sizeof(ManEntry));
        if (!ne) return -1;
        m->entries = ne;
        m->cap = nc;
    }
    if (m->bucketCap == 0 || (m->count + 1u) * 2u >= m->bucketCap) {
        size_t nbc = m->bucketCap ? m->bucketCap * 2u : 128u;
        while ((m->count + 1u) * 2u >= nbc) nbc *= 2u;
        if (manRehash(m, nbc) != 0) return -1;
    }

    float *copy = malloc(bytes);
    if (!copy) return -1;
    memcpy(copy, vecs, bytes);

    size_t posIdx = m->count;
    memcpy(m->entries[posIdx].hash, hash, VELA_HASH_BYTES);
    m->entries[posIdx].nChunks = nChunks;
    m->entries[posIdx].used    = markUsed;
    m->entries[posIdx].vecs    = copy;
    m->count++;

    size_t mask = m->bucketCap - 1u;
    size_t bpos = (size_t)manSlotHash(hash, nChunks) & mask;
    while (m->buckets[bpos] != 0) bpos = (bpos + 1u) & mask;
    m->buckets[bpos] = posIdx + 1u;
    return 0;
}

static int readAllHashFd(int fd, void *buf, size_t len, Sha256Ctx *hctx) {
    if (readAllFd(fd, buf, len) != 0) return -1;
    if (hctx) sha256Update(hctx, buf, len);
    return 0;
}

static void manLoad(const char *path, uint32_t dim, uint32_t expectedBackend,
                    const uint8_t expectedModelId[VELA_HASH_BYTES],
                    VelaManifest *m) {
    memset(m, 0, sizeof(*m));
    m->dim = dim;
    m->embedBackend = expectedBackend;
    memcpy(m->modelId, expectedModelId, VELA_HASH_BYTES);

    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        fprintf(stderr, "[WARNING] .vmanifest ignored: not a regular file\n");
        close(fd);
        return;
    }
    uint64_t fileSz = (uint64_t)st.st_size;
    if (fileSz < (uint64_t)(sizeof(VelaManHdr) + VELA_HASH_BYTES)) {
        fprintf(stderr, "[WARNING] .vmanifest ignored: truncated header\n");
        close(fd);
        return;
    }

    Sha256Ctx hctx;
    sha256Init(&hctx, true);

    VelaManHdr hdr;
    if (readAllHashFd(fd, &hdr, sizeof(hdr), &hctx) != 0 ||
        memcmp(hdr.magic, "VMAN", 4) != 0) {
        fprintf(stderr, "[WARNING] .vmanifest ignored: invalid magic\n");
        close(fd);
        return;
    }
    if (hdr.version != VELA_MAN_VERSION) {
        fprintf(stderr, "[WARNING] .vmanifest ignored: version %u != %u (rebuilding cache)\n",
                hdr.version, (unsigned)VELA_MAN_VERSION);
        close(fd);
        return;
    }
    if (hdr.dim != dim || hdr.embedBackend != expectedBackend ||
        hdr.reserved0 != 0 || !sha256Equal(hdr.modelId, expectedModelId)) {
        fprintf(stderr, "[WARNING] .vmanifest ignored: model, backend, or dimension changed\n");
        close(fd);
        return;
    }
    if (hdr.count > VELA_MAN_MAX_ENTRIES) {
        fprintf(stderr, "[WARNING] .vmanifest ignored: entry count exceeds cap\n");
        close(fd);
        return;
    }

    VelaManifest tmp = {0};
    tmp.dim = dim;
    tmp.embedBackend = expectedBackend;
    memcpy(tmp.modelId, expectedModelId, VELA_HASH_BYTES);

    uint64_t rem = fileSz - (uint64_t)sizeof(hdr) - (uint64_t)VELA_HASH_BYTES;
    size_t stride = (size_t)dim * sizeof(float);
    bool bad = false;

    for (uint32_t i = 0; i < hdr.count; i++) {
        if (rem < (uint64_t)(VELA_HASH_BYTES + 4u)) { bad = true; break; }
        uint8_t h[VELA_HASH_BYTES];
        uint32_t nc = 0;
        if (readAllHashFd(fd, h, VELA_HASH_BYTES, &hctx) != 0 ||
            readAllHashFd(fd, &nc, sizeof(nc), &hctx) != 0) {
            bad = true; break;
        }
        rem -= (uint64_t)(VELA_HASH_BYTES + 4u);
        if (nc == 0 || nc > VELA_MAN_MAX_CHUNKS || (size_t)nc > SIZE_MAX / stride) {
            bad = true; break;
        }
        size_t bytes = (size_t)nc * stride;
        if ((uint64_t)bytes > rem) { bad = true; break; }

        float *v = malloc(bytes);
        if (!v || readAllHashFd(fd, v, bytes, &hctx) != 0) {
            free(v); bad = true; break;
        }
        rem -= (uint64_t)bytes;

        size_t nFloats = (size_t)nc * (size_t)dim;
        for (size_t k = 0; k < nFloats; k++) {
            if (!isfinite(v[k])) { bad = true; break; }
        }
        if (bad || manPut(&tmp, h, nc, v, false) != 0) {
            free(v); bad = true; break;
        }
        free(v);
    }

    uint8_t fileDigest[VELA_HASH_BYTES];
    uint8_t calcDigest[VELA_HASH_BYTES];
    if (!bad) {
        if (rem != 0 || readAllFd(fd, fileDigest, VELA_HASH_BYTES) != 0 ||
            sha256Final(&hctx, calcDigest) != 0 || !sha256Equal(fileDigest, calcDigest)) {
            bad = true;
        }
    }
    close(fd);

    if (bad) {
        fprintf(stderr, "[WARNING] .vmanifest ignored: checksum or payload validation failed\n");
        manDestroy(&tmp);
        return;
    }

    *m = tmp;
}

static int writeAllHashFd(int fd, const void *buf, size_t len, Sha256Ctx *hctx) {
    if (hctx) sha256Update(hctx, buf, len);
    return writeAllFd(fd, buf, len);
}

static int manSave(const char *path, const VelaManifest *m, bool onlyUsed) {
    if (!path || !m) return 0;

    uint32_t saveCount = 0;
    for (size_t i = 0; i < m->count; i++) {
        if ((!onlyUsed || m->entries[i].used) &&
            m->entries[i].nChunks > 0 && m->entries[i].nChunks <= VELA_MAN_MAX_CHUNKS) {
            if (saveCount >= VELA_MAN_MAX_ENTRIES) break;
            saveCount++;
        }
    }
    if (saveCount == 0) return 0;

    char tmp[PATH_MAX];
    static uint64_t seq = 0;
    uint64_t s = __atomic_fetch_add(&seq, 1, __ATOMIC_RELAXED);
    if (snprintf(tmp, sizeof(tmp), "%s.%ld.%llu.tmp",
                 path, (long)getpid(), (unsigned long long)s) >= (int)sizeof(tmp)) {
        errno = ENAMETOOLONG;
        return -1;
    }
    int fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (fd < 0) return -1;

    Sha256Ctx hctx;
    sha256Init(&hctx, true);

    VelaManHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "VMAN", 4);
    hdr.version      = VELA_MAN_VERSION;
    hdr.dim          = m->dim;
    hdr.count        = saveCount;
    hdr.embedBackend = m->embedBackend;
    hdr.reserved0    = 0u;
    memcpy(hdr.modelId, m->modelId, VELA_HASH_BYTES);

    int rc = writeAllHashFd(fd, &hdr, sizeof(hdr), &hctx);
    uint32_t written = 0;
    for (size_t i = 0; rc == 0 && i < m->count && written < saveCount; i++) {
        if (onlyUsed && !m->entries[i].used) continue;
        uint32_t nc = m->entries[i].nChunks;
        if (nc == 0 || nc > VELA_MAN_MAX_CHUNKS) continue;
        size_t bytes = (size_t)nc * (size_t)m->dim * sizeof(float);
        if (writeAllHashFd(fd, m->entries[i].hash, VELA_HASH_BYTES, &hctx) != 0 ||
            writeAllHashFd(fd, &nc, sizeof(nc), &hctx) != 0 ||
            writeAllHashFd(fd, m->entries[i].vecs, bytes, &hctx) != 0) {
            rc = -1;
        }
        written++;
    }

    uint8_t digest[VELA_HASH_BYTES];
    if (rc == 0 && (sha256Final(&hctx, digest) != 0 ||
                    writeAllFd(fd, digest, VELA_HASH_BYTES) != 0)) {
        rc = -1;
    }
    if (rc == 0 && fdatasync(fd) != 0) rc = -1;
    if (close(fd) != 0) rc = -1;
    if (rc == 0 && (rename(tmp, path) != 0 || fsyncParentDir(path) != 0)) rc = -1;
    if (rc != 0) unlink(tmp);
    return rc;
}

static bool loopbackPortListening(uint16_t port) {
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) return false;
    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_port = htons(port);
    sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int r = connect(fd, (struct sockaddr *)&sin, sizeof(sin));
    bool up = false;
    if (r == 0) {
        up = true;
    } else if (errno == EINPROGRESS) {
        struct pollfd pfd = { .fd = fd, .events = POLLOUT };
        if (poll(&pfd, 1, 100) > 0) {
            int soErr = 0;
            socklen_t sl = sizeof(soErr);
            if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &soErr, &sl) == 0 && soErr == 0) {
                up = true;
            }
        }
    }
    close(fd);
    return up;
}

static int computeLocalModelId(const char *modelPathOpt, uint32_t dim, uint8_t outId[VELA_HASH_BYTES]) {
    const char *modPath = (modelPathOpt && modelPathOpt[0]) ? modelPathOpt : getenv("VELA_EMBED_MODEL");
    if (!modPath || !modPath[0]) modPath = "/mnt/hd1/velaModels/nomic-embed-text-v1.5.Q8_0.gguf";

    char realMod[PATH_MAX];
    if (!realpath(modPath, realMod)) return -1;

    int fd = open(realMod, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        close(fd);
        return -1;
    }

    uint8_t *ioBuf = malloc(1024u * 1024u);
    if (!ioBuf) { close(fd); return -1; }

    Sha256Ctx fCtx;
    sha256Init(&fCtx, true);
    int rc = 0;
    for (;;) {
        if (gPackStop) { rc = -2; break; }
        ssize_t r = read(fd, ioBuf, 1024u * 1024u);
        if (r < 0) { if (errno == EINTR) continue; rc = -1; break; }
        if (r == 0) break;
        sha256Update(&fCtx, ioBuf, (size_t)r);
    }
    free(ioBuf);
    close(fd);
    if (rc != 0) return rc;

    uint8_t ggufHash[VELA_HASH_BYTES];
    if (sha256Final(&fCtx, ggufHash) != 0) return -1;

    /* Matches velaEmbedFingerprint() "VEMB_GGUF_V2" domain so spawned and pre-running servers agree. */
    static const char tag[] = "VEMB_GGUF_V2";
    uint32_t leDim = htole32(dim);
    Sha256Ctx idCtx;
    sha256Init(&idCtx, true);
    sha256Update(&idCtx, tag, sizeof(tag));
    sha256Update(&idCtx, &leDim, sizeof(leDim));
    sha256Update(&idCtx, ggufHash, VELA_HASH_BYTES);
    return (sha256Final(&idCtx, outId) == 0) ? 0 : -1;
}

static int computeClientModelId(VelaEmbedClient *emb, uint32_t dim, uint8_t outId[VELA_HASH_BYTES]) {
    return velaEmbedFingerprint(emb, dim, outId);
}

/* ---------- Multi-drive file scanner + sandboxed CSV/Office/PDF adapters ---------- */
typedef enum {
    KIND_NONE = 0,
    KIND_TEXT = 1,
    KIND_CSV  = 2,
    KIND_PDF  = 3,
    KIND_DOCX = 4,
    KIND_PPTX = 5
} FileKind;

typedef enum {
    EXT_OK = 0,
    EXT_TRUNCATED,
    EXT_FAILED,
    EXT_TIMEOUT,
    EXT_CANCELLED
} ExtractStatus;

typedef struct {
    size_t ok;
    size_t truncated;
    size_t failed;
    size_t timeout;
} ExtractCounts;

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
            strcmp(name, "results") == 0 || strcmp(name, "lost+found") == 0 ||
            strcmp(name, "velaArchive") == 0 || strcmp(name, "velaCorpora") == 0 ||
            strcmp(name, "velaModels") == 0);
}

static FileKind classifyFile(const char *name, bool includePdfs) {
    if (strcmp(name, "CMakeLists.txt") == 0 || strcmp(name, "Makefile") == 0 ||
        strcmp(name, "LICENSE") == 0 || strcmp(name, "README") == 0) return KIND_TEXT;
    const char *dot = strrchr(name, '.');
    if (!dot) return KIND_NONE;
    if (strcasecmp(dot, ".csv") == 0 || strcasecmp(dot, ".tsv") == 0) return KIND_CSV;
    if (strcasecmp(dot, ".docx") == 0) return KIND_DOCX;
    if (strcasecmp(dot, ".pptx") == 0) return KIND_PPTX;
    if (includePdfs && strcasecmp(dot, ".pdf") == 0) return KIND_PDF;

    static const char *exts[] = {
        ".c", ".h", ".cc", ".cpp", ".hpp", ".comp", ".glsl",
        ".md", ".txt", ".rst", ".py", ".sh", ".json", ".yaml", ".yml",
        ".toml", ".cmake", ".rs", ".go", ".js", ".ts", ".s", ".S", ".asm", ".tex"
    };
    for (size_t i = 0; i < sizeof(exts) / sizeof(exts[0]); i++) {
        if (strcasecmp(dot, exts[i]) == 0) return KIND_TEXT;
    }
    return KIND_NONE;
}

static int scanDirFd(int dirFd, const char *relSub, bool includePdfs, FileList *fl) {
    int dupFd = dup(dirFd);
    if (dupFd < 0) return -1;
    DIR *dp = fdopendir(dupFd);
    if (!dp) { close(dupFd); return -1; }

    struct dirent *de;
    while ((de = readdir(dp)) != NULL && !gPackStop) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        if (de->d_name[0] == '.') continue;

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
            int subRc = scanDirFd(subFd, childRel, includePdfs, fl);
            close(subFd);
            if (subRc != 0) { closedir(dp); return -1; }
        } else if (S_ISREG(st.st_mode)) {
            FileKind k = classifyFile(de->d_name, includePdfs);
            if (k == KIND_NONE || st.st_size <= 0) continue;
            if (k == KIND_TEXT && st.st_size > (off_t)(4 * 1024 * 1024)) continue;
            if ((k == KIND_DOCX || k == KIND_PPTX || k == KIND_CSV) &&
                st.st_size > (off_t)(64 * 1024 * 1024)) continue;
            if (k == KIND_PDF && st.st_size > (off_t)(256 * 1024 * 1024)) continue;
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
    int curFd = fcntl(rootFd, F_DUPFD_CLOEXEC, 3);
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

static size_t trimUtf8Tail(const char *buf, size_t len) {
    size_t i = len;
    while (i > 0 && ((unsigned char)buf[i - 1] & 0xC0u) == 0x80u) i--;
    if (i > 0 && (unsigned char)buf[i - 1] >= 0xC0u) {
        unsigned char lead = (unsigned char)buf[i - 1];
        size_t need = (lead >= 0xF0u) ? 4u : (lead >= 0xE0u) ? 3u : 2u;
        if (len - (i - 1u) < need) return i - 1u;
    }
    return len;
}

/* Sandboxed fork+execve stdin->stdout extractor for PDF (pdftotext) & DOCX/PPTX (python3 -I -B). */
static char *runStdinExtractor(int srcFd, FileKind kind, size_t *outLen, ExtractStatus *outSt) {
    if (outLen) *outLen = 0;
    if (outSt) *outSt = EXT_FAILED;
    if (gPackStop) { if (outSt) *outSt = EXT_CANCELLED; return NULL; }
    if (lseek(srcFd, 0, SEEK_SET) != 0) return NULL;

    int pfd[2];
    if (pipe2(pfd, O_CLOEXEC | O_NONBLOCK) != 0) return NULL;

    pid_t parentPid = getpid();
    pid_t pid = fork();
    if (pid < 0) { close(pfd[0]); close(pfd[1]); return NULL; }
    if (pid == 0) {
        (void)setpgid(0, 0);
        (void)prctl(PR_SET_PDEATHSIG, SIGKILL);
        if (getppid() != parentPid) _exit(127);

        struct sigaction dfl;
        memset(&dfl, 0, sizeof(dfl));
        dfl.sa_handler = SIG_DFL;
        sigemptyset(&dfl.sa_mask);
        (void)sigaction(SIGINT, &dfl, NULL);
        (void)sigaction(SIGTERM, &dfl, NULL);
        (void)sigaction(SIGPIPE, &dfl, NULL);

        struct rlimit rl;
        rl.rlim_cur = rl.rlim_max = (rlim_t)(1024ULL << 20); /* 1 GiB VA cap */
        (void)setrlimit(RLIMIT_AS, &rl);
        rl.rlim_cur = rl.rlim_max = 120;
        (void)setrlimit(RLIMIT_CPU, &rl);
        rl.rlim_cur = rl.rlim_max = 0;
        (void)setrlimit(RLIMIT_CORE, &rl);

        int inFd = fcntl(srcFd, F_DUPFD_CLOEXEC, 3);
        int outFd = fcntl(pfd[1], F_DUPFD_CLOEXEC, 3);
        int devNull = open("/dev/null", O_WRONLY);
        if (inFd < 0 || outFd < 0 || devNull < 0) _exit(127);

        int nullSafe = (devNull <= 2) ? fcntl(devNull, F_DUPFD_CLOEXEC, 3) : devNull;
        if (nullSafe < 0) _exit(127);

        if (dup2(inFd, STDIN_FILENO) < 0 ||
            dup2(outFd, STDOUT_FILENO) < 0 ||
            dup2(nullSafe, STDERR_FILENO) < 0) _exit(127);

        int flOut = fcntl(STDOUT_FILENO, F_GETFL);
        if (flOut >= 0) (void)fcntl(STDOUT_FILENO, F_SETFL, flOut & ~O_NONBLOCK);
        int flIn = fcntl(STDIN_FILENO, F_GETFL);
        if (flIn >= 0) (void)fcntl(STDIN_FILENO, F_SETFL, flIn & ~O_NONBLOCK);

        if (close_range(3u, UINT_MAX, 0) != 0) _exit(127);

        char *envp[] = { "PATH=/usr/bin:/bin", "LC_ALL=C.UTF-8", NULL };
        if (kind == KIND_PDF) {
            char *argv[] = { "/usr/bin/pdftotext", "-q", "-enc", "UTF-8", "-", "-", NULL };
            execve("/usr/bin/pdftotext", argv, envp);
        } else {
            static const char *pyScript =
                "import sys,io,re,zipfile,xml.etree.ElementTree as ET\n"
                "M=32<<20; T=64<<20; N=4096\n"
                "raw=sys.stdin.buffer.read((64<<20)+1)\n"
                "if len(raw)>(64<<20): sys.exit(2)\n"
                "z=zipfile.ZipFile(io.BytesIO(raw))\n"
                "nl=z.namelist()\n"
                "if 'word/document.xml' in nl:\n"
                "  names=['word/document.xml']\n"
                "else:\n"
                "  names=sorted((n for n in nl if re.fullmatch(r'ppt/slides/slide[0-9]+\\.xml',n)),\n"
                "               key=lambda n:int(re.search(r'([0-9]+)\\.xml$',n).group(1)))\n"
                "if len(names)>N: sys.exit(3)\n"
                "o=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8',errors='replace')\n"
                "tot=0\n"
                "for n in names:\n"
                "  inf=z.getinfo(n); tot+=inf.file_size\n"
                "  if inf.file_size>M or tot>T: sys.exit(4)\n"
                "  with z.open(inf) as f: d=f.read(M+1)\n"
                "  if len(d)>M: sys.exit(4)\n"
                "  dl=d.lower()\n"
                "  if b'<!doctype' in dl or b'<!entity' in dl: sys.exit(5)\n"
                "  t=' '.join(s.strip() for s in ET.fromstring(d).itertext() if s.strip())\n"
                "  if t: o.write(t+'\\n')\n"
                "o.flush()\n";
            char *argv[] = { "/usr/bin/python3", "-I", "-B", "-c", (char *)pyScript, NULL };
            execve("/usr/bin/python3", argv, envp);
        }
        _exit(127);
    }
    (void)setpgid(pid, pid);
    close(pfd[1]);

    size_t maxOut = 512u * 1024u;
    size_t cap = 16384u, len = 0;
    char *buf = malloc(cap);
    if (!buf) {
        close(pfd[0]);
        (void)kill(-pid, SIGKILL);
        (void)kill(pid, SIGKILL);
        while (waitpid(pid, NULL, 0) < 0 && errno == EINTR) {}
        return NULL;
    }

    uint64_t deadline = packMonoMs() + (uint64_t)VELA_EXTRACT_DEADLINE_MS;
    ExtractStatus status = EXT_OK;
    bool gotEof = false;

    for (;;) {
        if (gPackStop) { status = EXT_CANCELLED; break; }
        uint64_t now = packMonoMs();
        if (now >= deadline) { status = EXT_TIMEOUT; break; }

        struct pollfd prfd = { .fd = pfd[0], .events = POLLIN };
        int waitMs = (deadline - now > 100ULL) ? 100 : (int)(deadline - now);
        int pr = poll(&prfd, 1, waitMs);
        if (pr < 0) {
            if (errno == EINTR) continue;
            status = EXT_FAILED;
            break;
        }
        if (pr == 0) continue;

        if (len + 4096u >= cap) {
            if (cap >= maxOut) { status = EXT_TRUNCATED; break; }
            size_t nc = cap * 2u;
            if (nc > maxOut) nc = maxOut;
            char *nb = realloc(buf, nc);
            if (!nb) { status = EXT_FAILED; break; }
            buf = nb;
            cap = nc;
        }

        ssize_t r = read(pfd[0], buf + len, cap - len - 1u);
        if (r < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            status = EXT_FAILED;
            break;
        }
        if (r == 0) { gotEof = true; break; }
        len += (size_t)r;
        if (len >= maxOut - 1u) { status = EXT_TRUNCATED; break; }
    }

    close(pfd[0]);
    if (!gotEof) {
        (void)kill(-pid, SIGKILL);
        (void)kill(pid, SIGKILL);
    }

    int wst = 0;
    while (waitpid(pid, &wst, 0) < 0 && errno == EINTR) {}
    (void)kill(-pid, SIGKILL);

    if (status == EXT_OK) {
        if (!gotEof || !WIFEXITED(wst) || WEXITSTATUS(wst) != 0) {
            status = EXT_FAILED;
        }
    }

    if (status != EXT_OK && status != EXT_TRUNCATED) {
        free(buf);
        if (outSt) *outSt = status;
        return NULL;
    }

    /* Replace embedded NULs in extracted prose with spaces instead of dropping the doc. */
    for (size_t i = 0; i < len; i++) {
        if (buf[i] == '\0') buf[i] = ' ';
    }
    len = trimUtf8Tail(buf, len);
    buf[len] = '\0';
    if (outLen) *outLen = len;
    if (outSt) *outSt = status;
    return buf;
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
    char    **texts;
    uint32_t *fileGroupStart;
    uint32_t *fileGroupCount;
    uint8_t (*fileHashes)[VELA_HASH_BYTES];
    size_t    nFileGroups;
    size_t    fileGroupCap;
    size_t    count;
    size_t    cap;
} ChunkTexts;

static void destroyChunkTexts(ChunkTexts *ct) {
    if (!ct) return;
    for (size_t i = 0; i < ct->count; i++) free(ct->texts[i]);
    free(ct->texts);
    free(ct->fileGroupStart);
    free(ct->fileGroupCount);
    free(ct->fileHashes);
    memset(ct, 0, sizeof(*ct));
}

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

static int pushFileGroup(ChunkTexts *ct, uint32_t start, uint32_t cnt, const uint8_t hash[VELA_HASH_BYTES]) {
    if (cnt == 0) return 0;
    if (ct->nFileGroups == ct->fileGroupCap) {
        size_t nc = ct->fileGroupCap ? ct->fileGroupCap * 2u : 64u;
        uint32_t *ns = realloc(ct->fileGroupStart, nc * sizeof(uint32_t));
        if (!ns) return -1;
        ct->fileGroupStart = ns;
        uint32_t *nk = realloc(ct->fileGroupCount, nc * sizeof(uint32_t));
        if (!nk) return -1;
        ct->fileGroupCount = nk;
        uint8_t (*nh)[VELA_HASH_BYTES] = realloc(ct->fileHashes, nc * VELA_HASH_BYTES);
        if (!nh) return -1;
        ct->fileHashes = nh;
        ct->fileGroupCap = nc;
    }
    ct->fileGroupStart[ct->nFileGroups] = start;
    ct->fileGroupCount[ct->nFileGroups] = cnt;
    memcpy(ct->fileHashes[ct->nFileGroups], hash, VELA_HASH_BYTES);
    ct->nFileGroups++;
    return 0;
}

static int emitSingleChunk(const char *slice, size_t sliceLen, const char *displayPath,
                           uint32_t dispS, uint32_t dispE, uint32_t *fileIdx,
                           VelaDocsBuilder *db, ChunkTexts *ct, Sha256Ctx *hCtx) {
    bool hasNonWs = false;
    for (size_t i = 0; i < sliceLen; i++) {
        if (!isspace((unsigned char)slice[i])) { hasNonWs = true; break; }
    }
    if (!hasNonWs) return 0;

    if (*fileIdx == UINT32_MAX && velaDocsBuilderAddFile(db, displayPath, fileIdx) != 0) {
        return -1;
    }
    char snip[144];
    makeSnippet(slice, sliceLen, snip);
    if (velaDocsBuilderAddChunk(db, *fileIdx, dispS, dispE, snip) != 0) return -1;

    size_t dispLen = strlen(displayPath);
    size_t hdrLen = 17u + dispLen + 1u;
    char *embTxt = malloc(hdrLen + sliceLen + 1u);
    if (!embTxt) return -1;
    memcpy(embTxt, "search_document: ", 17u);
    memcpy(embTxt + 17u, displayPath, dispLen);
    embTxt[17u + dispLen] = '\n';
    memcpy(embTxt + hdrLen, slice, sliceLen);
    size_t totalLen = hdrLen + sliceLen;
    embTxt[totalLen] = '\0';

    if (pushChunkText(ct, embTxt) != 0) { free(embTxt); return -1; }
    sha256Update(hCtx, embTxt, totalLen);
    return 0;
}

/* UTF-8 safe sliding byte-window emitter (900 B max, 128 B overlap, codepoint-aligned start & end). */
static int emitByteWindows(const char *buf, size_t segStart, size_t segEnd,
                           const char *displayPath, uint32_t dispS, uint32_t dispE,
                           uint32_t *fileIdx, VelaDocsBuilder *db, ChunkTexts *ct, Sha256Ctx *hCtx) {
    size_t b0 = segStart;
    while (b0 < segEnd) {
        while (b0 < segEnd && ((unsigned char)buf[b0] & 0xC0u) == 0x80u) b0++;
        if (b0 >= segEnd) break;

        size_t rawLen = (segEnd - b0 > 900u) ? 900u : (segEnd - b0);
        if (b0 + rawLen < segEnd) {
            rawLen = trimUtf8Tail(buf + b0, rawLen);
        }
        if (rawLen == 0) {
            /* Ensure forward progress even on degenerate malformed bytes. */
            rawLen = (segEnd - b0 > 900u) ? 900u : (segEnd - b0);
        }

        if (emitSingleChunk(buf + b0, rawLen, displayPath, dispS, dispE,
                            fileIdx, db, ct, hCtx) != 0) {
            return -1;
        }

        if (b0 + rawLen >= segEnd) break;
        size_t nextB0 = (rawLen > 128u) ? (b0 + rawLen - 128u) : (b0 + rawLen);
        while (nextB0 < segEnd && ((unsigned char)buf[nextB0] & 0xC0u) == 0x80u) nextB0++;
        if (nextB0 <= b0) {
            nextB0 = b0 + rawLen;
            while (nextB0 < segEnd && ((unsigned char)buf[nextB0] & 0xC0u) == 0x80u) nextB0++;
            if (nextB0 <= b0) break;
        }
        b0 = nextB0;
    }
    return 0;
}

static int chunkCsvSummary(int fd, const char *displayPath, VelaDocsBuilder *db, ChunkTexts *ct) {
    struct stat st;
    if (fstat(fd, &st) != 0) return 0;
    size_t headMax = 16384u;
    char *head = malloc(headMax + 1u);
    if (!head) return -1;
    size_t got = 0;
    while (got < headMax) {
        ssize_t r = read(fd, head + got, headMax - got);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        got += (size_t)r;
    }
    head[got] = '\0';
    if (got == 0 || memchr(head, '\0', got) != NULL) { free(head); return 0; }

    char summary[1024];
    size_t pos = 0;
    int hdrLines = 0;
    uint32_t physLine = 0;
    uint32_t lastPhysLine = 0;

    for (size_t i = 0; i < got && hdrLines < 5 && pos < 900u; ) {
        size_t lEnd = i;
        while (lEnd < got && head[lEnd] != '\n') lEnd++;
        physLine++;

        size_t rawLen = lEnd - i;
        while (rawLen > 0 && head[i + rawLen - 1u] == '\r') rawLen--;
        bool nonWs = false;
        for (size_t k = 0; k < rawLen; k++) {
            if (!isspace((unsigned char)head[i + k])) { nonWs = true; break; }
        }
        if (nonWs) {
            size_t lLen = (rawLen > 200u) ? 200u : rawLen;
            if (hdrLines == 0) {
                pos += (size_t)snprintf(summary + pos, sizeof(summary) - pos,
                                        "CSV/TSV schema (%lld bytes): ", (long long)st.st_size);
            } else {
                pos += (size_t)snprintf(summary + pos, sizeof(summary) - pos, " | row%d: ", hdrLines);
            }
            size_t avail = (sizeof(summary) - 2u > pos) ? (sizeof(summary) - 2u - pos) : 0;
            if (lLen > avail) lLen = avail;
            lLen = trimUtf8Tail(head + i, lLen);
            memcpy(summary + pos, head + i, lLen);
            pos += lLen;
            hdrLines++;
            lastPhysLine = physLine;
        }
        i = (lEnd < got) ? (lEnd + 1u) : got;
    }
    free(head);
    if (hdrLines == 0 || lastPhysLine == 0) return 0;
    pos = trimUtf8Tail(summary, pos);
    summary[pos] = '\0';

    uint32_t fileIdx = 0;
    if (velaDocsBuilderAddFile(db, displayPath, &fileIdx) != 0) return -1;
    char snip[144];
    makeSnippet(summary, pos, snip);
    if (velaDocsBuilderAddChunk(db, fileIdx, 1u, lastPhysLine, snip) != 0) return -1;

    size_t dispLen = strlen(displayPath);
    size_t hdrLen = 17u + dispLen + 1u;
    char *embTxt = malloc(hdrLen + pos + 1u);
    if (!embTxt) return -1;
    memcpy(embTxt, "search_document: ", 17u);
    memcpy(embTxt + 17u, displayPath, dispLen);
    embTxt[17u + dispLen] = '\n';
    memcpy(embTxt + hdrLen, summary, pos);
    size_t p = hdrLen + pos;
    embTxt[p] = '\0';

    uint32_t startIdx = (uint32_t)ct->count;
    if (pushChunkText(ct, embTxt) != 0) { free(embTxt); return -1; }
    uint8_t fHash[VELA_HASH_BYTES];
    sha256Hash(embTxt, p, fHash);
    return pushFileGroup(ct, startIdx, 1u, fHash);
}

static int chunkTextBuffer(const char *buf, size_t sz, FileKind kind, const char *displayPath,
                           uint32_t chunkLines, uint32_t overlap,
                           VelaDocsBuilder *db, ChunkTexts *ct) {
    if (!buf || sz == 0) return 0;
    if (kind == KIND_TEXT && memchr(buf, '\0', sz) != NULL) return 0;

    uint32_t fileIdx = UINT32_MAX;
    uint32_t startIdx = (uint32_t)ct->count;
    Sha256Ctx hCtx;
    sha256Init(&hCtx, true);

    /* Extracted prose (PDF/DOCX/PPTX): always use aligned byte-windows so dense prose is never truncated. */
    if (kind != KIND_TEXT) {
        if (emitByteWindows(buf, 0, sz, displayPath, 0u, 0u, &fileIdx, db, ct, &hCtx) != 0) {
            return -1;
        }
    } else {
        size_t lineCap = 128, nLines = 0;
        size_t *lineOff = malloc(lineCap * sizeof(size_t));
        if (!lineOff) return -1;
        lineOff[nLines++] = 0;
        for (size_t i = 0; i < sz; i++) {
            if (buf[i] == '\n' && i + 1u < sz) {
                if (nLines == lineCap) {
                    lineCap *= 2u;
                    size_t *nl = realloc(lineOff, lineCap * sizeof(size_t));
                    if (!nl) { free(lineOff); return -1; }
                    lineOff = nl;
                }
                lineOff[nLines++] = i + 1u;
            }
        }

        /* Adaptive line window: shrink l1 to stay <= 1024 B without dropping lines; sub-window single lines > 1024 B. */
        for (size_t l0 = 0; l0 < nLines; ) {
            size_t l1 = l0 + chunkLines;
            if (l1 > nLines) l1 = nLines;
            size_t b0 = lineOff[l0];
            size_t b1 = (l1 < nLines) ? lineOff[l1] : sz;
            while (l1 > l0 + 1u && (b1 - b0) > 1024u) {
                l1--;
                b1 = lineOff[l1];
            }

            uint32_t dispS = (uint32_t)(l0 + 1u);
            uint32_t dispE = (uint32_t)l1;
            if ((b1 - b0) > 1024u) {
                if (emitByteWindows(buf, b0, b1, displayPath, dispS, dispE,
                                    &fileIdx, db, ct, &hCtx) != 0) {
                    free(lineOff);
                    return -1;
                }
            } else {
                if (emitSingleChunk(buf + b0, b1 - b0, displayPath, dispS, dispE,
                                    &fileIdx, db, ct, &hCtx) != 0) {
                    free(lineOff);
                    return -1;
                }
            }

            if (l1 >= nLines) break;
            size_t span = l1 - l0;
            size_t effOv = (overlap * span) / chunkLines;
            if (effOv >= span) effOv = (span > 1u) ? (span - 1u) : 0u;
            size_t nextL0 = l1 - effOv;
            if (nextL0 <= l0) nextL0 = l0 + 1u;
            l0 = nextL0;
        }
        free(lineOff);
    }

    uint32_t added = (uint32_t)ct->count - startIdx;
    if (added == 0) return 0;
    uint8_t fHash[VELA_HASH_BYTES];
    if (sha256Final(&hCtx, fHash) != 0) return -1;
    return pushFileGroup(ct, startIdx, added, fHash);
}

/* Returns 0 on ok/skip, -2 on cancel, -1 on fatal error. */
static int chunkFile(int rootFd, const char *relPath, const char *displayPath,
                     FileKind kind, uint32_t chunkLines, uint32_t overlap,
                     VelaDocsBuilder *db, ChunkTexts *ct, ExtractCounts *ec) {
    if (gPackStop) return -2;
    int fd = openRelNoFollow(rootFd, relPath);
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        close(fd); return 0;
    }

    if (kind == KIND_CSV) {
        int rc = chunkCsvSummary(fd, displayPath, db, ct);
        close(fd);
        return rc;
    }
    if (kind == KIND_PDF || kind == KIND_DOCX || kind == KIND_PPTX) {
        size_t len = 0;
        ExtractStatus est = EXT_FAILED;
        char *txt = runStdinExtractor(fd, kind, &len, &est);
        close(fd);
        if (est == EXT_CANCELLED) { free(txt); return -2; }
        if (ec) {
            if (est == EXT_OK) ec->ok++;
            else if (est == EXT_TRUNCATED) ec->truncated++;
            else if (est == EXT_TIMEOUT) ec->timeout++;
            else ec->failed++;
        }
        if (!txt || len == 0) { free(txt); return 0; }
        int rc = chunkTextBuffer(txt, len, kind, displayPath, chunkLines, overlap, db, ct);
        free(txt);
        return rc;
    }

    size_t sz = (size_t)st.st_size;
    if (sz > 4u * 1024u * 1024u) { close(fd); return 0; }
    char *buf = malloc(sz + 1u);
    if (!buf) { close(fd); return -1; }
    if (readAllFd(fd, buf, sz) != 0) { free(buf); close(fd); return 0; }
    close(fd);
    buf[sz] = '\0';
    int rc = chunkTextBuffer(buf, sz, KIND_TEXT, displayPath, chunkLines, overlap, db, ct);
    free(buf);
    return rc;
}

static bool pathsOverlap(const char *a, const char *b) {
    size_t la = strlen(a), lb = strlen(b);
    if (strcmp(a, b) == 0) return true;
    if (strcmp(a, "/") == 0 || strcmp(b, "/") == 0) return true;
    if (la < lb && strncmp(a, b, la) == 0 && b[la] == '/') return true;
    if (lb < la && strncmp(b, a, lb) == 0 && a[lb] == '/') return true;
    return false;
}

static int cmdIngest(int argc, char **argv) {
    const char *dirs[32];
    int nDirs = 0;
    bool absPaths = false, includePdfs = false;
    const char *outPrefix = NULL;
    const char *embedUrl = NULL, *modelPath = NULL, *serverBin = NULL;
    uint32_t fmt = VELA_FMT_INT4, dim = 768;
    uint64_t clusters = 0, chunkLines = 24, overlap = 6, dimU = 768;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) {
            if (nDirs >= 32) { fprintf(stderr, "[FAIL] Max 32 --dir roots supported\n"); return 1; }
            dirs[nDirs++] = argv[++i];
        } else if (strcmp(argv[i], "--abs-paths") == 0) {
            absPaths = true;
        } else if (strcmp(argv[i], "--pdfs") == 0) {
            includePdfs = true;
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) outPrefix = argv[++i];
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
    if (nDirs == 0 || !outPrefix || !velaDimValid(fmt, dim) || overlap >= chunkLines) { usage(); return 1; }
    if (nDirs > 1) absPaths = true;

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = onPackSig;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT,  &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    sa.sa_handler = SIG_DFL;
    sigaction(SIGCHLD, &sa, NULL);

    /* Resolve & reject duplicate or nested --dir roots up front (fail fast). */
    char realRoots[32][PATH_MAX];
    dev_t rootDevs[32];
    ino_t rootInos[32];
    for (int dIdx = 0; dIdx < nDirs; dIdx++) {
        if (!realpath(dirs[dIdx], realRoots[dIdx])) {
            fprintf(stderr, "[FAIL] Cannot resolve directory %s\n", dirs[dIdx]);
            return 1;
        }
        struct stat st;
        if (stat(realRoots[dIdx], &st) != 0 || !S_ISDIR(st.st_mode)) {
            fprintf(stderr, "[FAIL] Not a directory: %s\n", realRoots[dIdx]);
            return 1;
        }
        rootDevs[dIdx] = st.st_dev;
        rootInos[dIdx] = st.st_ino;
        for (int prev = 0; prev < dIdx; prev++) {
            if ((rootDevs[prev] == rootDevs[dIdx] && rootInos[prev] == rootInos[dIdx]) ||
                pathsOverlap(realRoots[prev], realRoots[dIdx])) {
                fprintf(stderr, "[FAIL] --dir %s duplicates or is nested in %s\n",
                        dirs[dIdx], dirs[prev]);
                return 1;
            }
        }
    }

    VelaDocsBuilder db;
    velaDocsBuilderInit(&db);
    ChunkTexts ct = {0};
    ExtractCounts ec = {0};

    for (int dIdx = 0; dIdx < nDirs && !gPackStop; dIdx++) {
        int rootFd = open(realRoots[dIdx], O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (rootFd < 0) {
            fprintf(stderr, "[FAIL] Cannot open directory %s\n", realRoots[dIdx]);
            destroyChunkTexts(&ct);
            velaDocsBuilderDestroy(&db);
            return 1;
        }
        FileList fl = {0};
        if (scanDirFd(rootFd, "", includePdfs, &fl) != 0) {
            fprintf(stderr, "[FAIL] Error scanning %s\n", realRoots[dIdx]);
            close(rootFd);
            for (size_t i = 0; i < fl.count; i++) free(fl.paths[i]);
            free(fl.paths);
            destroyChunkTexts(&ct);
            velaDocsBuilderDestroy(&db);
            return 1;
        }
        if (fl.count > 1) qsort(fl.paths, fl.count, sizeof(char *), cmpStrPtr);

        for (size_t i = 0; i < fl.count && !gPackStop; i++) {
            char dispBuf[PATH_MAX];
            const char *disp = fl.paths[i];
            if (absPaths) {
                if (snprintf(dispBuf, sizeof(dispBuf), "%s/%s", realRoots[dIdx], fl.paths[i]) >= (int)sizeof(dispBuf)) {
                    continue;
                }
                disp = dispBuf;
            }
            const char *baseName = strrchr(fl.paths[i], '/');
            baseName = baseName ? (baseName + 1) : fl.paths[i];
            FileKind kind = classifyFile(baseName, includePdfs);
            int crc = chunkFile(rootFd, fl.paths[i], disp, kind,
                                (uint32_t)chunkLines, (uint32_t)overlap, &db, &ct, &ec);
            if (crc == -2) break;
            if (crc != 0) {
                close(rootFd);
                fprintf(stderr, "[FAIL] Error chunking %s\n", disp);
                for (size_t j = 0; j < fl.count; j++) free(fl.paths[j]);
                free(fl.paths);
                destroyChunkTexts(&ct);
                velaDocsBuilderDestroy(&db);
                return 1;
            }
        }
        close(rootFd);
        for (size_t i = 0; i < fl.count; i++) free(fl.paths[i]);
        free(fl.paths);
    }

    if (ec.ok + ec.truncated + ec.failed + ec.timeout > 0) {
        fprintf(stderr, "[NOTE] extract: ok=%zu truncated=%zu failed=%zu timeout=%zu\n",
                ec.ok, ec.truncated, ec.failed, ec.timeout);
    }

    if (gPackStop) {
        fprintf(stderr, "[NOTE] Interrupted before embedding\n");
        destroyChunkTexts(&ct);
        velaDocsBuilderDestroy(&db);
        return (gPackSig == SIGTERM) ? 143 : 130;
    }

    if (ct.count == 0 || ct.count != db.nChunks) {
        fprintf(stderr, "[FAIL] No non-empty chunks extracted\n");
        destroyChunkTexts(&ct);
        velaDocsBuilderDestroy(&db);
        return 1;
    }

    char manPath[PATH_MAX];
    if (snprintf(manPath, sizeof(manPath), "%s.vmanifest", outPrefix) >= (int)sizeof(manPath)) {
        destroyChunkTexts(&ct);
        velaDocsBuilderDestroy(&db);
        return 1;
    }

    /* Resolve embedder identity BEFORE trusting .vmanifest (P0-2). */
    VelaEmbedClient emb = { .serverPid = -1 };
    bool embOpen = false;
    bool useManifest = false;
    uint8_t modelId[VELA_HASH_BYTES] = {0};

    const char *envUrl = getenv("VELA_EMBED_URL");
    bool hasExplicitUrl = (embedUrl && embedUrl[0]) || (envUrl && envUrl[0]);
    bool defaultServerUp = (!hasExplicitUrl) && loopbackPortListening(8099);

    uint32_t embedBackend = VELA_BACKEND_CPU;
    if (hasExplicitUrl || defaultServerUp) {
        embedBackend = VELA_BACKEND_EXT;
    } else {
        const char *nglEnv = getenv("VELA_LLAMA_NGL");
        uint64_t nglV = 0;
        if (nglEnv && nglEnv[0] && parseU64Strict(nglEnv, &nglV) == 0 && nglV > 0) {
            const char *binOpt = (serverBin && serverBin[0]) ? serverBin : getenv("VELA_LLAMA_SERVER");
            if (!binOpt || !binOpt[0]) binOpt = "/home/zero/.local/velaLlama/llama-server";
            char binReal[PATH_MAX];
            if (realpath(binOpt, binReal) && strstr(binReal, "LlamaVk") != NULL) {
                embedBackend = VELA_BACKEND_VK;
            }
        }
    }

    if (!hasExplicitUrl && !defaultServerUp) {
        int idRc = computeLocalModelId(modelPath, dim, modelId);
        if (idRc == -2 || gPackStop) {
            destroyChunkTexts(&ct);
            velaDocsBuilderDestroy(&db);
            return (gPackSig == SIGTERM) ? 143 : 130;
        }
        if (idRc == 0) {
            useManifest = true;
        }
    }

    if (!useManifest) {
        int orc = velaEmbedOpenEx(embedUrl, modelPath, serverBin, &gPackStop, &emb);
        if (orc == -2 || gPackStop) {
            velaEmbedClose(&emb);
            destroyChunkTexts(&ct);
            velaDocsBuilderDestroy(&db);
            return (gPackSig == SIGTERM) ? 143 : 130;
        }
        if (orc == 0) {
            embOpen = true;
            int idRc = computeClientModelId(&emb, dim, modelId);
            if (idRc == -2 || gPackStop) {
                velaEmbedClose(&emb);
                destroyChunkTexts(&ct);
                velaDocsBuilderDestroy(&db);
                return (gPackSig == SIGTERM) ? 143 : 130;
            }
            if (idRc == 0) {
                useManifest = true;
            } else {
                fprintf(stderr, "[WARNING] embedder identity unknown; manifest cache disabled\n");
            }
        } else {
            fprintf(stderr, "[FAIL] Could not open local embedding server\n");
            destroyChunkTexts(&ct);
            velaDocsBuilderDestroy(&db);
            return 1;
        }
    }

    VelaManifest man = {0};
    if (useManifest) {
        manLoad(manPath, dim, embedBackend, modelId, &man);
    }

    size_t vecStride = (size_t)dim * sizeof(float);
    if (ct.count > SIZE_MAX / vecStride || ct.count * vecStride > ((size_t)2u << 30)) {
        fprintf(stderr, "[FAIL] Vector buffer size exceeds 2 GiB safety limit\n");
        if (embOpen) velaEmbedClose(&emb);
        manDestroy(&man);
        destroyChunkTexts(&ct);
        velaDocsBuilderDestroy(&db);
        return 1;
    }

    float *vecs = calloc(ct.count, vecStride);
    uint8_t *groupLoaded = calloc(ct.nFileGroups ? ct.nFileGroups : 1u, 1u);
    if (!vecs || !groupLoaded) {
        free(groupLoaded);
        free(vecs);
        if (embOpen) velaEmbedClose(&emb);
        manDestroy(&man);
        destroyChunkTexts(&ct);
        velaDocsBuilderDestroy(&db);
        return 1;
    }

    size_t cachedFiles = 0, uncachedChunks = 0;
    for (size_t g = 0; g < ct.nFileGroups; g++) {
        int mIdx = useManifest ? manFind(&man, ct.fileHashes[g], ct.fileGroupCount[g]) : -1;
        if (mIdx >= 0) {
            memcpy(vecs + (size_t)ct.fileGroupStart[g] * dim, man.entries[mIdx].vecs,
                   (size_t)ct.fileGroupCount[g] * vecStride);
            man.entries[mIdx].used = true;
            groupLoaded[g] = 1;
            cachedFiles++;
        } else {
            uncachedChunks += ct.fileGroupCount[g];
        }
    }

    int embErr = 0;
    if (uncachedChunks > 0) {
        if (!embOpen) {
            int orc = velaEmbedOpenEx(embedUrl, modelPath, serverBin, &gPackStop, &emb);
            if (orc == -2 || gPackStop) {
                velaEmbedClose(&emb);
                free(groupLoaded); free(vecs);
                manDestroy(&man);
                destroyChunkTexts(&ct);
                velaDocsBuilderDestroy(&db);
                return (gPackSig == SIGTERM) ? 143 : 130;
            }
            if (orc != 0) {
                fprintf(stderr, "[FAIL] Could not open local embedding server\n");
                free(groupLoaded); free(vecs);
                manDestroy(&man);
                destroyChunkTexts(&ct);
                velaDocsBuilderDestroy(&db);
                return 1;
            }
            embOpen = true;
        }
        velaEmbedSetCancelFlag(&emb, &gPackStop);

        size_t doneNew = 0;
        const size_t batchSz = 16;
        for (size_t g = 0; g < ct.nFileGroups && !embErr && !gPackStop; g++) {
            if (groupLoaded[g]) continue;

            /* Identical file group already embedded earlier in this same run: copy from cache (P0-1). */
            if (useManifest) {
                int hit = manFind(&man, ct.fileHashes[g], ct.fileGroupCount[g]);
                if (hit >= 0) {
                    memcpy(vecs + (size_t)ct.fileGroupStart[g] * dim, man.entries[hit].vecs,
                           (size_t)ct.fileGroupCount[g] * vecStride);
                    man.entries[hit].used = true;
                    groupLoaded[g] = 1;
                    cachedFiles++;
                    continue;
                }
            }

            uint32_t gStart = ct.fileGroupStart[g];
            uint32_t gCnt   = ct.fileGroupCount[g];
            for (uint32_t off = 0; off < gCnt; off += (uint32_t)batchSz) {
                uint32_t cnt = (gCnt - off > (uint32_t)batchSz) ? (uint32_t)batchSz : (gCnt - off);
                float *dst = vecs + (size_t)(gStart + off) * dim;
                size_t nVals = (size_t)cnt * (size_t)dim;
                for (size_t vi = 0; vi < nVals; vi++) dst[vi] = NAN;
                int brc = velaEmbedBatch(&emb, (const char *const *)(ct.texts + gStart + off), cnt,
                                         dim, dst);
                if (brc == 0) {
                    for (size_t vi = 0; vi < nVals; vi++) {
                        if (!isfinite(dst[vi])) { brc = -1; break; }
                    }
                }
                if (brc != 0) {
                    if (brc == -2 || gPackStop) {
                        fprintf(stderr, "\n[NOTE] Interrupted: saving %zu cached entries to %s\n",
                                man.count, manPath);
                    } else {
                        fprintf(stderr, "[FAIL] Embedding failed at chunk %u..%u\n",
                                gStart + off, gStart + off + cnt - 1u);
                    }
                    embErr = 1;
                    break;
                }
                doneNew += cnt;
            }
            if (!embErr) {
                groupLoaded[g] = 1;
                if (useManifest && gCnt <= VELA_MAN_MAX_CHUNKS) {
                    (void)manPut(&man, ct.fileHashes[g], gCnt, vecs + (size_t)gStart * dim, true);
                }
                if (doneNew % 64u < batchSz && uncachedChunks > 64u) {
                    fprintf(stderr, "  embedded %zu/%zu new chunks (%zu files cached)\r",
                            doneNew, uncachedChunks, cachedFiles);
                    fflush(stderr);
                }
            }
        }
        if (uncachedChunks > 64u) fprintf(stderr, "\n");
    }

    if (embOpen) velaEmbedClose(&emb);

    if (useManifest && man.count > 0) {
        /* Prune stale entries on clean completion; keep all entries on interrupt for resume. */
        bool pruneStale = (!embErr && !gPackStop);
        if (manSave(manPath, &man, pruneStale) != 0) {
            fprintf(stderr, "[WARNING] manifest save failed (%s): %s\n", manPath, strerror(errno));
        }
    }
    manDestroy(&man);

    bool allLoaded = (!embErr && !gPackStop);
    for (size_t g = 0; allLoaded && g < ct.nFileGroups; g++) {
        if (!groupLoaded[g]) allLoaded = false;
    }
    free(groupLoaded);
    destroyChunkTexts(&ct);

    if (gPackStop) {
        free(vecs);
        velaDocsBuilderDestroy(&db);
        return (gPackSig == SIGTERM) ? 143 : 130;
    }
    if (embErr || !allLoaded) {
        free(vecs);
        velaDocsBuilderDestroy(&db);
        return 1;
    }

    char docsPath[PATH_MAX];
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
    printf("[PASS] velaPack ingest: files=%u chunks=%u (cachedFiles=%zu newChunks=%zu) dim=%u pages=%llu clusters=%u fmt=%s scale=%.6f anchor=%s\n",
           nFiles, nChunks, cachedFiles, uncachedChunks, st.dim,
           (unsigned long long)st.nPages, kClusters,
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

    char shardPath[PATH_MAX], metaPath[PATH_MAX], idxPath[PATH_MAX], docsPath[PATH_MAX];
    if (snprintf(shardPath, sizeof(shardPath), "%s.vshard", prefix) >= (int)sizeof(shardPath) ||
        snprintf(metaPath,  sizeof(metaPath),  "%s.vmeta",  prefix) >= (int)sizeof(metaPath) ||
        snprintf(idxPath,   sizeof(idxPath),   "%s.vidx",   prefix) >= (int)sizeof(idxPath) ||
        snprintf(docsPath,  sizeof(docsPath),  "%s.vdocs",  prefix) >= (int)sizeof(docsPath)) return 1;

    VelaMeta meta;
    if (velaMetaLoad(metaPath, pinPtr, &meta) != 0) {
        fprintf(stderr, "[FAIL] velaMetaLoad failed on %s\n", metaPath);
        return 1;
    }
    int fd = open(shardPath, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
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
    ensureStdFds();
    if (argc < 2) { usage(); return 1; }
    if (strcmp(argv[1], "build")  == 0) return cmdBuild(argc, argv);
    if (strcmp(argv[1], "import") == 0) return cmdImport(argc, argv);
    if (strcmp(argv[1], "ingest") == 0) return cmdIngest(argc, argv);
    if (strcmp(argv[1], "verify") == 0) return cmdVerify(argc, argv);
    usage();
    return 1;
}
