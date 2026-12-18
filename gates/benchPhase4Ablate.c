#define _GNU_SOURCE
#include "gateStats.h"
#include "velaFormat.h"
#include "velaIndex.h"
#include "velaPipe.h"
#include "velaRing.h"
#include "velaScx.h"
#include "velaShaNi.h"
#include "velaTopK.h"
#include "velaTypes.h"
#include "velaVk.h"
#include "vkCtx.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <unistd.h>

enum {
    P4_INT4_VECS   = 1000000,           /* 15,625 pages = 61.04 MiB */
    P4_SLOT_PAGES  = 64,                /* 256 KiB slots = 4,096 INT4 vecs/slot */
    P4_QD          = 64,
    P4_QUERIES     = 8,
    P4_TOPK        = 10,
    P4_BLK_TRIALS  = 10,                /* Mirrored 2-block A1..A5 + A5..A1 = 20 trials/arm */
    P4_TRIALS      = P4_BLK_TRIALS * 2,
    P4_HOG_BYTES   = 64 * 1024 * 1024,
    P4_IVF_BUCKETS = 256,
    P4_IVF_PROBE   = 8
};

static const double P4_TCRIT_19 = 2.093024; /* Student-t 95% two-tailed, df=19 (N=20) */
static const char *P4_SHARD_PRE = "build/p4Int4";
static const char *P4_PROOF_F   = "build/p4Coarse.vprf";

static inline uint64_t splitMix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static int readU64File(const char *path, uint64_t *out) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    unsigned long long v = 0;
    int ok = (fscanf(fp, "%llu", &v) == 1);
    fclose(fp);
    if (!ok) return -1;
    *out = (uint64_t)v;
    return 0;
}

static int readStrFile(const char *path, char *buf, size_t len) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    if (!fgets(buf, (int)len, fp)) { fclose(fp); return -1; }
    fclose(fp);
    size_t n = strlen(buf);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) buf[--n] = '\0';
    return 0;
}

static void pickHogCpus(int nCpus, int *hog0, int *hog1, char *topo, size_t topoLen) {
    *hog0 = 0;
    *hog1 = (nCpus >= 3) ? 2 : (nCpus >= 2 ? 1 : 0);
    char sib0[32] = "?", sib2[32] = "?";
    readStrFile("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list", sib0, sizeof(sib0));
    if (nCpus >= 3) readStrFile("/sys/devices/system/cpu/cpu2/topology/thread_siblings_list", sib2, sizeof(sib2));
    int c1 = -1, c2 = -1;
    if (sscanf(sib0, "%d%*[-,]%d", &c1, &c2) >= 1 && nCpus >= 3) {
        for (int c = 1; c < nCpus; c++) {
            if (c != c1 && c != c2) { *hog1 = c; break; }
        }
    }
    snprintf(topo, topoLen, "cpu0_sib=%s cpu2_sib=%s -> hog=(%d,%d)", sib0, sib2, *hog0, *hog1);
}

typedef struct {
    int            cpuId;
    uint8_t       *src;
    uint8_t       *dst;
    size_t         len;
    atomic_int    *runFlag;
    atomic_int    *readyCnt;
    atomic_uint_fast64_t bytesDone;
} HogArg;

static int spawnPinned(pthread_t *th, int cpuId, void *(*fn)(void *), void *arg) {
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) return -1;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpuId, &set);
    if (pthread_attr_setaffinity_np(&attr, sizeof(set), &set) != 0) {
        pthread_attr_destroy(&attr);
        return -1;
    }
    int rc = pthread_create(th, &attr, fn, arg);
    pthread_attr_destroy(&attr);
    return (rc == 0) ? 0 : -1;
}

static void *hogWorkerFn(void *arg) {
    HogArg *a = (HogArg *)arg;
    memcpy(a->dst, a->src, a->len);
    atomic_fetch_add_explicit(a->readyCnt, 1, memory_order_release);
    while (atomic_load_explicit(a->runFlag, memory_order_acquire)) {
        memcpy(a->dst, a->src, a->len);
        atomic_fetch_add_explicit(&a->bytesDone, 2ULL * (uint64_t)a->len, memory_order_relaxed);
    }
    return NULL;
}

/* Fair pipelined 2x POSIX pread + Vulkan staging baseline (Arm A1) */
typedef struct {
    int             fd;
    uint64_t        nPages;
    uint32_t        vpp;
    void           *stagingMap[2];
    uint8_t        *hostBounce[2];
    uint64_t        baseDoc[2];
    uint32_t        nVecs[2];
    int             bufState[2];
    int             err;
    pthread_mutex_t mu;
    pthread_cond_t  cv;
} PosixPipeState;

static void *posixReaderFn(void *arg) {
    PosixPipeState *ps = (PosixPipeState *)arg;
    uint32_t cur = 0;
    for (uint64_t p0 = 0; p0 < ps->nPages; p0 += P4_SLOT_PAGES) {
        pthread_mutex_lock(&ps->mu);
        while (ps->bufState[cur] != 0 && !ps->err) pthread_cond_wait(&ps->cv, &ps->mu);
        int ab = ps->err;
        pthread_mutex_unlock(&ps->mu);
        if (ab) return NULL;

        uint64_t cnt = (ps->nPages - p0 > P4_SLOT_PAGES) ? P4_SLOT_PAGES : (ps->nPages - p0);
        size_t need = (size_t)cnt * VELA_PAGE_BYTES;
        size_t got = 0;
        off_t off = (off_t)(p0 * VELA_PAGE_BYTES);
        while (got < need) {
            ssize_t r = pread(ps->fd, ps->hostBounce[cur] + got, need - got, off + (off_t)got);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) {
                pthread_mutex_lock(&ps->mu); ps->err = 1; pthread_cond_broadcast(&ps->cv); pthread_mutex_unlock(&ps->mu);
                return NULL;
            }
            got += (size_t)r;
        }
        memcpy(ps->stagingMap[cur], ps->hostBounce[cur], need);

        pthread_mutex_lock(&ps->mu);
        ps->baseDoc[cur]  = p0 * (uint64_t)ps->vpp;
        ps->nVecs[cur]    = (uint32_t)(cnt * ps->vpp);
        ps->bufState[cur] = 1;
        pthread_cond_broadcast(&ps->cv);
        pthread_mutex_unlock(&ps->mu);
        cur ^= 1u;
    }
    pthread_mutex_lock(&ps->mu);
    while (ps->bufState[cur] != 0 && !ps->err) pthread_cond_wait(&ps->cv, &ps->mu);
    ps->bufState[cur] = -1;
    pthread_cond_broadcast(&ps->cv);
    pthread_mutex_unlock(&ps->mu);
    return NULL;
}

static int runA1PosixPipe(VelaVkEngine *vk, int fd, const VelaMeta *meta,
                          const uint8_t *queries, uint32_t nQueries,
                          VkBufObj stgBuf[2], void *stgMap[2],
                          VelaTopK *outTopK, double *outMs) {
    if (posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) != 0) return -1;
    for (uint32_t q = 0; q < nQueries; q++) velaTopKReset(&outTopK[q]);

    size_t chunkBytes = (size_t)P4_SLOT_PAGES * VELA_PAGE_BYTES;
    PosixPipeState ps;
    memset(&ps, 0, sizeof(ps));
    ps.fd = fd; ps.nPages = meta->hdr.nPages; ps.vpp = meta->hdr.vecsPerPage;
    ps.stagingMap[0] = stgMap[0]; ps.stagingMap[1] = stgMap[1];
    ps.hostBounce[0] = malloc(chunkBytes); ps.hostBounce[1] = malloc(chunkBytes);
    if (!ps.hostBounce[0] || !ps.hostBounce[1]) { free(ps.hostBounce[0]); free(ps.hostBounce[1]); return -1; }
    if (pthread_mutex_init(&ps.mu, NULL) != 0) { free(ps.hostBounce[0]); free(ps.hostBounce[1]); return -1; }
    if (pthread_cond_init(&ps.cv, NULL) != 0) {
        pthread_mutex_destroy(&ps.mu); free(ps.hostBounce[0]); free(ps.hostBounce[1]); return -1;
    }

    uint64_t t0 = nowMonoNs();
    pthread_t rdTh;
    if (pthread_create(&rdTh, NULL, posixReaderFn, &ps) != 0) {
        pthread_cond_destroy(&ps.cv); pthread_mutex_destroy(&ps.mu);
        free(ps.hostBounce[0]); free(ps.hostBounce[1]); return -1;
    }

    uint32_t cur = 0;
    int inflight = -1, err = 0;
    while (1) {
        pthread_mutex_lock(&ps.mu);
        while (ps.bufState[cur] == 0 && !ps.err) pthread_cond_wait(&ps.cv, &ps.mu);
        int st = ps.bufState[cur], rdErr = ps.err;
        uint64_t bDoc = ps.baseDoc[cur];
        uint32_t nv = ps.nVecs[cur];
        pthread_mutex_unlock(&ps.mu);
        if (rdErr) { err = 1; break; }
        if (st == -1) break;

        if (velaVkSubmitStaging(vk, cur, meta->hdr.fmt, &stgBuf[cur], bDoc, nv, queries, nQueries) != 0) {
            err = 1; break;
        }
        if (inflight >= 0) {
            if (velaVkWaitStagingMerge(vk, (uint32_t)inflight, meta->hdr.nVecs, outTopK) != 0) { err = 1; break; }
            pthread_mutex_lock(&ps.mu);
            ps.bufState[inflight] = 0;
            pthread_cond_broadcast(&ps.cv);
            pthread_mutex_unlock(&ps.mu);
        }
        inflight = (int)cur;
        cur ^= 1u;
    }
    if (inflight >= 0) {
        if (!err && velaVkWaitStagingMerge(vk, (uint32_t)inflight, meta->hdr.nVecs, outTopK) != 0) err = 1;
        pthread_mutex_lock(&ps.mu);
        ps.bufState[inflight] = 0;
        if (err) ps.err = 1;
        pthread_cond_broadcast(&ps.cv);
        pthread_mutex_unlock(&ps.mu);
    }
    if (err) {
        pthread_mutex_lock(&ps.mu); ps.err = 1; pthread_cond_broadcast(&ps.cv); pthread_mutex_unlock(&ps.mu);
        velaVkDrainAbort(vk, NULL);
    }
    pthread_join(rdTh, NULL);
    uint64_t t1 = nowMonoNs();

    pthread_cond_destroy(&ps.cv);
    pthread_mutex_destroy(&ps.mu);
    free(ps.hostBounce[0]); free(ps.hostBounce[1]);
    if (err) return -1;
    *outMs = (double)(t1 - t0) * 1e-6;
    return 0;
}

typedef struct {
    VelaScx *scx;
    bool     favorVerifiers; /* false for A4 BWLOCK++ blanket, true for A5 scxVela */
} ScxHookCtx;

static void onPipeEnter(uint32_t tid, int role, void *ctx) {
    ScxHookCtx *hc = (ScxHookCtx *)ctx;
    if (!hc || !hc->scx) return;
    if (role == 2 && !hc->favorVerifiers) return; /* BWLOCK++ does NOT protect SHA-NI verifiers! */
    (void)velaScxFavorTid(hc->scx, tid);
}

static void onPipeExit(uint32_t tid, int role, void *ctx) {
    ScxHookCtx *hc = (ScxHookCtx *)ctx;
    if (!hc || !hc->scx) return;
    if (role == 2 && !hc->favorVerifiers) return;
    (void)velaScxUnfavorTid(hc->scx, tid);
}

static int cmpDbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static double pctVal(const double *sorted, size_t n, double p) {
    double idx = p * (double)(n - 1);
    size_t lo = (size_t)floor(idx);
    size_t hi = (size_t)ceil(idx);
    double frac = idx - (double)lo;
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

typedef struct {
    double meanMs, ciLo, ciHi, p50Ms, p95Ms, p99Ms, qps, mjPerQuery, hogGbS;
} ArmSummary;

static int summarizeArm(const double *vals, size_t n, uint64_t totalRaplUj,
                        uint64_t totalHogBytes, double totalSec, ArmSummary *out) {
    StatSummary st;
    if (calcStats(vals, n, &st) != 0) return -1;
    double half = (n > 1) ? (P4_TCRIT_19 * st.stdDev / sqrt((double)n)) : 0.0;

    double sorted[P4_TRIALS];
    memcpy(sorted, vals, n * sizeof(double));
    qsort(sorted, n, sizeof(double), cmpDbl);

    out->meanMs     = st.mean;
    out->ciLo       = st.mean - half;
    out->ciHi       = st.mean + half;
    out->p50Ms      = pctVal(sorted, n, 0.50);
    out->p95Ms      = pctVal(sorted, n, 0.95);
    out->p99Ms      = pctVal(sorted, n, 0.99);
    out->qps        = (double)P4_QUERIES / (st.mean * 1e-3);
    out->mjPerQuery = ((double)totalRaplUj * 1e-3) / (double)(n * P4_QUERIES);
    out->hogGbS     = ((double)totalHogBytes / 1e9) / (totalSec > 1e-9 ? totalSec : 1e-9);
    return 0;
}

static uint64_t raplDeltaUj(uint64_t e0, uint64_t e1, uint64_t maxRange) {
    return (e1 >= e0) ? (e1 - e0) : (maxRange - e0 + e1);
}

static bool allTopKEqual(const VelaTopK *a, const VelaTopK *b, uint32_t nQ) {
    for (uint32_t q = 0; q < nQ; q++) if (!velaTopKEqual(&a[q], &b[q])) return false;
    return true;
}

int main(void) {
    int rcExit = 1;
    if (geteuid() != 0) {
        fprintf(stderr, "[FAIL] Phase 4 ablation requires root (sched_ext + PMU + RAPL): run with sudo ./build/benchPhase4Ablate\n");
        return 1;
    }

    char gov[32], dpm[32], topo[128] = "";
    if (checkFixedClocks(gov, sizeof(gov), dpm, sizeof(dpm)) != 0) {
        fprintf(stderr, "[FAIL] Clocks not fixed (gov=%s, dpm=%s)\n", gov, dpm);
        return 1;
    }
    uint64_t raplMaxUj = 0, raplProbe = 0;
    if (readU64File("/sys/class/powercap/intel-rapl:0/max_energy_range_uj", &raplMaxUj) != 0 ||
        readU64File("/sys/class/powercap/intel-rapl:0/energy_uj", &raplProbe) != 0 || raplMaxUj == 0) {
        fprintf(stderr, "[FAIL] RAPL package energy unreadable\n");
        return 1;
    }

    struct utsname uts;
    uname(&uts);
    int nCpus = (int)sysconf(_SC_NPROCESSORS_ONLN);
    int hog0Cpu = 0, hog1Cpu = 2;
    pickHogCpus(nCpus, &hog0Cpu, &hog1Cpu, topo, sizeof(topo));

    VkCtx ctx = {0};
    VelaRing ring = VELA_RING_INIT;
    VelaVkEngine vk = {0};
    VelaScx scx = VELA_SCX_INIT;
    VelaMeta meta = {0};
    VelaIndex ivf = {0};
    VkBufObj stgBuf[2] = {{0}, {0}};
    void *stgMap[2] = {NULL, NULL};
    int fdDir = -1, fdBuf = -1;
    char sPath[256] = "", mPath[256] = "";
    uint8_t *hogSrc = MAP_FAILED, *hogDst = MAP_FAILED;
    atomic_int hogRun, hogReady;
    atomic_init(&hogRun, 0); atomic_init(&hogReady, 0);
    pthread_t hogTh[2];
    int hogsStarted = 0;

    VelaTopK gold[P4_QUERIES] = {0}, got[P4_QUERIES] = {0}, ivfGold = {0}, ivfGot = {0};
    for (uint32_t q = 0; q < P4_QUERIES; q++) {
        if (velaTopKInit(&gold[q], P4_TOPK) != 0 || velaTopKInit(&got[q], P4_TOPK) != 0) goto cleanup;
    }
    if (velaTopKInit(&ivfGold, P4_TOPK) != 0 || velaTopKInit(&ivfGot, P4_TOPK) != 0) goto cleanup;

    snprintf(sPath, sizeof(sPath), "%s.vshard", P4_SHARD_PRE);
    snprintf(mPath, sizeof(mPath), "%s.vmeta",  P4_SHARD_PRE);

    if (velaVkInitDevice(&ctx) != 0) goto cleanup;
    printf("[NOTE] Host: Linux %s | %s | %s | RAPL=OK | gov=%s | dpm=%s\n",
           uts.release, ctx.devProps.deviceName, topo, gov, dpm);

    VelaPackStats pk = {0};
    if (velaPackGenerate(P4_SHARD_PRE, VELA_FMT_INT4, P4_INT4_VECS, 77777, &pk) != 0 ||
        velaMetaLoad(mPath, pk.rootHash, &meta) != 0) {
        fprintf(stderr, "[FAIL] Pack/load Phase 4 shard failed\n");
        goto cleanup;
    }

    fdDir = open(sPath, O_RDONLY | O_DIRECT | O_CLOEXEC);
    fdBuf = open(sPath, O_RDONLY | O_CLOEXEC);
    if (fdDir < 0 || fdBuf < 0 || velaShardCheckFdSize(fdDir, &meta) != 0) goto cleanup;

    VelaRingCfg rcfg = {
        .nSlabs = 2, .slabBytes = VELA_SLAB_BYTES, .pagesPerSlot = P4_SLOT_PAGES,
        .queueDepth = P4_QD,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .sqPoll = false
    };
    if (velaRingInit(&ctx, &rcfg, &ring) != 0 ||
        velaVkInit(&ctx, VELA_SHADER_DIR, P4_SLOT_PAGES, &vk) != 0) goto cleanup;

    size_t stgBytes = (size_t)P4_SLOT_PAGES * VELA_PAGE_BYTES;
    VkMemoryPropertyFlags wcReq   = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkMemoryPropertyFlags wcAvoid = VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    for (int i = 0; i < 2; i++) {
        if (vkCtxAllocBuf(&ctx, stgBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, wcReq, wcAvoid, &stgBuf[i]) != 0 ||
            vkMapMemory(ctx.dev, stgBuf[i].mem, 0, stgBytes, 0, &stgMap[i]) != VK_SUCCESS) goto cleanup;
    }

    /* 1. Build in-RAM coarse IVF index + prove end-to-end coarse->rerank->offline .vprf replay */
    uint64_t tIvf0 = nowMonoNs();
    if (velaIndexBuildFromShard(sPath, &meta, P4_IVF_BUCKETS, &ivf) != 0) {
        fprintf(stderr, "[FAIL] velaIndexBuildFromShard failed\n");
        goto cleanup;
    }
    double ivfBuildMs = (double)(nowMonoNs() - tIvf0) * 1e-6;

    uint8_t queries[P4_QUERIES * VELA_BYTES_VEC_INT4];
    uint64_t qSeed = 90909ULL;
    for (size_t b = 0; b < sizeof(queries); b += 8) {
        uint64_t r = splitMix64(&qSeed);
        memcpy(queries + b, &r, 8);
    }

    uint64_t selPages[4096];
    uint32_t nSelPages = 0;
    uint64_t tSel0 = nowMonoNs();
    if (velaIndexSelectPages(&ivf, queries, P4_IVF_PROBE, selPages, 4096, &nSelPages) != 0) goto cleanup;
    double ivfSelectMs = (double)(nowMonoNs() - tSel0) * 1e-6;

    /* Golden CPU Top-10 over those coarse-selected pages */
    uint8_t pgBuf[VELA_PAGE_BYTES];
    for (uint32_t i = 0; i < nSelPages; i++) {
        if (pread(fdBuf, pgBuf, VELA_PAGE_BYTES, (off_t)(selPages[i] * VELA_PAGE_BYTES)) != VELA_PAGE_BYTES) goto cleanup;
        velaCpuScorePage(VELA_FMT_INT4, pgBuf, selPages[i], meta.hdr.nVecs, queries, 1, &ivfGold);
    }
    if (velaPipeCandRerank(&vk, &ring, fdDir, &meta, selPages, nSelPages, queries, P4_TOPK, P4_PROOF_F, &ivfGot) != 0 ||
        !velaTopKEqual(&ivfGold, &ivfGot)) {
        fprintf(stderr, "[FAIL] Coarse IVF -> velaPipeCandRerank exactness failed\n");
        goto cleanup;
    }
    VelaProofReport prfRep = {0};
    int ivfReplayOk = (velaProofVerifyOffline(P4_PROOF_F, pk.rootHash, queries, VELA_BYTES_VEC_INT4, P4_TOPK, &prfRep) == 0) ? 1 : 0;
    printf("[PASS] Coarse IVF (%u buckets, %.1f KiB RAM, build %.1f ms, select %.3f ms -> %u pages) -> Vega 3 -> Offline Replay=%d/1 (%.2f ms)\n",
           ivf.nBuckets, (double)ivf.ramBytes / 1024.0, ivfBuildMs, ivfSelectMs, nSelPages, ivfReplayOk, prfRep.elapsedMs);

    /* Compute golden exact Top-10 over all 1,000,000 INT4 vectors for all 8 queries */
    if (velaPipeScanRerank(&vk, &ring, fdDir, &meta, queries, P4_QUERIES, P4_TOPK, 4, true, gold, NULL) != 0) goto cleanup;

    /* 2. Init scxVela (tracing active across ALL 5 arms so instrumentation is 100% symmetric) */
    const uint64_t hogThresh = 5000ULL; /* calibrated on zero: cacheHot ~100/ms vs STREAM hog ~20,000/ms */
    if (velaScxInit(VELA_BPF_OBJ_PATH, hogThresh, &scx) != 0) {
        fprintf(stderr, "[FAIL] velaScxInit failed\n");
        goto cleanup;
    }

    /* 3. Start 2T background DDR4 STREAM hogs pinned to distinct physical cores */
    hogSrc = mmap(NULL, P4_HOG_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    hogDst = mmap(NULL, P4_HOG_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (hogSrc == MAP_FAILED || hogDst == MAP_FAILED ||
        mlock(hogSrc, P4_HOG_BYTES) != 0 || mlock(hogDst, P4_HOG_BYTES) != 0) goto cleanup;
    memset(hogSrc, 0xA5, P4_HOG_BYTES);
    memset(hogDst, 0x00, P4_HOG_BYTES);

    atomic_store(&hogRun, 1);
    HogArg hArgs[2] = {
        { .cpuId = hog0Cpu, .src = hogSrc, .dst = hogDst, .len = P4_HOG_BYTES / 2, .runFlag = &hogRun, .readyCnt = &hogReady },
        { .cpuId = hog1Cpu, .src = hogSrc + P4_HOG_BYTES / 2, .dst = hogDst + P4_HOG_BYTES / 2, .len = P4_HOG_BYTES / 2, .runFlag = &hogRun, .readyCnt = &hogReady }
    };
    atomic_init(&hArgs[0].bytesDone, 0); atomic_init(&hArgs[1].bytesDone, 0);
    if (spawnPinned(&hogTh[0], hArgs[0].cpuId, hogWorkerFn, &hArgs[0]) != 0) goto cleanup;
    hogsStarted++;
    if (spawnPinned(&hogTh[1], hArgs[1].cpuId, hogWorkerFn, &hArgs[1]) != 0) goto cleanup;
    hogsStarted++;
    while (atomic_load_explicit(&hogReady, memory_order_acquire) < 2) sched_yield();
    usleep(80000); /* let PMU classify both background STREAM hogs */

    /* 4. Mirrored 2-block 5-way ablation: Block 0 = A1..A5, Block 1 = A5..A1 (N=20 trials/arm) */
    double armMs[5][P4_TRIALS];
    uint64_t armRaplUj[5] = {0}, armHogBytes[5] = {0};
    double armSec[5] = {0};
    VelaStats scxA4Stats = {0}, scxA5Stats = {0};
    int exactTotal = 0;

    for (int blk = 0; blk < 2; blk++) {
        for (int step = 0; step < 5; step++) {
            int arm = (blk == 0) ? step : (4 - step); /* 0=A1, 1=A2, 2=A3, 3=A4, 4=A5 */
            ScxHookCtx hCtx = { .scx = &scx, .favorVerifiers = (arm == 4) };
            VelaPipeHooks hooks = { .onThreadEnter = onPipeEnter, .onThreadExit = onPipeExit, .ctx = &hCtx };

            if (arm == 3 || arm == 4) {
                if (velaScxEnable(&scx, arm == 3) != 0) {
                    fprintf(stderr, "[FAIL] velaScxEnable(arm=%d) failed\n", arm + 1);
                    goto cleanup;
                }
                usleep(40000); /* settle scheduler + PMU */
            }

            /* 1 discarded warmup trial per arm block */
            double warmMs = 0.0;
            VelaPipeStats pst = {0};
            if (arm == 0) {
                if (runA1PosixPipe(&vk, fdBuf, &meta, queries, P4_QUERIES, stgBuf, stgMap, got, &warmMs) != 0) goto cleanup;
            } else if (arm == 1) {
                if (velaPipeScanRerankEx(&vk, &ring, fdDir, &meta, queries, P4_QUERIES, P4_TOPK, 4, false, NULL, got, &pst) != 0) goto cleanup;
            } else if (arm == 2) {
                if (velaPipeScanRerankEx(&vk, &ring, fdDir, &meta, queries, P4_QUERIES, P4_TOPK, 4, true, NULL, got, &pst) != 0) goto cleanup;
            } else {
                if (velaPipeScanRerankEx(&vk, &ring, fdDir, &meta, queries, P4_QUERIES, P4_TOPK, 4, true, &hooks, got, &pst) != 0) goto cleanup;
            }

            uint64_t e0 = 0, e1 = 0;
            if (readU64File("/sys/class/powercap/intel-rapl:0/energy_uj", &e0) != 0) goto cleanup;
            uint64_t tBlk0 = nowMonoNs();
            uint64_t hb0 = atomic_load_explicit(&hArgs[0].bytesDone, memory_order_relaxed) +
                           atomic_load_explicit(&hArgs[1].bytesDone, memory_order_relaxed);

            for (int i = 0; i < P4_BLK_TRIALS; i++) {
                int idx = blk * P4_BLK_TRIALS + i;
                if (arm == 0) {
                    if (runA1PosixPipe(&vk, fdBuf, &meta, queries, P4_QUERIES, stgBuf, stgMap, got, &armMs[arm][idx]) != 0) goto cleanup;
                } else if (arm == 1) {
                    if (velaPipeScanRerankEx(&vk, &ring, fdDir, &meta, queries, P4_QUERIES, P4_TOPK, 4, false, NULL, got, &pst) != 0) goto cleanup;
                    armMs[arm][idx] = pst.elapsedMs;
                } else if (arm == 2) {
                    if (velaPipeScanRerankEx(&vk, &ring, fdDir, &meta, queries, P4_QUERIES, P4_TOPK, 4, true, NULL, got, &pst) != 0) goto cleanup;
                    armMs[arm][idx] = pst.elapsedMs;
                } else {
                    if (velaPipeScanRerankEx(&vk, &ring, fdDir, &meta, queries, P4_QUERIES, P4_TOPK, 4, true, &hooks, got, &pst) != 0) goto cleanup;
                    armMs[arm][idx] = pst.elapsedMs;
                }
                if (!allTopKEqual(gold, got, P4_QUERIES)) {
                    fprintf(stderr, "[FAIL] Exactness mismatch in arm A%d trial %d\n", arm + 1, idx);
                    goto cleanup;
                }
                exactTotal++;
            }

            uint64_t hb1 = atomic_load_explicit(&hArgs[0].bytesDone, memory_order_relaxed) +
                           atomic_load_explicit(&hArgs[1].bytesDone, memory_order_relaxed);
            uint64_t tBlk1 = nowMonoNs();
            if (readU64File("/sys/class/powercap/intel-rapl:0/energy_uj", &e1) != 0) goto cleanup;

            armRaplUj[arm]   += raplDeltaUj(e0, e1, raplMaxUj);
            armHogBytes[arm] += (hb1 - hb0);
            armSec[arm]      += (double)(tBlk1 - tBlk0) * 1e-9;

            if (arm == 3 || arm == 4) {
                VelaStats stOut = {0};
                if (velaScxDisable(&scx, &stOut) != 0) {
                    fprintf(stderr, "[FAIL] velaScxDisable(arm=%d) failed (exitKind=%u)\n", arm + 1, stOut.scxExitKind);
                    goto cleanup;
                }
                if (arm == 3) scxA4Stats = stOut;
                else          scxA5Stats = stOut;
            }
        }
    }

    /* Stop background STREAM hogs cleanly */
    atomic_store_explicit(&hogRun, 0, memory_order_release);
    for (int i = 0; i < hogsStarted; i++) pthread_join(hogTh[i], NULL);
    hogsStarted = 0;

    ArmSummary sum[5];
    for (int a = 0; a < 5; a++) {
        if (summarizeArm(armMs[a], P4_TRIALS, armRaplUj[a], armHogBytes[a], armSec[a], &sum[a]) != 0) goto cleanup;
    }

    /* Paired trial comparisons for A5 vs A1, A5 vs A3, A5 vs A4 */
    double gainA1[P4_TRIALS], gainA3[P4_TRIALS], gainA4[P4_TRIALS];
    for (int i = 0; i < P4_TRIALS; i++) {
        gainA1[i] = (1.0 - armMs[4][i] / armMs[0][i]) * 100.0;
        gainA3[i] = (1.0 - armMs[4][i] / armMs[2][i]) * 100.0;
        gainA4[i] = (1.0 - armMs[4][i] / armMs[3][i]) * 100.0;
    }
    StatSummary stGA1, stGA3, stGA4;
    if (calcStats(gainA1, P4_TRIALS, &stGA1) != 0 ||
        calcStats(gainA3, P4_TRIALS, &stGA3) != 0 ||
        calcStats(gainA4, P4_TRIALS, &stGA4) != 0) goto cleanup;
    double hA1 = P4_TCRIT_19 * stGA1.stdDev / sqrt((double)P4_TRIALS);
    double hA3 = P4_TCRIT_19 * stGA3.stdDev / sqrt((double)P4_TRIALS);
    double hA4 = P4_TCRIT_19 * stGA4.stdDev / sqrt((double)P4_TRIALS);
    stGA1.ciLo = stGA1.mean - hA1; stGA1.ciHi = stGA1.mean + hA1;
    stGA3.ciLo = stGA3.mean - hA3; stGA3.ciHi = stGA3.mean + hA3;
    stGA4.ciLo = stGA4.mean - hA4; stGA4.ciHi = stGA4.mean + hA4;

    double p99DropVsA1 = (1.0 - sum[4].p99Ms / sum[0].p99Ms) * 100.0;
    double p99DropVsA3 = (1.0 - sum[4].p99Ms / sum[2].p99Ms) * 100.0;
    double p99DropVsA4 = (1.0 - sum[4].p99Ms / sum[3].p99Ms) * 100.0;

    int passAll = (exactTotal == 5 * P4_TRIALS && ivfReplayOk == 1 &&
                   scxA4Stats.scxExitKind == VELA_SCX_EXIT_UNREG && scxA4Stats.scxExitCode == 0 &&
                   scxA5Stats.scxExitKind == VELA_SCX_EXIT_UNREG && scxA5Stats.scxExitCode == 0 &&
                   scxA5Stats.ringbufDropCnt == 0 && scxA5Stats.pmuMuxDropCnt == 0 && scxA5Stats.timerFailCnt == 0 &&
                   scxA5Stats.hogThrottleCnt > 0 &&
                   stGA1.ciLo > 0.0 && stGA3.ciLo > 0.0 && stGA4.ciLo > 0.0 &&
                   sum[4].p99Ms < sum[0].p99Ms && sum[4].p99Ms < sum[2].p99Ms && sum[4].p99Ms < sum[3].p99Ms &&
                   sum[0].mjPerQuery > 0.0 && sum[4].mjPerQuery > 0.0);

    const char *names[5] = {
        "A1 POSIX-pipe+Vk + EEVDF   ",
        "A2 udmabuf unver + EEVDF   ",
        "A3 udmabuf+SHANI + EEVDF   ",
        "A4 A3 + BWLOCK++ blanket   ",
        "A5 Full Vela-UMA (scxVela) "
    };
    printf("\n=== Phase 4 5-Way Ablation Under 2T STREAM Contention (1M INT4, Q=%d, N=%d mirrored trials) ===\n",
           P4_QUERIES, P4_TRIALS);
    for (int a = 0; a < 5; a++) {
        printf("%s: mean=%6.2f ms [%6.2f, %6.2f] | p50=%6.2f p95=%6.2f p99=%6.2f ms | QPS=%5.1f | RAPL=%5.1f mJ/q | hog=%5.2f GB/s\n",
               names[a], sum[a].meanMs, sum[a].ciLo, sum[a].ciHi,
               sum[a].p50Ms, sum[a].p95Ms, sum[a].p99Ms, sum[a].qps, sum[a].mjPerQuery, sum[a].hogGbS);
    }
    printf("A5 Latency Reduction (paired 95%% CI): vs A1=-%.1f%% [%.1f, %.1f] | vs A3=-%.1f%% [%.1f, %.1f] | vs A4(BWLOCK++)=-%.1f%% [%.1f, %.1f]\n",
           stGA1.mean, stGA1.ciLo, stGA1.ciHi, stGA3.mean, stGA3.ciLo, stGA3.ciHi, stGA4.mean, stGA4.ciLo, stGA4.ciHi);
    printf("A5 p99 Tail Drop                    : vs A1=-%.1f%% | vs A3=-%.1f%% | vs A4(BWLOCK++)=-%.1f%%\n",
           p99DropVsA1, p99DropVsA3, p99DropVsA4);
    printf("Integrity & SCX Health              : exact=%d/%d | IVF replay=%d/1 | A5 throttles=%llu, exitKind=%u, drops=%llu/%llu\n",
           exactTotal, 5 * P4_TRIALS, ivfReplayOk,
           (unsigned long long)scxA5Stats.hogThrottleCnt, scxA5Stats.scxExitKind,
           (unsigned long long)scxA5Stats.ringbufDropCnt, (unsigned long long)scxA5Stats.pmuMuxDropCnt);
    printf("\n[%s] Phase 4: %s\n", passAll ? "PASS" : "FAIL",
           passAll ? "Full Vela-UMA (A5) beats POSIX (A1), EEVDF (A3), and BWLOCK++ (A4) on mean & p99 with 100% exactness"
                   : "Phase 4 ablation criteria not met");

    FILE *jf = fopen("results/phase4Ablation.json", "w");
    if (!jf) goto cleanup;
    int wr = fprintf(jf,
        "{\n"
        "  \"phase\": \"4\",\n"
        "  \"kernel\": \"%s\",\n"
        "  \"topology\": \"%s\",\n"
        "  \"gov\": \"%s\", \"dpm\": \"%s\",\n"
        "  \"design\": \"mirrored_2x10_under_2T_STREAM\",\n"
        "  \"trialsPerArm\": %d, \"tCrit95\": %.6f,\n"
        "  \"nVecs\": %d, \"nQueries\": %d, \"topK\": %d,\n"
        "  \"ivfBuckets\": %u, \"ivfRamKiB\": %.2f, \"ivfBuildMs\": %.2f, \"ivfSelectMs\": %.3f, \"ivfCandPages\": %u, \"ivfOfflineReplayOk\": %d, \"ivfReplayMs\": %.3f,\n"
        "  \"A1_posixPipeEevdf\":   { \"meanMs\": %.3f, \"ciLo\": %.3f, \"ciHi\": %.3f, \"p50Ms\": %.3f, \"p95Ms\": %.3f, \"p99Ms\": %.3f, \"qps\": %.2f, \"raplMjPerQuery\": %.2f, \"hogGbS\": %.3f },\n"
        "  \"A2_udmabufUnverEevdf\":{ \"meanMs\": %.3f, \"ciLo\": %.3f, \"ciHi\": %.3f, \"p50Ms\": %.3f, \"p95Ms\": %.3f, \"p99Ms\": %.3f, \"qps\": %.2f, \"raplMjPerQuery\": %.2f, \"hogGbS\": %.3f },\n"
        "  \"A3_udmabufShaNiEevdf\":{ \"meanMs\": %.3f, \"ciLo\": %.3f, \"ciHi\": %.3f, \"p50Ms\": %.3f, \"p95Ms\": %.3f, \"p99Ms\": %.3f, \"qps\": %.2f, \"raplMjPerQuery\": %.2f, \"hogGbS\": %.3f },\n"
        "  \"A4_bwlockBlanket\":    { \"meanMs\": %.3f, \"ciLo\": %.3f, \"ciHi\": %.3f, \"p50Ms\": %.3f, \"p95Ms\": %.3f, \"p99Ms\": %.3f, \"qps\": %.2f, \"raplMjPerQuery\": %.2f, \"hogGbS\": %.3f, \"throttles\": %llu, \"scxExitKind\": %u },\n"
        "  \"A5_velaUmaFull\":      { \"meanMs\": %.3f, \"ciLo\": %.3f, \"ciHi\": %.3f, \"p50Ms\": %.3f, \"p95Ms\": %.3f, \"p99Ms\": %.3f, \"qps\": %.2f, \"raplMjPerQuery\": %.2f, \"hogGbS\": %.3f, \"throttles\": %llu, \"scxExitKind\": %u },\n"
        "  \"pairedA5DropVsA1Pct\": %.2f, \"pairedA5DropVsA1CiLo\": %.2f, \"pairedA5DropVsA1CiHi\": %.2f,\n"
        "  \"pairedA5DropVsA3Pct\": %.2f, \"pairedA5DropVsA3CiLo\": %.2f, \"pairedA5DropVsA3CiHi\": %.2f,\n"
        "  \"pairedA5DropVsA4Pct\": %.2f, \"pairedA5DropVsA4CiLo\": %.2f, \"pairedA5DropVsA4CiHi\": %.2f,\n"
        "  \"p99DropVsA1Pct\": %.2f, \"p99DropVsA3Pct\": %.2f, \"p99DropVsA4Pct\": %.2f,\n"
        "  \"exactMatches\": %d, \"exactTotal\": %d,\n"
        "  \"scxA5RingDrops\": %llu, \"scxA5MuxDrops\": %llu, \"scxA5TimerFails\": %llu,\n"
        "  \"verdict\": \"%s\"\n"
        "}\n",
        uts.release, topo, gov, dpm, P4_TRIALS, P4_TCRIT_19, P4_INT4_VECS, P4_QUERIES, P4_TOPK,
        ivf.nBuckets, (double)ivf.ramBytes / 1024.0, ivfBuildMs, ivfSelectMs, nSelPages, ivfReplayOk, prfRep.elapsedMs,
        sum[0].meanMs, sum[0].ciLo, sum[0].ciHi, sum[0].p50Ms, sum[0].p95Ms, sum[0].p99Ms, sum[0].qps, sum[0].mjPerQuery, sum[0].hogGbS,
        sum[1].meanMs, sum[1].ciLo, sum[1].ciHi, sum[1].p50Ms, sum[1].p95Ms, sum[1].p99Ms, sum[1].qps, sum[1].mjPerQuery, sum[1].hogGbS,
        sum[2].meanMs, sum[2].ciLo, sum[2].ciHi, sum[2].p50Ms, sum[2].p95Ms, sum[2].p99Ms, sum[2].qps, sum[2].mjPerQuery, sum[2].hogGbS,
        sum[3].meanMs, sum[3].ciLo, sum[3].ciHi, sum[3].p50Ms, sum[3].p95Ms, sum[3].p99Ms, sum[3].qps, sum[3].mjPerQuery, sum[3].hogGbS, (unsigned long long)scxA4Stats.hogThrottleCnt, scxA4Stats.scxExitKind,
        sum[4].meanMs, sum[4].ciLo, sum[4].ciHi, sum[4].p50Ms, sum[4].p95Ms, sum[4].p99Ms, sum[4].qps, sum[4].mjPerQuery, sum[4].hogGbS, (unsigned long long)scxA5Stats.hogThrottleCnt, scxA5Stats.scxExitKind,
        stGA1.mean, stGA1.ciLo, stGA1.ciHi,
        stGA3.mean, stGA3.ciLo, stGA3.ciHi,
        stGA4.mean, stGA4.ciLo, stGA4.ciHi,
        p99DropVsA1, p99DropVsA3, p99DropVsA4,
        exactTotal, 5 * P4_TRIALS,
        (unsigned long long)scxA5Stats.ringbufDropCnt, (unsigned long long)scxA5Stats.pmuMuxDropCnt, (unsigned long long)scxA5Stats.timerFailCnt,
        passAll ? "PASS" : "FAIL");
    if (wr < 0 || fclose(jf) != 0) goto cleanup;
    rcExit = passAll ? 0 : 1;

cleanup:
    if (hogsStarted > 0) {
        atomic_store_explicit(&hogRun, 0, memory_order_release);
        for (int i = 0; i < hogsStarted; i++) pthread_join(hogTh[i], NULL);
    }
    velaScxDestroy(&scx);
    if (ctx.dev) vkDeviceWaitIdle(ctx.dev);
    for (int i = 0; i < 2; i++) {
        if (stgMap[i] && stgBuf[i].mem) vkUnmapMemory(ctx.dev, stgBuf[i].mem);
        vkCtxFreeBuf(&ctx, &stgBuf[i]);
    }
    velaVkDestroy(&vk);
    velaRingDestroy(&ctx, &ring);
    if (fdBuf >= 0) close(fdBuf);
    if (fdDir >= 0) close(fdDir);
    velaIndexDestroy(&ivf);
    velaMetaDestroy(&meta);
    vkCtxDestroy(&ctx);
    for (uint32_t q = 0; q < P4_QUERIES; q++) { velaTopKDestroy(&gold[q]); velaTopKDestroy(&got[q]); }
    velaTopKDestroy(&ivfGold); velaTopKDestroy(&ivfGot);
    if (hogSrc != MAP_FAILED) { munlock(hogSrc, P4_HOG_BYTES); munmap(hogSrc, P4_HOG_BYTES); }
    if (hogDst != MAP_FAILED) { munlock(hogDst, P4_HOG_BYTES); munmap(hogDst, P4_HOG_BYTES); }
    if (sPath[0]) unlink(sPath);
    if (mPath[0]) unlink(mPath);
    unlink(P4_PROOF_F);
    return rcExit;
}
