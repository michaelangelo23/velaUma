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
#include <bpf/bpf.h>
#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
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
    P4_ROUNDS      = 10,                /* 10 true interleaved rotated rounds across all 7 arms */
    P4_ARMS        = 7,                 /* A1, A1b, A2, A3, A4a, A4b, A5 */
    P4_HOG_BYTES   = 64 * 1024 * 1024,
    P4_HOT_WORDS   = 16384,             /* 64 KiB L2-resident bystander */
    P4_IVF_BUCKETS = 256,
    P4_IVF_PROBE   = 8
};

static const double P4_TCRIT_9 = 2.262157; /* Student-t 95% two-tailed, df=9 (N=10 matched rounds) */
static const char *P4_SHARD_PRE = "build/p4Int4";
static const char *P4_PROOF_F   = "build/p4Coarse.vprf";

static inline uint64_t splitMix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static pid_t getTid(void) { return (pid_t)syscall(SYS_gettid); }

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

static void pickCpus(int nCpus, int *hog0, int *hog1, int *hotCpu, char *topo, size_t topoLen) {
    *hog0   = 0;
    *hog1   = (nCpus >= 3) ? 2 : (nCpus >= 2 ? 1 : 0);
    *hotCpu = (nCpus >= 2) ? 1 : 0;
    char sib0[32] = "?", sib2[32] = "?";
    readStrFile("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list", sib0, sizeof(sib0));
    if (nCpus >= 3) readStrFile("/sys/devices/system/cpu/cpu2/topology/thread_siblings_list", sib2, sizeof(sib2));
    int c1 = -1, c2 = -1;
    if (sscanf(sib0, "%d%*[-,]%d", &c1, &c2) >= 1 && nCpus >= 3) {
        for (int c = 1; c < nCpus; c++) {
            if (c != c1 && c != c2) { *hog1 = c; break; }
        }
        if (c2 >= 0 && c2 < nCpus && c2 != *hog1) *hotCpu = c2;
    }
    snprintf(topo, topoLen, "cpu0_sib=%s cpu2_sib=%s -> hog=(%d,%d) hot=%d",
             sib0, sib2, *hog0, *hog1, *hotCpu);
}

typedef struct {
    int            cpuId;
    int            calSleepMs;
    uint8_t       *src;
    uint8_t       *dst;
    size_t         len;
    uint32_t      *hotBuf;
    atomic_int    *runFlag;
    atomic_int    *readyCnt;
    atomic_int     tid;
    atomic_uint_fast64_t opsDone;
} BgWorkerArg;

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
    BgWorkerArg *a = (BgWorkerArg *)arg;
    atomic_store_explicit(&a->tid, (int)getTid(), memory_order_release);
    memcpy(a->dst, a->src, a->len);
    atomic_fetch_add_explicit(a->readyCnt, 1, memory_order_release);
    int iter = 0;
    while (atomic_load_explicit(a->runFlag, memory_order_acquire)) {
        memcpy(a->dst, a->src, a->len);
        atomic_fetch_add_explicit(&a->opsDone, 2ULL * (uint64_t)a->len, memory_order_relaxed);
        if (a->calSleepMs > 0 && (++iter & 3) == 0) usleep((useconds_t)a->calSleepMs * 1000U);
    }
    return NULL;
}

/* 64 KiB L2-resident bystander worker: tests whether scheduler spares innocent cache-hot CPU work. */
static void *hotBystanderFn(void *arg) {
    BgWorkerArg *a = (BgWorkerArg *)arg;
    atomic_store_explicit(&a->tid, (int)getTid(), memory_order_release);
    uint32_t acc = 0x9E3779B9U;
    for (int i = 0; i < P4_HOT_WORDS; i++) acc ^= a->hotBuf[i];
    atomic_fetch_add_explicit(a->readyCnt, 1, memory_order_release);
    int iter = 0;
    while (atomic_load_explicit(a->runFlag, memory_order_acquire)) {
        for (int i = 0; i < P4_HOT_WORDS; i += 16) {
            acc = acc * 1664525U + a->hotBuf[i];
        }
        atomic_fetch_add_explicit(&a->opsDone, P4_HOT_WORDS / 16, memory_order_relaxed);
        if (a->calSleepMs > 0 && (++iter & 255) == 0) usleep((useconds_t)a->calSleepMs * 1000U);
    }
    if (acc == 0xFFFFFFFFU) atomic_fetch_add_explicit(&a->opsDone, 1ULL, memory_order_relaxed);
    return NULL;
}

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
    if (velaVkUploadQueries(vk, meta->hdr.fmt, meta->hdr.dim, queries, nQueries) != 0) return -1;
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

        if (velaVkSubmitStaging(vk, cur, meta->hdr.fmt, meta->hdr.dim, &stgBuf[cur], bDoc, nv / meta->hdr.vecsPerPage) != 0) {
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

/* Arm A1b: io_uring O_DIRECT QD=64 into registered host bounce buffers + memcpy to Vulkan staging + EEVDF.
   Isolates pure zero-copy udmabuf benefit (A2 vs A1b) from io_uring O_DIRECT QD=64 benefit (A1b vs A1)! */
static int runA1bUringStaging(VelaVkEngine *vk, int fdDir, const VelaMeta *meta,
                              const uint8_t *queries, uint32_t nQueries,
                              VkBufObj stgBuf[2], void *stgMap[2],
                              VelaTopK *outTopK, double *outMs) {
    if (velaVkUploadQueries(vk, meta->hdr.fmt, meta->hdr.dim, queries, nQueries) != 0) return -1;
    for (uint32_t q = 0; q < nQueries; q++) velaTopKReset(&outTopK[q]);

    const uint32_t nSlots = 48;
    const size_t slotBytes = (size_t)P4_SLOT_PAGES * VELA_PAGE_BYTES;
    void *slab = NULL;
    if (posix_memalign(&slab, VELA_PAGE_BYTES, (size_t)nSlots * slotBytes) != 0 || !slab) return -1;

    struct io_uring ring;
    struct io_uring_params params;
    memset(&params, 0, sizeof(params));
#ifdef IORING_SETUP_COOP_TASKRUN
    params.flags = IORING_SETUP_COOP_TASKRUN;
#endif
    if (io_uring_queue_init_params(64, &ring, &params) != 0 &&
        io_uring_queue_init(64, &ring, 0) != 0) {
        free(slab); return -1;
    }
    struct iovec iov = { .iov_base = slab, .iov_len = (size_t)nSlots * slotBytes };
    if (io_uring_register_buffers(&ring, &iov, 1) != 0) {
        io_uring_queue_exit(&ring); free(slab); return -1;
    }
    int regFds[1] = { fdDir };
    bool fixedFile = (io_uring_register_files(&ring, regFds, 1) == 0);

    uint64_t t0 = nowMonoNs();
    uint64_t nextPage = 0, totalPages = meta->hdr.nPages;
    uint64_t slotPage[48] = {0};
    uint32_t slotCnt[48]  = {0};
    uint8_t  slotBusy[48] = {0};
    uint32_t inflightIo = 0;
    uint32_t curStg = 0;
    int inflightVk = -1;
    int err = 0;

    while (!err && (nextPage < totalPages || inflightIo > 0)) {
        uint32_t prepped = 0;
        for (uint32_t s = 0; s < nSlots && nextPage < totalPages; s++) {
            if (slotBusy[s]) continue;
            struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
            if (!sqe) break;
            uint64_t rem = totalPages - nextPage;
            uint32_t cnt = (rem > P4_SLOT_PAGES) ? P4_SLOT_PAGES : (uint32_t)rem;
            uint8_t *dst = (uint8_t *)slab + (size_t)s * slotBytes;
            io_uring_prep_read_fixed(sqe, fixedFile ? 0 : fdDir, dst,
                                     cnt * VELA_PAGE_BYTES, (off_t)(nextPage * VELA_PAGE_BYTES), 0);
            if (fixedFile) sqe->flags |= IOSQE_FIXED_FILE;
            io_uring_sqe_set_data64(sqe, s);
            slotBusy[s] = 1;
            slotPage[s] = nextPage;
            slotCnt[s]  = cnt;
            nextPage   += cnt;
            prepped++;
        }
        if (prepped > 0) {
            uint32_t subDone = 0;
            while (subDone < prepped) {
                int sub = io_uring_submit(&ring);
                if (sub == -EINTR) continue;
                if (sub <= 0) { err = 1; break; }
                subDone += (uint32_t)sub;
                inflightIo += (uint32_t)sub;
            }
            if (err) break;
        }
        if (inflightIo > 0) {
            struct io_uring_cqe *cqe = NULL;
            if (io_uring_wait_cqe(&ring, &cqe) < 0 || !cqe) { err = 1; break; }
            uint32_t s = (uint32_t)io_uring_cqe_get_data64(cqe);
            int32_t res = cqe->res;
            io_uring_cqe_seen(&ring, cqe);
            inflightIo--;
            if (s >= nSlots || res != (int32_t)(slotCnt[s] * VELA_PAGE_BYTES)) { err = 1; break; }

            if (inflightVk == (int)curStg) {
                if (velaVkWaitStagingMerge(vk, (uint32_t)inflightVk, meta->hdr.nVecs, outTopK) != 0) { err = 1; break; }
                inflightVk = -1;
            }
            /* Unavoidable staging copy: host bounce buffer -> Vulkan staging buffer */
            memcpy(stgMap[curStg], (uint8_t *)slab + (size_t)s * slotBytes, (size_t)slotCnt[s] * VELA_PAGE_BYTES);
            uint64_t bDoc = slotPage[s] * (uint64_t)meta->hdr.vecsPerPage;
            uint32_t pCnt = slotCnt[s];
            slotBusy[s] = 0;

            if (velaVkSubmitStaging(vk, curStg, meta->hdr.fmt, meta->hdr.dim, &stgBuf[curStg], bDoc, pCnt) != 0) {
                err = 1; break;
            }
            if (inflightVk >= 0) {
                if (velaVkWaitStagingMerge(vk, (uint32_t)inflightVk, meta->hdr.nVecs, outTopK) != 0) { err = 1; break; }
            }
            inflightVk = (int)curStg;
            curStg ^= 1u;
        }
    }
    if (inflightVk >= 0) {
        if (!err && velaVkWaitStagingMerge(vk, (uint32_t)inflightVk, meta->hdr.nVecs, outTopK) != 0) err = 1;
    }
    if (err) velaVkDrainAbort(vk, NULL);
    while (inflightIo > 0) {
        struct io_uring_cqe *cqe = NULL;
        int wrc = io_uring_wait_cqe(&ring, &cqe);
        if (wrc == -EINTR) continue;
        if (wrc < 0 || !cqe) { err = 1; break; }
        io_uring_cqe_seen(&ring, cqe);
        inflightIo--;
    }
    uint64_t t1 = nowMonoNs();

    if (fixedFile) (void)io_uring_unregister_files(&ring);
    int unregRc = io_uring_unregister_buffers(&ring);
    io_uring_queue_exit(&ring);
    if (unregRc != 0) err = 1;
    if (inflightIo == 0 && unregRc == 0) free(slab);
    if (err) return -1;
    *outMs = (double)(t1 - t0) * 1e-6;
    return 0;
}

typedef struct {
    VelaScx    *scx;
    bool        favorVerifiers; /* false for A4a BWLOCK++, true for A4b & A5 */
    atomic_int *errCnt;
} ScxHookCtx;

static void onPipeEnter(uint32_t tid, int role, void *ctx) {
    ScxHookCtx *hc = (ScxHookCtx *)ctx;
    if (!hc || !hc->scx) return;
    if (role == 2 && !hc->favorVerifiers) return;
    uint8_t bpfRole = (role == 2) ? VELA_ROLE_VERIFY : VELA_ROLE_CRIT;
    if (velaScxFavorTidRole(hc->scx, tid, bpfRole) != 0 && hc->errCnt) {
        atomic_fetch_add_explicit(hc->errCnt, 1, memory_order_relaxed);
    }
}

static void onPipeExit(uint32_t tid, int role, void *ctx) {
    ScxHookCtx *hc = (ScxHookCtx *)ctx;
    if (!hc || !hc->scx) return;
    if (role == 2 && !hc->favorVerifiers) return;
    if (velaScxUnfavorTid(hc->scx, tid) != 0 && hc->errCnt) {
        atomic_fetch_add_explicit(hc->errCnt, 1, memory_order_relaxed);
    }
}

static int cmpDbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static double pctVal(const double *sorted, size_t n, double p) {
    double idx = p * (double)(n - 1);
    size_t lo = (size_t)floor(idx), hi = (size_t)ceil(idx);
    double frac = idx - (double)lo;
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

typedef struct {
    double meanMs, ciLo, ciHi, p50Ms, p95Ms, maxMs, qps, mjPerQuery, hogGbS, hotMops;
} ArmSummary;

static int summarizeArm(const double *vals, size_t n, uint64_t totalRaplUj,
                        uint64_t totalHogBytes, uint64_t totalHotOps, double totalSec,
                        ArmSummary *out) {
    StatSummary st;
    if (calcStats(vals, n, &st) != 0) return -1;
    double half = (n > 1) ? (P4_TCRIT_9 * st.stdDev / sqrt((double)n)) : 0.0;

    double sorted[P4_ROUNDS];
    memcpy(sorted, vals, n * sizeof(double));
    qsort(sorted, n, sizeof(double), cmpDbl);

    out->meanMs     = st.mean;
    out->ciLo       = st.mean - half;
    out->ciHi       = st.mean + half;
    out->p50Ms      = pctVal(sorted, n, 0.50);
    out->p95Ms      = pctVal(sorted, n, 0.95);
    out->maxMs      = sorted[n - 1];
    out->qps        = (double)P4_QUERIES / (st.mean * 1e-3);
    out->mjPerQuery = ((double)totalRaplUj * 1e-3) / (double)(n * P4_QUERIES);
    out->hogGbS     = ((double)totalHogBytes / 1e9) / (totalSec > 1e-9 ? totalSec : 1e-9);
    out->hotMops    = ((double)totalHotOps   / 1e6) / (totalSec > 1e-9 ? totalSec : 1e-9);
    return 0;
}

static uint64_t raplDeltaUj(uint64_t e0, uint64_t e1, uint64_t maxRange) {
    return (e1 >= e0) ? (e1 - e0) : (maxRange - e0 + e1);
}

static bool allTopKEqual(const VelaTopK *a, const VelaTopK *b, uint32_t nQ) {
    for (uint32_t q = 0; q < nQ; q++) if (!velaTopKEqual(&a[q], &b[q])) return false;
    return true;
}

static int studentCi95(const double *vals, size_t n, StatSummary *out, double tCrit) {
    if (calcStats(vals, n, out) != 0) return -1;
    double half = (n > 1) ? (tCrit * out->stdDev / sqrt((double)n)) : 0.0;
    out->ciLo = out->mean - half;
    out->ciHi = out->mean + half;
    return 0;
}

int main(void) {
    int rcExit = 1;
    if (geteuid() != 0) {
        fprintf(stderr, "[FAIL] Phase 4 ablation requires root: run with sudo ./build/benchPhase4Ablate\n");
        return 1;
    }

    char gov[32], dpm[32], topo[128] = "", raplName[64] = "";
    if (checkFixedClocks(gov, sizeof(gov), dpm, sizeof(dpm)) != 0) {
        fprintf(stderr, "[FAIL] Clocks not fixed (gov=%s, dpm=%s)\n", gov, dpm);
        return 1;
    }
    uint64_t raplMaxUj = 0, raplProbe = 0;
    if (readStrFile("/sys/class/powercap/intel-rapl:0/name", raplName, sizeof(raplName)) != 0 ||
        strcmp(raplName, "package-0") != 0 ||
        readU64File("/sys/class/powercap/intel-rapl:0/max_energy_range_uj", &raplMaxUj) != 0 ||
        readU64File("/sys/class/powercap/intel-rapl:0/energy_uj", &raplProbe) != 0 || raplMaxUj == 0) {
        fprintf(stderr, "[FAIL] RAPL package-0 energy zone invalid/unreadable (name=%s)\n", raplName);
        return 1;
    }

    struct utsname uts;
    uname(&uts);
    int nCpus = (int)sysconf(_SC_NPROCESSORS_ONLN);
    int hog0Cpu = 0, hog1Cpu = 2, hotCpu = 1;
    pickCpus(nCpus, &hog0Cpu, &hog1Cpu, &hotCpu, topo, sizeof(topo));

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
    uint32_t *hotBuf = MAP_FAILED;
    atomic_int bgRun, bgReady, hookErrCnt;
    atomic_init(&bgRun, 0); atomic_init(&bgReady, 0); atomic_init(&hookErrCnt, 0);
    pthread_t bgTh[3];
    int bgStarted = 0;

    VelaTopK gold[P4_QUERIES] = {0}, got[P4_QUERIES] = {0}, ivfGold = {0}, ivfGot = {0};
    for (uint32_t q = 0; q < P4_QUERIES; q++) {
        if (velaTopKInit(&gold[q], P4_TOPK) != 0 || velaTopKInit(&got[q], P4_TOPK) != 0) goto cleanup;
    }
    if (velaTopKInit(&ivfGold, P4_TOPK) != 0 || velaTopKInit(&ivfGot, P4_TOPK) != 0) goto cleanup;

    snprintf(sPath, sizeof(sPath), "%s.vshard", P4_SHARD_PRE);
    snprintf(mPath, sizeof(mPath), "%s.vmeta",  P4_SHARD_PRE);

    if (velaVkInitDevice(&ctx) != 0) goto cleanup;
    printf("[NOTE] Host: Linux %s | %s | %s | RAPL=%s | gov=%s | dpm=%s\n",
           uts.release, ctx.devProps.deviceName, topo, raplName, gov, dpm);

    VelaPackStats pk = {0};
    if (velaPackGenerate(P4_SHARD_PRE, VELA_FMT_INT4, P4_INT4_VECS, 77777, &pk) != 0 ||
        velaMetaLoad(mPath, pk.anchorHash, &meta) != 0) goto cleanup;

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
    if (velaIndexBuildFromShard(sPath, &meta, P4_IVF_BUCKETS, &ivf) != 0) goto cleanup;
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

    uint8_t pgBuf[VELA_PAGE_BYTES];
    for (uint32_t i = 0; i < nSelPages; i++) {
        if (pread(fdBuf, pgBuf, VELA_PAGE_BYTES, (off_t)(selPages[i] * VELA_PAGE_BYTES)) != VELA_PAGE_BYTES) goto cleanup;
        velaCpuScorePage(VELA_FMT_INT4, pgBuf, selPages[i], meta.hdr.nVecs, queries, 1, &ivfGold);
    }
    if (velaPipeCandRerank(&vk, &ring, fdDir, &meta, selPages, nSelPages, queries, P4_TOPK, P4_PROOF_F, &ivfGot) != 0 ||
        !velaTopKEqual(&ivfGold, &ivfGot)) goto cleanup;
    VelaProofReport prfRep = {0};
    int ivfReplayOk = (velaProofVerifyOffline(P4_PROOF_F, pk.anchorHash, queries, VELA_BYTES_VEC_INT4, P4_TOPK, &prfRep) == 0) ? 1 : 0;
    printf("[PASS] Coarse IVF (%u buckets, %.1f KiB RAM, build %.1f ms, select %.3f ms -> %u pages) -> Vega 3 -> Offline Replay=%d/1 (%.2f ms)\n",
           ivf.hdr.nBuckets, (double)ivf.ramBytes / 1024.0, ivfBuildMs, ivfSelectMs, nSelPages, ivfReplayOk, prfRep.elapsedMs);

    if (velaPipeScanRerank(&vk, &ring, fdDir, &meta, queries, P4_QUERIES, P4_TOPK, 4, true, gold, NULL) != 0) goto cleanup;

    /* 2. Init scxVela + live PMU calibration (64 KiB cacheHot vs STREAM hog) */
    if (velaScxInit(VELA_BPF_OBJ_PATH, 0, &scx) != 0) goto cleanup;

    hogSrc = mmap(NULL, P4_HOG_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    hogDst = mmap(NULL, P4_HOG_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    hotBuf = mmap(NULL, P4_HOT_WORDS * sizeof(uint32_t), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (hogSrc == MAP_FAILED || hogDst == MAP_FAILED || hotBuf == MAP_FAILED ||
        mlock(hogSrc, P4_HOG_BYTES) != 0 || mlock(hogDst, P4_HOG_BYTES) != 0 ||
        mlock(hotBuf, P4_HOT_WORDS * sizeof(uint32_t)) != 0) goto cleanup;
    memset(hogSrc, 0xA5, P4_HOG_BYTES);
    memset(hogDst, 0x00, P4_HOG_BYTES);
    for (int i = 0; i < P4_HOT_WORDS; i++) hotBuf[i] = (uint32_t)(i * 2654435761U);

    uint64_t calibHot = 0, calibHog = 0, hogThresh = 5000ULL;
    {
        atomic_int cRun, cReady;
        atomic_init(&cRun, 1); atomic_init(&cReady, 0);
        BgWorkerArg cHot = { .cpuId = hog1Cpu, .calSleepMs = 1, .hotBuf = hotBuf, .runFlag = &cRun, .readyCnt = &cReady };
        BgWorkerArg cHog = { .cpuId = hog0Cpu, .calSleepMs = 1, .src = hogSrc, .dst = hogDst, .len = P4_HOG_BYTES / 2, .runFlag = &cRun, .readyCnt = &cReady };
        atomic_init(&cHot.tid, 0); atomic_init(&cHog.tid, 0);
        pthread_t tH, tG;
        int cr = 0;
        if (spawnPinned(&tH, cHot.cpuId, hotBystanderFn, &cHot) == 0) {
            cr++;
            if (spawnPinned(&tG, cHog.cpuId, hogWorkerFn, &cHog) == 0) cr++;
        }
        if (cr < 2) {
            atomic_store(&cRun, 0);
            if (cr >= 1) pthread_join(tH, NULL);
            goto cleanup;
        }
        while (atomic_load(&cReady) < 2) sched_yield();
        uint32_t zk = 0;
        VelaConfig cCfg = {
            .gpuTtlNs = 2000000ULL, .pmuSamplePeriod = VELA_SCX_PMU_PERIOD,
            .calibHotTid = (uint32_t)atomic_load(&cHot.tid),
            .calibHogTid = (uint32_t)atomic_load(&cHog.tid),
            .targetTgid = (uint32_t)getpid(), .nrCpus = (uint32_t)scx.nCpus,
            .enableThrottle = 0, .blanketMode = 0, .quietRing = 1
        };
        int urc = bpf_map_update_elem(scx.cfgMapFd, &zk, &cCfg, BPF_ANY);
        if (urc == 0) usleep(250000);
        atomic_store(&cRun, 0);
        pthread_join(tH, NULL);
        pthread_join(tG, NULL);
        if (urc != 0) goto cleanup;

        VelaStats stCal = {0};
        if (velaScxReadStats(&scx, &stCal) != 0 || stCal.calibHotSamples == 0 || stCal.calibHogSamples == 0 || stCal.calibHogEwma <= stCal.calibHotEwma * 4ULL) {
            fprintf(stderr, "[FAIL] Live PMU calibration separation insufficient (%llu vs %llu)\n",
                    (unsigned long long)stCal.calibHotEwma, (unsigned long long)stCal.calibHogEwma);
            goto cleanup;
        }
        calibHot = stCal.calibHotEwma;
        calibHog = stCal.calibHogEwma;
        hogThresh = (calibHot * 2ULL + calibHog) / 3ULL;
        if (hogThresh <= calibHot * 2ULL) hogThresh = calibHot * 4ULL + 100ULL;
        if (velaScxSetThresh(&scx, hogThresh) != 0) goto cleanup;
        printf("[PASS] Live PMU calibration: cacheHot=%llu/ms vs STREAM hog=%llu/ms -> thresh=%llu/ms\n",
               (unsigned long long)calibHot, (unsigned long long)calibHog, (unsigned long long)hogThresh);
    }

    /* 3. Launch co-running 2T STREAM hogs (cpu0, cpu2) + 1T 64 KiB cacheHot bystander (cpu1) */
    atomic_store(&bgRun, 1);
    BgWorkerArg bgArgs[3] = {
        { .cpuId = hog0Cpu, .src = hogSrc, .dst = hogDst, .len = P4_HOG_BYTES / 2, .runFlag = &bgRun, .readyCnt = &bgReady },
        { .cpuId = hog1Cpu, .src = hogSrc + P4_HOG_BYTES / 2, .dst = hogDst + P4_HOG_BYTES / 2, .len = P4_HOG_BYTES / 2, .runFlag = &bgRun, .readyCnt = &bgReady },
        { .cpuId = hotCpu,  .hotBuf = hotBuf, .runFlag = &bgRun, .readyCnt = &bgReady }
    };
    for (int i = 0; i < 3; i++) { atomic_init(&bgArgs[i].tid, 0); atomic_init(&bgArgs[i].opsDone, 0); }
    if (spawnPinned(&bgTh[0], bgArgs[0].cpuId, hogWorkerFn,    &bgArgs[0]) != 0) goto cleanup;
    bgStarted++;
    if (spawnPinned(&bgTh[1], bgArgs[1].cpuId, hogWorkerFn,    &bgArgs[1]) != 0) goto cleanup;
    bgStarted++;
    if (spawnPinned(&bgTh[2], bgArgs[2].cpuId, hotBystanderFn, &bgArgs[2]) != 0) goto cleanup;
    bgStarted++;
    while (atomic_load_explicit(&bgReady, memory_order_acquire) < 3) sched_yield();
    usleep(80000);

    /* 4. N=10 true interleaved rotated rounds across all 7 arms (A1, A1b, A2, A3, A4a, A4b, A5) */
    double armMs[P4_ARMS][P4_ROUNDS];
    uint64_t armRaplUj[P4_ARMS] = {0}, armHogBytes[P4_ARMS] = {0}, armHotOps[P4_ARMS] = {0};
    double armSec[P4_ARMS] = {0};
    uint64_t scxThrottles[P4_ARMS] = {0}, scxMuxDrops[P4_ARMS] = {0}, scxTimerFails[P4_ARMS] = {0};
    int scxCleanExits[P4_ARMS] = {0};
    int exactTotal = 0;

    for (int r = 0; r < P4_ROUNDS; r++) {
        for (int k = 0; k < P4_ARMS; k++) {
            int arm = (r + k) % P4_ARMS; /* 0=A1, 1=A1b, 2=A2, 3=A3, 4=A4a, 5=A4b, 6=A5 */
            bool useScx = (arm >= 4);
            bool blanket = (arm == 4 || arm == 5);
            bool favVer  = (arm == 5 || arm == 6);
            ScxHookCtx hCtx = { .scx = &scx, .favorVerifiers = favVer, .errCnt = &hookErrCnt };
            VelaPipeHooks hooks = { .onThreadEnter = onPipeEnter, .onThreadExit = onPipeExit, .ctx = &hCtx };

            if (useScx) {
                if (velaScxEnable(&scx, blanket) != 0) {
                    fprintf(stderr, "[FAIL] velaScxEnable(arm=%d, round=%d) failed\n", arm, r);
                    goto cleanup;
                }
                usleep(20000);
            }

            /* 1 discarded warmup scan per arm per round */
            double warmMs = 0.0;
            VelaPipeStats pst = {0};
            if (arm == 0) {
                if (runA1PosixPipe(&vk, fdBuf, &meta, queries, P4_QUERIES, stgBuf, stgMap, got, &warmMs) != 0) goto cleanup;
            } else if (arm == 1) {
                if (runA1bUringStaging(&vk, fdDir, &meta, queries, P4_QUERIES, stgBuf, stgMap, got, &warmMs) != 0) goto cleanup;
            } else if (arm == 2) {
                if (velaPipeScanRerankEx(&vk, &ring, fdDir, &meta, queries, P4_QUERIES, P4_TOPK, 4, false, NULL, got, &pst) != 0) goto cleanup;
            } else if (arm == 3) {
                if (velaPipeScanRerankEx(&vk, &ring, fdDir, &meta, queries, P4_QUERIES, P4_TOPK, 4, true, NULL, got, &pst) != 0) goto cleanup;
            } else {
                if (velaPipeScanRerankEx(&vk, &ring, fdDir, &meta, queries, P4_QUERIES, P4_TOPK, 4, true, &hooks, got, &pst) != 0) goto cleanup;
            }

            /* Timed trial: measure RAPL, hog BW, and bystander hot Mops strictly over the timed scan */
            uint64_t e0 = 0, e1 = 0;
            if (readU64File("/sys/class/powercap/intel-rapl:0/energy_uj", &e0) != 0) goto cleanup;
            uint64_t t0 = nowMonoNs();
            uint64_t hb0 = atomic_load_explicit(&bgArgs[0].opsDone, memory_order_relaxed) +
                           atomic_load_explicit(&bgArgs[1].opsDone, memory_order_relaxed);
            uint64_t ho0 = atomic_load_explicit(&bgArgs[2].opsDone, memory_order_relaxed);

            if (arm == 0) {
                if (runA1PosixPipe(&vk, fdBuf, &meta, queries, P4_QUERIES, stgBuf, stgMap, got, &armMs[arm][r]) != 0) goto cleanup;
            } else if (arm == 1) {
                if (runA1bUringStaging(&vk, fdDir, &meta, queries, P4_QUERIES, stgBuf, stgMap, got, &armMs[arm][r]) != 0) goto cleanup;
            } else if (arm == 2) {
                if (velaPipeScanRerankEx(&vk, &ring, fdDir, &meta, queries, P4_QUERIES, P4_TOPK, 4, false, NULL, got, &pst) != 0) goto cleanup;
                armMs[arm][r] = pst.elapsedMs;
            } else if (arm == 3) {
                if (velaPipeScanRerankEx(&vk, &ring, fdDir, &meta, queries, P4_QUERIES, P4_TOPK, 4, true, NULL, got, &pst) != 0) goto cleanup;
                armMs[arm][r] = pst.elapsedMs;
            } else {
                if (velaPipeScanRerankEx(&vk, &ring, fdDir, &meta, queries, P4_QUERIES, P4_TOPK, 4, true, &hooks, got, &pst) != 0) goto cleanup;
                armMs[arm][r] = pst.elapsedMs;
            }

            uint64_t hb1 = atomic_load_explicit(&bgArgs[0].opsDone, memory_order_relaxed) +
                           atomic_load_explicit(&bgArgs[1].opsDone, memory_order_relaxed);
            uint64_t ho1 = atomic_load_explicit(&bgArgs[2].opsDone, memory_order_relaxed);
            uint64_t t1 = nowMonoNs();
            if (readU64File("/sys/class/powercap/intel-rapl:0/energy_uj", &e1) != 0) goto cleanup;

            if (!allTopKEqual(gold, got, P4_QUERIES)) {
                fprintf(stderr, "[FAIL] Exactness mismatch arm=%d round=%d\n", arm, r);
                goto cleanup;
            }
            exactTotal++;

            armRaplUj[arm]   += raplDeltaUj(e0, e1, raplMaxUj);
            armHogBytes[arm] += (hb1 - hb0);
            armHotOps[arm]   += (ho1 - ho0);
            armSec[arm]      += (double)(t1 - t0) * 1e-9;

            if (useScx) {
                VelaStats stOut = {0};
                if (velaScxDisable(&scx, &stOut) != 0) {
                    fprintf(stderr, "[FAIL] velaScxDisable(arm=%d, round=%d) failed\n", arm, r);
                    goto cleanup;
                }
                scxThrottles[arm]  += stOut.hogThrottleCnt;
                scxMuxDrops[arm]   += stOut.pmuMuxDropCnt;
                scxTimerFails[arm] += stOut.timerFailCnt;
                if (stOut.scxExitKind == VELA_SCX_EXIT_UNREG && stOut.scxExitCode == 0) scxCleanExits[arm]++;
            }
        }
    }

    atomic_store_explicit(&bgRun, 0, memory_order_release);
    for (int i = 0; i < bgStarted; i++) pthread_join(bgTh[i], NULL);
    bgStarted = 0;

    ArmSummary sum[P4_ARMS];
    for (int a = 0; a < P4_ARMS; a++) {
        if (summarizeArm(armMs[a], P4_ROUNDS, armRaplUj[a], armHogBytes[a], armHotOps[a], armSec[a], &sum[a]) != 0) goto cleanup;
    }

    /* Contemporaneous matched-round paired percentage drops for A5 vs A1, A1b, A3, A4a, A4b + pure udmabuf A2 vs A1b */
    double dA1[P4_ROUNDS], dA1b[P4_ROUNDS], dA2vsA1b[P4_ROUNDS], dA3[P4_ROUNDS], dA4a[P4_ROUNDS], dA4b[P4_ROUNDS];
    for (int r = 0; r < P4_ROUNDS; r++) {
        dA1[r]      = (1.0 - armMs[6][r] / armMs[0][r]) * 100.0;
        dA1b[r]     = (1.0 - armMs[6][r] / armMs[1][r]) * 100.0;
        dA2vsA1b[r] = (1.0 - armMs[2][r] / armMs[1][r]) * 100.0;
        dA3[r]      = (1.0 - armMs[6][r] / armMs[3][r]) * 100.0;
        dA4a[r]     = (1.0 - armMs[6][r] / armMs[4][r]) * 100.0;
        dA4b[r]     = (1.0 - armMs[6][r] / armMs[5][r]) * 100.0;
    }
    StatSummary stDA1, stDA1b, stDA2vsA1b, stDA3, stDA4a, stDA4b;
    if (studentCi95(dA1,      P4_ROUNDS, &stDA1,      P4_TCRIT_9) != 0 ||
        studentCi95(dA1b,     P4_ROUNDS, &stDA1b,     P4_TCRIT_9) != 0 ||
        studentCi95(dA2vsA1b, P4_ROUNDS, &stDA2vsA1b, P4_TCRIT_9) != 0 ||
        studentCi95(dA3,      P4_ROUNDS, &stDA3,      P4_TCRIT_9) != 0 ||
        studentCi95(dA4a,     P4_ROUNDS, &stDA4a,     P4_TCRIT_9) != 0 ||
        studentCi95(dA4b,     P4_ROUNDS, &stDA4b,     P4_TCRIT_9) != 0) goto cleanup;

    double hotRetainA4bPct = (sum[5].hotMops / sum[3].hotMops) * 100.0;
    double hotRetainA5Pct  = (sum[6].hotMops / sum[3].hotMops) * 100.0;

    int raplAllPos = 1;
    for (int a = 0; a < P4_ARMS; a++) if (sum[a].mjPerQuery <= 0.0) raplAllPos = 0;

    int passAll = (exactTotal == P4_ARMS * P4_ROUNDS && ivfReplayOk == 1 &&
                   atomic_load(&hookErrCnt) == 0 && raplAllPos == 1 &&
                   scxCleanExits[4] == P4_ROUNDS && scxCleanExits[5] == P4_ROUNDS && scxCleanExits[6] == P4_ROUNDS &&
                   scxMuxDrops[4] == 0 && scxMuxDrops[5] == 0 && scxMuxDrops[6] == 0 &&
                   scxTimerFails[4] == 0 && scxTimerFails[5] == 0 && scxTimerFails[6] == 0 &&
                   scxThrottles[6] > 0 &&
                   stDA1.ciLo > 0.0 && stDA1b.ciLo > 0.0 && stDA3.ciLo > 0.0 && stDA4a.ciLo > 0.0 &&
                   sum[6].hotMops > sum[5].hotMops * 1.25);

    const char *names[P4_ARMS] = {
        "A1  POSIX-pipe+Vk + EEVDF   ",
        "A1b io_uring+Stg  + EEVDF   ",
        "A2  udmabuf unver + EEVDF   ",
        "A3  udmabuf+SHANI + EEVDF   ",
        "A4a BWLOCK++ blanket        ",
        "A4b Blanket + verif(NORM)   ",
        "A5  Full Vela-UMA (PMU scx) "
    };
    printf("\n=== Phase 4 7-Arm Interleaved Ablation Under 2T STREAM + 64 KiB Bystander (1M INT4, Q=%d, N=%d rounds) ===\n",
           P4_QUERIES, P4_ROUNDS);
    for (int a = 0; a < P4_ARMS; a++) {
        printf("%s: mean=%6.2f ms [%6.2f, %6.2f] | p50=%6.2f p95=%6.2f max=%6.2f | QPS=%5.1f | RAPL=%5.1f mJ/q | hot=%5.1f Mops/s | hog=%5.2f GB/s\n",
               names[a], sum[a].meanMs, sum[a].ciLo, sum[a].ciHi,
               sum[a].p50Ms, sum[a].p95Ms, sum[a].maxMs, sum[a].qps, sum[a].mjPerQuery, sum[a].hotMops, sum[a].hogGbS);
    }
    printf("Matched-Round Paired A5 Drop (95%% CI): vs A1=%+.1f%% [%+.1f, %+.1f] | vs A1b=%+.1f%% [%+.1f, %+.1f] | vs A3=%+.1f%% [%+.1f, %+.1f] | vs A4a=%+.1f%% [%+.1f, %+.1f]\n",
           stDA1.mean, stDA1.ciLo, stDA1.ciHi, stDA1b.mean, stDA1b.ciLo, stDA1b.ciHi,
           stDA3.mean, stDA3.ciLo, stDA3.ciHi, stDA4a.mean, stDA4a.ciLo, stDA4a.ciHi);
    printf("Pure Zero-Copy Isolation (A2 vs A1b) : %+.1f%% [%+.1f, %+.1f] | A5 vs A4b=%+.1f%% [%+.1f, %+.1f]\n",
           stDA2vsA1b.mean, stDA2vsA1b.ciLo, stDA2vsA1b.ciHi, stDA4b.mean, stDA4b.ciLo, stDA4b.ciHi);
    printf("PMU Bystander Isolation (vs A3 hot)  : A4b blanket=%.1f%% vs A5 PMU scxVela=%.1f%% (%.2fx higher bystander throughput)\n",
           hotRetainA4bPct, hotRetainA5Pct, sum[6].hotMops / (sum[5].hotMops > 1e-6 ? sum[5].hotMops : 1e-6));
    printf("Integrity & Cumulative SCX Health    : exact=%d/%d | IVF=%d/1 | hookErr=%d | cleanExits(A4a/A4b/A5)=%d/%d/%d of %d | A5 throttles=%llu mux=%llu tfail=%llu\n",
           exactTotal, P4_ARMS * P4_ROUNDS, ivfReplayOk, atomic_load(&hookErrCnt),
           scxCleanExits[4], scxCleanExits[5], scxCleanExits[6], P4_ROUNDS,
           (unsigned long long)scxThrottles[6], (unsigned long long)scxMuxDrops[6], (unsigned long long)scxTimerFails[6]);
    printf("\n[%s] Phase 4: %s\n", passAll ? "PASS" : "FAIL",
           passAll ? "Full Vela-UMA (A5) beats A1/A3/A4a on latency and beats A4b on cache-hot bystander isolation (100% exact)"
                   : "Phase 4 ablation criteria not met");

    FILE *jf = fopen("results/phase4Ablation.json", "w");
    if (!jf) goto cleanup;
    int wr = fprintf(jf,
        "{\n"
        "  \"phase\": \"4\",\n"
        "  \"kernel\": \"%s\",\n"
        "  \"topology\": \"%s\",\n"
        "  \"raplZone\": \"%s\",\n"
        "  \"gov\": \"%s\", \"dpm\": \"%s\",\n"
        "  \"design\": \"interleaved_rotated_7x10_under_2T_STREAM_plus_64KiB_hot\",\n"
        "  \"rounds\": %d, \"tCrit95\": %.6f,\n"
        "  \"nVecs\": %d, \"nQueries\": %d, \"topK\": %d,\n"
        "  \"calibHotMissPerMs\": %llu, \"calibHogMissPerMs\": %llu, \"hogThreshMissPerMs\": %llu,\n"
        "  \"ivfBuckets\": %u, \"ivfRamKiB\": %.2f, \"ivfBuildMs\": %.2f, \"ivfSelectMs\": %.3f, \"ivfCandPages\": %u, \"ivfOfflineReplayOk\": %d, \"ivfReplayMs\": %.3f,\n"
        "  \"A1_posixPipeEevdf\":     { \"meanMs\": %.3f, \"ciLo\": %.3f, \"ciHi\": %.3f, \"p50Ms\": %.3f, \"p95Ms\": %.3f, \"maxMs\": %.3f, \"qps\": %.2f, \"raplPkgMjPerQuery\": %.2f, \"hotMops\": %.2f, \"hogGbS\": %.3f },\n"
        "  \"A1b_uringStagingEevdf\": { \"meanMs\": %.3f, \"ciLo\": %.3f, \"ciHi\": %.3f, \"p50Ms\": %.3f, \"p95Ms\": %.3f, \"maxMs\": %.3f, \"qps\": %.2f, \"raplPkgMjPerQuery\": %.2f, \"hotMops\": %.2f, \"hogGbS\": %.3f },\n"
        "  \"A2_udmabufUnverEevdf\":  { \"meanMs\": %.3f, \"ciLo\": %.3f, \"ciHi\": %.3f, \"p50Ms\": %.3f, \"p95Ms\": %.3f, \"maxMs\": %.3f, \"qps\": %.2f, \"raplPkgMjPerQuery\": %.2f, \"hotMops\": %.2f, \"hogGbS\": %.3f },\n"
        "  \"A3_udmabufShaNiEevdf\":  { \"meanMs\": %.3f, \"ciLo\": %.3f, \"ciHi\": %.3f, \"p50Ms\": %.3f, \"p95Ms\": %.3f, \"maxMs\": %.3f, \"qps\": %.2f, \"raplPkgMjPerQuery\": %.2f, \"hotMops\": %.2f, \"hogGbS\": %.3f },\n"
        "  \"A4a_bwlockBlanket\":     { \"meanMs\": %.3f, \"ciLo\": %.3f, \"ciHi\": %.3f, \"p50Ms\": %.3f, \"p95Ms\": %.3f, \"maxMs\": %.3f, \"qps\": %.2f, \"raplPkgMjPerQuery\": %.2f, \"hotMops\": %.2f, \"hogGbS\": %.3f, \"cumThrottles\": %llu, \"cleanExits\": %d },\n"
        "  \"A4b_blanketFavVerif\":   { \"meanMs\": %.3f, \"ciLo\": %.3f, \"ciHi\": %.3f, \"p50Ms\": %.3f, \"p95Ms\": %.3f, \"maxMs\": %.3f, \"qps\": %.2f, \"raplPkgMjPerQuery\": %.2f, \"hotMops\": %.2f, \"hogGbS\": %.3f, \"cumThrottles\": %llu, \"cleanExits\": %d },\n"
        "  \"A5_velaUmaFullPmuScx\":  { \"meanMs\": %.3f, \"ciLo\": %.3f, \"ciHi\": %.3f, \"p50Ms\": %.3f, \"p95Ms\": %.3f, \"maxMs\": %.3f, \"qps\": %.2f, \"raplPkgMjPerQuery\": %.2f, \"hotMops\": %.2f, \"hogGbS\": %.3f, \"cumThrottles\": %llu, \"cleanExits\": %d },\n"
        "  \"pairedA5DropVsA1Pct\": %.2f, \"pairedA5DropVsA1CiLo\": %.2f, \"pairedA5DropVsA1CiHi\": %.2f,\n"
        "  \"pairedA5DropVsA1bPct\": %.2f, \"pairedA5DropVsA1bCiLo\": %.2f, \"pairedA5DropVsA1bCiHi\": %.2f,\n"
        "  \"pairedA2DropVsA1bPct\": %.2f, \"pairedA2DropVsA1bCiLo\": %.2f, \"pairedA2DropVsA1bCiHi\": %.2f,\n"
        "  \"pairedA5DropVsA3Pct\": %.2f, \"pairedA5DropVsA3CiLo\": %.2f, \"pairedA5DropVsA3CiHi\": %.2f,\n"
        "  \"pairedA5DropVsA4aPct\": %.2f, \"pairedA5DropVsA4aCiLo\": %.2f, \"pairedA5DropVsA4aCiHi\": %.2f,\n"
        "  \"pairedA5DropVsA4bPct\": %.2f, \"pairedA5DropVsA4bCiLo\": %.2f, \"pairedA5DropVsA4bCiHi\": %.2f,\n"
        "  \"hotRetainA4bPct\": %.2f, \"hotRetainA5Pct\": %.2f,\n"
        "  \"exactMatches\": %d, \"exactTotal\": %d,\n"
        "  \"hookErrCnt\": %d, \"cumMuxDrops\": %llu, \"cumTimerFails\": %llu,\n"
        "  \"verdict\": \"%s\"\n"
        "}\n",
        uts.release, topo, raplName, gov, dpm, P4_ROUNDS, P4_TCRIT_9, P4_INT4_VECS, P4_QUERIES, P4_TOPK,
        (unsigned long long)calibHot, (unsigned long long)calibHog, (unsigned long long)hogThresh,
        ivf.hdr.nBuckets, (double)ivf.ramBytes / 1024.0, ivfBuildMs, ivfSelectMs, nSelPages, ivfReplayOk, prfRep.elapsedMs,
        sum[0].meanMs, sum[0].ciLo, sum[0].ciHi, sum[0].p50Ms, sum[0].p95Ms, sum[0].maxMs, sum[0].qps, sum[0].mjPerQuery, sum[0].hotMops, sum[0].hogGbS,
        sum[1].meanMs, sum[1].ciLo, sum[1].ciHi, sum[1].p50Ms, sum[1].p95Ms, sum[1].maxMs, sum[1].qps, sum[1].mjPerQuery, sum[1].hotMops, sum[1].hogGbS,
        sum[2].meanMs, sum[2].ciLo, sum[2].ciHi, sum[2].p50Ms, sum[2].p95Ms, sum[2].maxMs, sum[2].qps, sum[2].mjPerQuery, sum[2].hotMops, sum[2].hogGbS,
        sum[3].meanMs, sum[3].ciLo, sum[3].ciHi, sum[3].p50Ms, sum[3].p95Ms, sum[3].maxMs, sum[3].qps, sum[3].mjPerQuery, sum[3].hotMops, sum[3].hogGbS,
        sum[4].meanMs, sum[4].ciLo, sum[4].ciHi, sum[4].p50Ms, sum[4].p95Ms, sum[4].maxMs, sum[4].qps, sum[4].mjPerQuery, sum[4].hotMops, sum[4].hogGbS, (unsigned long long)scxThrottles[4], scxCleanExits[4],
        sum[5].meanMs, sum[5].ciLo, sum[5].ciHi, sum[5].p50Ms, sum[5].p95Ms, sum[5].maxMs, sum[5].qps, sum[5].mjPerQuery, sum[5].hotMops, sum[5].hogGbS, (unsigned long long)scxThrottles[5], scxCleanExits[5],
        sum[6].meanMs, sum[6].ciLo, sum[6].ciHi, sum[6].p50Ms, sum[6].p95Ms, sum[6].maxMs, sum[6].qps, sum[6].mjPerQuery, sum[6].hotMops, sum[6].hogGbS, (unsigned long long)scxThrottles[6], scxCleanExits[6],
        stDA1.mean, stDA1.ciLo, stDA1.ciHi,
        stDA1b.mean, stDA1b.ciLo, stDA1b.ciHi,
        stDA2vsA1b.mean, stDA2vsA1b.ciLo, stDA2vsA1b.ciHi,
        stDA3.mean, stDA3.ciLo, stDA3.ciHi,
        stDA4a.mean, stDA4a.ciLo, stDA4a.ciHi,
        stDA4b.mean, stDA4b.ciLo, stDA4b.ciHi,
        hotRetainA4bPct, hotRetainA5Pct,
        exactTotal, P4_ARMS * P4_ROUNDS,
        atomic_load(&hookErrCnt),
        (unsigned long long)(scxMuxDrops[4] + scxMuxDrops[5] + scxMuxDrops[6]),
        (unsigned long long)(scxTimerFails[4] + scxTimerFails[5] + scxTimerFails[6]),
        passAll ? "PASS" : "FAIL");
    int fc = fclose(jf);
    if (wr < 0 || fc != 0) goto cleanup;
    rcExit = passAll ? 0 : 1;

cleanup:
    if (bgStarted > 0) {
        atomic_store_explicit(&bgRun, 0, memory_order_release);
        for (int i = 0; i < bgStarted; i++) pthread_join(bgTh[i], NULL);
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
    if (hotBuf != MAP_FAILED) { munlock(hotBuf, P4_HOT_WORDS * sizeof(uint32_t)); munmap(hotBuf, P4_HOT_WORDS * sizeof(uint32_t)); }
    if (sPath[0]) unlink(sPath);
    if (mPath[0]) unlink(mPath);
    unlink(P4_PROOF_F);
    return rcExit;
}
