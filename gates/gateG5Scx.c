#define _GNU_SOURCE
#include "gateStats.h"
#include "velaBpfShared.h"
#include "velaTypes.h"
#include "vkCtx.h"
#include <bpf/bpf.h>
#include <bpf/libbpf.h>
#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
#include <linux/perf_event.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <unistd.h>

enum {
    G5_GPU_COPY_BYTES = 64 * 1024 * 1024,
    G5_STREAM_BYTES   = 64 * 1024 * 1024,
    G5_HOT_BUF_WORDS  = 16384,            /* 64 KiB L2-resident working set (exceeds 32 KiB Zen 1 L1D) */
    G5_BLOCK_TRIALS   = 15,               /* ABBA: 2 blocks x 15 = 30 trials per scheduler */
    G5_TOTAL_TRIALS   = G5_BLOCK_TRIALS * 2,
    G5_PMU_PERIOD     = 200000,
    G5_URING_BYTES    = 4 * 1024 * 1024,
    G5_URING_CHUNK    = 256 * 1024,
    G5_SCX_EXIT_UNREG = 64
};

static const char *G5_PROBE_FILE = "build/g5UringProbe.bin";

static int libbpfQuiet(enum libbpf_print_level lvl, const char *fmt, va_list args) {
    if (lvl == LIBBPF_DEBUG || lvl == LIBBPF_INFO) return 0;
    return vfprintf(stderr, fmt, args);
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

static void pickTopologyCpus(int nCpus, int *hog0Cpu, int *hog1Cpu, int *hotCpu, char *topoStr, size_t topoLen) {
    *hog0Cpu = 0;
    *hog1Cpu = (nCpus >= 3) ? 2 : (nCpus >= 2 ? 1 : 0);
    *hotCpu  = (nCpus >= 2) ? 1 : 0;

    char sib0[32] = "?", sib2[32] = "?";
    readStrFile("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list", sib0, sizeof(sib0));
    if (nCpus >= 3) readStrFile("/sys/devices/system/cpu/cpu2/topology/thread_siblings_list", sib2, sizeof(sib2));

    /* Ensure hog0 and hog1 sit on distinct physical cores when possible. */
    int c1 = -1, c2 = -1;
    if (sscanf(sib0, "%d%*[-,]%d", &c1, &c2) >= 1 && nCpus >= 3) {
        for (int cpu = 1; cpu < nCpus; cpu++) {
            if (cpu != c1 && cpu != c2) { *hog1Cpu = cpu; break; }
        }
        if (c2 >= 0 && c2 < nCpus && c2 != *hog1Cpu) *hotCpu = c2;
    }
    snprintf(topoStr, topoLen, "cpu0_sib=%s cpu2_sib=%s -> hog=(%d,%d) hot=%d",
             sib0, sib2, *hog0Cpu, *hog1Cpu, *hotCpu);
}

typedef struct {
    int            cpuId;
    int            calSleepMs;
    int            useSchedIdle;
    uint8_t       *src;
    uint8_t       *dst;
    size_t         len;
    uint32_t      *hotBuf;
    atomic_int    *runFlag;
    atomic_int    *readyCnt;
    atomic_int     tid;
    atomic_int     policyFail;
    atomic_uint_fast64_t opsDone;
} WorkerArg;

static pid_t getTid(void) {
    return (pid_t)syscall(SYS_gettid);
}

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

static void *hogStreamWorker(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    if (wa->useSchedIdle) {
        struct sched_param sp = { .sched_priority = 0 };
        if (sched_setscheduler(0, SCHED_IDLE, &sp) != 0) {
            atomic_store_explicit(&wa->policyFail, 1, memory_order_release);
        }
    }
    atomic_store_explicit(&wa->tid, (int)getTid(), memory_order_release);

    memcpy(wa->dst, wa->src, wa->len);
    atomic_fetch_add_explicit(wa->readyCnt, 1, memory_order_release);

    int iter = 0;
    while (atomic_load_explicit(wa->runFlag, memory_order_acquire)) {
        memcpy(wa->dst, wa->src, wa->len);
        atomic_fetch_add_explicit(&wa->opsDone, 2ULL * (uint64_t)wa->len, memory_order_relaxed);
        if (wa->calSleepMs > 0 && (++iter & 3) == 0) usleep((useconds_t)wa->calSleepMs * 1000U);
    }
    return NULL;
}

static void *cacheHotWorker(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    atomic_store_explicit(&wa->tid, (int)getTid(), memory_order_release);

    /* Warm 64 KiB L2-resident working set before signaling ready. */
    uint32_t acc = 0x9E3779B9U;
    for (int i = 0; i < G5_HOT_BUF_WORDS; i++) acc ^= wa->hotBuf[i];
    atomic_fetch_add_explicit(wa->readyCnt, 1, memory_order_release);

    int iter = 0;
    while (atomic_load_explicit(wa->runFlag, memory_order_acquire)) {
        for (int i = 0; i < G5_HOT_BUF_WORDS; i += 16) {
            acc = acc * 1664525U + wa->hotBuf[i];
        }
        atomic_fetch_add_explicit(&wa->opsDone, G5_HOT_BUF_WORDS / 16, memory_order_relaxed);
        if (wa->calSleepMs > 0 && (++iter & 255) == 0) usleep((useconds_t)wa->calSleepMs * 1000U);
    }
    if (acc == 0xFFFFFFFFU) atomic_fetch_add_explicit(&wa->opsDone, 1ULL, memory_order_relaxed);
    return NULL;
}

typedef struct {
    u64 drmRunEvts;
    u64 drmProcEvts;
    u64 uringEvts;
} EvtAudit;

static int onRingEvt(void *ctx, void *data, size_t len) {
    EvtAudit *ea = (EvtAudit *)ctx;
    if (len < sizeof(VelaEvent)) return 0;
    const VelaEvent *e = (const VelaEvent *)data;
    if (e->type == VELA_EVT_DRM_RUN)    ea->drmRunEvts++;
    if (e->type == VELA_EVT_DRM_PROC)   ea->drmProcEvts++;
    if (e->type == VELA_EVT_URING_DONE) ea->uringEvts++;
    return 0;
}

static int runGpuCopyOnce(const VkCtx *ctx, VkCommandBuffer cmd, VkQueryPool qPool,
                          VkFence fence, VkBuffer src, VkBuffer dst,
                          double *outGbS, double *outHostMs) {
    uint64_t t0 = nowMonoNs();
    if (vkResetFences(ctx->dev, 1, &fence) != VK_SUCCESS) return -1;
    if (vkResetCommandBuffer(cmd, 0) != VK_SUCCESS) return -1;

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return -1;

    vkCmdResetQueryPool(cmd, qPool, 0, 2);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qPool, 0);
    VkBufferCopy reg = { .srcOffset = 0, .dstOffset = 0, .size = G5_GPU_COPY_BYTES };
    vkCmdCopyBuffer(cmd, src, dst, 1, &reg);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qPool, 1);
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) return -1;

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    if (vkQueueSubmit(ctx->queue, 1, &si, fence) != VK_SUCCESS) return -1;
    if (vkWaitForFences(ctx->dev, 1, &fence, VK_TRUE, 10000000000ULL) != VK_SUCCESS) return -1;
    uint64_t t1 = nowMonoNs();

    uint64_t ts[2] = {0, 0};
    if (vkGetQueryPoolResults(ctx->dev, qPool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) return -1;
    double deltaNs = vkCtxTsDeltaNs(ctx, ts[0], ts[1]);
    if (deltaNs <= 0.0) return -1;

    *outGbS = (2.0 * (double)G5_GPU_COPY_BYTES) / deltaNs;
    if (outHostMs) *outHostMs = (double)(t1 - t0) * 1e-6;
    return 0;
}

static int runUringProbe(void) {
    int fd = open(G5_PROBE_FILE, O_RDWR | O_CREAT | O_TRUNC | O_DIRECT | O_CLOEXEC, 0644);
    if (fd < 0) return -1;

    void *raw = NULL;
    if (posix_memalign(&raw, VELA_PAGE_BYTES, G5_URING_BYTES) != 0 || !raw) {
        close(fd); unlink(G5_PROBE_FILE); return -1;
    }
    memset(raw, 0x3C, G5_URING_BYTES);
    if (pwrite(fd, raw, G5_URING_BYTES, 0) != G5_URING_BYTES || fdatasync(fd) != 0) {
        free(raw); close(fd); unlink(G5_PROBE_FILE); return -1;
    }

    struct io_uring ring;
    if (io_uring_queue_init(32, &ring, 0) != 0) {
        free(raw); close(fd); unlink(G5_PROBE_FILE); return -1;
    }
    struct iovec iov = { .iov_base = raw, .iov_len = G5_URING_BYTES };
    if (io_uring_register_buffers(&ring, &iov, 1) != 0) {
        io_uring_queue_exit(&ring); free(raw); close(fd); unlink(G5_PROBE_FILE); return -1;
    }

    uint32_t nSqe = G5_URING_BYTES / G5_URING_CHUNK;
    for (uint32_t i = 0; i < nSqe; i++) {
        struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
        if (!sqe) {
            io_uring_unregister_buffers(&ring); io_uring_queue_exit(&ring);
            free(raw); close(fd); unlink(G5_PROBE_FILE); return -1;
        }
        off_t off = (off_t)i * G5_URING_CHUNK;
        io_uring_prep_read_fixed(sqe, fd, (uint8_t *)raw + off, G5_URING_CHUNK, off, 0);
    }
    if (io_uring_submit(&ring) != (int)nSqe) {
        io_uring_unregister_buffers(&ring); io_uring_queue_exit(&ring);
        free(raw); close(fd); unlink(G5_PROBE_FILE); return -1;
    }
    int bad = 0;
    for (uint32_t i = 0; i < nSqe; i++) {
        struct io_uring_cqe *cqe = NULL;
        if (io_uring_wait_cqe(&ring, &cqe) < 0 || !cqe || cqe->res != G5_URING_CHUNK) bad = 1;
        if (cqe) io_uring_cqe_seen(&ring, cqe);
    }

    io_uring_unregister_buffers(&ring);
    io_uring_queue_exit(&ring);
    free(raw);
    close(fd);
    unlink(G5_PROBE_FILE);
    return bad ? -1 : 0;
}

static int runConcurrentBlock(const VkCtx *ctx, VkCommandBuffer cmd, VkQueryPool qPool, VkFence fence,
                              VkBuffer src, VkBuffer dst,
                              uint8_t *hSrc, uint8_t *hDst, uint32_t *hotBuf,
                              int hog0Cpu, int hog1Cpu, int hotCpu, int useSchedIdle,
                              int favoredMapFd, bool enrollSelf,
                              double *gpuArrOut, double *latArrOut, int nTrials,
                              double *outHotMops, double *outHogGbS) {
    atomic_int runFlag, readyCnt;
    atomic_init(&runFlag, 1);
    atomic_init(&readyCnt, 0);

    WorkerArg args[3] = {
        { .cpuId = hog0Cpu, .useSchedIdle = useSchedIdle, .src = hSrc, .dst = hDst, .len = G5_STREAM_BYTES / 2, .runFlag = &runFlag, .readyCnt = &readyCnt },
        { .cpuId = hog1Cpu, .useSchedIdle = useSchedIdle, .src = hSrc + G5_STREAM_BYTES / 2, .dst = hDst + G5_STREAM_BYTES / 2, .len = G5_STREAM_BYTES / 2, .runFlag = &runFlag, .readyCnt = &readyCnt },
        { .cpuId = hotCpu,  .hotBuf = hotBuf, .runFlag = &runFlag, .readyCnt = &readyCnt }
    };
    for (int i = 0; i < 3; i++) { atomic_init(&args[i].tid, 0); atomic_init(&args[i].policyFail, 0); atomic_init(&args[i].opsDone, 0); }

    pthread_t tids[3];
    int created = 0;
    if (spawnPinned(&tids[0], args[0].cpuId, hogStreamWorker, &args[0]) == 0) {
        created++;
        if (spawnPinned(&tids[1], args[1].cpuId, hogStreamWorker, &args[1]) == 0) {
            created++;
            if (spawnPinned(&tids[2], args[2].cpuId, cacheHotWorker, &args[2]) == 0) {
                created++;
            }
        }
    }
    if (created < 3) {
        atomic_store_explicit(&runFlag, 0, memory_order_release);
        for (int i = 0; i < created; i++) pthread_join(tids[i], NULL);
        return -1;
    }

    while (atomic_load_explicit(&readyCnt, memory_order_acquire) < 3) sched_yield();
    if (atomic_load_explicit(&args[0].policyFail, memory_order_acquire) ||
        atomic_load_explicit(&args[1].policyFail, memory_order_acquire)) {
        atomic_store_explicit(&runFlag, 0, memory_order_release);
        for (int i = 0; i < 3; i++) pthread_join(tids[i], NULL);
        return -1;
    }

    /* Honest PMU isolation: enroll ONLY mainTid (GPU submitter) as VELA_ROLE_CRIT;
       do NOT whitelist hotTid! The 64 KiB cache-hot bystander MUST survive purely via PMU classification. */
    u32 mainTid = (u32)getTid();
    if (enrollSelf && favoredMapFd >= 0) {
        u8 roleCrit = VELA_ROLE_CRIT;
        if (bpf_map_update_elem(favoredMapFd, &mainTid, &roleCrit, BPF_ANY) != 0) {
            atomic_store_explicit(&runFlag, 0, memory_order_release);
            for (int i = 0; i < 3; i++) pthread_join(tids[i], NULL);
            return -1;
        }
    }

    /* Warmup 60 ms so PMU classifies hog vs hot; read opsDone strictly inside [tStart, tEnd]. */
    usleep(60000);
    uint64_t tStart = nowMonoNs();
    uint64_t hogStart = atomic_load_explicit(&args[0].opsDone, memory_order_relaxed) +
                        atomic_load_explicit(&args[1].opsDone, memory_order_relaxed);
    uint64_t hotStart = atomic_load_explicit(&args[2].opsDone, memory_order_relaxed);

    int ok = 0;
    for (int t = 0; t < nTrials; t++) {
        if (runGpuCopyOnce(ctx, cmd, qPool, fence, src, dst, &gpuArrOut[t], &latArrOut[t]) != 0) {
            ok = -1;
            break;
        }
    }

    uint64_t hogEnd = atomic_load_explicit(&args[0].opsDone, memory_order_relaxed) +
                      atomic_load_explicit(&args[1].opsDone, memory_order_relaxed);
    uint64_t hotEnd = atomic_load_explicit(&args[2].opsDone, memory_order_relaxed);
    uint64_t tEnd = nowMonoNs();

    atomic_store_explicit(&runFlag, 0, memory_order_release);
    for (int i = 0; i < 3; i++) pthread_join(tids[i], NULL);

    if (enrollSelf && favoredMapFd >= 0) {
        bpf_map_delete_elem(favoredMapFd, &mainTid);
    }
    if (ok != 0) return -1;

    double sec = (double)(tEnd - tStart) * 1e-9;
    *outHotMops = (double)(hotEnd - hotStart) / 1e6 / sec;
    *outHogGbS  = (double)(hogEnd - hogStart) / 1e9 / sec;
    return 0;
}

static int studentCi95(const double *vals, size_t n, StatSummary *out, double tCrit) {
    if (calcStats(vals, n, out) != 0) return -1;
    double half = (n > 1) ? (tCrit * out->stdDev / sqrt((double)n)) : 0.0;
    out->ciLo = out->mean - half;
    out->ciHi = out->mean + half;
    return 0;
}

static int g5ReadStats(int stateFd, int cpuStFd, int nPos, VelaStats *out) {
    memset(out, 0, sizeof(*out));
    u32 zk = 0;
    VelaGlobalState gs = {0};
    if (bpf_map_lookup_elem(stateFd, &zk, &gs) != 0) return -1;
    size_t stride = (sizeof(VelaCpuStats) + 7u) & ~7u;
    uint8_t *buf = calloc((size_t)nPos, stride);
    if (!buf) return -1;
    if (bpf_map_lookup_elem(cpuStFd, &zk, buf) != 0) { free(buf); return -1; }
    for (int c = 0; c < nPos; c++) {
        VelaCpuStats cs;
        memcpy(&cs, buf + (size_t)c * stride, sizeof(cs));
        out->drmRunCnt       += cs.drmRunCnt;
        out->drmProcCnt      += cs.drmProcCnt;
        out->uringDoneCnt    += cs.uringDoneCnt;
        out->ringbufDropCnt  += cs.ringbufDropCnt;
        out->pmuSampleCnt    += cs.pmuSampleCnt;
        out->pmuOvfSampleCnt += cs.pmuOvfSampleCnt;
        out->pmuMuxDropCnt   += cs.pmuMuxDropCnt;
        out->hogThrottleCnt  += cs.hogThrottleCnt;
        out->fastEnqCnt      += cs.fastEnqCnt;
        out->normEnqCnt      += cs.normEnqCnt;
        out->tickHogCnt      += cs.tickHogCnt;
        out->dispParkCnt     += cs.dispParkCnt;
        out->dispMoveCnt     += cs.dispMoveCnt;
        out->timerFireCnt    += cs.timerFireCnt;
        out->timerFailCnt    += cs.timerFailCnt;
        out->antiStarveCnt   += cs.antiStarveCnt;
    }
    free(buf);
    out->tsRunNs = gs.tsRunNs; out->tsDoneNs = gs.tsDoneNs; out->tsIoNs = gs.tsIoNs;
    out->calibHotEwma = gs.calibHotEwma; out->calibHogEwma = gs.calibHogEwma;
    out->calibHotSamples = gs.calibHotSamples; out->calibHogSamples = gs.calibHogSamples;
    out->scxExitKind = gs.scxExitKind; out->scxExitCode = gs.scxExitCode;
    return 0;
}

static int g5ResetStats(int stateFd, int cpuStFd, int nPos) {
    u32 zk = 0;
    VelaGlobalState gs = {0};
    if (bpf_map_update_elem(stateFd, &zk, &gs, BPF_ANY) != 0) return -1;
    size_t stride = (sizeof(VelaCpuStats) + 7u) & ~7u;
    uint8_t *buf = calloc((size_t)nPos, stride);
    if (!buf) return -1;
    int rc = bpf_map_update_elem(cpuStFd, &zk, buf, BPF_ANY);
    free(buf);
    return (rc == 0) ? 0 : -1;
}

int main(void) {
    int rcExit = 1;
    if (geteuid() != 0) {
        fprintf(stderr, "[FAIL] Gate G5 requires root/CAP_BPF+CAP_PERFMON: run with sudo ./build/gateG5Scx\n");
        return 1;
    }

    char gov[32], dpm[32], nmiW[16] = "?", topoStr[128] = "";
    if (checkFixedClocks(gov, sizeof(gov), dpm, sizeof(dpm)) != 0) {
        fprintf(stderr, "[FAIL] Clocks not fixed (gov=%s, dpm=%s)\n", gov, dpm);
        return 1;
    }
    readStrFile("/proc/sys/kernel/nmi_watchdog", nmiW, sizeof(nmiW));

    struct utsname uts;
    uname(&uts);
    libbpf_set_print(libbpfQuiet);

    int nCpus = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (nCpus <= 0 || nCpus > VELA_MAX_CPUS) {
        fprintf(stderr, "[FAIL] Unsupported online CPU count=%d (max=%d)\n", nCpus, VELA_MAX_CPUS);
        return 1;
    }
    int hog0Cpu = 0, hog1Cpu = 2, hotCpu = 1;
    pickTopologyCpus(nCpus, &hog0Cpu, &hog1Cpu, &hotCpu, topoStr, sizeof(topoStr));

    VkCtx ctx = {0};
    VkBufObj srcBuf = {0}, dstBuf = {0};
    VkQueryPool qPool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    struct bpf_object *obj = NULL;
    struct bpf_link *lkRun = NULL, *lkProc = NULL, *lkUring = NULL, *lkSwitch = NULL, *lkScx = NULL;
    struct bpf_link *lkPmu[VELA_MAX_CPUS] = {0};
    struct ring_buffer *rb = NULL;
    int pmuFds[VELA_MAX_CPUS];
    for (int i = 0; i < VELA_MAX_CPUS; i++) pmuFds[i] = -1;

    uint8_t *hogSrc = mmap(NULL, G5_STREAM_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    uint8_t *hogDst = mmap(NULL, G5_STREAM_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    uint32_t *hotBuf = mmap(NULL, G5_HOT_BUF_WORDS * sizeof(uint32_t), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (hogSrc == MAP_FAILED || hogDst == MAP_FAILED || hotBuf == MAP_FAILED) goto cleanup;
    if (mlock(hogSrc, G5_STREAM_BYTES) != 0 || mlock(hogDst, G5_STREAM_BYTES) != 0 ||
        mlock(hotBuf, G5_HOT_BUF_WORDS * sizeof(uint32_t)) != 0) {
        perror("[FAIL] mlock");
        goto cleanup;
    }
    memset(hogSrc, 0xA5, G5_STREAM_BYTES);
    memset(hogDst, 0x00, G5_STREAM_BYTES);
    for (int i = 0; i < G5_HOT_BUF_WORDS; i++) hotBuf[i] = (uint32_t)(i * 2654435761U);

    if (vkCtxInit(&ctx, NULL, 0) != 0) goto cleanup;
    printf("[NOTE] Host: Linux %s | %s | CPUs=%d (%s) | nmi_watchdog=%s | gov=%s | dpm=%s\n",
           uts.release, ctx.devProps.deviceName, nCpus, topoStr, nmiW, gov, dpm);

    const VkMemoryPropertyFlags wcReq   = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags wcAvoid = VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (vkCtxAllocBuf(&ctx, G5_GPU_COPY_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, wcReq, wcAvoid, &srcBuf) != 0 ||
        vkCtxAllocBuf(&ctx, G5_GPU_COPY_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, wcReq, wcAvoid, &dstBuf) != 0) goto cleanup;

    void *p = NULL;
    if (vkMapMemory(ctx.dev, srcBuf.mem, 0, G5_GPU_COPY_BYTES, 0, &p) != VK_SUCCESS) goto cleanup;
    memset(p, 0x5A, G5_GPU_COPY_BYTES);
    vkUnmapMemory(ctx.dev, srcBuf.mem);
    if (vkMapMemory(ctx.dev, dstBuf.mem, 0, G5_GPU_COPY_BYTES, 0, &p) != VK_SUCCESS) goto cleanup;
    memset(p, 0x00, G5_GPU_COPY_BYTES);
    vkUnmapMemory(ctx.dev, dstBuf.mem);

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = ctx.cmdPool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1
    };
    VkQueryPoolCreateInfo qpci = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 };
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkAllocateCommandBuffers(ctx.dev, &cbai, &cmd) != VK_SUCCESS ||
        vkCreateQueryPool(ctx.dev, &qpci, NULL, &qPool) != VK_SUCCESS ||
        vkCreateFence(ctx.dev, &fci, NULL, &fence) != VK_SUCCESS) goto cleanup;

    for (int w = 0; w < 3; w++) {
        double g, l;
        if (runGpuCopyOnce(&ctx, cmd, qPool, fence, srcBuf.buf, dstBuf.buf, &g, &l) != 0) goto cleanup;
    }

    /* 1. Solo no-BPF baseline (20 trials) */
    double soloNoBpfLat[20], soloNoBpfGb[20];
    for (int t = 0; t < 20; t++) {
        if (runGpuCopyOnce(&ctx, cmd, qPool, fence, srcBuf.buf, dstBuf.buf, &soloNoBpfGb[t], &soloNoBpfLat[t]) != 0) goto cleanup;
    }
    StatSummary stSoloNoBpf, stSoloLatNoBpf;
    if (studentCi95(soloNoBpfGb, 20, &stSoloNoBpf, 2.0930) != 0 ||
        studentCi95(soloNoBpfLat, 20, &stSoloLatNoBpf, 2.0930) != 0) goto cleanup;

    /* 2. Open & load scxVela BPF object directly (zero skeleton ABI skew) */
    obj = bpf_object__open_file(VELA_BPF_OBJ_PATH, NULL);
    if (!obj) { fprintf(stderr, "[FAIL] bpf_object__open_file(%s) failed\n", VELA_BPF_OBJ_PATH); goto cleanup; }
    if (bpf_object__load(obj) != 0) { fprintf(stderr, "[FAIL] bpf_object__load failed (BPF verifier)\n"); goto cleanup; }
    printf("[PASS] BPF verifier loaded scxVela (tp_btf/drm_run_job, drm_sched_process_job, io_uring_complete, sched_switch, perf_event + sched_ext_ops)\n");

    struct bpf_map *pmuMap    = bpf_object__find_map_by_name(obj, "pmuArray");
    struct bpf_map *stateMap  = bpf_object__find_map_by_name(obj, "stateMap");
    struct bpf_map *cpuStMap  = bpf_object__find_map_by_name(obj, "cpuStatsMap");
    struct bpf_map *cfgMap    = bpf_object__find_map_by_name(obj, "cfgMap");
    struct bpf_map *favMap    = bpf_object__find_map_by_name(obj, "favoredPidMap");
    struct bpf_map *ringMap   = bpf_object__find_map_by_name(obj, "evtRing");
    struct bpf_map *scxMap    = bpf_object__find_map_by_name(obj, "scxVelaOps");
    struct bpf_program *prRun    = bpf_object__find_program_by_name(obj, "onDrmRunJob");
    struct bpf_program *prProc   = bpf_object__find_program_by_name(obj, "onDrmProcJob");
    struct bpf_program *prUring  = bpf_object__find_program_by_name(obj, "onUringDone");
    struct bpf_program *prSwitch = bpf_object__find_program_by_name(obj, "onSchedSwitch");
    struct bpf_program *prPmu    = bpf_object__find_program_by_name(obj, "onPmuOverflow");
    if (!pmuMap || !stateMap || !cpuStMap || !cfgMap || !favMap || !ringMap || !scxMap ||
        !prRun || !prProc || !prUring || !prSwitch || !prPmu) goto cleanup;

    int pmuMapFd   = bpf_map__fd(pmuMap);
    int stateMapFd = bpf_map__fd(stateMap);
    int cpuStMapFd = bpf_map__fd(cpuStMap);
    int nPosCpus   = libbpf_num_possible_cpus();
    if (nPosCpus <= 0 || nPosCpus > 256) goto cleanup;
    int cfgMapFd   = bpf_map__fd(cfgMap);
    int favMapFd   = bpf_map__fd(favMap);
    int ringFd     = bpf_map__fd(ringMap);

    struct perf_event_attr pe = {
        .type = PERF_TYPE_HARDWARE,
        .size = sizeof(pe),
        .config = PERF_COUNT_HW_CACHE_MISSES,
        .sample_period = G5_PMU_PERIOD,
        .read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING
    };
    for (int cpu = 0; cpu < nCpus; cpu++) {
        pmuFds[cpu] = (int)syscall(SYS_perf_event_open, &pe, -1, cpu, -1, 0);
        if (pmuFds[cpu] < 0) { perror("[FAIL] perf_event_open"); goto cleanup; }
        u32 key = (u32)cpu;
        if (bpf_map_update_elem(pmuMapFd, &key, &pmuFds[cpu], BPF_ANY) != 0) {
            perror("[FAIL] pmuArray update"); goto cleanup;
        }
    }

    /* Phase A: Tracing-only + PMU (SCX disabled) */
    lkRun    = bpf_program__attach(prRun);
    lkProc   = bpf_program__attach(prProc);
    lkUring  = bpf_program__attach(prUring);
    lkSwitch = bpf_program__attach(prSwitch);
    if (!lkRun || !lkProc || !lkUring || !lkSwitch) {
        fprintf(stderr, "[FAIL] Failed to attach tp_btf programs\n");
        goto cleanup;
    }
    for (int cpu = 0; cpu < nCpus; cpu++) {
        lkPmu[cpu] = bpf_program__attach_perf_event(prPmu, pmuFds[cpu]);
        if (!lkPmu[cpu]) { fprintf(stderr, "[FAIL] attach_perf_event cpu%d\n", cpu); goto cleanup; }
        pmuFds[cpu] = -1; /* libbpf link owns & closes perf FD on bpf_link__destroy */
    }

    EvtAudit ea = {0};
    rb = ring_buffer__new(ringFd, onRingEvt, &ea, NULL);
    if (!rb) goto cleanup;

    /* PMU calibration: 64 KiB cacheHot vs STREAM hog */
    atomic_int calRun, calReady;
    atomic_init(&calRun, 1); atomic_init(&calReady, 0);
    WorkerArg calHot = { .cpuId = hog1Cpu, .calSleepMs = 1, .hotBuf = hotBuf, .runFlag = &calRun, .readyCnt = &calReady };
    WorkerArg calHog = { .cpuId = hog0Cpu, .calSleepMs = 1, .src = hogSrc, .dst = hogDst, .len = G5_STREAM_BYTES / 2, .runFlag = &calRun, .readyCnt = &calReady };
    atomic_init(&calHot.tid, 0); atomic_init(&calHog.tid, 0);
    pthread_t thHot, thHog;
    int calCreated = 0;
    if (spawnPinned(&thHot, calHot.cpuId, cacheHotWorker, &calHot) == 0) {
        calCreated++;
        if (spawnPinned(&thHog, calHog.cpuId, hogStreamWorker, &calHog) == 0) {
            calCreated++;
        }
    }
    if (calCreated < 2) {
        atomic_store(&calRun, 0);
        if (calCreated >= 1) pthread_join(thHot, NULL);
        goto cleanup;
    }
    while (atomic_load(&calReady) < 2) sched_yield();

    u32 zeroKey = 0;
    VelaConfig cfg = {
        .gpuTtlNs = 2000000ULL,
        .hogMissPerMsThresh = 0,
        .pmuSamplePeriod = G5_PMU_PERIOD,
        .calibHotTid = (u32)atomic_load(&calHot.tid),
        .calibHogTid = (u32)atomic_load(&calHog.tid),
        .targetTgid = (u32)getpid(),
        .nrCpus = (u32)nCpus,
        .enableThrottle = 0
    };
    int cfgRc = bpf_map_update_elem(cfgMapFd, &zeroKey, &cfg, BPF_ANY);
    if (cfgRc == 0) usleep(250000);
    atomic_store(&calRun, 0);
    pthread_join(thHot, NULL);
    pthread_join(thHog, NULL);
    if (cfgRc != 0) goto cleanup;

    double soloTraceLat[20], soloTraceGb[20];
    uint64_t tClkPre = nowMonoNs();
    for (int t = 0; t < 20; t++) {
        if (runGpuCopyOnce(&ctx, cmd, qPool, fence, srcBuf.buf, dstBuf.buf, &soloTraceGb[t], &soloTraceLat[t]) != 0) goto cleanup;
    }
    uint64_t tClkPost = nowMonoNs();
    if (runUringProbe() != 0) goto cleanup;
    if (ring_buffer__consume(rb) < 0) goto cleanup;

    VelaStats stA = {0};
    if (g5ReadStats(stateMapFd, cpuStMapFd, nPosCpus, &stA) != 0) goto cleanup;
    StatSummary stSoloTrace, stSoloLatTrace;
    if (studentCi95(soloTraceGb, 20, &stSoloTrace, 2.0930) != 0 ||
        studentCi95(soloTraceLat, 20, &stSoloLatTrace, 2.0930) != 0) goto cleanup;

    int clkOk = (stA.tsRunNs >= tClkPre - 50000ULL && stA.tsDoneNs <= tClkPost + 50000ULL && stA.tsDoneNs >= stA.tsRunNs);
    double overheadUs = (stSoloLatTrace.median - stSoloLatNoBpf.median) * 1000.0;
    int traceOk = (stA.drmRunCnt == 20 && stA.drmProcCnt == 20 && stA.uringDoneCnt >= 16 &&
                   ea.drmRunEvts == 20 && ea.drmProcEvts == 20 && ea.uringEvts >= 16 &&
                   stA.ringbufDropCnt == 0 && stA.pmuSampleCnt > 0 && stA.pmuMuxDropCnt == 0 &&
                   stA.calibHotSamples > 0 && stA.calibHogSamples > 0 &&
                   clkOk && overheadUs < 200.0 && stA.calibHogEwma > stA.calibHotEwma * 4);

    printf("[%s] Phase A Tracing-only: drmRun=%llu/%llu drmProc=%llu/%llu uring=%llu ringDrops=%llu pmu=%llu muxDrops=%llu\n",
           traceOk ? "PASS" : "FAIL",
           (unsigned long long)stA.drmRunCnt, (unsigned long long)ea.drmRunEvts,
           (unsigned long long)stA.drmProcCnt, (unsigned long long)ea.drmProcEvts,
           (unsigned long long)stA.uringDoneCnt, (unsigned long long)stA.ringbufDropCnt,
           (unsigned long long)stA.pmuSampleCnt, (unsigned long long)stA.pmuMuxDropCnt);
    printf("[NOTE] PMU cache-miss calibration: cacheHot=%llu/ms (%u samples) vs STREAM hog=%llu/ms (%u samples)\n",
           (unsigned long long)stA.calibHotEwma, stA.calibHotSamples,
           (unsigned long long)stA.calibHogEwma, stA.calibHogSamples);
    printf("[NOTE] Submit overhead w/ tp_btf+perf: %+.1f us (%.2f -> %.2f ms) | clock_aligned=%s\n",
           overheadUs, stSoloLatNoBpf.median, stSoloLatTrace.median, clkOk ? "YES" : "NO");
    if (!traceOk) goto cleanup;

    /* Non-sched_ext control: verify SCX disabled, then run SCHED_IDLE on the 2 STREAM hogs. */
    char preScxState[32] = "";
    readStrFile("/sys/kernel/sched_ext/state", preScxState, sizeof(preScxState));
    if (strcmp(preScxState, "disabled") != 0) {
        fprintf(stderr, "[FAIL] sched_ext already active before control (%s)\n", preScxState);
        goto cleanup;
    }
    double ctrlGpu[G5_BLOCK_TRIALS], ctrlLat[G5_BLOCK_TRIALS], ctrlHotMops = 0.0, ctrlHogGb = 0.0;
    if (runConcurrentBlock(&ctx, cmd, qPool, fence, srcBuf.buf, dstBuf.buf, hogSrc, hogDst, hotBuf,
                           hog0Cpu, hog1Cpu, hotCpu, 1, -1, false,
                           ctrlGpu, ctrlLat, G5_BLOCK_TRIALS, &ctrlHotMops, &ctrlHogGb) != 0) goto cleanup;
    StatSummary stCtrlGpu;
    if (studentCi95(ctrlGpu, G5_BLOCK_TRIALS, &stCtrlGpu, 2.1448) != 0) goto cleanup;

    /* Phase B: Reset statsMap, set threshold, run ABBA (EEVDF -> scxVela -> scxVela -> EEVDF) w/ identical tracing */
    u64 thresh = (stA.calibHotEwma * 2ULL + stA.calibHogEwma) / 3ULL;
    if (thresh <= stA.calibHotEwma * 2ULL) thresh = stA.calibHotEwma * 4ULL + 100ULL;
    cfg.hogMissPerMsThresh = thresh;
    cfg.calibHotTid = 0;
    cfg.calibHogTid = 0;
    cfg.enableThrottle = 1;
    if (bpf_map_update_elem(cfgMapFd, &zeroKey, &cfg, BPF_ANY) != 0) goto cleanup;

    if (g5ResetStats(stateMapFd, cpuStMapFd, nPosCpus) != 0) goto cleanup;
    if (ring_buffer__consume(rb) < 0) goto cleanup;

    double eevdfGpu[G5_TOTAL_TRIALS], eevdfLat[G5_TOTAL_TRIALS];
    double scxGpu[G5_TOTAL_TRIALS], scxLat[G5_TOTAL_TRIALS];
    double eevdfHotBlk[2], eevdfHogBlk[2], scxHotBlk[2], scxHogBlk[2];
    char scxState[32] = "", scxOps[64] = "", scxExitState[32] = "";

    /* Block 0: EEVDF (A1) */
    if (runConcurrentBlock(&ctx, cmd, qPool, fence, srcBuf.buf, dstBuf.buf, hogSrc, hogDst, hotBuf,
                           hog0Cpu, hog1Cpu, hotCpu, 0, -1, false,
                           &eevdfGpu[0], &eevdfLat[0], G5_BLOCK_TRIALS, &eevdfHotBlk[0], &eevdfHogBlk[0]) != 0) goto cleanup;

    /* Block 1 & 2: scxVela (B1, B2) */
    lkScx = bpf_map__attach_struct_ops(scxMap);
    if (!lkScx) { fprintf(stderr, "[FAIL] Failed to attach sched_ext scxVelaOps\n"); goto cleanup; }
    readStrFile("/sys/kernel/sched_ext/state", scxState, sizeof(scxState));
    readStrFile("/sys/kernel/sched_ext/root/ops", scxOps, sizeof(scxOps));
    printf("[PASS] sched_ext active: state=%s ops=%s (hogThresh=%llu misses/ms)\n",
           scxState, scxOps, (unsigned long long)thresh);

    /* Reset statsMap right before scxVela blocks so stB reflects pure scxVela metrics */
    if (g5ResetStats(stateMapFd, cpuStMapFd, nPosCpus) != 0) goto cleanup;
    if (runConcurrentBlock(&ctx, cmd, qPool, fence, srcBuf.buf, dstBuf.buf, hogSrc, hogDst, hotBuf,
                           hog0Cpu, hog1Cpu, hotCpu, 0, favMapFd, true,
                           &scxGpu[0], &scxLat[0], G5_BLOCK_TRIALS, &scxHotBlk[0], &scxHogBlk[0]) != 0) goto cleanup;
    if (runConcurrentBlock(&ctx, cmd, qPool, fence, srcBuf.buf, dstBuf.buf, hogSrc, hogDst, hotBuf,
                           hog0Cpu, hog1Cpu, hotCpu, 0, favMapFd, true,
                           &scxGpu[G5_BLOCK_TRIALS], &scxLat[G5_BLOCK_TRIALS], G5_BLOCK_TRIALS, &scxHotBlk[1], &scxHogBlk[1]) != 0) goto cleanup;

    readStrFile("/sys/kernel/sched_ext/state", scxState, sizeof(scxState));
    bpf_link__destroy(lkScx); lkScx = NULL;
    readStrFile("/sys/kernel/sched_ext/state", scxExitState, sizeof(scxExitState));

    if (ring_buffer__consume(rb) < 0) goto cleanup;
    VelaStats stB = {0};
    if (g5ReadStats(stateMapFd, cpuStMapFd, nPosCpus, &stB) != 0) goto cleanup;

    /* Block 3: EEVDF (A2) */
    if (runConcurrentBlock(&ctx, cmd, qPool, fence, srcBuf.buf, dstBuf.buf, hogSrc, hogDst, hotBuf,
                           hog0Cpu, hog1Cpu, hotCpu, 0, -1, false,
                           &eevdfGpu[G5_BLOCK_TRIALS], &eevdfLat[G5_BLOCK_TRIALS], G5_BLOCK_TRIALS, &eevdfHotBlk[1], &eevdfHogBlk[1]) != 0) goto cleanup;

    StatSummary stEevdfGpu, stEevdfLat, stScxGpu, stScxLat;
    if (studentCi95(eevdfGpu, G5_TOTAL_TRIALS, &stEevdfGpu, 2.0452) != 0 ||
        studentCi95(eevdfLat, G5_TOTAL_TRIALS, &stEevdfLat, 2.0452) != 0 ||
        studentCi95(scxGpu,   G5_TOTAL_TRIALS, &stScxGpu,   2.0452) != 0 ||
        studentCi95(scxLat,   G5_TOTAL_TRIALS, &stScxLat,   2.0452) != 0) goto cleanup;

    double eevdfHotMops = 0.5 * (eevdfHotBlk[0] + eevdfHotBlk[1]);
    double eevdfHogGb   = 0.5 * (eevdfHogBlk[0]  + eevdfHogBlk[1]);
    double scxHotMops   = 0.5 * (scxHotBlk[0]   + scxHotBlk[1]);
    double scxHogGb     = 0.5 * (scxHogBlk[0]    + scxHogBlk[1]);

    double gpuGainPct = (stScxGpu.mean / stEevdfGpu.mean - 1.0) * 100.0;
    double hotKeepPct = (scxHotMops / eevdfHotMops) * 100.0;

    int scxOk = (strcmp(scxOps, "scxVela") == 0 && strcmp(scxState, "enabled") == 0 &&
                 strcmp(scxExitState, "disabled") == 0 &&
                 stB.scxExitKind == G5_SCX_EXIT_UNREG && stB.scxExitCode == 0 &&
                 stB.ringbufDropCnt == 0 && stB.pmuMuxDropCnt == 0 && stB.timerFailCnt == 0 &&
                 stB.hogThrottleCnt > 0 && stB.fastEnqCnt > 0 &&
                 stScxGpu.ciLo > stEevdfGpu.ciHi &&
                 stScxGpu.mean >= stEevdfGpu.mean * 1.25 &&
                 scxHotMops >= eevdfHotMops * 0.90 &&
                 scxHogGb >= eevdfHogGb * 0.20);

    printf("\n=== Gate G5 Results (ABBA N=%d/sched, 2T STREAM + 64 KiB Cache-Hot) ===\n", G5_TOTAL_TRIALS);
    printf("SCHED_IDLE ctrl : GPU=%.2f GB/s (mean=%.2f, CI [%.2f, %.2f]) | hot=%.1f Mops/s | hog=%.2f GB/s\n",
           stCtrlGpu.median, stCtrlGpu.mean, stCtrlGpu.ciLo, stCtrlGpu.ciHi, ctrlHotMops, ctrlHogGb);
    printf("EEVDF (A1+A2)   : GPU=%.2f GB/s med / %.2f mean (CI [%.2f, %.2f], %.2f ms) | hot=%.1f Mops/s | hog=%.2f GB/s\n",
           stEevdfGpu.median, stEevdfGpu.mean, stEevdfGpu.ciLo, stEevdfGpu.ciHi, stEevdfLat.mean, eevdfHotMops, eevdfHogGb);
    printf("scxVela (B1+B2) : GPU=%.2f GB/s med / %.2f mean (CI [%.2f, %.2f], %.2f ms) | hot=%.1f Mops/s | hog=%.2f GB/s\n",
           stScxGpu.median, stScxGpu.mean, stScxGpu.ciLo, stScxGpu.ciHi, stScxLat.mean, scxHotMops, scxHogGb);
    printf("Delta           : GPU %+.1f%% (mean) | hot retained %.1f%% | throttles=%llu | fastEnq=%llu | normEnq=%llu | antiStv=%llu | tickHog=%llu | dispPark=%llu | timer=%llu | exitKind=%u\n",
           gpuGainPct, hotKeepPct, (unsigned long long)stB.hogThrottleCnt,
           (unsigned long long)stB.fastEnqCnt, (unsigned long long)stB.normEnqCnt, (unsigned long long)stB.antiStarveCnt, (unsigned long long)stB.tickHogCnt,
           (unsigned long long)stB.dispParkCnt, (unsigned long long)stB.timerFireCnt, stB.scxExitKind);
    printf("\n[%s] Gate G5: %s\n", scxOk ? "PASS" : "FAIL",
           scxOk ? "tp_btf + PMU task storage + full sched_ext scxVela verified (clean SCX_EXIT_UNREG)"
                 : "Gate G5 failed");

    FILE *jf = fopen("results/gateG5Scx.json", "w");
    if (!jf) { perror("[FAIL] fopen results/gateG5Scx.json"); goto cleanup; }
    int wr = fprintf(jf,
        "{\n"
        "  \"gate\": \"G5\",\n"
        "  \"kernel\": \"%s\",\n"
        "  \"topology\": \"%s\",\n"
        "  \"nmiWatchdog\": \"%s\",\n"
        "  \"design\": \"ABBA_2x15\",\n"
        "  \"trialsPerSched\": %d,\n"
        "  \"drmRunCntPhaseA\": %llu,\n"
        "  \"drmProcCntPhaseA\": %llu,\n"
        "  \"uringDoneCntPhaseA\": %llu,\n"
        "  \"pmuSampleCntPhaseA\": %llu,\n"
        "  \"drmRunCntPhaseB\": %llu,\n"
        "  \"drmProcCntPhaseB\": %llu,\n"
        "  \"ringbufDropCnt\": %llu,\n"
        "  \"pmuSampleCntPhaseB\": %llu,\n"
        "  \"pmuOvfSampleCntPhaseB\": %llu,\n"
        "  \"pmuMuxDropCnt\": %llu,\n"
        "  \"calibHotMissPerMs\": %llu,\n"
        "  \"calibHogMissPerMs\": %llu,\n"
        "  \"calibHotSamples\": %u,\n"
        "  \"calibHogSamples\": %u,\n"
        "  \"hogThreshMissPerMs\": %llu,\n"
        "  \"submitOverheadUs\": %.2f,\n"
        "  \"clockAligned\": %s,\n"
        "  \"soloNoBpfGbS\": %.3f,\n"
        "  \"schedIdleCtrlGpuMeanGbS\": %.3f, \"schedIdleCtrlHogGbS\": %.3f,\n"
        "  \"eevdfConcGpuMedGbS\": %.3f, \"eevdfConcGpuMeanGbS\": %.3f, \"eevdfCiLo\": %.3f, \"eevdfCiHi\": %.3f, \"eevdfLatMeanMs\": %.3f, \"eevdfHotMops\": %.2f, \"eevdfHogGbS\": %.3f,\n"
        "  \"scxConcGpuMedGbS\": %.3f, \"scxConcGpuMeanGbS\": %.3f, \"scxCiLo\": %.3f, \"scxCiHi\": %.3f, \"scxLatMeanMs\": %.3f, \"scxHotMops\": %.2f, \"scxHogGbS\": %.3f,\n"
        "  \"gpuGainPct\": %.2f,\n"
        "  \"hotRetainPct\": %.2f,\n"
        "  \"hogThrottleCnt\": %llu,\n"
        "  \"fastEnqCnt\": %llu,\n"
        "  \"tickHogCnt\": %llu,\n"
        "  \"dispParkCnt\": %llu,\n"
        "  \"dispMoveCnt\": %llu,\n"
        "  \"timerFireCnt\": %llu,\n"
        "  \"timerFailCnt\": %llu,\n"
        "  \"scxExitKind\": %u,\n"
        "  \"scxExitCode\": %lld,\n"
        "  \"scxExitState\": \"%s\",\n"
        "  \"verdict\": \"%s\"\n"
        "}\n",
        uts.release, topoStr, nmiW, G5_TOTAL_TRIALS,
        (unsigned long long)stA.drmRunCnt, (unsigned long long)stA.drmProcCnt,
        (unsigned long long)stA.uringDoneCnt, (unsigned long long)stA.pmuSampleCnt,
        (unsigned long long)stB.drmRunCnt, (unsigned long long)stB.drmProcCnt,
        (unsigned long long)stB.ringbufDropCnt, (unsigned long long)stB.pmuSampleCnt,
        (unsigned long long)stB.pmuOvfSampleCnt, (unsigned long long)stB.pmuMuxDropCnt,
        (unsigned long long)stA.calibHotEwma, (unsigned long long)stA.calibHogEwma,
        stA.calibHotSamples, stA.calibHogSamples,
        (unsigned long long)thresh, overheadUs, clkOk ? "true" : "false",
        stSoloNoBpf.median,
        stCtrlGpu.mean, ctrlHogGb,
        stEevdfGpu.median, stEevdfGpu.mean, stEevdfGpu.ciLo, stEevdfGpu.ciHi, stEevdfLat.mean, eevdfHotMops, eevdfHogGb,
        stScxGpu.median, stScxGpu.mean, stScxGpu.ciLo, stScxGpu.ciHi, stScxLat.mean, scxHotMops, scxHogGb,
        gpuGainPct, hotKeepPct,
        (unsigned long long)stB.hogThrottleCnt, (unsigned long long)stB.fastEnqCnt,
        (unsigned long long)stB.tickHogCnt, (unsigned long long)stB.dispParkCnt,
        (unsigned long long)stB.dispMoveCnt, (unsigned long long)stB.timerFireCnt,
        (unsigned long long)stB.timerFailCnt, stB.scxExitKind, (long long)stB.scxExitCode,
        scxExitState, scxOk ? "PASS" : "FAIL");
    int fc = fclose(jf);
    if (wr < 0 || fc != 0) { fprintf(stderr, "[FAIL] writing results/gateG5Scx.json\n"); goto cleanup; }
    rcExit = scxOk ? 0 : 1;

cleanup:
    if (lkScx)    bpf_link__destroy(lkScx);
    if (rb)       ring_buffer__free(rb);
    for (int i = 0; i < VELA_MAX_CPUS; i++) if (lkPmu[i]) bpf_link__destroy(lkPmu[i]);
    if (lkSwitch) bpf_link__destroy(lkSwitch);
    if (lkUring)  bpf_link__destroy(lkUring);
    if (lkProc)   bpf_link__destroy(lkProc);
    if (lkRun)    bpf_link__destroy(lkRun);
    for (int i = 0; i < VELA_MAX_CPUS; i++) if (pmuFds[i] >= 0) close(pmuFds[i]);
    if (obj)      bpf_object__close(obj);
    if (ctx.dev)  vkDeviceWaitIdle(ctx.dev);
    if (fence)    vkDestroyFence(ctx.dev, fence, NULL);
    if (qPool)    vkDestroyQueryPool(ctx.dev, qPool, NULL);
    vkCtxFreeBuf(&ctx, &dstBuf);
    vkCtxFreeBuf(&ctx, &srcBuf);
    vkCtxDestroy(&ctx);
    if (hogSrc && hogSrc != MAP_FAILED) { munlock(hogSrc, G5_STREAM_BYTES); munmap(hogSrc, G5_STREAM_BYTES); }
    if (hogDst && hogDst != MAP_FAILED) { munlock(hogDst, G5_STREAM_BYTES); munmap(hogDst, G5_STREAM_BYTES); }
    if (hotBuf && hotBuf != MAP_FAILED) { munlock(hotBuf, G5_HOT_BUF_WORDS * sizeof(uint32_t)); munmap(hotBuf, G5_HOT_BUF_WORDS * sizeof(uint32_t)); }
    return rcExit;
}
