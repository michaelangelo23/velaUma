#define _GNU_SOURCE
#include "gateStats.h"
#include "velaBpfShared.h"
#include "velaTypes.h"
#include "vkCtx.h"
#include "scxVela.skel.h"
#include <bpf/bpf.h>
#include <bpf/libbpf.h>
#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
#include <linux/perf_event.h>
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
    G5_GPU_COPY_BYTES = 64 * 1024 * 1024, /* 64 MiB copy = 128 MiB DDR4 traffic */
    G5_STREAM_BYTES   = 64 * 1024 * 1024,
    G5_TRIALS         = 20,
    G5_URING_BYTES    = 4 * 1024 * 1024,
    G5_URING_CHUNK    = 256 * 1024
};

static const char *G5_PROBE_FILE = "build/g5UringProbe.bin";

static int libbpfQuiet(enum libbpf_print_level lvl, const char *fmt, va_list args) {
    if (lvl == LIBBPF_WARN || lvl == LIBBPF_INFO) return 0;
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

typedef struct {
    int            cpuId;
    int            calSleepMs;
    uint8_t       *src;
    uint8_t       *dst;
    size_t         len;
    atomic_int    *runFlag;
    atomic_int    *readyCnt;
    atomic_int     tid;
    atomic_uint_fast64_t opsDone;
} WorkerArg;

static int spawnPinned(pthread_t *th, int cpuId, void *(*fn)(void *), void *arg) {
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpuId, &set);
    pthread_attr_setaffinity_np(&attr, sizeof(set), &set);
    int rc = pthread_create(th, &attr, fn, arg);
    pthread_attr_destroy(&attr);
    return rc;
}

static pid_t getTid(void) {
    return (pid_t)syscall(SYS_gettid);
}

static void *hogStreamWorker(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(wa->cpuId, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    atomic_store_explicit(&wa->tid, (int)getTid(), memory_order_release);

    memcpy(wa->dst, wa->src, wa->len);
    atomic_fetch_add_explicit(wa->readyCnt, 1, memory_order_release);

    while (atomic_load_explicit(wa->runFlag, memory_order_acquire)) {
        memcpy(wa->dst, wa->src, wa->len);
        atomic_fetch_add_explicit(&wa->opsDone, 2ULL * (uint64_t)wa->len, memory_order_relaxed);
    }
    return NULL;
}

static void *cacheHotWorker(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(wa->cpuId, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    atomic_store_explicit(&wa->tid, (int)getTid(), memory_order_release);
    atomic_fetch_add_explicit(wa->readyCnt, 1, memory_order_release);

    uint64_t x = 0x123456789ABCDEF0ULL;
    int iter = 0;
    while (atomic_load_explicit(wa->runFlag, memory_order_acquire)) {
        for (int i = 0; i < 4096; i++) {
            x = x * 6364136223846793005ULL + 1442695040888963407ULL;
            x ^= x >> 33;
        }
        atomic_fetch_add_explicit(&wa->opsDone, 4096ULL, memory_order_relaxed);
        if (wa->calSleepMs > 0 && (++iter & 255) == 0) usleep((useconds_t)wa->calSleepMs * 1000U);
    }
    if (x == 0) atomic_fetch_add_explicit(&wa->opsDone, 1ULL, memory_order_relaxed);
    return NULL;
}

typedef struct {
    u64 drmRunEvts;
    u64 drmProcEvts;
    u64 uringEvts;
    u64 maxSkewNs;
} EvtAudit;

static int onRingEvt(void *ctx, void *data, size_t len) {
    EvtAudit *ea = (EvtAudit *)ctx;
    if (len < sizeof(VelaEvent)) return 0;
    const VelaEvent *e = (const VelaEvent *)data;
    if (e->type == VELA_EVT_DRM_RUN)    ea->drmRunEvts++;
    if (e->type == VELA_EVT_DRM_PROC)   ea->drmProcEvts++;
    if (e->type == VELA_EVT_URING_DONE) ea->uringEvts++;

    u64 hostNow = nowMonoNs();
    u64 skew = (hostNow >= e->tsNs) ? (hostNow - e->tsNs) : (e->tsNs - hostNow);
    if (skew > ea->maxSkewNs && e->type == VELA_EVT_DRM_PROC) {
        /* Skew checked more tightly inline during active submit; track sanity upper bound here. */
        ea->maxSkewNs = skew;
    }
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
        off_t off = (off_t)i * G5_URING_CHUNK;
        io_uring_prep_read_fixed(sqe, fd, (uint8_t *)raw + off, G5_URING_CHUNK, off, 0);
    }
    io_uring_submit(&ring);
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

static int runConcurrentBench(const VkCtx *ctx, VkCommandBuffer cmd, VkQueryPool qPool, VkFence fence,
                              VkBuffer src, VkBuffer dst,
                              uint8_t *hSrc, uint8_t *hDst,
                              int favoredMapFd, bool enrollSelf,
                              double *outGpuMedGbS, double *outGpuCiLo, double *outGpuCiHi,
                              double *outLatMedMs, double *outHotMops, double *outHogGbS) {
    atomic_int runFlag, readyCnt;
    atomic_init(&runFlag, 1);
    atomic_init(&readyCnt, 0);

    /* 2T STREAM hog on cpu0 & cpu2 (distinct physical cores) + 1 cache-hot worker on cpu1. */
    WorkerArg args[3] = {
        { .cpuId = 0, .src = hSrc, .dst = hDst, .len = G5_STREAM_BYTES / 2, .runFlag = &runFlag, .readyCnt = &readyCnt },
        { .cpuId = 2, .src = hSrc + G5_STREAM_BYTES / 2, .dst = hDst + G5_STREAM_BYTES / 2, .len = G5_STREAM_BYTES / 2, .runFlag = &runFlag, .readyCnt = &readyCnt },
        { .cpuId = 1, .runFlag = &runFlag, .readyCnt = &readyCnt }
    };
    for (int i = 0; i < 3; i++) { atomic_init(&args[i].tid, 0); atomic_init(&args[i].opsDone, 0); }

    pthread_t tids[3];
    if (spawnPinned(&tids[0], args[0].cpuId, hogStreamWorker, &args[0]) != 0 ||
        spawnPinned(&tids[1], args[1].cpuId, hogStreamWorker, &args[1]) != 0 ||
        spawnPinned(&tids[2], args[2].cpuId, cacheHotWorker,  &args[2]) != 0) {
        return -1;
    }
    while (atomic_load_explicit(&readyCnt, memory_order_acquire) < 3) sched_yield();

    if (enrollSelf && favoredMapFd >= 0) {
        u32 mainTid = (u32)getTid();
        u32 hotTid  = (u32)atomic_load_explicit(&args[2].tid, memory_order_acquire);
        u8 one = 1;
        bpf_map_update_elem(favoredMapFd, &mainTid, &one, BPF_ANY);
        bpf_map_update_elem(favoredMapFd, &hotTid,  &one, BPF_ANY);
    }

    /* Reset counters & let PMU classify hog vs hot for 60 ms before timed GPU trials. */
    usleep(60000);
    for (int i = 0; i < 3; i++) atomic_store_explicit(&args[i].opsDone, 0, memory_order_relaxed);
    uint64_t tStart = nowMonoNs();

    double gpuArr[G5_TRIALS], latArr[G5_TRIALS];
    for (int t = 0; t < G5_TRIALS; t++) {
        if (runGpuCopyOnce(ctx, cmd, qPool, fence, src, dst, &gpuArr[t], &latArr[t]) != 0) {
            atomic_store_explicit(&runFlag, 0, memory_order_release);
            for (int i = 0; i < 3; i++) pthread_join(tids[i], NULL);
            return -1;
        }
    }
    uint64_t tEnd = nowMonoNs();
    atomic_store_explicit(&runFlag, 0, memory_order_release);
    for (int i = 0; i < 3; i++) pthread_join(tids[i], NULL);

    double sec = (double)(tEnd - tStart) * 1e-9;
    uint64_t hogBytes = atomic_load_explicit(&args[0].opsDone, memory_order_relaxed) +
                        atomic_load_explicit(&args[1].opsDone, memory_order_relaxed);
    uint64_t hotOps   = atomic_load_explicit(&args[2].opsDone, memory_order_relaxed);

    StatSummary stG, stL;
    calcStats(gpuArr, G5_TRIALS, &stG);
    calcStats(latArr, G5_TRIALS, &stL);
    *outGpuMedGbS = stG.median;
    *outGpuCiLo   = stG.ciLo;
    *outGpuCiHi   = stG.ciHi;
    *outLatMedMs  = stL.median;
    *outHotMops   = (double)hotOps / 1e6 / sec;
    *outHogGbS    = (double)hogBytes / 1e9 / sec;
    return 0;
}

int main(void) {
    int rcExit = 1;
    if (geteuid() != 0) {
        fprintf(stderr, "[FAIL] Gate G5 requires root/CAP_BPF+CAP_PERFMON: run with sudo ./build/gateG5Scx\n");
        return 1;
    }

    char gov[32], dpm[32], nmiW[16] = "?";
    if (checkFixedClocks(gov, sizeof(gov), dpm, sizeof(dpm)) != 0) {
        fprintf(stderr, "[FAIL] Clocks not fixed (gov=%s, dpm=%s)\n", gov, dpm);
        return 1;
    }
    readStrFile("/proc/sys/kernel/nmi_watchdog", nmiW, sizeof(nmiW));

    struct utsname uts;
    uname(&uts);
    libbpf_set_print(libbpfQuiet);

    VkCtx ctx = {0};
    VkBufObj srcBuf = {0}, dstBuf = {0};
    VkQueryPool qPool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    struct scxVela_bpf *skel = NULL;
    struct bpf_link *lkRun = NULL, *lkProc = NULL, *lkUring = NULL, *lkSwitch = NULL, *lkScx = NULL;
    struct bpf_link *lkPmu[VELA_MAX_CPUS] = {0};
    struct ring_buffer *rb = NULL;
    int pmuFds[VELA_MAX_CPUS];
    for (int i = 0; i < VELA_MAX_CPUS; i++) pmuFds[i] = -1;
    int nCpus = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (nCpus <= 0 || nCpus > VELA_MAX_CPUS) nCpus = 4;

    uint8_t *hogSrc = mmap(NULL, G5_STREAM_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    uint8_t *hogDst = mmap(NULL, G5_STREAM_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (hogSrc == MAP_FAILED || hogDst == MAP_FAILED) goto cleanup;
    mlock(hogSrc, G5_STREAM_BYTES);
    mlock(hogDst, G5_STREAM_BYTES);
    memset(hogSrc, 0xA5, G5_STREAM_BYTES);
    memset(hogDst, 0x00, G5_STREAM_BYTES);

    if (vkCtxInit(&ctx, NULL, 0) != 0) goto cleanup;
    printf("[NOTE] Host: Linux %s | %s | CPUs=%d | nmi_watchdog=%s | gov=%s | dpm=%s\n",
           uts.release, ctx.devProps.deviceName, nCpus, nmiW, gov, dpm);

    const VkMemoryPropertyFlags wcReq   = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags wcAvoid = VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (vkCtxAllocBuf(&ctx, G5_GPU_COPY_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, wcReq, wcAvoid, &srcBuf) != 0 ||
        vkCtxAllocBuf(&ctx, G5_GPU_COPY_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, wcReq, wcAvoid, &dstBuf) != 0) goto cleanup;

    void *p = NULL;
    if (vkMapMemory(ctx.dev, srcBuf.mem, 0, G5_GPU_COPY_BYTES, 0, &p) == VK_SUCCESS) { memset(p, 0x5A, G5_GPU_COPY_BYTES); vkUnmapMemory(ctx.dev, srcBuf.mem); }
    if (vkMapMemory(ctx.dev, dstBuf.mem, 0, G5_GPU_COPY_BYTES, 0, &p) == VK_SUCCESS) { memset(p, 0x00, G5_GPU_COPY_BYTES); vkUnmapMemory(ctx.dev, dstBuf.mem); }

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = ctx.cmdPool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1
    };
    VkQueryPoolCreateInfo qpci = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 };
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkAllocateCommandBuffers(ctx.dev, &cbai, &cmd) != VK_SUCCESS ||
        vkCreateQueryPool(ctx.dev, &qpci, NULL, &qPool) != VK_SUCCESS ||
        vkCreateFence(ctx.dev, &fci, NULL, &fence) != VK_SUCCESS) goto cleanup;

    /* Warmup GPU copy */
    for (int w = 0; w < 3; w++) {
        double g, l;
        if (runGpuCopyOnce(&ctx, cmd, qPool, fence, srcBuf.buf, dstBuf.buf, &g, &l) != 0) goto cleanup;
    }

    /* 1. Solo no-BPF GPU submit baseline + EEVDF concurrent baseline */
    double soloNoBpfLat[G5_TRIALS], soloNoBpfGb[G5_TRIALS];
    for (int t = 0; t < G5_TRIALS; t++) {
        if (runGpuCopyOnce(&ctx, cmd, qPool, fence, srcBuf.buf, dstBuf.buf, &soloNoBpfGb[t], &soloNoBpfLat[t]) != 0) goto cleanup;
    }
    StatSummary stSoloNoBpf, stSoloLatNoBpf;
    calcStats(soloNoBpfGb, G5_TRIALS, &stSoloNoBpf);
    calcStats(soloNoBpfLat, G5_TRIALS, &stSoloLatNoBpf);

    double eevdfGpuGb, eevdfCiLo, eevdfCiHi, eevdfLatMs, eevdfHotMops, eevdfHogGb;
    if (runConcurrentBench(&ctx, cmd, qPool, fence, srcBuf.buf, dstBuf.buf, hogSrc, hogDst,
                           -1, false, &eevdfGpuGb, &eevdfCiLo, &eevdfCiHi,
                           &eevdfLatMs, &eevdfHotMops, &eevdfHogGb) != 0) goto cleanup;

    printf("[NOTE] EEVDF baseline: solo=%.2f GB/s (%.2f ms) | conc=%.2f GB/s (%.2f ms) | hot=%.1f Mops/s | hog=%.2f GB/s\n",
           stSoloNoBpf.median, stSoloLatNoBpf.median, eevdfGpuGb, eevdfLatMs, eevdfHotMops, eevdfHogGb);

    /* 2. Open & load scxVela BPF skeleton (verifies all tp_btf + struct_ops programs in kernel 6.14). */
    skel = scxVela_bpf__open();
    if (!skel) { fprintf(stderr, "[FAIL] scxVela_bpf__open failed\n"); goto cleanup; }
    if (scxVela_bpf__load(skel) != 0) { fprintf(stderr, "[FAIL] scxVela_bpf__load failed (BPF verifier)\n"); goto cleanup; }
    printf("[PASS] BPF verifier loaded scxVela (tp_btf/drm_run_job, drm_sched_process_job, io_uring_complete, sched_switch + sched_ext_ops)\n");

    int pmuMapFd   = bpf_map__fd(skel->maps.pmuArray);
    int statsMapFd = bpf_map__fd(skel->maps.statsMap);
    int cfgMapFd   = bpf_map__fd(skel->maps.cfgMap);
    int favMapFd   = bpf_map__fd(skel->maps.favoredPidMap);
    int ringFd     = bpf_map__fd(skel->maps.evtRing);

    struct perf_event_attr pe = {
        .type = PERF_TYPE_HARDWARE,
        .size = sizeof(pe),
        .config = PERF_COUNT_HW_CACHE_MISSES,
        .sample_period = 20000,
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

    /* Phase A: Attach ONLY tp_btf tracing + PMU (SCX NOT enabled yet). */
    lkRun    = bpf_program__attach(skel->progs.onDrmRunJob);
    lkProc   = bpf_program__attach(skel->progs.onDrmProcJob);
    lkUring  = bpf_program__attach(skel->progs.onUringDone);
    lkSwitch = bpf_program__attach(skel->progs.onSchedSwitch);
    if (!lkRun || !lkProc || !lkUring || !lkSwitch) {
        fprintf(stderr, "[FAIL] Failed to attach one or more tp_btf programs\n");
        goto cleanup;
    }

    EvtAudit ea = {0};
    rb = ring_buffer__new(ringFd, onRingEvt, &ea, NULL);
    if (!rb) goto cleanup;

    /* Run PMU calibration: 1 cache-hot worker + 1 STREAM hog worker for 200 ms. */
    atomic_int calRun, calReady;
    atomic_init(&calRun, 1); atomic_init(&calReady, 0);
    WorkerArg calHot = { .cpuId = 2, .calSleepMs = 1, .runFlag = &calRun, .readyCnt = &calReady };
    WorkerArg calHog = { .cpuId = 0, .src = hogSrc, .dst = hogDst, .len = G5_STREAM_BYTES / 2, .runFlag = &calRun, .readyCnt = &calReady };
    atomic_init(&calHot.tid, 0); atomic_init(&calHog.tid, 0);
    pthread_t thHot, thHog;
    spawnPinned(&thHot, calHot.cpuId, cacheHotWorker,  &calHot);
    spawnPinned(&thHog, calHog.cpuId, hogStreamWorker, &calHog);
    while (atomic_load(&calReady) < 2) sched_yield();

    u32 zeroKey = 0;
    VelaConfig cfg = {
        .gpuTtlNs = 2000000ULL,
        .hogMissPerMsThresh = 0,
        .calibHotTid = (u32)atomic_load(&calHot.tid),
        .calibHogTid = (u32)atomic_load(&calHog.tid),
        .enableThrottle = 0
    };
    bpf_map_update_elem(cfgMapFd, &zeroKey, &cfg, BPF_ANY);
    usleep(250000);
    atomic_store(&calRun, 0);
    pthread_join(thHot, NULL);
    pthread_join(thHog, NULL);

    /* Run tracing-only GPU submit overhead + clock alignment + io_uring probe. */
    double soloTraceLat[G5_TRIALS], soloTraceGb[G5_TRIALS];
    uint64_t tClkPre = nowMonoNs();
    for (int t = 0; t < G5_TRIALS; t++) {
        if (runGpuCopyOnce(&ctx, cmd, qPool, fence, srcBuf.buf, dstBuf.buf, &soloTraceGb[t], &soloTraceLat[t]) != 0) goto cleanup;
    }
    uint64_t tClkPost = nowMonoNs();
    if (runUringProbe() != 0) goto cleanup;

    ring_buffer__consume(rb);
    VelaStats stA = {0};
    bpf_map_lookup_elem(statsMapFd, &zeroKey, &stA);
    StatSummary stSoloTrace, stSoloLatTrace;
    calcStats(soloTraceGb, G5_TRIALS, &stSoloTrace);
    calcStats(soloTraceLat, G5_TRIALS, &stSoloLatTrace);

    int clkOk = (stA.tsRunNs >= tClkPre - 50000ULL && stA.tsDoneNs <= tClkPost + 50000ULL && stA.tsDoneNs >= stA.tsRunNs);
    double overheadUs = (stSoloLatTrace.median - stSoloLatNoBpf.median) * 1000.0;
    int traceOk = (stA.drmRunCnt >= G5_TRIALS && stA.drmProcCnt >= G5_TRIALS && stA.uringDoneCnt >= 16 &&
                   stA.ringbufDropCnt == 0 && stA.pmuSampleCnt > 0 && stA.pmuMuxDropCnt == 0 &&
                   clkOk && stA.calibHogEwma > stA.calibHotEwma * 4);

    printf("[%s] Phase A Tracing-only: drmRun=%llu drmProc=%llu uringDone=%llu ringDrops=%llu pmuSamples=%llu muxDrops=%llu\n",
           traceOk ? "PASS" : "FAIL",
           (unsigned long long)stA.drmRunCnt, (unsigned long long)stA.drmProcCnt,
           (unsigned long long)stA.uringDoneCnt, (unsigned long long)stA.ringbufDropCnt,
           (unsigned long long)stA.pmuSampleCnt, (unsigned long long)stA.pmuMuxDropCnt);
    printf("[NOTE] PMU L2-miss calibration: cacheHot=%llu misses/ms (%u samples) vs STREAM hog=%llu misses/ms (%u samples)\n",
           (unsigned long long)stA.calibHotEwma, stA.calibHotSamples,
           (unsigned long long)stA.calibHogEwma, stA.calibHogSamples);
    printf("[NOTE] Submit overhead w/ tp_btf: %+.1f us (%.2f -> %.2f ms) | clock_aligned=%s\n",
           overheadUs, stSoloLatNoBpf.median, stSoloLatTrace.median, clkOk ? "YES" : "NO");

    if (!traceOk) goto cleanup;

    /* Phase B: Compute threshold & enable full SCX switching. */
    u64 thresh = (stA.calibHotEwma * 4ULL + stA.calibHogEwma) / 4ULL;
    if (thresh <= stA.calibHotEwma * 2ULL) thresh = stA.calibHotEwma * 4ULL + 100ULL;
    cfg.hogMissPerMsThresh = thresh;
    cfg.calibHotTid = 0;
    cfg.calibHogTid = 0;
    cfg.enableThrottle = 1;
    bpf_map_update_elem(cfgMapFd, &zeroKey, &cfg, BPF_ANY);

    /* Enroll main process & our GPU thread in favoredPidMap before attaching SCX. */
    u32 selfTid = (u32)getTid();
    u8 one = 1;
    bpf_map_update_elem(favMapFd, &selfTid, &one, BPF_ANY);

    for (int cpu = 0; cpu < nCpus; cpu++) {
        lkPmu[cpu] = bpf_program__attach_perf_event(skel->progs.onPmuOverflow, pmuFds[cpu]);
        if (!lkPmu[cpu]) { fprintf(stderr, "[FAIL] attach_perf_event cpu%d\n", cpu); goto cleanup; }
    }
    lkScx = bpf_map__attach_struct_ops(skel->maps.scxVelaOps);
    if (!lkScx) { fprintf(stderr, "[FAIL] Failed to attach sched_ext scxVelaOps\n"); goto cleanup; }

    char scxState[32] = "", scxOps[64] = "";
    readStrFile("/sys/kernel/sched_ext/state", scxState, sizeof(scxState));
    readStrFile("/sys/kernel/sched_ext/root/ops", scxOps, sizeof(scxOps));
    printf("[PASS] sched_ext active: state=%s ops=%s (hogThresh=%llu misses/ms)\n",
           scxState, scxOps, (unsigned long long)thresh);

    double scxGpuGb, scxCiLo, scxCiHi, scxLatMs, scxHotMops, scxHogGb;
    if (runConcurrentBench(&ctx, cmd, qPool, fence, srcBuf.buf, dstBuf.buf, hogSrc, hogDst,
                           favMapFd, true, &scxGpuGb, &scxCiLo, &scxCiHi,
                           &scxLatMs, &scxHotMops, &scxHogGb) != 0) goto cleanup;

    readStrFile("/sys/kernel/sched_ext/state", scxState, sizeof(scxState));
    ring_buffer__consume(rb);
    VelaStats stB = {0};
    bpf_map_lookup_elem(statsMapFd, &zeroKey, &stB);

    /* Detach SCX and confirm clean EEVDF restoration. */
    bpf_link__destroy(lkScx); lkScx = NULL;
    char scxExitState[32] = "";
    readStrFile("/sys/kernel/sched_ext/state", scxExitState, sizeof(scxExitState));

    double gpuGainPct = (scxGpuGb / eevdfGpuGb - 1.0) * 100.0;
    double hotKeepPct = (scxHotMops / eevdfHotMops) * 100.0;
    int scxOk = (strcmp(scxOps, "scxVela") == 0 && strcmp(scxState, "enabled") == 0 &&
                 strcmp(scxExitState, "disabled") == 0 &&
                 stB.hogThrottleCnt > 0 && stB.fastEnqCnt > 0 &&
                 stB.ringbufDropCnt == 0 && stB.pmuMuxDropCnt == 0 &&
                 scxGpuGb >= eevdfGpuGb * 1.25 &&
                 scxHotMops >= eevdfHotMops * 0.90 &&
                 scxHogGb > 0.5);

    printf("\n=== Gate G5 Results (EEVDF vs scxVela Full SCX under 2T STREAM + Cache-Hot) ===\n");
    printf("EEVDF  : GPU=%.2f GB/s (CI [%.2f, %.2f], %.2f ms) | cacheHot=%.1f Mops/s | hog=%.2f GB/s\n",
           eevdfGpuGb, eevdfCiLo, eevdfCiHi, eevdfLatMs, eevdfHotMops, eevdfHogGb);
    printf("scxVela: GPU=%.2f GB/s (CI [%.2f, %.2f], %.2f ms) | cacheHot=%.1f Mops/s | hog=%.2f GB/s\n",
           scxGpuGb, scxCiLo, scxCiHi, scxLatMs, scxHotMops, scxHogGb);
    printf("Delta  : GPU %+.1f%% | cacheHot retained %.1f%% | hogThrottles=%llu | fastEnq=%llu | tickHog=%llu | dispPark=%llu | timerFire=%llu | exitState=%s\n",
           gpuGainPct, hotKeepPct, (unsigned long long)stB.hogThrottleCnt,
           (unsigned long long)stB.fastEnqCnt, (unsigned long long)stB.tickHogCnt,
           (unsigned long long)stB.dispParkCnt, (unsigned long long)stB.timerFireCnt, scxExitState);
    printf("\n[%s] Gate G5: %s\n", scxOk ? "PASS" : "FAIL",
           scxOk ? "tp_btf + PMU task storage + full sched_ext scxVela verified (0 verifier/watchdog errors)"
                 : "Gate G5 failed");

    FILE *jf = fopen("results/gateG5Scx.json", "w");
    if (!jf) { perror("[FAIL] fopen results/gateG5Scx.json"); goto cleanup; }
    fprintf(jf,
        "{\n"
        "  \"gate\": \"G5\",\n"
        "  \"kernel\": \"%s\",\n"
        "  \"nmiWatchdog\": \"%s\",\n"
        "  \"trials\": %d,\n"
        "  \"drmRunCnt\": %llu,\n"
        "  \"drmProcCnt\": %llu,\n"
        "  \"uringDoneCnt\": %llu,\n"
        "  \"ringbufDropCnt\": %llu,\n"
        "  \"pmuSampleCnt\": %llu,\n"
        "  \"pmuMuxDropCnt\": %llu,\n"
        "  \"calibHotMissPerMs\": %llu,\n"
        "  \"calibHogMissPerMs\": %llu,\n"
        "  \"hogThreshMissPerMs\": %llu,\n"
        "  \"submitOverheadUs\": %.2f,\n"
        "  \"clockAligned\": %s,\n"
        "  \"soloNoBpfGbS\": %.3f,\n"
        "  \"eevdfConcGpuGbS\": %.3f, \"eevdfCiLo\": %.3f, \"eevdfCiHi\": %.3f, \"eevdfLatMs\": %.3f, \"eevdfHotMops\": %.2f, \"eevdfHogGbS\": %.3f,\n"
        "  \"scxConcGpuGbS\": %.3f, \"scxCiLo\": %.3f, \"scxCiHi\": %.3f, \"scxLatMs\": %.3f, \"scxHotMops\": %.2f, \"scxHogGbS\": %.3f,\n"
        "  \"gpuGainPct\": %.2f,\n"
        "  \"hotRetainPct\": %.2f,\n"
        "  \"hogThrottleCnt\": %llu,\n"
        "  \"fastEnqCnt\": %llu,\n"
        "  \"tickHogCnt\": %llu,\n"
        "  \"dispParkCnt\": %llu,\n"
        "  \"dispMoveCnt\": %llu,\n"
        "  \"timerFireCnt\": %llu,\n"
        "  \"scxExitState\": \"%s\",\n"
        "  \"verdict\": \"%s\"\n"
        "}\n",
        uts.release, nmiW, G5_TRIALS,
        (unsigned long long)stB.drmRunCnt, (unsigned long long)stB.drmProcCnt,
        (unsigned long long)stB.uringDoneCnt, (unsigned long long)stB.ringbufDropCnt,
        (unsigned long long)stB.pmuSampleCnt, (unsigned long long)stB.pmuMuxDropCnt,
        (unsigned long long)stA.calibHotEwma, (unsigned long long)stA.calibHogEwma,
        (unsigned long long)thresh, overheadUs, clkOk ? "true" : "false",
        stSoloNoBpf.median,
        eevdfGpuGb, eevdfCiLo, eevdfCiHi, eevdfLatMs, eevdfHotMops, eevdfHogGb,
        scxGpuGb, scxCiLo, scxCiHi, scxLatMs, scxHotMops, scxHogGb,
        gpuGainPct, hotKeepPct,
        (unsigned long long)stB.hogThrottleCnt, (unsigned long long)stB.fastEnqCnt,
        (unsigned long long)stB.tickHogCnt, (unsigned long long)stB.dispParkCnt,
        (unsigned long long)stB.dispMoveCnt, (unsigned long long)stB.timerFireCnt,
        scxExitState, scxOk ? "PASS" : "FAIL");
    fclose(jf);
    rcExit = scxOk ? 0 : 1;

cleanup:
    if (lkScx)    bpf_link__destroy(lkScx);
    if (rb)       ring_buffer__free(rb);
    if (lkSwitch) bpf_link__destroy(lkSwitch);
    if (lkUring)  bpf_link__destroy(lkUring);
    if (lkProc)   bpf_link__destroy(lkProc);
    if (lkRun)    bpf_link__destroy(lkRun);
    for (int i = 0; i < VELA_MAX_CPUS; i++) if (lkPmu[i]) bpf_link__destroy(lkPmu[i]);
    for (int i = 0; i < VELA_MAX_CPUS; i++) if (pmuFds[i] >= 0) close(pmuFds[i]);
    if (skel)     scxVela_bpf__destroy(skel);
    if (ctx.dev)  vkDeviceWaitIdle(ctx.dev);
    if (fence)    vkDestroyFence(ctx.dev, fence, NULL);
    if (qPool)    vkDestroyQueryPool(ctx.dev, qPool, NULL);
    vkCtxFreeBuf(&ctx, &dstBuf);
    vkCtxFreeBuf(&ctx, &srcBuf);
    vkCtxDestroy(&ctx);
    if (hogSrc && hogSrc != MAP_FAILED) { munlock(hogSrc, G5_STREAM_BYTES); munmap(hogSrc, G5_STREAM_BYTES); }
    if (hogDst && hogDst != MAP_FAILED) { munlock(hogDst, G5_STREAM_BYTES); munmap(hogDst, G5_STREAM_BYTES); }
    return rcExit;
}
