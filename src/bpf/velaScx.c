#define _GNU_SOURCE
#include "velaScx.h"
#include <bpf/bpf.h>
#include <errno.h>
#include <linux/perf_event.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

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

static void resetScx(VelaScx *s) {
    memset(s, 0, sizeof(*s));
    for (int i = 0; i < VELA_MAX_CPUS; i++) s->pmuFds[i] = -1;
    s->stateMapFd    = -1;
    s->cpuStatsMapFd = -1;
    s->cfgMapFd      = -1;
    s->favMapFd      = -1;
}

static int clearFavoredMap(int favMapFd) {
    if (favMapFd < 0) return -1;
    uint32_t key = 0, nextKey = 0;
    int rc = 0;
    bool hasKey = (bpf_map_get_next_key(favMapFd, NULL, &key) == 0);
    while (hasKey) {
        bool hasNext = (bpf_map_get_next_key(favMapFd, &key, &nextKey) == 0);
        if (bpf_map_delete_elem(favMapFd, &key) != 0 && errno != ENOENT) rc = -1;
        key = nextKey;
        hasKey = hasNext;
    }
    return rc;
}

int velaScxResetStats(const VelaScx *s) {
    if (!s || !s->initialized || s->nPossibleCpus <= 0) return -1;
    uint32_t zeroKey = 0;
    VelaGlobalState zeroSt = {0};
    if (bpf_map_update_elem(s->stateMapFd, &zeroKey, &zeroSt, BPF_ANY) != 0) return -1;

    size_t stride = (sizeof(VelaCpuStats) + 7u) & ~7u;
    uint8_t *zeros = calloc((size_t)s->nPossibleCpus, stride);
    if (!zeros) return -1;
    int rc = bpf_map_update_elem(s->cpuStatsMapFd, &zeroKey, zeros, BPF_ANY);
    free(zeros);
    return (rc == 0) ? 0 : -1;
}

int velaScxInit(const char *bpfObjPath, uint64_t hogThreshMissPerMs, VelaScx *out) {
    if (!out) return -1;
    resetScx(out);
    if (!bpfObjPath || geteuid() != 0) return -1;

    char st[32] = "";
    if (readStrFile("/sys/kernel/sched_ext/state", st, sizeof(st)) != 0 ||
        strcmp(st, "disabled") != 0) {
        fprintf(stderr, "[FAIL] sched_ext not disabled before velaScxInit (state=%s)\n", st);
        return -1;
    }

    int nCpus = (int)sysconf(_SC_NPROCESSORS_ONLN);
    int nPos  = libbpf_num_possible_cpus();
    if (nCpus <= 0 || nCpus > VELA_MAX_CPUS || nPos <= 0 || nPos > 256) return -1;

    libbpf_set_print(libbpfQuiet);
    out->nCpus         = nCpus;
    out->nPossibleCpus = nPos;
    out->hogThreshMissPerMs = hogThreshMissPerMs;
    out->targetTgid    = (uint32_t)getpid();
    out->initialized   = true;

    out->obj = bpf_object__open_file(bpfObjPath, NULL);
    if (!out->obj || bpf_object__load(out->obj) != 0) {
        velaScxDestroy(out);
        return -1;
    }

    struct bpf_map *pmuMap   = bpf_object__find_map_by_name(out->obj, "pmuArray");
    struct bpf_map *stateMap = bpf_object__find_map_by_name(out->obj, "stateMap");
    struct bpf_map *cpuStMap = bpf_object__find_map_by_name(out->obj, "cpuStatsMap");
    struct bpf_map *cfgMap   = bpf_object__find_map_by_name(out->obj, "cfgMap");
    struct bpf_map *favMap   = bpf_object__find_map_by_name(out->obj, "favoredPidMap");
    out->scxMap              = bpf_object__find_map_by_name(out->obj, "scxVelaOps");
    struct bpf_program *prRun    = bpf_object__find_program_by_name(out->obj, "onDrmRunJob");
    struct bpf_program *prProc   = bpf_object__find_program_by_name(out->obj, "onDrmProcJob");
    struct bpf_program *prUring  = bpf_object__find_program_by_name(out->obj, "onUringDone");
    struct bpf_program *prSwitch = bpf_object__find_program_by_name(out->obj, "onSchedSwitch");
    struct bpf_program *prPmu    = bpf_object__find_program_by_name(out->obj, "onPmuOverflow");
    if (!pmuMap || !stateMap || !cpuStMap || !cfgMap || !favMap || !out->scxMap ||
        !prRun || !prProc || !prUring || !prSwitch || !prPmu) {
        velaScxDestroy(out);
        return -1;
    }

    int pmuMapFd       = bpf_map__fd(pmuMap);
    out->stateMapFd    = bpf_map__fd(stateMap);
    out->cpuStatsMapFd = bpf_map__fd(cpuStMap);
    out->cfgMapFd      = bpf_map__fd(cfgMap);
    out->favMapFd      = bpf_map__fd(favMap);

    struct perf_event_attr pe = {
        .type = PERF_TYPE_HARDWARE,
        .size = sizeof(pe),
        .config = PERF_COUNT_HW_CACHE_MISSES,
        .sample_period = VELA_SCX_PMU_PERIOD,
        .read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING
    };
    for (int cpu = 0; cpu < nCpus; cpu++) {
        out->pmuFds[cpu] = (int)syscall(SYS_perf_event_open, &pe, -1, cpu, -1, 0);
        if (out->pmuFds[cpu] < 0) { velaScxDestroy(out); return -1; }
        uint32_t key = (uint32_t)cpu;
        if (bpf_map_update_elem(pmuMapFd, &key, &out->pmuFds[cpu], BPF_ANY) != 0) {
            velaScxDestroy(out); return -1;
        }
    }

    uint32_t zeroKey = 0;
    VelaConfig cfg = {
        .gpuTtlNs = 2000000ULL,
        .hogMissPerMsThresh = hogThreshMissPerMs,
        .pmuSamplePeriod = VELA_SCX_PMU_PERIOD,
        .targetTgid = out->targetTgid,
        .nrCpus = (uint32_t)nCpus,
        .enableThrottle = 0,
        .blanketMode = 0,
        .quietRing = 1
    };
    if (bpf_map_update_elem(out->cfgMapFd, &zeroKey, &cfg, BPF_ANY) != 0) {
        velaScxDestroy(out); return -1;
    }

    out->lkRun    = bpf_program__attach(prRun);
    out->lkProc   = bpf_program__attach(prProc);
    out->lkUring  = bpf_program__attach(prUring);
    out->lkSwitch = bpf_program__attach(prSwitch);
    if (!out->lkRun || !out->lkProc || !out->lkUring || !out->lkSwitch) {
        velaScxDestroy(out); return -1;
    }
    for (int cpu = 0; cpu < nCpus; cpu++) {
        out->lkPmu[cpu] = bpf_program__attach_perf_event(prPmu, out->pmuFds[cpu]);
        if (!out->lkPmu[cpu]) { velaScxDestroy(out); return -1; }
        out->pmuFds[cpu] = -1;
    }
    return 0;
}

int velaScxSetThresh(VelaScx *s, uint64_t hogThreshMissPerMs) {
    if (!s || !s->initialized) return -1;
    s->hogThreshMissPerMs = hogThreshMissPerMs;
    uint32_t zeroKey = 0;
    VelaConfig cfg = {0};
    if (bpf_map_lookup_elem(s->cfgMapFd, &zeroKey, &cfg) != 0) return -1;
    cfg.hogMissPerMsThresh = hogThreshMissPerMs;
    return (bpf_map_update_elem(s->cfgMapFd, &zeroKey, &cfg, BPF_ANY) == 0) ? 0 : -1;
}

int velaScxFavorTidRole(VelaScx *s, uint32_t tid, uint8_t role) {
    if (!s || !s->initialized || tid == 0 ||
        (role != VELA_ROLE_CRIT && role != VELA_ROLE_VERIFY)) return -1;
    return (bpf_map_update_elem(s->favMapFd, &tid, &role, BPF_ANY) == 0) ? 0 : -1;
}

int velaScxFavorTid(VelaScx *s, uint32_t tid) {
    return velaScxFavorTidRole(s, tid, VELA_ROLE_CRIT);
}

int velaScxUnfavorTid(VelaScx *s, uint32_t tid) {
    if (!s || !s->initialized || tid == 0) return -1;
    int rc = bpf_map_delete_elem(s->favMapFd, &tid);
    return (rc == 0 || errno == ENOENT) ? 0 : -1;
}

int velaScxEnable(VelaScx *s, bool blanketMode) {
    if (!s || !s->initialized || s->scxActive) return -1;
    if (velaScxResetStats(s) != 0) return -1;

    uint32_t zeroKey = 0;
    VelaConfig cfg = {
        .gpuTtlNs = 2000000ULL,
        .hogMissPerMsThresh = s->hogThreshMissPerMs,
        .pmuSamplePeriod = VELA_SCX_PMU_PERIOD,
        .targetTgid = s->targetTgid,
        .nrCpus = (uint32_t)s->nCpus,
        .enableThrottle = 1,
        .blanketMode = blanketMode ? 1u : 0u,
        .quietRing = 1
    };
    if (bpf_map_update_elem(s->cfgMapFd, &zeroKey, &cfg, BPF_ANY) != 0) return -1;

    s->lkScx = bpf_map__attach_struct_ops(s->scxMap);
    if (!s->lkScx) {
        cfg.enableThrottle = 0;
        cfg.blanketMode = 0;
        (void)bpf_map_update_elem(s->cfgMapFd, &zeroKey, &cfg, BPF_ANY);
        (void)clearFavoredMap(s->favMapFd);
        return -1;
    }

    char st[32] = "", ops[64] = "";
    if (readStrFile("/sys/kernel/sched_ext/state", st, sizeof(st)) != 0 ||
        readStrFile("/sys/kernel/sched_ext/root/ops", ops, sizeof(ops)) != 0 ||
        strcmp(st, "enabled") != 0 || strcmp(ops, "scxVela") != 0) {
        bpf_link__destroy(s->lkScx);
        s->lkScx = NULL;
        cfg.enableThrottle = 0;
        cfg.blanketMode = 0;
        (void)bpf_map_update_elem(s->cfgMapFd, &zeroKey, &cfg, BPF_ANY);
        (void)clearFavoredMap(s->favMapFd);
        return -1;
    }
    s->scxActive = true;
    return 0;
}

int velaScxReadStats(const VelaScx *s, VelaStats *outStats) {
    if (!s || !s->initialized || !outStats || s->nPossibleCpus <= 0) return -1;
    memset(outStats, 0, sizeof(*outStats));

    uint32_t zeroKey = 0;
    VelaGlobalState gs = {0};
    if (bpf_map_lookup_elem(s->stateMapFd, &zeroKey, &gs) != 0) return -1;

    size_t stride = (sizeof(VelaCpuStats) + 7u) & ~7u;
    uint8_t *buf = calloc((size_t)s->nPossibleCpus, stride);
    if (!buf) return -1;
    if (bpf_map_lookup_elem(s->cpuStatsMapFd, &zeroKey, buf) != 0) {
        free(buf); return -1;
    }

    for (int c = 0; c < s->nPossibleCpus; c++) {
        VelaCpuStats cs;
        memcpy(&cs, buf + (size_t)c * stride, sizeof(cs));
        outStats->drmRunCnt       += cs.drmRunCnt;
        outStats->drmProcCnt      += cs.drmProcCnt;
        outStats->uringDoneCnt    += cs.uringDoneCnt;
        outStats->ringbufDropCnt  += cs.ringbufDropCnt;
        outStats->pmuSampleCnt    += cs.pmuSampleCnt;
        outStats->pmuOvfSampleCnt += cs.pmuOvfSampleCnt;
        outStats->pmuMuxDropCnt   += cs.pmuMuxDropCnt;
        outStats->hogThrottleCnt  += cs.hogThrottleCnt;
        outStats->fastEnqCnt      += cs.fastEnqCnt;
        outStats->normEnqCnt      += cs.normEnqCnt;
        outStats->tickHogCnt      += cs.tickHogCnt;
        outStats->dispParkCnt     += cs.dispParkCnt;
        outStats->dispMoveCnt     += cs.dispMoveCnt;
        outStats->timerFireCnt    += cs.timerFireCnt;
        outStats->timerFailCnt    += cs.timerFailCnt;
        outStats->antiStarveCnt   += cs.antiStarveCnt;
    }
    free(buf);

    outStats->tsRunNs         = gs.tsRunNs;
    outStats->tsDoneNs        = gs.tsDoneNs;
    outStats->tsIoNs          = gs.tsIoNs;
    outStats->calibHotEwma    = gs.calibHotEwma;
    outStats->calibHogEwma    = gs.calibHogEwma;
    outStats->calibHotSamples = gs.calibHotSamples;
    outStats->calibHogSamples = gs.calibHogSamples;
    outStats->scxExitKind     = gs.scxExitKind;
    outStats->scxExitCode     = gs.scxExitCode;
    return 0;
}

int velaScxDisable(VelaScx *s, VelaStats *outStats) {
    if (!s || !s->initialized || !s->scxActive) return -1;

    bpf_link__destroy(s->lkScx);
    s->lkScx = NULL;
    s->scxActive = false;

    uint32_t zeroKey = 0;
    VelaConfig cfg = {
        .gpuTtlNs = 2000000ULL,
        .hogMissPerMsThresh = s->hogThreshMissPerMs,
        .pmuSamplePeriod = VELA_SCX_PMU_PERIOD,
        .targetTgid = s->targetTgid,
        .nrCpus = (uint32_t)s->nCpus,
        .enableThrottle = 0,
        .blanketMode = 0,
        .quietRing = 1
    };
    int cfgRc = bpf_map_update_elem(s->cfgMapFd, &zeroKey, &cfg, BPF_ANY);
    int clrRc = clearFavoredMap(s->favMapFd);

    char st[32] = "";
    if (readStrFile("/sys/kernel/sched_ext/state", st, sizeof(st)) != 0 ||
        strcmp(st, "disabled") != 0) {
        return -1;
    }

    VelaStats snap = {0};
    if (velaScxReadStats(s, &snap) != 0) return -1;
    if (outStats) *outStats = snap;
    if (cfgRc != 0 || clrRc != 0) return -1;
    return (snap.scxExitKind == VELA_SCX_EXIT_UNREG && snap.scxExitCode == 0) ? 0 : -1;
}

void velaScxDestroy(VelaScx *s) {
    if (!s) return;
    if (!s->initialized) { resetScx(s); return; }
    if (s->lkScx)    bpf_link__destroy(s->lkScx);
    (void)clearFavoredMap(s->favMapFd);
    for (int i = 0; i < VELA_MAX_CPUS; i++) if (s->lkPmu[i]) bpf_link__destroy(s->lkPmu[i]);
    if (s->lkSwitch) bpf_link__destroy(s->lkSwitch);
    if (s->lkUring)  bpf_link__destroy(s->lkUring);
    if (s->lkProc)   bpf_link__destroy(s->lkProc);
    if (s->lkRun)    bpf_link__destroy(s->lkRun);
    for (int i = 0; i < VELA_MAX_CPUS; i++) if (s->pmuFds[i] >= 0) close(s->pmuFds[i]);
    if (s->obj)      bpf_object__close(s->obj);
    resetScx(s);
}
