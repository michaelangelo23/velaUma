#ifndef VELA_BPF_SHARED_H
#define VELA_BPF_SHARED_H

#ifdef __BPF__
typedef __u8  u8;
typedef __u32 u32;
typedef __u64 u64;
typedef __s64 s64;
#else
#include <stdint.h>
typedef uint8_t  u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int64_t  s64;
#endif

enum {
    VELA_EVT_DRM_RUN    = 1,
    VELA_EVT_DRM_PROC   = 2,
    VELA_EVT_URING_DONE = 3
};

enum {
    VELA_DSQ_HOG  = 1,
    VELA_DSQ_FAST = 2,
    VELA_DSQ_NORM = 3,
    VELA_MAX_CPUS = 8
};

enum {
    VELA_ROLE_NONE   = 0,
    VELA_ROLE_CRIT   = 1, /* GPU submit + NVMe I/O producer -> VELA_DSQ_FAST */
    VELA_ROLE_VERIFY = 2  /* SHA-NI verify worker -> VELA_DSQ_NORM (hog-exempt, non-starving) */
};

typedef struct {
    u64 tsNs;
    u64 aux;
    u32 pid;
    u32 cpu;
    u32 type;
    u32 pad;
} VelaEvent;

typedef struct {
    u64 missEwmaPerMs;
    u64 ovfRatePerMs;
    u64 lastSliceNs;
    u32 sampleCnt;
    u8  isHog;
    u8  pad[3];
} VelaTaskMeta;

/* Small global shared state (timestamps, PMU calibration, SCX exit info). */
typedef struct {
    u64 tsRunNs;
    u64 tsDoneNs;
    u64 tsIoNs;
    u64 calibHotEwma;
    u64 calibHogEwma;
    s64 scxExitCode;
    u32 calibHotSamples;
    u32 calibHogSamples;
    u32 scxExitKind;
    u32 pad;
} VelaGlobalState;

/* Lock-free per-CPU hot counters (BPF_MAP_TYPE_PERCPU_ARRAY, zero cross-core atomic bouncing). */
typedef struct {
    u64 drmRunCnt;
    u64 drmProcCnt;
    u64 uringDoneCnt;
    u64 ringbufDropCnt;
    u64 pmuSampleCnt;
    u64 pmuOvfSampleCnt;
    u64 pmuMuxDropCnt;
    u64 hogThrottleCnt;
    u64 fastEnqCnt;
    u64 normEnqCnt;
    u64 tickHogCnt;
    u64 dispParkCnt;
    u64 dispMoveCnt;
    u64 timerFireCnt;
    u64 timerFailCnt;
    u64 antiStarveCnt;
    u32 fastStreak;
    u32 pad;
} VelaCpuStats;

/* Userspace aggregated view combining VelaGlobalState + sum(VelaCpuStats[cpu]). */
typedef struct {
    u64 drmRunCnt;
    u64 drmProcCnt;
    u64 uringDoneCnt;
    u64 ringbufDropCnt;
    u64 pmuSampleCnt;
    u64 pmuOvfSampleCnt;
    u64 pmuMuxDropCnt;
    u64 hogThrottleCnt;
    u64 fastEnqCnt;
    u64 normEnqCnt;
    u64 tsRunNs;
    u64 tsDoneNs;
    u64 tsIoNs;
    u64 calibHotEwma;
    u64 calibHogEwma;
    u64 tickHogCnt;
    u64 dispParkCnt;
    u64 dispMoveCnt;
    u64 timerFireCnt;
    u64 timerFailCnt;
    u64 antiStarveCnt;
    s64 scxExitCode;
    u32 calibHotSamples;
    u32 calibHogSamples;
    u32 scxExitKind;
    u32 pad;
} VelaStats;

typedef struct {
    u64 gpuTtlNs;
    u64 hogMissPerMsThresh;
    u64 pmuSamplePeriod;
    u32 calibHotTid;
    u32 calibHogTid;
    u32 targetTgid;
    u32 nrCpus;
    u32 enableThrottle;
    u8  blanketMode;
    u8  quietRing;
    u8  pad2[2];
} VelaConfig;

#ifndef __BPF__
_Static_assert((sizeof(VelaCpuStats) % 8u) == 0, "VelaCpuStats must be 8B-aligned for PERCPU_ARRAY");
#endif

#endif
