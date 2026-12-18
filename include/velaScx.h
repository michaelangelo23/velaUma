#ifndef VELA_SCX_H
#define VELA_SCX_H

#include "velaBpfShared.h"
#include <bpf/libbpf.h>
#include <stdbool.h>
#include <stdint.h>

enum {
    VELA_SCX_EXIT_UNREG = 64,
    VELA_SCX_PMU_PERIOD = 200000
};

typedef struct {
    struct bpf_object *obj;
    struct bpf_map    *scxMap;
    struct bpf_link   *lkRun;
    struct bpf_link   *lkProc;
    struct bpf_link   *lkUring;
    struct bpf_link   *lkSwitch;
    struct bpf_link   *lkScx;
    struct bpf_link   *lkPmu[VELA_MAX_CPUS];
    int                pmuFds[VELA_MAX_CPUS];
    int                statsMapFd;
    int                cfgMapFd;
    int                favMapFd;
    int                nCpus;
    uint64_t           hogThreshMissPerMs;
    uint32_t           targetTgid;
    bool               scxActive;
    bool               initialized;
} VelaScx;

#define VELA_SCX_INIT { .pmuFds = {-1,-1,-1,-1,-1,-1,-1,-1}, .statsMapFd = -1, .cfgMapFd = -1, .favMapFd = -1 }

/* Load scxVela.bpf.o, attach tp_btf + per-CPU PMU events (requires root/CAP_BPF+CAP_PERFMON). */
int  velaScxInit(const char *bpfObjPath, uint64_t hogThreshMissPerMs, VelaScx *out);
void velaScxDestroy(VelaScx *s);

/* Update hog miss threshold dynamically (e.g. after live PMU calibration). */
int velaScxSetThresh(VelaScx *s, uint64_t hogThreshMissPerMs);

/* Enroll / remove a thread TID in favoredPidMap (protected from throttling). */
int velaScxFavorTid(VelaScx *s, uint32_t tid);
int velaScxUnfavorTid(VelaScx *s, uint32_t tid);

/* Enable full sched_ext switching (blanketMode=false: PMU-aware scxVela; blanketMode=true: BWLOCK++). */
int velaScxEnable(VelaScx *s, bool blanketMode);

/* Disable sched_ext, confirm SCX_EXIT_UNREG (64), and read final VelaStats. */
int velaScxDisable(VelaScx *s, VelaStats *outStats);

/* Read current VelaStats snapshot from statsMap. */
int velaScxReadStats(const VelaScx *s, VelaStats *outStats);

#endif
