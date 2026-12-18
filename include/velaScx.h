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
    int                stateMapFd;
    int                cpuStatsMapFd;
    int                cfgMapFd;
    int                favMapFd;
    int                nCpus;
    int                nPossibleCpus;
    uint64_t           hogThreshMissPerMs;
    uint32_t           targetTgid;
    bool               scxActive;
    bool               initialized;
} VelaScx;

#define VELA_SCX_INIT { .pmuFds = {-1,-1,-1,-1,-1,-1,-1,-1}, .stateMapFd = -1, .cpuStatsMapFd = -1, .cfgMapFd = -1, .favMapFd = -1 }

int  velaScxInit(const char *bpfObjPath, uint64_t hogThreshMissPerMs, VelaScx *out);
void velaScxDestroy(VelaScx *s);
int  velaScxSetThresh(VelaScx *s, uint64_t hogThreshMissPerMs);

/* Enroll a TID with explicit role (VELA_ROLE_CRIT -> FAST DSQ, VELA_ROLE_VERIFY -> NORM DSQ hog-exempt). */
int  velaScxFavorTidRole(VelaScx *s, uint32_t tid, uint8_t role);
int  velaScxFavorTid(VelaScx *s, uint32_t tid);
int  velaScxUnfavorTid(VelaScx *s, uint32_t tid);

int  velaScxEnable(VelaScx *s, bool blanketMode);
int  velaScxDisable(VelaScx *s, VelaStats *outStats);
int  velaScxReadStats(const VelaScx *s, VelaStats *outStats);
int  velaScxResetStats(const VelaScx *s);

#endif
