#include "vmlinux.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include <bpf/bpf_core_read.h>
#include "velaBpfShared.h"

#define PF_IO_WORKER_BIT      0x00000010u
#define PF_WQ_WORKER_BIT      0x00000020u
#define PF_KTHREAD_BIT        0x00200000u
#define PF_EXEMPT_MASK        (PF_IO_WORKER_BIT | PF_WQ_WORKER_BIT | PF_KTHREAD_BIT)

#define VELA_SLICE_FAST_NS    2000000ULL
#define VELA_SLICE_NORM_NS    4000000ULL
#define VELA_SLICE_HOG_NS      250000ULL
#define VELA_HOG_PAUSE_NS     2000000ULL
#define VELA_INFLIGHT_TTL    50000000ULL
#define VELA_FAST_STREAK_MAX  4u

#define READ_ONCE(x)          (*(volatile typeof(x) *)&(x))
#define WRITE_ONCE(x, v)      (*(volatile typeof(x) *)&(x) = (v))

char LICENSE[] SEC("license") = "GPL";

struct drm_sched_job;
struct drm_sched_entity;
struct drm_sched_fence;
struct io_ring_ctx;
struct io_uring_cqe;

extern s32 scx_bpf_create_dsq(u64 dsq_id, s32 node) __ksym;
extern s32 scx_bpf_select_cpu_dfl(struct task_struct *p, s32 prev_cpu,
                                  u64 wake_flags, bool *is_idle) __ksym;
extern void scx_bpf_dsq_insert(struct task_struct *p, u64 dsq_id,
                               u64 slice, u64 enq_flags) __ksym;
extern bool scx_bpf_dsq_move_to_local(u64 dsq_id) __ksym;
extern s32 scx_bpf_dsq_nr_queued(u64 dsq_id) __ksym;
extern void scx_bpf_kick_cpu(s32 cpu, u64 flags) __ksym;

struct {
    __uint(type, BPF_MAP_TYPE_RINGBUF);
    __uint(max_entries, 256 * 1024);
} evtRing SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_PERF_EVENT_ARRAY);
    __uint(key_size, sizeof(u32));
    __uint(value_size, sizeof(u32));
} pmuArray SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_TASK_STORAGE);
    __uint(map_flags, BPF_F_NO_PREALLOC);
    __type(key, int);
    __type(value, VelaTaskMeta);
} taskMetaMap SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, 1024);
    __type(key, u32);
    __type(value, u8); /* VELA_ROLE_CRIT or VELA_ROLE_VERIFY */
} favoredPidMap SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, u32);
    __type(value, VelaGlobalState);
} stateMap SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
    __uint(max_entries, 1);
    __type(key, u32);
    __type(value, VelaCpuStats);
} cpuStatsMap SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, u32);
    __type(value, VelaConfig);
} cfgMap SEC(".maps");

struct HogGate {
    struct bpf_timer timer;
    u64 allowUntilNs;
    u64 gpuInflight;
    u64 timerArmed;
};

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, u32);
    __type(value, struct HogGate);
} hogGateMap SEC(".maps");

struct CpuPmuPrev {
    u64 counter;
    u64 enabled;
    u64 running;
    u64 switchNs;
    u64 lastOvfNs;
    u32 lastOvfPid;
    u8  valid;
    u8  pad[3];
};

struct {
    __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
    __uint(max_entries, 1);
    __type(key, u32);
    __type(value, struct CpuPmuPrev);
} cpuPmuPrevMap SEC(".maps");

static __always_inline VelaGlobalState *getState(void) {
    u32 zero = 0;
    return bpf_map_lookup_elem(&stateMap, &zero);
}

static __always_inline VelaCpuStats *getCpuStats(void) {
    u32 zero = 0;
    return bpf_map_lookup_elem(&cpuStatsMap, &zero);
}

static __always_inline VelaConfig *getCfg(void) {
    u32 zero = 0;
    return bpf_map_lookup_elem(&cfgMap, &zero);
}

static __always_inline struct HogGate *getGate(void) {
    u32 zero = 0;
    return bpf_map_lookup_elem(&hogGateMap, &zero);
}

static __always_inline void kickAllCpus(u64 flags) {
    VelaConfig *cfg = getCfg();
    u32 nCpus = cfg ? READ_ONCE(cfg->nrCpus) : 0;
    if (nCpus == 0) return;
    if (nCpus > VELA_MAX_CPUS) nCpus = VELA_MAX_CPUS;
    for (u32 i = 0; i < VELA_MAX_CPUS; i++) {
        if (i < nCpus) scx_bpf_kick_cpu((s32)i, flags);
    }
}

static int hogTimerCb(void *map, int *key, struct HogGate *gate) {
    u64 now = bpf_ktime_get_ns();
    WRITE_ONCE(gate->allowUntilNs, now + VELA_SLICE_HOG_NS);
    WRITE_ONCE(gate->timerArmed, 0);
    VelaCpuStats *cs = getCpuStats();
    if (cs) cs->timerFireCnt++;
    kickAllCpus(SCX_KICK_IDLE);
    return 0;
}

static __always_inline void armHogTimer(struct HogGate *gate) {
    if (!gate) return;
    if (__sync_val_compare_and_swap(&gate->timerArmed, 0, 1) == 0) {
        if (bpf_timer_start(&gate->timer, VELA_HOG_PAUSE_NS, 0) != 0) {
            WRITE_ONCE(gate->timerArmed, 0);
            VelaCpuStats *cs = getCpuStats();
            if (cs) cs->timerFailCnt++;
        }
    }
}

static __always_inline void emitEvt(VelaCpuStats *cs, u32 type, u64 ts, u64 aux) {
    VelaConfig *cfg = getCfg();
    if (cfg && READ_ONCE(cfg->quietRing)) return;
    VelaEvent *e = bpf_ringbuf_reserve(&evtRing, sizeof(*e), 0);
    if (!e) {
        if (cs) cs->ringbufDropCnt++;
        return;
    }
    e->tsNs = ts;
    e->aux  = aux;
    e->pid  = (u32)(bpf_get_current_pid_tgid() & 0xFFFFFFFFu);
    e->cpu  = bpf_get_smp_processor_id();
    e->type = type;
    e->pad  = 0;
    bpf_ringbuf_submit(e, 0);
}

SEC("tp_btf/drm_run_job")
int BPF_PROG(onDrmRunJob, struct drm_sched_job *job, struct drm_sched_entity *entity) {
    u64 now = bpf_ktime_get_ns();
    VelaGlobalState *st = getState();
    VelaCpuStats *cs = getCpuStats();
    struct HogGate *gate = getGate();
    if (cs) cs->drmRunCnt++;
    if (st) WRITE_ONCE(st->tsRunNs, now);
    if (gate) __sync_fetch_and_add(&gate->gpuInflight, 1);
    emitEvt(cs, VELA_EVT_DRM_RUN, now, (u64)job);
    return 0;
}

SEC("tp_btf/drm_sched_process_job")
int BPF_PROG(onDrmProcJob, struct drm_sched_fence *fence) {
    u64 now = bpf_ktime_get_ns();
    VelaGlobalState *st = getState();
    VelaCpuStats *cs = getCpuStats();
    struct HogGate *gate = getGate();
    if (cs) cs->drmProcCnt++;
    if (st) WRITE_ONCE(st->tsDoneNs, now);
    if (gate) {
        u64 old = 0;
        for (int i = 0; i < 8; i++) {
            u64 cur = READ_ONCE(gate->gpuInflight);
            if (cur == 0) break;
            u64 prev = __sync_val_compare_and_swap(&gate->gpuInflight, cur, cur - 1);
            if (prev == cur) { old = cur; break; }
        }
        if (old == 1) kickAllCpus(SCX_KICK_IDLE);
    }
    emitEvt(cs, VELA_EVT_DRM_PROC, now, (u64)fence);
    return 0;
}

SEC("tp_btf/io_uring_complete")
int BPF_PROG(onUringDone, struct io_ring_ctx *ringCtx, void *req, struct io_uring_cqe *cqe) {
    u64 now = bpf_ktime_get_ns();
    VelaGlobalState *st = getState();
    VelaCpuStats *cs = getCpuStats();
    VelaConfig *cfg = getCfg();
    u32 tgid = (u32)(bpf_get_current_pid_tgid() >> 32);
    if (cs) cs->uringDoneCnt++;
    if (st && (!cfg || cfg->targetTgid == 0 || tgid == cfg->targetTgid)) {
        WRITE_ONCE(st->tsIoNs, now);
    }
    emitEvt(cs, VELA_EVT_URING_DONE, now, (u64)req);
    return 0;
}

SEC("perf_event")
int onPmuOverflow(struct bpf_perf_event_data *ctx) {
    u64 now = bpf_ktime_get_ns();
    u32 zero = 0;
    struct CpuPmuPrev *pv = bpf_map_lookup_elem(&cpuPmuPrevMap, &zero);
    VelaConfig *cfg = getCfg();
    VelaCpuStats *cs = getCpuStats();
    if (!pv || !cfg || !cs || cfg->pmuSamplePeriod == 0) return 0;

    struct task_struct *curr = (struct task_struct *)bpf_get_current_task_btf();
    if (!curr || curr->pid == 0) return 0;
    u32 currTid = curr->pid;

    u64 prevNs  = pv->lastOvfNs;
    u32 prevTid = pv->lastOvfPid;
    pv->lastOvfNs  = now;
    pv->lastOvfPid = currTid;
    if (prevNs == 0 || prevTid != currTid || now <= prevNs) return 0;

    u64 dtNs = now - prevNs;
    if (dtNs < 50000ULL) dtNs = 50000ULL;
    u64 ratePerMs = (cfg->pmuSamplePeriod * 1000000ULL) / dtNs;

    VelaTaskMeta *tm = bpf_task_storage_get(&taskMetaMap, curr, 0,
                                            BPF_LOCAL_STORAGE_GET_F_CREATE);
    if (tm) {
        u64 ewma = (tm->sampleCnt == 0)
            ? ratePerMs
            : ((tm->missEwmaPerMs * 3ULL + ratePerMs) >> 2);
        tm->missEwmaPerMs = ewma;
        tm->sampleCnt++;
        WRITE_ONCE(tm->ovfRatePerMs, ratePerMs);
        if (cfg->hogMissPerMsThresh > 0) {
            u8 hog = (ewma >= cfg->hogMissPerMsThresh) ? 1 : 0;
            WRITE_ONCE(tm->isHog, hog);
        }
        cs->pmuOvfSampleCnt++;
    }
    return 0;
}

SEC("tp_btf/sched_switch")
int BPF_PROG(onSchedSwitch, bool preempt, struct task_struct *prev, struct task_struct *next) {
    u64 now = bpf_ktime_get_ns();
    u32 zero = 0;
    struct CpuPmuPrev *pv = bpf_map_lookup_elem(&cpuPmuPrevMap, &zero);
    VelaGlobalState *st = getState();
    VelaCpuStats *cs = getCpuStats();
    VelaConfig *cfg = getCfg();
    if (!pv || !st || !cs || !cfg) return 0;

    pv->lastOvfNs  = 0;
    pv->lastOvfPid = 0;

    struct bpf_perf_event_value ev = {};
    if (bpf_perf_event_read_value(&pmuArray, BPF_F_CURRENT_CPU, &ev, sizeof(ev)) != 0) {
        pv->valid = 0;
        cs->pmuMuxDropCnt++;
        return 0;
    }

    if (pv->valid && prev && prev->pid != 0) {
        if (ev.running > pv->running && ev.enabled >= pv->enabled &&
            ev.counter >= pv->counter && now > pv->switchNs &&
            (ev.enabled - pv->enabled) == (ev.running - pv->running)) {
            u64 dMiss = ev.counter - pv->counter;
            u64 dtNs  = now - pv->switchNs;
            if (dtNs >= 200000ULL) {
                VelaTaskMeta *tm = bpf_task_storage_get(&taskMetaMap, prev, 0,
                                                        BPF_LOCAL_STORAGE_GET_F_CREATE);
                if (tm) {
                    u64 ratePerMs = (dMiss * 1000000ULL) / dtNs;
                    u64 ewma = (tm->sampleCnt == 0)
                        ? ratePerMs
                        : ((tm->missEwmaPerMs * 3ULL + ratePerMs) >> 2);
                    tm->missEwmaPerMs = ewma;
                    tm->lastSliceNs   = dtNs;
                    tm->sampleCnt++;
                    u8 hog = (cfg->hogMissPerMsThresh > 0 &&
                              ewma >= cfg->hogMissPerMsThresh) ? 1 : 0;
                    WRITE_ONCE(tm->isHog, hog);
                    cs->pmuSampleCnt++;

                    u32 pid = prev->pid;
                    if (cfg->calibHotTid && pid == cfg->calibHotTid) {
                        WRITE_ONCE(st->calibHotEwma, ewma);
                        __sync_fetch_and_add(&st->calibHotSamples, 1);
                    } else if (cfg->calibHogTid && pid == cfg->calibHogTid) {
                        WRITE_ONCE(st->calibHogEwma, ewma);
                        __sync_fetch_and_add(&st->calibHogSamples, 1);
                    }
                }
            }
        } else {
            cs->pmuMuxDropCnt++;
        }
    }

    pv->counter  = ev.counter;
    pv->enabled  = ev.enabled;
    pv->running  = ev.running;
    pv->switchNs = now;
    pv->valid    = 1;
    return 0;
}

static __always_inline u8 getTaskRole(struct task_struct *p) {
    u32 tid = p->pid;
    u8 *v = bpf_map_lookup_elem(&favoredPidMap, &tid);
    return v ? *v : VELA_ROLE_NONE;
}

static __always_inline bool isHogTask(struct task_struct *p) {
    if ((p->flags & PF_EXEMPT_MASK) || getTaskRole(p) != VELA_ROLE_NONE) return false;
    VelaConfig *cfg = getCfg();
    if (cfg && READ_ONCE(cfg->blanketMode)) return true;
    VelaTaskMeta *tm = bpf_task_storage_get(&taskMetaMap, p, 0, 0);
    return (tm && READ_ONCE(tm->isHog));
}

static __always_inline bool gpuBurstActive(u64 now) {
    VelaGlobalState *st = getState();
    VelaConfig *cfg = getCfg();
    struct HogGate *gate = getGate();
    if (!st || !cfg || !READ_ONCE(cfg->enableThrottle)) return false;
    u64 tsRun  = READ_ONCE(st->tsRunNs);
    u64 tsDone = READ_ONCE(st->tsDoneNs);
    u64 tsIo   = READ_ONCE(st->tsIoNs);
    if (gate && READ_ONCE(gate->gpuInflight) > 0) {
        if (tsRun && now >= tsRun && (now - tsRun) <= VELA_INFLIGHT_TTL) return true;
    }
    u64 ttl = cfg->gpuTtlNs;
    if (tsRun  && now >= tsRun  && (now - tsRun)  <= ttl) return true;
    if (tsDone && now >= tsDone && (now - tsDone) <= ttl) return true;
    if (tsIo   && now >= tsIo   && (now - tsIo)   <= ttl) return true;
    return false;
}

SEC("struct_ops/scxVela_select_cpu")
s32 BPF_PROG(scxVela_select_cpu, struct task_struct *p, s32 prev_cpu, u64 wake_flags) {
    bool isIdle = false;
    s32 cpu = scx_bpf_select_cpu_dfl(p, prev_cpu, wake_flags, &isIdle);
    u64 now = bpf_ktime_get_ns();

    if (isIdle && (!isHogTask(p) || !gpuBurstActive(now))) {
        u8 role = getTaskRole(p);
        bool crit = ((p->flags & PF_EXEMPT_MASK) != 0) || (role == VELA_ROLE_CRIT);
        u64 slice = crit ? VELA_SLICE_FAST_NS : VELA_SLICE_NORM_NS;
        scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL, slice, 0);
        VelaCpuStats *cs = getCpuStats();
        if (cs) {
            if (crit) cs->fastEnqCnt++;
            else      cs->normEnqCnt++;
        }
    }
    return cpu;
}

SEC("struct_ops/scxVela_enqueue")
void BPF_PROG(scxVela_enqueue, struct task_struct *p, u64 enq_flags) {
    u64 now = bpf_ktime_get_ns();
    VelaCpuStats *cs = getCpuStats();
    struct HogGate *gate = getGate();

    if (p->flags & PF_EXEMPT_MASK) {
        scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL, VELA_SLICE_FAST_NS, enq_flags | SCX_ENQ_PREEMPT);
        if (cs) cs->fastEnqCnt++;
        return;
    }

    u8 role = getTaskRole(p);
    if (role == VELA_ROLE_CRIT) {
        scx_bpf_dsq_insert(p, VELA_DSQ_FAST, VELA_SLICE_FAST_NS, enq_flags);
        if (cs) cs->fastEnqCnt++;
        kickAllCpus(SCX_KICK_IDLE);
        return;
    }

    if (role == VELA_ROLE_VERIFY) {
        scx_bpf_dsq_insert(p, VELA_DSQ_NORM, VELA_SLICE_NORM_NS, enq_flags);
        if (cs) cs->normEnqCnt++;
        kickAllCpus(SCX_KICK_IDLE);
        return;
    }

    if (isHogTask(p) && gpuBurstActive(now)) {
        scx_bpf_dsq_insert(p, VELA_DSQ_HOG, VELA_SLICE_HOG_NS, enq_flags);
        if (cs) cs->hogThrottleCnt++;
        armHogTimer(gate);
        return;
    }

    scx_bpf_dsq_insert(p, VELA_DSQ_NORM, VELA_SLICE_NORM_NS, enq_flags);
    if (cs) cs->normEnqCnt++;
    kickAllCpus(SCX_KICK_IDLE);
}

SEC("struct_ops/scxVela_dispatch")
void BPF_PROG(scxVela_dispatch, s32 cpu, struct task_struct *prev) {
    VelaCpuStats *cs = getCpuStats();

    /* Anti-starvation ceiling: after VELA_FAST_STREAK_MAX consecutive FAST dispatches,
       guarantee VELA_DSQ_NORM (verifiers, interactive shells, cache-hot bystanders) a turn! */
    if (cs && cs->fastStreak >= VELA_FAST_STREAK_MAX &&
        scx_bpf_dsq_nr_queued(VELA_DSQ_NORM) > 0) {
        if (scx_bpf_dsq_move_to_local(VELA_DSQ_NORM)) {
            cs->fastStreak = 0;
            cs->antiStarveCnt++;
            return;
        }
    }

    if (scx_bpf_dsq_move_to_local(VELA_DSQ_FAST)) {
        if (cs) cs->fastStreak++;
        return;
    }
    if (scx_bpf_dsq_move_to_local(VELA_DSQ_NORM)) {
        if (cs) cs->fastStreak = 0;
        return;
    }

    u64 now = bpf_ktime_get_ns();
    struct HogGate *gate = getGate();
    u64 allow = gate ? READ_ONCE(gate->allowUntilNs) : 0;

    if (!gpuBurstActive(now) || now < allow) {
        if (scx_bpf_dsq_move_to_local(VELA_DSQ_HOG)) {
            if (cs) { cs->dispMoveCnt++; cs->fastStreak = 0; }
        }
        return;
    }
    if (scx_bpf_dsq_nr_queued(VELA_DSQ_HOG) > 0) {
        if (cs) cs->dispParkCnt++;
        armHogTimer(gate);
    }
}

SEC("struct_ops/scxVela_tick")
void BPF_PROG(scxVela_tick, struct task_struct *p) {
    u64 now = bpf_ktime_get_ns();
    struct HogGate *gate = getGate();
    if (isHogTask(p) && gpuBurstActive(now)) {
        u64 allow = gate ? READ_ONCE(gate->allowUntilNs) : 0;
        if (now >= allow) {
            p->scx.slice = 0;
            VelaCpuStats *cs = getCpuStats();
            if (cs) cs->tickHogCnt++;
        }
    }
}

SEC("struct_ops.s/scxVela_init")
s32 BPF_PROG(scxVela_init) {
    struct HogGate *gate = getGate();
    if (gate) {
        WRITE_ONCE(gate->allowUntilNs, 0);
        WRITE_ONCE(gate->gpuInflight, 0);
        WRITE_ONCE(gate->timerArmed, 0);
        int err = bpf_timer_init(&gate->timer, &hogGateMap, 1);
        if (err && err != -16) return err;
        err = bpf_timer_set_callback(&gate->timer, hogTimerCb);
        if (err) return err;
    }
    int err = scx_bpf_create_dsq(VELA_DSQ_HOG, -1);
    if (err) return err;
    err = scx_bpf_create_dsq(VELA_DSQ_FAST, -1);
    if (err) return err;
    return scx_bpf_create_dsq(VELA_DSQ_NORM, -1);
}

SEC("struct_ops.s/scxVela_exit")
void BPF_PROG(scxVela_exit, struct scx_exit_info *ei) {
    VelaGlobalState *st = getState();
    VelaCpuStats *cs = getCpuStats();
    struct HogGate *gate = getGate();
    if (gate) {
        if (bpf_timer_cancel(&gate->timer) < 0 && cs) cs->timerFailCnt++;
        WRITE_ONCE(gate->timerArmed, 0);
        WRITE_ONCE(gate->allowUntilNs, 0);
        WRITE_ONCE(gate->gpuInflight, 0);
    }
    if (st && ei) {
        st->scxExitKind = (u32)ei->kind;
        st->scxExitCode = (s64)ei->exit_code;
    }
}

SEC(".struct_ops.link")
struct sched_ext_ops scxVelaOps = {
    .select_cpu = (void *)scxVela_select_cpu,
    .enqueue    = (void *)scxVela_enqueue,
    .dispatch   = (void *)scxVela_dispatch,
    .tick       = (void *)scxVela_tick,
    .init       = (void *)scxVela_init,
    .exit       = (void *)scxVela_exit,
    .timeout_ms = 10000,
    .flags      = SCX_OPS_ENQ_LAST,
    .name       = "scxVela"
};
