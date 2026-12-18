#include "vmlinux.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include "velaBpfShared.h"

#define PF_WQ_WORKER_BIT   0x00000020u
#define PF_KTHREAD_BIT     0x00200000u
#define VELA_SLICE_FAST_NS SCX_SLICE_DFL
#define VELA_SLICE_HOG_NS   250000ULL
#define VELA_HOG_PAUSE_NS  2000000ULL
#define VELA_PMU_PERIOD    100000ULL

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
    __type(value, u8);
} favoredPidMap SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, u32);
    __type(value, VelaStats);
} statsMap SEC(".maps");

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
    u8  valid;
    u8  pad[7];
};

struct {
    __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
    __uint(max_entries, 1);
    __type(key, u32);
    __type(value, struct CpuPmuPrev);
} cpuPmuPrevMap SEC(".maps");

static __always_inline VelaStats *getStats(void) {
    u32 zero = 0;
    return bpf_map_lookup_elem(&statsMap, &zero);
}

static __always_inline struct HogGate *getGate(void) {
    u32 zero = 0;
    return bpf_map_lookup_elem(&hogGateMap, &zero);
}

static int hogTimerCb(void *map, int *key, struct HogGate *gate) {
    u64 now = bpf_ktime_get_ns();
    gate->allowUntilNs = now + VELA_SLICE_HOG_NS;
    __sync_lock_test_and_set(&gate->timerArmed, 0);
    VelaStats *st = getStats();
    if (st) __sync_fetch_and_add(&st->timerFireCnt, 1);
    for (s32 cpu = 0; cpu < 4; cpu++) {
        scx_bpf_kick_cpu(cpu, SCX_KICK_IDLE);
    }
    return 0;
}

static __always_inline void armHogTimer(struct HogGate *gate) {
    if (!gate) return;
    if (__sync_val_compare_and_swap(&gate->timerArmed, 0, 1) == 0) {
        bpf_timer_start(&gate->timer, VELA_HOG_PAUSE_NS, 0);
    }
}

static __always_inline void emitEvt(VelaStats *st, u32 type, u64 ts, u64 aux) {
    VelaEvent *e = bpf_ringbuf_reserve(&evtRing, sizeof(*e), 0);
    if (!e) {
        if (st) __sync_fetch_and_add(&st->ringbufDropCnt, 1);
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
    VelaStats *st = getStats();
    struct HogGate *gate = getGate();
    if (st) {
        __sync_fetch_and_add(&st->drmRunCnt, 1);
        __sync_val_compare_and_swap(&st->tsRunNs, st->tsRunNs, now);
    }
    if (gate) {
        __sync_fetch_and_add(&gate->gpuInflight, 1);
    }
    emitEvt(st, VELA_EVT_DRM_RUN, now, (u64)job);
    return 0;
}

SEC("tp_btf/drm_sched_process_job")
int BPF_PROG(onDrmProcJob, struct drm_sched_fence *fence) {
    u64 now = bpf_ktime_get_ns();
    VelaStats *st = getStats();
    struct HogGate *gate = getGate();
    if (st) {
        __sync_fetch_and_add(&st->drmProcCnt, 1);
        __sync_val_compare_and_swap(&st->tsDoneNs, st->tsDoneNs, now);
    }
    if (gate) {
        u64 cur = gate->gpuInflight;
        if (cur > 0) __sync_fetch_and_sub(&gate->gpuInflight, 1);
        if (cur <= 1) {
            for (s32 cpu = 0; cpu < 4; cpu++) {
                scx_bpf_kick_cpu(cpu, SCX_KICK_IDLE);
            }
        }
    }
    emitEvt(st, VELA_EVT_DRM_PROC, now, (u64)fence);
    return 0;
}

SEC("tp_btf/io_uring_complete")
int BPF_PROG(onUringDone, struct io_ring_ctx *ringCtx, void *req, struct io_uring_cqe *cqe) {
    u64 now = bpf_ktime_get_ns();
    VelaStats *st = getStats();
    if (st) {
        __sync_fetch_and_add(&st->uringDoneCnt, 1);
        __sync_val_compare_and_swap(&st->tsIoNs, st->tsIoNs, now);
    }
    emitEvt(st, VELA_EVT_URING_DONE, now, (u64)req);
    return 0;
}

/* PMU overflow handler: catches never-yielding CPU-bound STREAM hogs in ~1 ms. */
SEC("perf_event")
int onPmuOverflow(struct bpf_perf_event_data *ctx) {
    u64 now = bpf_ktime_get_ns();
    u32 zero = 0;
    struct CpuPmuPrev *pv = bpf_map_lookup_elem(&cpuPmuPrevMap, &zero);
    VelaConfig *cfg = bpf_map_lookup_elem(&cfgMap, &zero);
    VelaStats *st = getStats();
    if (!pv || !cfg || !st) return 0;

    u64 prevNs = pv->lastOvfNs;
    pv->lastOvfNs = now;
    if (prevNs == 0 || now <= prevNs) return 0;

    u64 dtNs = now - prevNs;
    if (dtNs < 50000ULL) dtNs = 50000ULL;
    u64 ratePerMs = (VELA_PMU_PERIOD * 1000000ULL) / dtNs;

    struct task_struct *curr = (struct task_struct *)bpf_get_current_task_btf();
    if (!curr || curr->pid == 0) return 0;

    VelaTaskMeta *tm = bpf_task_storage_get(&taskMetaMap, curr, 0,
                                            BPF_LOCAL_STORAGE_GET_F_CREATE);
    if (tm) {
        if (tm->sampleCnt == 0) tm->missEwmaPerMs = ratePerMs;
        else tm->missEwmaPerMs = (tm->missEwmaPerMs * 3ULL + ratePerMs) >> 2;
        tm->lastSliceNs = dtNs;
        tm->sampleCnt++;
        tm->isHog = (cfg->hogMissPerMsThresh > 0 &&
                     tm->missEwmaPerMs >= cfg->hogMissPerMsThresh) ? 1 : 0;
        __sync_fetch_and_add(&st->pmuSampleCnt, 1);
    }
    return 0;
}

SEC("tp_btf/sched_switch")
int BPF_PROG(onSchedSwitch, bool preempt, struct task_struct *prev, struct task_struct *next) {
    u64 now = bpf_ktime_get_ns();
    u32 zero = 0;
    struct CpuPmuPrev *pv = bpf_map_lookup_elem(&cpuPmuPrevMap, &zero);
    VelaStats *st = getStats();
    VelaConfig *cfg = bpf_map_lookup_elem(&cfgMap, &zero);
    if (!pv || !st || !cfg) return 0;

    struct bpf_perf_event_value ev = {};
    if (bpf_perf_event_read_value(&pmuArray, BPF_F_CURRENT_CPU, &ev, sizeof(ev)) != 0) {
        return 0;
    }

    if (pv->valid && ev.running > pv->running && ev.enabled >= pv->enabled) {
        u64 dEn  = ev.enabled - pv->enabled;
        u64 dRun = ev.running - pv->running;
        if (dEn == dRun && ev.counter >= pv->counter && now > pv->switchNs) {
            u64 dMiss = ev.counter - pv->counter;
            u64 dtNs  = now - pv->switchNs;
            if (dtNs >= 200000ULL) {
                VelaTaskMeta *tm = bpf_task_storage_get(&taskMetaMap, prev, 0,
                                                        BPF_LOCAL_STORAGE_GET_F_CREATE);
                if (tm) {
                    u64 ratePerMs = (dMiss * 1000000ULL) / dtNs;
                    if (tm->sampleCnt == 0) {
                        tm->missEwmaPerMs = ratePerMs;
                    } else {
                        tm->missEwmaPerMs = (tm->missEwmaPerMs * 3ULL + ratePerMs) >> 2;
                    }
                    tm->lastMissDelta = dMiss;
                    tm->lastSliceNs   = dtNs;
                    tm->sampleCnt++;
                    tm->isHog = (cfg->hogMissPerMsThresh > 0 &&
                                 tm->missEwmaPerMs >= cfg->hogMissPerMsThresh) ? 1 : 0;
                    __sync_fetch_and_add(&st->pmuSampleCnt, 1);

                    u32 pid = prev->pid;
                    if (cfg->calibHotTid && pid == cfg->calibHotTid) {
                        st->calibHotEwma = tm->missEwmaPerMs;
                        __sync_fetch_and_add(&st->calibHotSamples, 1);
                    } else if (cfg->calibHogTid && pid == cfg->calibHogTid) {
                        st->calibHogEwma = tm->missEwmaPerMs;
                        __sync_fetch_and_add(&st->calibHogSamples, 1);
                    }
                }
            }
        } else {
            __sync_fetch_and_add(&st->pmuMuxDropCnt, 1);
        }
    }

    pv->counter  = ev.counter;
    pv->enabled  = ev.enabled;
    pv->running  = ev.running;
    pv->switchNs = now;
    pv->valid    = 1;
    return 0;
}

static __always_inline bool isFavoredTask(struct task_struct *p) {
    u32 tid = p->pid;
    u8 *v = bpf_map_lookup_elem(&favoredPidMap, &tid);
    return (v && *v);
}

static __always_inline bool isHogTask(struct task_struct *p) {
    if ((p->flags & (PF_WQ_WORKER_BIT | PF_KTHREAD_BIT)) || isFavoredTask(p)) return false;
    VelaTaskMeta *tm = bpf_task_storage_get(&taskMetaMap, p, 0, 0);
    return (tm && tm->isHog);
}

static __always_inline bool gpuBurstActive(u64 now) {
    u32 zero = 0;
    VelaStats *st = bpf_map_lookup_elem(&statsMap, &zero);
    VelaConfig *cfg = bpf_map_lookup_elem(&cfgMap, &zero);
    struct HogGate *gate = bpf_map_lookup_elem(&hogGateMap, &zero);
    if (!st || !cfg || !cfg->enableThrottle) return false;
    if (gate && gate->gpuInflight > 0) return true;
    u64 ttl = cfg->gpuTtlNs;
    if (st->tsRunNs  && now >= st->tsRunNs  && (now - st->tsRunNs)  <= ttl) return true;
    if (st->tsDoneNs && now >= st->tsDoneNs && (now - st->tsDoneNs) <= ttl) return true;
    if (st->tsIoNs   && now >= st->tsIoNs   && (now - st->tsIoNs)   <= ttl) return true;
    return false;
}

SEC("struct_ops/scxVela_select_cpu")
s32 BPF_PROG(scxVela_select_cpu, struct task_struct *p, s32 prev_cpu, u64 wake_flags) {
    bool isIdle = false;
    s32 cpu = scx_bpf_select_cpu_dfl(p, prev_cpu, wake_flags, &isIdle);
    u64 now = bpf_ktime_get_ns();

    if (isIdle && (!isHogTask(p) || !gpuBurstActive(now))) {
        scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL, VELA_SLICE_FAST_NS, 0);
    }
    return cpu;
}

SEC("struct_ops/scxVela_enqueue")
void BPF_PROG(scxVela_enqueue, struct task_struct *p, u64 enq_flags) {
    u64 now = bpf_ktime_get_ns();
    VelaStats *st = getStats();
    struct HogGate *gate = getGate();

    if ((p->flags & PF_WQ_WORKER_BIT) || isFavoredTask(p)) {
        scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL, VELA_SLICE_FAST_NS, enq_flags);
        if (st) __sync_fetch_and_add(&st->fastEnqCnt, 1);
        return;
    }

    if (isHogTask(p) && gpuBurstActive(now)) {
        scx_bpf_dsq_insert(p, VELA_DSQ_HOG, VELA_SLICE_HOG_NS, enq_flags);
        if (st) __sync_fetch_and_add(&st->hogThrottleCnt, 1);
        armHogTimer(gate);
        return;
    }

    scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL, VELA_SLICE_FAST_NS, enq_flags);
}

SEC("struct_ops/scxVela_dispatch")
void BPF_PROG(scxVela_dispatch, s32 cpu, struct task_struct *prev) {
    u64 now = bpf_ktime_get_ns();
    struct HogGate *gate = getGate();
    VelaStats *st = getStats();
    if (!gpuBurstActive(now) || (gate && now < gate->allowUntilNs)) {
        if (scx_bpf_dsq_move_to_local(VELA_DSQ_HOG) && st) __sync_fetch_and_add(&st->dispMoveCnt, 1);
        return;
    }
    if (st) __sync_fetch_and_add(&st->dispParkCnt, 1);
    armHogTimer(gate);
}

SEC("struct_ops/scxVela_tick")
void BPF_PROG(scxVela_tick, struct task_struct *p) {
    u64 now = bpf_ktime_get_ns();
    struct HogGate *gate = getGate();
    if (isHogTask(p) && gpuBurstActive(now)) {
        if (!gate || now >= gate->allowUntilNs) {
            p->scx.slice = 0;
            VelaStats *st = getStats();
            if (st) __sync_fetch_and_add(&st->tickHogCnt, 1);
        }
    }
}

SEC("struct_ops.s/scxVela_init")
s32 BPF_PROG(scxVela_init) {
    struct HogGate *gate = getGate();
    if (gate) {
        bpf_timer_init(&gate->timer, &hogGateMap, 1);
        bpf_timer_set_callback(&gate->timer, hogTimerCb);
    }
    return scx_bpf_create_dsq(VELA_DSQ_HOG, -1);
}

SEC("struct_ops.s/scxVela_exit")
void BPF_PROG(scxVela_exit, struct scx_exit_info *ei) {
    struct HogGate *gate = getGate();
    if (gate) {
        bpf_timer_cancel(&gate->timer);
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
