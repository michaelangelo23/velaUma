# Problems & Resolution Log

## 1. Scheduler Scope Conflict (`full SCX` vs `SCX_OPS_SWITCH_PARTIAL`)
- **Symptom:** Original proof specified full SCX switching while plan specified `SCX_OPS_SWITCH_PARTIAL` alongside throttling background `SCHED_OTHER` streaming hogs.
- **Root Cause:** Under `SCX_OPS_SWITCH_PARTIAL`, un-tagged `SCHED_OTHER` tasks stay on EEVDF and cannot be throttled by `scx_vela`.
- **Planned Resolution:** In Gate `G5` / Phase 3, either explicitly enroll benchmark background hogs into `SCHED_EXT` (keeping `sshd`/kworkers on EEVDF), or use full SCX with `sshd`/`PF_WQ_WORKER` fast-pathed.

## 2. Non-Root RAPL Read Permission
- **Symptom:** `/sys/class/powercap/intel-rapl:0/energy_uj` is `0400 root:root` (Platypus mitigation).
- **Planned Resolution:** Read RAPL joules via a locked-down root probe or `sudo` during ablation sweeps.

## 3. Linux 6.14 `sched_ext` Lacks `bpf_perf_event_read_value`
- **Symptom:** Calling `bpf_perf_event_read_value` inside `scx` `struct_ops` hooks fails BPF verification on kernel `6.14` (`kernel/sched/ext.c#L5537`).
- **Resolution:** Read per-CPU `PERF_EVENT_ARRAY` (`BPF_F_CURRENT_CPU`) inside a companion GPL `tp_btf/sched_switch` program, attribute L2-miss delta to `prev`, stash in `BPF_MAP_TYPE_TASK_STORAGE`, and read from `scxVela`.

## 4. `G4` `INT8 x INT8` Throughput vs Plain Exact `FP32`
- **Symptom:** 4-way balanced-4-bit `v_pk_fma_f16` (`HH/HL/LH/LL`) yields ~96 GMAC/s vs ~192 GMAC/s for plain `FP32` FMA (which is already bit-exact for `INT8 x INT8` up to 1,024 terms: `2^24 / 16384 = 1024`).
- **Resolution:** Benchmark `INT8->FP32`, `INT8->4x FP16x2`, and native balanced `INT4->1x FP16x2` (~384 GMAC/s, 2x FP32 + 2x less DDR4 bytes) side-by-side in Gate `G4` and select the empirical winner.

## 5. `G3` RADV 25.0.7 `DEVICE_LOCAL` vs `GTT_WC` Label Mismatch
- **Symptom:** On Mesa 25.0.7 RADV, `DEVICE_LOCAL` maps to the `256 MiB` UMA VRAM carve-out, while USWC is `GTT_WC` (`HOST_VISIBLE | HOST_COHERENT`, non-`HOST_CACHED`).
- **Resolution:** Benchmark and report all 4 memory types separately in Gate `G3`.
