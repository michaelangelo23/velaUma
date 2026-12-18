# Problems & Resolution Log

## 1. Scheduler Scope Conflict (`full SCX` vs `SCX_OPS_SWITCH_PARTIAL`) -- `[RESOLVED in Gate G5]`
- **Symptom:** Original proof specified full SCX switching while plan specified `SCX_OPS_SWITCH_PARTIAL` alongside throttling background `SCHED_OTHER` streaming hogs.
- **Root Cause:** Under `SCX_OPS_SWITCH_PARTIAL`, un-tagged `SCHED_OTHER` tasks stay on EEVDF and cannot be throttled by `scx_vela`.
- **Measured Resolution (`Gate G5`):** Implemented full SCX switching (`SCX_OPS_ENQ_LAST`, exempting `PF_WQ_WORKER | PF_IO_WORKER | PF_KTHREAD` and fast-pathing `sshd` + `favoredPidMap` TIDs), recovering `+52.48%` GPU bandwidth with clean `SCX_EXIT_UNREG` (`64`).

## 2. Non-Root RAPL Read Permission -- `[RESOLVED in Phase 4]`
- **Symptom:** `/sys/class/powercap/intel-rapl:0/energy_uj` (AMD RAPL-compatible `powercap` driver interface on `zero`) is `0400 root:root` (Platypus mitigation).
- **Measured Resolution (`Phase 4`):** Confirmed `/sys/class/powercap/intel-rapl:0/name == package-0` (`max_energy_range_uj = 65,532,610,987 uJ`) and read wrap-safe package energy directly under `sudo ./build/benchPhase4Ablate` (`336.26 mJ/q` `A1` -> `63.71 mJ/q` `A5`).

## 3. Linux 6.14 `sched_ext` Lacks `bpf_perf_event_read_value` -- `[RESOLVED in Gate G5]`
- **Symptom:** Calling `bpf_perf_event_read_value` inside `scx` `struct_ops` hooks fails BPF verification on kernel `6.14` (`kernel/sched/ext.c#L5537`).
- **Measured Resolution (`Gate G5`):** Companion `tp_btf/sched_switch` reads `PERF_EVENT_ARRAY` (`BPF_F_CURRENT_CPU`) into `BPF_MAP_TYPE_TASK_STORAGE` (`63` vs `18162 misses/ms`, `0` mux drops) with `onPmuOverflow` attached as a same-task fallback for unswitched CPU-bound hogs (`0` overflow triggers needed in the final 3-DSQ Gate G5 run because `1 ms`/`250 us` slicing regularly preempted hogs).

## 4. `G4` `INT8 x INT8` Throughput vs Plain Exact `FP32` -- `[RESOLVED]`
- **Symptom:** Theoretical estimates (`~96 GMAC/s` for 4-way `INT8_FP16x2` vs `~192 GMAC/s` for exact `INT8_FP32` vs `~384 GMAC/s` for `INT4_FP16x2`) predicted 4-way `INT8_FP16x2` would be slower than `INT8_FP32`.
- **Measured Resolution (`Gate G4`, `results/gateG4Shader.json`):** Confirmed on live Vega 3 (`128-d` AoS, `Q=8` batch, DDR4/layout-bounded): `INT8_FP32` (`40.27 GMAC/s`, `20` VGPRs) beats 4-way `INT8_FP16x2` (`27.40 GMAC/s`, `84` VGPRs), while native `INT4_FP16x2` wins (`81.05 GMAC/s`, `36` VGPRs, `7` subgroups/SIMD, `2x` less DDR4 traffic).

## 5. `G3` RADV 25.0.7 `DEVICE_LOCAL` vs `GTT_WC` Label Mismatch -- `[RESOLVED]`
- **Symptom:** On Mesa 25.0.7 RADV, `DEVICE_LOCAL` maps to the `256 MiB` UMA VRAM carve-out, while USWC is `GTT_WC` (`HOST_VISIBLE | HOST_COHERENT`, non-`HOST_CACHED`).
- **Measured Resolution (`Gate G3`, `results/gateG3SnoopBw.json`):** Benchmarked all 4 paths separately (`DEV_LOCAL` `36.34`, `GTT_WC` `34.79`, `udmabuf` `34.17`, `hostPtr` `33.97 GB/s`); `udmabuf` achieves `98.18%` clean-snoop parity while avoiding the `>400x` USWC CPU-read cliff.
