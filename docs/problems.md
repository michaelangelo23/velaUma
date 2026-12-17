# Problems & Resolution Log

## 1. Scheduler Scope Conflict (`full SCX` vs `SCX_OPS_SWITCH_PARTIAL`)
- **Symptom:** Original proof specified full SCX switching while plan specified `SCX_OPS_SWITCH_PARTIAL` alongside throttling background `SCHED_OTHER` streaming hogs.
- **Root Cause:** Under `SCX_OPS_SWITCH_PARTIAL`, un-tagged `SCHED_OTHER` tasks stay on EEVDF and cannot be throttled by `scx_vela`.
- **Planned Resolution:** In Gate `G5` / Phase 3, either explicitly enroll benchmark background hogs into `SCHED_EXT` (keeping `sshd`/kworkers on EEVDF), or use full SCX with `sshd`/`PF_WQ_WORKER` fast-pathed.

## 2. Non-Root RAPL Read Permission
- **Symptom:** `/sys/class/powercap/intel-rapl:0/energy_uj` is `0400 root:root` (Platypus mitigation).
- **Planned Resolution:** Read RAPL joules via a locked-down root probe or `sudo` during ablation sweeps.
