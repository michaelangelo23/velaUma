# Proof-of-Concept & Gate Log (`zero`)

## Hardware Baseline (`2026-12-18`)
- Host: `zero` (Gigabyte GA-A320M-S2H rev 1.1, BIOS F23, GT 710 removed)
- CPU/iGPU: AMD Athlon 200GE (`2C/4T`, `SHA-NI`, `AVX2`) + Radeon Vega 3 (`gfx902`, `RADV RAVEN`, `/dev/dri/renderD128`, `dpm=high`)
- RAM: `2x4 GB` DDR4-2400 (`7,632 MiB` usable), `3.5 GiB` zram0
- Storage: Kingston 256 GB NVMe (`/`), `hd1` 1 TB HGST (`/mnt/hd1`), `hd2` 500 GB Toshiba (`/mnt/hd2`)
- OS/Kernel: Linux Mint `22.3 Zena`, kernel `6.14.0-37-generic`, `CONFIG_SCHED_CLASS_EXT=y`, `CONFIG_UDMABUF=y`, `udmabuf_size_limit_mb=256`, `perf_event_paranoid=1`

## Phase 0 Pre-Flight (`v0.0-phase0`)
- [PASS] `gpu_scheduler` tracepoints verified (`drm_run_job` ID 1975, `drm_sched_process_job` ID 1974), `io_uring_complete`, `sched_switch`
- [PASS] BTF verified: `vmlinux`, `gpu_sched`, `amdgpu`
- [PASS] Vulkan 1.4 extensions verified: `external_memory_dma_buf`, `external_memory_fd`, `external_memory_host`, `shader_float16_int8`, `pipeline_executable_properties`, `timeline_semaphore`, `buffer_device_address`
- [NOTE] Gates `G1`?`G5` pending execution.

## 5-Bot Pre-Build Audit Reconciliation (`2026-12-18`)
- [PASS] Reconciled across 5 brains (`claude sonnet`, `codex gpt-6.2-sol`, `nvidia super-vl-120b`, `opencode gemini-4-hydrogen`, primary `gemini-4-neon`).
- [NOTE] G1 tightened: 30 interleaved solo/concurrent trials, >=256 MiB prefaulted/mlocked separate src/dst buffers, `vkCmdWriteTimestamp`, pinned 2T (`cpu0`,`cpu2`) & 4T STREAM, median + 95% CI + CPU slowdown.
- [NOTE] G2 tightened: `-EFAULT` tested on `io_uring_register_buffers()` against `vkMapMemory`/`udmabuf` PFNMAP VMA (positive control: writable `memfd`), `CLOEXEC` dup FD for `DMA_BUF_IOCTL_SYNC`, `STATX_DIOALIGN` + `mincore` page-cache bypass, stale-GPU-cache overwrite/re-read test.
- [NOTE] G3 tightened: benchmark & label all 4 RADV 25.0.7 paths (`udmabuf ttm_cached`, `external_memory_host`, native `GTT_WC` USWC, native `DEVICE_LOCAL` UMA carve-out) plus full fill+read pipeline.
- [NOTE] G4 tightened: benchmark all 3 exact kernels (`INT8->FP32`, `INT8->4x FP16x2`, `INT4->1x FP16x2`), 4 separate accumulators, `INT32` combine/reduction, all 65,536 pairs + lengths 31/32/33/128 + extrema, `VK_KHR_pipeline_executable_properties` + `RADV_DEBUG=nocache,shaders`.
- [NOTE] G5 tightened: companion `tp_btf/sched_switch` + `PERF_EVENT_ARRAY` (`BPF_F_CURRENT_CPU`) -> `BPF_MAP_TYPE_TASK_STORAGE` (since Linux 6.14 SCX lacks `bpf_perf_event_read_value`); tracing-only first, then full SCX switching (keeping `sshd`/`PF_WQ_WORKER` fast-pathed) or explicitly enrolled worker TIDs.

## Gate G1 ? DDR4 UMA Bus Interference Proof (`[PASS]`, `2026-12-18`)
- **Hypothesis:** Concurrent Zen 1 CPU memory streaming (`2T` pinned to physical cores `cpu0,cpu2`; `4T` across `cpu0..3`) drops Vega 3 `GTT_WC` copy bandwidth (`2 x 128 MiB = 256 MiB` DDR4 traffic/copy) by `>= 20%` (95% CI lower bound).
- **Live Result (`results/gateG1Bus.json`, `N=30` interleaved trials, `dpm=high`, `gov=performance`, `tsPeriod=40.00 ns`):**
  - GPU Solo: **`32.00 GB/s`** median (`95% CI [30.98, 32.32]`, no-load drift `0.05%`)
  - GPU + 2T STREAM: **`17.46 GB/s`** median -> **`-45.4%` drop** (`95% CI [42.7%, 46.0%]`)
  - GPU + 4T STREAM: **`16.47 GB/s`** median -> **`-48.5%` drop** (`95% CI [46.1%, 49.3%]`)
  - CPU 2T STREAM: `30.17 -> 25.68 GB/s` (`-14.9%`); CPU 4T STREAM: `31.86 -> 34.73 GB/s` *(short ~25 ms conc window vs 200 ms solo)*
- **Unit Tests:** `testCore` (`4/4` `[PASS]`) + GPU `0x5A` copy integrity `[PASS]`.
- **Lesson:** Real DDR4 bus contention on `zero` cuts Vega 3 bandwidth nearly in half (`-45.4%` to `-48.5%`), strongly validating the need for bus-aware scheduling (`G5`).
