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
