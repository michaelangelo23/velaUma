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

## Gate G2 ? `memfd` + `io_uring` `O_DIRECT` + `/dev/udmabuf` -> RADV DMA-BUF (`[PASS]`, `2026-12-18`)
- **Hypothesis:** Sealed `memfd` (`F_SEAL_SHRINK`, `MAP_SHARED`) can be registered with `io_uring` `O_DIRECT` and exported via `/dev/udmabuf` into RADV (`VK_EXT_external_memory_dma_buf`), while PFNMAP VMAs fail GUP (`-EFAULT`), and overwritten arena slots stay GPU-coherent with zero stale bytes.
- **Live Result (`results/gateG2DmaBuf.json`, `32 MiB` = `8,192` x `4 KiB` pages, `memType=5`, `flags=0xe`, `HOST_CACHED=YES`, `dedicated=false`):**
  - `STATX_DIOALIGN`: `mem_align=4`, `offset_align=512` `[PASS]`
  - `O_DIRECT` bypass (`mincore`): **`0 / 8,192`** cached pages `[PASS]`
  - Negative GUP controls: `io_uring_register_buffers(vkMapMemory)` = **`-14 (-EFAULT)`**, `io_uring_register_buffers(udmabuf_mmap)` = **`-14 (-EFAULT)`** `[PASS]`
  - Positive GUP control: `io_uring_register_buffers(memfd)` = **`0`** `[PASS]`
  - Gen-1 zero-copy integrity (`NVMe -> memfd/udmabuf -> DMA_BUF_SYNC -> RADV copy -> verify`): **`8,192 / 8,192` pages exact** `[PASS]`
  - Gen-2 stale-GPU-cache reuse (same arena slots overwritten on NVMe + `READ_FIXED` -> same GPU buffer re-read): **`8,192 / 8,192` pages Gen-2 exact (`0` stale bytes)** `[PASS]`
- **Unit & Leak Tests:** `testCore` (`6/6` `[PASS]`, including 10x `16 MiB` `dmaArena` loop `delta=+0 KiB` + `128 MiB` slab init).

## Gate G2 Hardening & Compute-Shader L2 Coherence Re-Verification (`[PASS]`, `2026-12-18`)
- **Fixes Applied After 5-Bot Audit:**
  - `dmaArena`: added `DMA_ARENA_INIT` + `initialized` flag (safe `{0}` destroy), checked `mr.size` overflow & `vkGetBufferMemoryRequirements2` dedicated query, bounded `xioctl` `EAGAIN` retries, `DMA_BUF_SYNC_VALID_FLAGS_MASK` validation.
  - `gateG2DmaBuf`: `mincore()` before any `fadvise` on both Gen-1 & Gen-2 (`0/8192` cached), `VmFlags` `pf/io` check on PFNMAP VMAs, `DMA_BUF_SYNC_WRITE` bracketing around `READ_FIXED`, CPU verify before GPU read, `VK_QUEUE_FAMILY_FOREIGN_EXT` acquire/release + `SHADER_WRITE|TRANSFER_WRITE -> HOST_READ` barriers, sub-L2 (`256 KiB` x 4 reps) `shaders/g2ReadSum.comp` compute shader coherency test (`glslangValidator` + `spirv-val` clean), unified `goto cleanup`, strict `memcpy` aliasing.
- **Live Result (`results/gateG2DmaBuf.json`):** `Linux 6.14.0-37-generic`, `Mesa 25.0.7`, `Gen-1 (cpu=1, copy32MiB=1, compute256KiB=1)` `[PASS]`, `Gen-2 reuse (mincore=1, cpu=1, copy32MiB=1, compute256KiB_L2=1)` `[PASS]`.
- **Unit/Leak Tests (`testCore` `6/6` `[PASS]`):** `RSS 69188->69188 KiB (+0)`, `openFds 12->12 (+0)`.

## Gate G3 ? Snooped `udmabuf` (`ttm_cached`) vs `external_memory_host` vs `GTT_WC` vs `DEV_LOCAL` (`[PASS]`, `2026-12-18`)
- **Hypothesis:** Measure Vega 3 coalesced compute-read bandwidth (`64 MiB`, `shaders/g3ReadBw.comp`, `N=30` interleaved trials) + full fill/read pipeline across all 4 RADV `25.0.7` memory types (`dpm=high`, `gov=performance`); `[GO]` if `udmabuf / GTT_WC >= 80%`.
- **Live Result (`results/gateG3SnoopBw.json`, `Linux 6.14.0-37-generic`, `Mesa 25.0.7`):**
  - Path 0 `udmabuf` (`ttm_cached`, `memType=5`, `0xe`): **`34.06 GB/s`** (`95% CI [34.01, 34.07]`)
  - Path 1 `hostPtr` (`external_memory_host`, `memType=5`, `0xe`): **`33.86 GB/s`** (`95% CI [33.81, 33.90]`)
  - Path 2 `GTT_WC` (`USWC`, `memType=2`, `0x6`): **`34.73 GB/s`** (`95% CI [34.71, 34.73]`)
  - Path 3 `DEV_LOCAL` (`UMA`, `memType=0`, `0x1`): **`36.33 GB/s`** (`95% CI [36.30, 36.33]`)
  - Ratio `udmabuf / GTT_WC`: **`98.1%`** (`[PASS] GO`, zero `llama.cpp#30552` collapse)
  - Full CPU-fill/checksum + GPU-read pipeline: `udmabuf = 3.91 GB/s`, `hostPtr = 4.34 GB/s` vs `GTT_WC = 0.04 GB/s`
  - CPU read-back (`SHA-NI` proxy): `udmabuf WB = 15.06 GB/s` vs `GTT_WC USWC = 0.04 GB/s` (**`422.6x` USWC read cliff**)
- **Lesson:** `udmabuf` gives `98.1%` of `GTT_WC` GPU read speed with zero `USERPTR` HMM storms AND avoids the `422.6x` USWC CPU-read cliff for `SHA-NI`.

## Gate G3 Hardening & Dirty-Line Snoop Measurement (`[PASS]`, `2026-12-18`)
- **Fixes Applied After 5-Bot Audit:**
  - Added `VK_BUFFER_USAGE_TRANSFER_SRC_BIT` to `wcBuf` (VUID 00118) + `TRANSFER_WRITE -> COMPUTE_SHADER/SHADER_READ` barrier after copy to `devBuf`.
  - Enforced `minImportedHostPointerAlignment`, `mr.alignment`, `vkGetPhysicalDeviceExternalBufferProperties`, `vkGetBufferMemoryRequirements2` dedicated reqs, and `mlock` status logging in `initHostPtrBuf`.
  - Added `VK_QUEUE_FAMILY_FOREIGN_EXT` acquire/release for Path 0 (`udmabuf`), explicit `outSum` clearing + distinct per-path & per-trial seeds, end timestamp before visibility barrier, rotated trial order `(t+k)&3`, paired per-trial ratio CI, and decision-derived verdict.
  - Replaced mixed fill+read with pure write-only `fillWriteOnly` (register checksum) and added separate **dirty-line (`CPU write -> GPU read`)** measurements alongside clean GPU-only and scalar CPU read-back.
- **Live Result (`results/gateG3SnoopBw.json`, `N=30` balanced GPU / `N=15` dirty-line & pipeline):**
  - Clean GPU-only (`64 MiB`): `udmabuf = 34.14` (`mean 34.28`, `CI [34.16, 34.40]`), `hostPtr = 33.93`, `GTT_WC = 34.78`, `DEV_LOCAL = 36.37 GB/s`; paired `udmabuf/GTT_WC` ratio **`98.2%` med (`95% CI [98.2%, 98.9%]`, `[PASS] GO`)**.
  - Write-only CPU fill: `udmabuf = 8.05`, `hostPtr = 7.91`, `GTT_WC = 11.64 GB/s`.
  - Dirty-line GPU read (`CPU write -> GPU read`): `udmabuf = 19.47`, `hostPtr = 22.11`, `GTT_WC = 34.78 GB/s`.
  - End-to-end fill+GPU: `udmabuf = 4.78`, `hostPtr = 5.23`, `GTT_WC = 8.42 GB/s`.
  - Scalar CPU read-back: `udmabuf WB = 14.93 GB/s` vs `GTT_WC USWC = 0.04 GB/s` (**`412.7x` USWC read cliff**).
- **Lesson:** For `velaUma`'s NVMe `O_DIRECT` -> `SHA-NI` read -> GPU read path, CPU `SHA-NI` only reads clean NVMe-filled lines (avoiding both the `412.7x` USWC CPU-read cliff AND the dirty-line snoop penalty), keeping GPU reads near `34.14 GB/s` (`98.2%`).
- **Final G3 Verification Patch (`VUID 02806` + collision-free hash + dirty-line CI):**
  - Removed `VkMemoryDedicatedAllocateInfo` from `HOST_ALLOCATION_BIT_EXT` (`VUID 02806` compliant), replaced fill hash with collision-free odd multiplier mix, and added paired dirty-line ratio CI (`55.1%` med, `CI [52.2%, 63.5%]`).
  - Clean GPU-only (`N=30`): `udmabuf = 34.10` (`CI [34.14, 34.40]`), `hostPtr = 33.99`, `GTT_WC = 34.76`, `DEV_LOCAL = 36.36 GB/s`; paired clean ratio CI **`[98.2%, 98.9%]` (`GO`)**.
  - Scalar CPU read-back: `udmabuf WB = 14.77 GB/s` vs `GTT_WC USWC = 0.04 GB/s` (`414.3x` cliff).
- **Final G3 Verification Run (`49/49` distinct checksums + `"criterion": "clean-snoop"`):**
  - Clean GPU-only (`N=30` balanced): `udmabuf = 34.17` (`mean 34.30`, `CI [34.18, 34.42]`), `hostPtr = 33.97`, `GTT_WC = 34.79`, `DEV_LOCAL = 36.34 GB/s`; paired clean ratio **`98.2%` med (`CI [98.2%, 98.9%]`, `GO`)**.
  - Dirty-line GPU read (`N=15`): `udmabuf = 19.24`, `hostPtr = 24.30`, `GTT_WC = 34.62 GB/s` (paired dirty ratio **`55.5%` med, `CI [52.9%, 64.0%]`**).
  - Scalar CPU read-back: `udmabuf WB = 14.97 GB/s` vs `GTT_WC USWC = 0.04 GB/s` (`413.8x` cliff).

## Gate G4 ? Exact Shader Math, ACO `v_pk_fma_f16` ISA & Throughput (`[PASS]`, `2026-12-18`)
- **Hypothesis:** Verify 0 bit-error INT32 parity across `INT8->FP32` (`v_fma_f32`), `INT8->4x FP16x2` (`v_pk_fma_f16`), and native `INT4->1x FP16x2` (`v_pk_fma_f16`), audit ACO ISA (`VK_KHR_pipeline_executable_properties`), and measure `Q=1` stream vs `Q=8` LDS-tiled batch `128-d` throughput (AoS layout on `udmabuf`).
- **Live Result (`results/gateG4Shader.json`, `N=20` balanced trials, `dpm=high`, `gov=performance`):**
  - **Exactness (`0` errors):** `262,144` exhaustive `INT8` checks (`65,536` pairs x 2 lanes x 2 kernels) `[PASS]`, `INT8` `K=31,32,33,128` extrema+random `[PASS]`, `INT4` exhaustive `256` pairs x 8 lanes + `K=31,32,33,128` extrema `[PASS]`, `24,576` `128-d Q=8` batch dots `[PASS]`.
  - **ACO ISA & Spills:**
    - `INT8_FP32`: `VGPRs=18`, `SGPRs=10`, `LDS=4096 B`, `spills=0 B`, `v_fma_f32=1`
    - `INT8_FP16x2`: `VGPRs=110`, `SGPRs=12`, `LDS=4096 B`, `spills=0 B`, `v_pk_fma_f16=1`, `v_fma_mix=0`
    - `INT4_FP16x2`: `VGPRs=34`, `SGPRs=12`, `LDS=2048 B`, `spills=0 B`, `v_pk_fma_f16=1`, `v_fma_mix=0`
  - **Throughput (`128-d` AoS on `udmabuf`):**
    - `INT8_FP32`: Stream Q=1 **`9.20 GMAC/s`** | Batch Q=8 **`40.47 GMAC/s`** (`CI [40.45, 40.53]`)
    - `INT8_FP16x2`: Stream Q=1 **`8.36 GMAC/s`** | Batch Q=8 **`27.37 GMAC/s`** (`CI [27.30, 27.42]`)
    - `INT4_FP16x2`: Stream Q=1 **`15.83 GMAC/s`** | Batch Q=8 **`79.20 GMAC/s`** (`CI [78.95, 79.58]`, **`1.96x`** over `INT8_FP32`, **`2.89x`** over `INT8_FP16x2`)
- **Lesson:** Empirical silicon confirms `claude`'s audit: for `INT8` reranking, exact `INT8_FP32` beats 4-way `INT8_FP16x2` (`40.47` vs `27.37 GMAC/s`, `18` vs `110` VGPRs), while native `INT4_FP16x2` with `v_pk_fma_f16` wins decisively (`79.20 GMAC/s`, `34` VGPRs, `2x` less DDR4 traffic).
- **Final G4 Verification Run (`N=24` counterbalanced, `FOREIGN_EXT` + `dmaArenaSync` + exact stat parsing + 4-lane INT8 + stream/batch tail oracle):**
  - ACO ISA (`0` spills): `INT8_FP32` (`VGPRs=20`, `SGPRs=16`, `subgrp/SIMD=4`, `v_fma_f32`), `INT8_FP16x2` (`VGPRs=84`, `SGPRs=16`, `subgrp/SIMD=3`, `v_pk_fma_f16`), `INT4_FP16x2` (`VGPRs=36`, `SGPRs=16`, `subgrp/SIMD=7`, `v_pk_fma_f16`).
  - Exactness (`0` errors): `524,288` exhaustive INT8 checks (`65,536` pairs x 4 lanes x 2 kernels), `K=31,32,33,128` extrema+random, INT4 `256` pairs x 8 lanes, poisoned Stream Q=1 & Batch Q=8 sampled+tail oracle.
  - Throughput (`128-d` AoS on `udmabuf`): `INT8_FP32` **`9.05`** / **`41.28 GMAC/s`** (`CI [41.19, 41.48]`), `INT8_FP16x2` **`7.63`** / **`26.78 GMAC/s`** (`CI [26.69, 26.98]`), `INT4_FP16x2` **`17.18`** / **`82.98 GMAC/s`** (`CI [82.20, 83.49]`, **`2.01x`** over `INT8_FP32`, **`3.10x`** over `INT8_FP16x2`).
- **Final G4 Verification Patch (`(t/6)&1` 6x2 crossed counterbalancing + full 128-vector tail oracle + `statMask==0x1F` + `dbBytes` bounds):**
  - Throughput (`N=24` crossed `6x2` AoS trials): `INT8_FP32` **`9.47`** / **`40.27 GMAC/s`** (`CI [40.26, 40.56]`), `INT8_FP16x2` **`8.11`** / **`27.40 GMAC/s`** (`CI [27.23, 27.41]`), `INT4_FP16x2` **`17.24`** / **`81.05 GMAC/s`** (`CI [80.23, 81.92]`, **`2.01x`** over `INT8_FP32`).
