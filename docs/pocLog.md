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
- [PASS] All Phase 0 Gates `G1`-`G5` complete (`[PASS]`).

## 5-Bot Pre-Build Audit Reconciliation (`2026-12-18`)
- [PASS] Reconciled across 5 brains (`claude sonnet`, `codex gpt-6.2-sol`, `nvidia super-vl-120b`, `opencode gemini-4-hydrogen`, primary `gemini-4-neon`).
- [NOTE] G1 tightened: 30 interleaved solo/concurrent trials, >=256 MiB prefaulted/mlocked separate src/dst buffers, `vkCmdWriteTimestamp`, pinned 2T (`cpu0`,`cpu2`) & 4T STREAM, median + 95% CI + CPU slowdown.
- [NOTE] G2 tightened: `-EFAULT` tested on `io_uring_register_buffers()` against `vkMapMemory`/`udmabuf` PFNMAP VMA (positive control: writable `memfd`), `CLOEXEC` dup FD for `DMA_BUF_IOCTL_SYNC`, `STATX_DIOALIGN` + `mincore` page-cache bypass, stale-GPU-cache overwrite/re-read test.
- [NOTE] G3 tightened: benchmark & label all 4 RADV 25.0.7 paths (`udmabuf ttm_cached`, `external_memory_host`, native `GTT_WC` USWC, native `DEVICE_LOCAL` UMA carve-out) plus full fill+read pipeline.
- [NOTE] G4 tightened: benchmark all 3 exact kernels (`INT8->FP32`, `INT8->4x FP16x2`, `INT4->1x FP16x2`), 4 separate accumulators, `INT32` combine/reduction, all 65,536 pairs + lengths 31/32/33/128 + extrema, `VK_KHR_pipeline_executable_properties` + `RADV_DEBUG=nocache,shaders`.
- [NOTE] G5 tightened: companion `tp_btf/sched_switch` + `PERF_EVENT_ARRAY` (`BPF_F_CURRENT_CPU`) -> `BPF_MAP_TYPE_TASK_STORAGE` (since Linux 6.14 SCX lacks `bpf_perf_event_read_value`); tracing-only first, then full SCX switching (keeping `sshd`/`PF_WQ_WORKER` fast-pathed) or explicitly enrolled worker TIDs.

## Gate G1 - DDR4 UMA Bus Interference Proof (`[PASS]`, `2026-12-18`)
- **Hypothesis:** Concurrent Zen 1 CPU memory streaming (`2T` pinned to physical cores `cpu0,cpu2`; `4T` across `cpu0..3`) drops Vega 3 `GTT_WC` copy bandwidth (`2 x 128 MiB = 256 MiB` DDR4 traffic/copy) by `>= 20%` (95% mean CI lower bound).
- **Live Result (`results/gateG1Bus.json`, `N=30` interleaved trials, `dpm=high`, `gov=performance`, `tsPeriod=40.00 ns`):**
  - GPU Solo: **`32.004 GB/s`** median (no-load drift **`0.021%`**)
  - GPU + 2T STREAM: **`17.854 GB/s`** median -> **`-44.23%` drop** (`95% mean CI [42.15%, 45.24%]`)
  - GPU + 4T STREAM: **`16.475 GB/s`** median -> **`-48.55%` drop** (`95% mean CI [46.42%, 49.22%]`)
  - CPU 2T STREAM: `29.509 -> 25.695 GB/s` (`-12.9%`); CPU 4T STREAM: `31.521 -> 34.728 GB/s` *(short ~25 ms conc window vs 200 ms solo)*
  - *(Historical Run 1 prior to `testCore` expansion measured `32.00 / 17.46 (-45.4%) / 16.47 (-48.5%)`, `0.05%` drift.)*
- **Unit Tests:** `testCore` (`4/4` at `v0.1-gate-g1`, expanded to `6/6` at `v0.2-gate-g2`, `[PASS]`) + GPU `0x5A` copy integrity `[PASS]`.
- **Lesson:** Real DDR4 bus contention on `zero` cuts Vega 3 bandwidth nearly in half (`-44.23%` to `-48.55%`), strongly validating the need for bus-aware scheduling (`G5`).

## Gate G2 - `memfd` + `io_uring` `O_DIRECT` + `/dev/udmabuf` -> RADV DMA-BUF (`[PASS]`, `2026-12-18`)
- **Hypothesis:** Sealed `memfd` (`F_SEAL_SHRINK`, `MAP_SHARED`) can be registered with `io_uring` `O_DIRECT` and exported via `/dev/udmabuf` into RADV (`VK_EXT_external_memory_dma_buf`), while PFNMAP VMAs fail GUP (`-EFAULT`), and overwritten arena slots stay GPU-coherent with zero stale bytes.
- **Hardening Applied (`b948e90` -> `da8bbea`):**
  - `dmaArena`: `DMA_ARENA_INIT` + `initialized` flag, checked `mr.size` overflow & `vkGetBufferMemoryRequirements2`, bounded `xioctl` (`rc >= 0`), `DMA_BUF_SYNC_VALID_FLAGS_MASK`.
  - `gateG2DmaBuf`: `mincore()` before any `fadvise` AND post-`READ_FIXED` on both Gen-1 & Gen-2 (`0/8192` cached), `VmFlags` `pf/io` check on PFNMAP VMAs, `DMA_BUF_SYNC_WRITE` bracketing around `READ_FIXED` (always closed on error), `DMA_BUF_SYNC_READ` with checked `END` around CPU verify, `VK_QUEUE_FAMILY_FOREIGN_EXT` acquire/release + `SHADER_WRITE|TRANSFER_WRITE -> HOST_READ` barriers + checked `vkInvalidateMappedMemoryRanges()`, sub-L2 (`256 KiB` x 4 reps) `shaders/g2ReadSum.comp` compute shader coherency test, strict `memcpy` aliasing.
- **Live Result (`results/gateG2DmaBuf.json`, `32 MiB` = `8,192` x `4 KiB` pages, `Linux 6.14.0-37-generic`, `Mesa 25.0.7`, `memType=5`, `flags=0xe`, `HOST_CACHED=YES`, `dedicated=false`):**
  - `STATX_DIOALIGN`: `mem_align=4`, `offset_align=512` `[PASS]`
  - `O_DIRECT` bypass (`mincore` post-write & post-read): **`0 / 8,192`** cached pages in both Gen-1 & Gen-2 `[PASS]`
  - Negative GUP controls: `io_uring_register_buffers(vkMapMemory)` = **`-14 (-EFAULT, pfn=1)`**, `io_uring_register_buffers(udmabuf_mmap)` = **`-14 (-EFAULT, pfn=1)`** `[PASS]`
  - Positive GUP control: `io_uring_register_buffers(memfd)` = **`0`** `[PASS]`
  - Gen-1 zero-copy integrity (`cpu=1`, `copy32MiB=1`, `compute256KiB=1`): **`8,192 / 8,192` pages exact** `[PASS]`
  - Gen-2 stale-GPU-cache reuse (`mincore=1`, `cpu=1`, `copy32MiB=1`, `compute256KiB_L2=1`): **`8,192 / 8,192` pages Gen-2 exact (`0` stale bytes)** `[PASS]`
- **Unit/Leak Tests (`testCore` `6/6` `[PASS]`):** `RSS 69224->69224 KiB (+0)`, `openFds 12->12 (+0)` across 10x `16 MiB` `dmaArena` loop + `128 MiB` slab init + live `START`-only sync rejection.

## Gate G3 - Snooped `udmabuf` (`ttm_cached`) vs `external_memory_host` vs `GTT_WC` vs `DEV_LOCAL` (`[PASS]`, `2026-12-18`)
- **Hypothesis:** Measure Vega 3 coalesced compute-read bandwidth (`64 MiB`, `shaders/g3ReadBw.comp`, `N=30` balanced `(t+k)&3` trials, `dpm=high`, `gov=performance`) across all 4 RADV `25.0.7` memory domains plus write-only CPU fill, dirty-line (`CPU write -> GPU read`), and scalar CPU read-back; `[GO]` if paired `udmabuf / GTT_WC` clean-snoop 95% mean CI lower bound `>= 80%`.
- **Hardening Applied (`6e99559` -> `fdcf85c`):**
  - Fixed `wcBuf` `TRANSFER_SRC` (VUID `00118`) + `devBuf` post-copy barrier, removed `VkMemoryDedicatedAllocateInfo` from `HOST_ALLOCATION_BIT_EXT` (VUID `02806`), checked `minImportedHostPointerAlignment` & `mlock`, added `FOREIGN_EXT` acquire/release for Path 0, cleared `outSum` per dispatch, `49/49` distinct non-linear fill hashes, separate `fillWriteOnly` (zero USWC reads) vs `dirtyGpu` vs scalar `cpuReadChecksum`, and `"criterion": "clean-snoop"` in JSON.
- **Final Verified Result (`results/gateG3SnoopBw.json`, `N=30` GPU-only / `N=15` dirty-line & pipeline, `CI` = 95% CI around mean):**
  - Clean GPU-only (`64 MiB`):
    - Path 0 `udmabuf` (`ttm_cached`, `memType=5`, `0xe`): **`34.165 GB/s`** med (`mean 34.300`, `CI [34.181, 34.419]`)
    - Path 1 `hostPtr` (`external_memory_host`, `memType=5`, `0xe`, `mlocked=true`): **`33.969 GB/s`** med (`mean 33.952`, `CI [33.917, 33.986]`)
    - Path 2 `GTT_WC` (`USWC`, `memType=2`, `0x6`): **`34.793 GB/s`** med (`mean 34.800`, `CI [34.782, 34.819]`)
    - Path 3 `DEV_LOCAL` (`UMA`, `memType=0`, `0x1`): **`36.338 GB/s`** med (`mean 36.336`, `CI [36.309, 36.362]`)
    - Paired clean `udmabuf / GTT_WC` ratio: **`98.18%`** med (`mean 98.56%`, **`CI [98.25%, 98.87%]`**, `[PASS]` **`GO`** under `clean-snoop` criterion).
  - Write-only CPU fill (`N=15`): `udmabuf = 7.426`, `hostPtr = 7.236`, `GTT_WC = 9.361 GB/s`.
  - Dirty-line GPU read (`CPU write -> GPU read`, `N=15`): `udmabuf = 19.236`, `hostPtr = 24.301`, `GTT_WC = 34.621 GB/s` (paired dirty ratio **`55.51%` med**, `CI [52.95%, 64.03%]`).
  - End-to-end fill+GPU (`N=15`): `udmabuf = 4.535`, `hostPtr = 5.013`, `GTT_WC = 7.149 GB/s`.
  - Scalar CPU read-back (`N=15`): `udmabuf WB = 14.973 GB/s` vs `GTT_WC USWC = 0.036 GB/s` (**`~415.9x`** from rounded JSON; `413.8x` unrounded trial ratio).
  - *(Historical initial drafts prior to `fdcf85c` reported `34.06`/`34.14` GB/s and `3.91 GB/s` mixed fill+read.)*
- **Lesson:** `udmabuf` hits `98.2%` of `GTT_WC` on clean GPU reads (the NVMe `O_DIRECT` -> read-only `SHA-NI` -> GPU path) while avoiding the `>400x` USWC CPU-read cliff; dirty CPU-written cache lines carry a real `~45%` snoop penalty (`19.24 GB/s`).

## Gate G4 - Exact Shader Math, ACO `v_pk_fma_f16` ISA & Throughput (`[PASS]`, `2026-12-18`)
- **Hypothesis:** Verify `0` bit-error `INT32` parity across `INT8->FP32` (`v_fma_f32`), `INT8->4x FP16x2` (`v_pk_fma_f16`), and native `INT4->1x FP16x2` (`v_pk_fma_f16`), audit ACO ISA (`VK_KHR_pipeline_executable_properties`), and measure `Q=1` stream vs `Q=8` LDS-tiled batch `128-d` throughput (`AoS` layout on `udmabuf`).
- **Hardening Applied (`559bf3b` -> `d6e8df2`):**
  - Added `dmaArenaSync` (`WRITE` & tight `READ`) + `VK_EXT_queue_family_foreign` acquire/release in `dispatchG4`, exact `strcmp` stat parsing (`statMask == 0x1F`, `vgprs > 0 && sgprs > 0`, `0` spills/scratch), XOR-8 `decodeSigned4` (no signed-shift UB), host dispatch bounds (`nVecs * kWords * 4 <= dbBytes`, `kWords <= 32`, `nQueries <= 8`), poisoned `outBuf` + full `0..511` / strided / `N-128..N-1` tail oracle checks on both Stream `Q=1` & Batch `Q=8`, and fully crossed `6x2` counterbalanced schedule (`(t/6)&1`, `N=24`).
- **Final Verified Result (`results/gateG4Shader.json`, `N=24` crossed `6x2` trials, `CI` = 95% CI around mean):**
  - **Exactness (`0` errors):** `524,288` exhaustive `INT8` checks (`65,536` pairs x 4 byte lanes x 2 kernels), `INT8` `K=31,32,33,128` extrema+random, `INT4` `256` pairs x 8 nibble lanes + `K=31,32,33,128` extrema, plus Stream `Q=1` & Batch `Q=8` oracle with full 128-vector tail `[PASS]`.
  - **ACO ISA & Spills (`statMask=0x1F`, `spilledVgprs=0`, `spilledSgprs=0`, `scratch=0`):**
    - `INT8_FP32`: `VGPRs=20`, `SGPRs=16`, `LDS=4096 B`, `subgroups/SIMD=4`, `v_fma_f32=1`
    - `INT8_FP16x2`: `VGPRs=84`, `SGPRs=16`, `LDS=4096 B`, `subgroups/SIMD=3`, `v_pk_fma_f16=1`, `v_fma_mix=0`
    - `INT4_FP16x2`: `VGPRs=36`, `SGPRs=16`, `LDS=2048 B`, `subgroups/SIMD=7`, `v_pk_fma_f16=1`, `v_fma_mix=0`
  - **Throughput (`128-d` AoS on `udmabuf`):**
    - `INT8_FP32`: Stream `Q=1` **`9.472 GMAC/s`** (`CI [9.401, 9.545]`) | Batch `Q=8` **`40.268 GMAC/s`** (`CI [40.260, 40.555]`)
    - `INT8_FP16x2`: Stream `Q=1` **`8.108 GMAC/s`** (`CI [7.942, 8.192]`) | Batch `Q=8` **`27.398 GMAC/s`** (`CI [27.234, 27.409]`)
    - `INT4_FP16x2`: Stream `Q=1` **`17.244 GMAC/s`** (`CI [17.002, 17.438]`) | Batch `Q=8` **`81.054 GMAC/s`** (`CI [80.231, 81.920]`, **`2.01x`** over `INT8_FP32`, **`2.96x`** over `INT8_FP16x2`)
  - *(Historical pre-fix runs prior to `d6e8df2` reported `Pre-Sched VGPRs` `18/110/34` due to substring matching and `79.20`/`82.98 GMAC/s` before crossed `6x2` counterbalancing.)*
- **Lesson:** Empirical silicon confirms `claude`'s audit: for `INT8` reranking, exact `INT8_FP32` beats 4-way `INT8_FP16x2` (`40.27` vs `27.40 GMAC/s`, `20` vs `84` VGPRs), while native `INT4_FP16x2` with `v_pk_fma_f16` wins decisively (`81.05 GMAC/s`, `36` VGPRs, `7` subgroups/SIMD, `2x` less DDR4 traffic).

## Gate G5 (v1.0.0 snapshot; see v2.0 below for current results) - `sched_ext` (`scxVela`) + `tp_btf` + PMU Task Storage (`[PASS]`, `2026-12-18`)
- **Hypothesis:** A companion `tp_btf/sched_switch` + `PERF_EVENT_ARRAY` (`BPF_F_CURRENT_CPU`) + same-task `perf_event` overflow probe can classify high cache-miss STREAM hogs (`BPF_MAP_TYPE_TASK_STORAGE`) with negligible tracing overhead, and full `sched_ext` (`scxVela` with `SCX_OPS_ENQ_LAST` + work-conserving 3-DSQ `FAST/NORM/HOG` + `bpf_timer` pacing) recovers Vega 3 bandwidth under 2T STREAM contention without starving a `64 KiB` L2-resident cache-hot worker.
- **Hardening Applied (`44b2f79` -> 3-DSQ Final):**
  - Loaded `scxVela.bpf.o` via `bpf_object__open_file` (zero skeleton ABI skew), fixed `pmuFds` ownership (`-1` after `attach_perf_event`), fixed `libbpfQuiet`, added CAS `gpuInflight` with `50 ms` stale-inflight cap, `WRITE_ONCE`/`READ_ONCE` timestamps, guarded `nrCpus` kick loops, `PF_IO_WORKER | PF_WQ_WORKER | PF_KTHREAD` + `sshd` exemptions, checked `bpf_timer` init (`-EBUSY` re-attach safe)/start/cancel + `SCX_EXIT_UNREG` (`64`), shared `pmuSamplePeriod` (`200000`) with same-task overflow streak isolation, 3-DSQ priority dispatch (`VELA_DSQ_FAST -> VELA_DSQ_NORM -> VELA_DSQ_HOG`), `64 KiB` L2-resident cache-hot worker, checked `SCHED_IDLE` non-SCX control, strict `[tStart, tEnd]` `opsDone` bracketing, and `ABBA` counterbalanced `2x15` (`N=30`) blocks under identical tracing.
- **Final Verified Result (`results/gateG5Scx.json`, `Linux 6.14.0-37-generic`, `cpu0_sib=0-1 cpu2_sib=2-3 -> hog=(0,2) hot=1`, `ABBA_2x15` `N=30`/sched, `95%` Student-t CI around mean):**
  - **Phase A Tracing-only:** `soloNoBpf=32.166 GB/s`, `drmRunPhaseA=20`, `drmProcPhaseA=20`, `uringDonePhaseA=16`, `pmuSamplesPhaseA=448`, `clockAligned=true`, submit overhead **`+5.48 us`** (zero Phase A drops asserted).
  - **PMU Calibration (`PERF_COUNT_HW_CACHE_MISSES`):** `64 KiB` `cacheHot = 63 misses/ms` (`177` samples) vs `STREAM hog = 18162 misses/ms` (`1` samples), `hogThresh = 4603 misses/ms`.
  - **Non-SCX `SCHED_IDLE` Control (`N=15`, `SCX=disabled`):** `GPU = 18.391 GB/s` mean | `hog = 15.571 GB/s`.
  - **`EEVDF` (`A1+A2`, `N=30`, identical tracing):** `GPU = 18.362 GB/s` med / **`18.204 GB/s`** mean (`CI [17.997, 18.411]`, `7.958 ms`) | `64 KiB` `cacheHot = 721.63 Mops/s` | `hog = 15.159 GB/s`.
  - **`scxVela` (`B1+B2`, `N=30`, full 3-DSQ SCX):** `GPU = 28.763 GB/s` med / **`27.757 GB/s`** mean (`CI [26.588, 28.925]`, `5.364 ms`, **`+52.48%`** mean GPU gain) | `64 KiB` `cacheHot = 746.51 Mops/s` (**`103.45%`** retained) | `hog = 5.414 GB/s` (`drmRunPhaseB=30`, `drmProcPhaseB=30`, `pmuSamplesPhaseB=656`, `pmuOvfPhaseB=0`, `hogThrottles=147`, `fastEnq=525`, `tickHog=104`, `dispPark=318`, `dispMove=147`, `timerFire=63`, `timerFail=0`, `ringDrops=0`, `muxDrops=0`, `scxExitKind=64` `SCX_EXIT_UNREG`, `scxExitCode=0`, `scxExitState=disabled`).
- **Lesson:** Standard Linux `EEVDF` and `SCHED_IDLE` cannot throttle DRAM-saturating background threads running on idle cores (`18.20-18.39 GB/s` GPU). Work-conserving 3-DSQ `scxVela` (`SCX_OPS_ENQ_LAST` + `2 ms` `bpf_timer` pacing) recovers **`+52.48%`** GPU BW while keeping `64 KiB` L2-resident compute unthrottled (`103.45%`).

## Phase 1 (v1.0.0 snapshot; see v2.0 below for current results) - `velaRing` Zero-Copy Arena + `SHA-NI` RFC 9162 Storage (`[PASS]`, `2026-12-18`)
- **Objective:** Build the production `2 x 64 MiB` (`128 MiB`) `memfd` + `/dev/udmabuf` + `io_uring` `READ_FIXED` (`O_DIRECT`) zero-copy slot ring (`velaRing`), the `.vshard`/`.vmeta` format + `velaPack` CLI (`INT4` & `INT8` matching `G4` layouts), and the x86-64 `SHA-NI` Merkle verifier (`RFC 9162` section 2.1 largest-power-of-two internal tree with position-bound `0x00 || LE64(pageIdx) || page[4096]` leaves), targeting `>= 1,450 MiB/s` verified NVMe scan with 100% tamper detection.
- **Hardening Applied (`7bc3537` -> Phase 1 Final):**
  - Cached `sha256HasHw()` CPUID check atomically (+38% `1T` `SHA-NI` speed), added `2^61`-byte SHA-256 overflow guard, `VELA_MAX_MERKLE_PAGES` cap, caller-bound `(expectedIdx, expectedNPages)` in `merkleVerifyProof`, exhaustive `0..256 B` x (`1/7/31 B` chunk) streaming SHA-NI vs scalar differential tests, `offsetof(VelaMetaHdr, hdrHash) == 96` assert, `hdrHash` over bytes `[0..95]` covering `reserved[16]` (`flags == 0`, `pad0 == 0`, `reserved == 0`), out-of-band pinned-root verification (`velaMetaLoad` & `velaPack verify --root HEX64`), PID-scoped `O_EXCL|O_NOFOLLOW` `.tmp` files + `rename`, strict `parseU64Strict` CLI parsing, `fstat`-on-FD size checks, `slotClaiming` CAS transition before field init + atomic ring counters, `velaRingSubmitAll` short-submit/`-EINTR` loop + separate `submittedInflight` drain accounting, ref-counted per-slab `DMA_BUF_IOCTL_SYNC` with init pre-warm, timeline check (`tlCompleted >= tlTarget`) in `velaRingReleaseSlot`, race-free `SlotQueue` wait retry, `STATX_DIOALIGN` on both shards, full 5-mode discarded warmup, and rotated `5x10` trials with pre/post `mincore`.
- **Final Verified Result (`results/phase1Storage.json`, `Linux 6.14.0-37-generic`, `gov=performance`, `dpm=high`, `rotated_5x10_1warmup`, `tCrit95=2.262157`, `slot=256 KiB`, `arena=128 MiB`, `dioAlign=4/512`):**
  - **Dataset Pack (`velaPackGenerate`):** `1,000,000` `INT4` (`15625` pages = `61.04 MiB`, `344.88 MiB/s`); `1,000,000` `INT8` (`31250` pages = `122.07 MiB`, `352.22 MiB/s`).
  - **Pure in-RAM `SHA-NI` RFC 9162 (`N=5` rotated medians, `1M` `INT4` = `61.04 MiB`):** `1T = 760.69` | `2T = 1488.53` | `4T = 2681.08 MiB/s`.
  - **NVMe `O_DIRECT` `io_uring` `READ_FIXED` (`122.07 MiB` `INT8` & `61.04 MiB` `INT4`, `N=10` rotated, `95%` Student-t CI around mean):**
    - Raw `io_uring` (`INT8`): **`1566.14`** med / **`1563.28 MiB/s`** mean (`CI [1556.89, 1569.68]`)
    - Verified `1T` `SHA-NI` (`INT8`): `734.39` med / `735.46 MiB/s` mean (`CI [733.84, 737.08]`)
    - Verified `2T` `SHA-NI` (`INT8`): `1447.63` med / `1428.51 MiB/s` mean (`CI [1403.96, 1453.06]`)
    - Verified `4T` `SHA-NI` (`INT8`): **`1558.28`** med / **`1551.23 MiB/s`** mean (**`CI [1541.39, 1561.07]`**, pre-specified `ciLo >= 1,450 MiB/s` `[PASS]`)
    - Verified `2T` `SHA-NI` (`INT4`): `1488.54` med / `1469.01 MiB/s` mean (`CI [1437.67, 1500.36]`)
    - Paired `4T` auth tax vs raw: **`+0.77%`** mean (`95% CI [+0.01%, +1.53%]`).
  - **Page-Cache Bypass (`mincore` pre/post):** `INT4 = 0/0`, `INT8 = 0/0` cached pages `[PASS]`.
  - **Adversarial Tamper & Quarantine Proof:** Clean pre/post control scans `6/6`, shard attacks caught **`5/5`** (pages 0/512/1023 bit-flips + intra-slot swap + cross-slot swap), metadata attacks caught **`3/3`** (wrong pinned root, reserved byte flip, leaf byte flip), real quarantined GPU-gate refusals **`6`** `[PASS]`.
- **Unit Tests:** `testCore` `11/11` (`+testShaNiNist` exhaustive `0..256 B` x 3 chunk splits + `2^61` overflow + cap, `+testMerkleRfc9162` exhaustive `n=1..65`, `+testFormatRoundTrip` w/ pinned root, `+testVelaRingLifecycle` w/ `slotClaiming`, timeline `-EBUSY`, & quarantine `[PASS]`).

## Phase 2 (v1.0.0 snapshot; see v2.0 below for current results) - `velaVk` Timeline Reranker + 3-Stage `velaPipe` + Offline `velaReplay` (`[PASS]`, `2026-12-18`)
- **Objective:** Wire `velaRing` zero-copy `memfd`/`udmabuf` slots directly into Vega 3 Vulkan 1.3 compute pipelines (`g4Int4Fp16x2.spv` + `g4Int8Fp32.spv`) via `VK_KHR_timeline_semaphore` + `VK_EXT_queue_family_foreign` acquire/release barriers (`velaVk`), overlap NVMe `O_DIRECT` + `4T` `SHA-NI` RFC 9162 + async Vega 3 compute (`velaPipe`), prove bit-exactness vs CPU oracle and 100-query randomized out-of-order determinism, and verify standalone `.vprf` proof bundles offline with zero GPU (`velaReplay`).
- **Hardening Applied (`6bf2c61` -> Phase 2 Final):**
  - Reordered `velaVkSubmitSlot` to record/validate command buffers before `velaRingMarkGpuInflight` and quarantine on `vkQueueSubmit` failure, added `velaVkDrainAbort` (`vkDeviceWaitIdle` + slot quarantine), `isStaging` job tags guarding ring vs staging mutual exclusion across all 4 slots, and explicit `vkFreeCommandBuffers` in `velaVkDestroy`; upgraded POSIX+staging baseline to a fair **double-buffered 2-stage pipelined** `pread`+`memcpy`+async-Vulkan engine; switched `velaPipe` condvars to `CLOCK_MONOTONIC`, capped concurrent GPU jobs to `< ring->nSlots` (with `-EPROTO` stale-CQE drain continuity), rejected duplicate/out-of-range candidate pages up front in `velaPipeCandRerank` with synced `velaRingCopyVerifiedSlot`; added length-checked `expectedQueryOpt` (`expectedQueryLen == vBytes`) and `expectedKOpt` + `EINTR`-safe EOF check to `velaProofVerifyOffline`; added paired trial CIs + replicated `CPU 4T INT8` + pre/post `mincore` on both shards + 6 checked-restore `.vprf` tamper tests.
- **Final Verified Result (`results/phase2Rerank.json`, `Linux 6.14.0-37-generic`, `gov=performance`, `dpm=high`, `rotated_6x10_1warmup`, `N=10`, `tCrit95=2.262157`, `1,000,000` vecs, `Q=8`, `K=10`):**
  - **CPU `4T` `INT4` Oracle (`61.04 MiB`):** `240.583 ms` mean (`CI [236.975, 244.191]`, `4.258 GMAC/s`)
  - **CPU `4T` `INT8` Oracle (`122.07 MiB`):** `165.846 ms` mean (`CI [162.644, 169.048]`, `6.178 GMAC/s`)
  - **Pipelined `2x` POSIX `pread` + Vulkan Staging (`INT4 Q=8`):** `86.312 ms` mean (`CI [84.676, 87.948]`, `11.871 GMAC/s`)
  - **`Vela-UMA` Unverified `udmabuf` (`INT4 Q=8`):** `42.889 ms` mean (`CI [42.114, 43.663]`, `23.890 GMAC/s`)
  - **`Vela-UMA` FULL Verified (`INT4 Q=8`, `61.04 MiB`):** **`49.274 ms`** mean / `49.568 ms` med (`CI [48.456, 50.091]`, **`20.792 GMAC/s`**, `1239.30 MiB/s`)
  - **`Vela-UMA` FULL Verified (`INT8 Q=8`, `122.07 MiB`):** **`79.609 ms`** mean / `79.564 ms` med (`CI [79.397, 79.821]`, `12.863 GMAC/s`, **`1533.39 MiB/s`**)
  - **Paired Trial Speedups & Verify Tax (`95%` Student-t CI):**
    - `INT4` vs `CPU 4T`: **`4.89x`** (`CI [4.76x, 5.02x]`)
    - `INT4` vs Pipelined `POSIX+staging`: **`1.75x`** (`CI [1.70x, 1.81x]`)
    - `INT8` vs `CPU 4T`: **`2.08x`** (`CI [2.04x, 2.12x]`)
    - `INT4` Verify Tax vs Unverified: **`+14.97%`** (`CI [+11.87%, +18.07%]`)
  - **Exactness, Page-Cache Bypass & Offline Replay:** `60/60` bit-exact Top-10 scans, **`100/100`** randomized out-of-order candidate reranks (`256` pages = `16,384` vecs), offline no-GPU replay **`1/1`** (`3.067 ms`), `.vprf` tamper rejection **`6/6`** (bad root, bad query, score flip, page flip, truncation, trailing byte; checked restore + clean re-verify), `mincore` pre/post `INT4 = 0/0`, `INT8 = 0/0` `[PASS]`.
- **Unit Tests:** `testCore` `13/13` (`+testTopKAssociative`, `+testVelaVkAndReplay` w/ duplicate-page & length-checked expectedQuery/K rejection `[PASS]`).

## Phases 3-4 (v1.0.0 Baseline, superseded by v2.0 below) - `velaScx` + `velaIndex` Coarse IVF + 6-Arm Live Ablation (`[PASS]`, `2026-12-18`)
- **Objective:** Integrate `scxVela` (`velaScx`) directly with `velaPipe` thread-enrollment hooks, add an in-RAM coarse page-centroid IVF index (`velaIndex`) feeding `velaPipeCandRerank` + offline `.vprf` replay, and run a statistically rigorous 6-arm interleaved ablation (`A1`, `A2`, `A3`, `A4a`, `A4b`, `A5`) under co-running `2T` DDR4 STREAM hogs (`cpu0,cpu2`) + `64 KiB` L2-resident bystander (`cpu1`) with package-0 RAPL energy.
- **Hardening Applied (`8c29573` -> `v1.0.0` Final):**
  - Added `quietRing=1` production mode (bypassing unused ringbuf writes) and `-EBUSY`-safe `bpf_timer_init` re-attach, upgraded `scxVela` to work-conserving 3-DSQ priority dispatch (`VELA_DSQ_FAST -> VELA_DSQ_NORM -> VELA_DSQ_HOG`) so favored `SHA-NI`/I/O/GPU workers immediately utilize parked-hog CPUs without blocking behind `20 ms` normal slices, added `clearFavoredMap` + `enableThrottle=0` reset in `velaScxDisable` and checked hook error counters, skipped empty IVF buckets and guarded 32-bit/overflow bounds in `velaIndex`, added live PMU calibration, replaced block-grouped runs with **`N=10` true interleaved rotated rounds** (`tCrit95=2.262157`, `df=9`), added **`A4b` (blanket + verifiers favored)** + **`64 KiB` bystander** to cleanly separate verifier exemption from PMU classification, verified RAPL `package-0` zone name (note: Zen 1 `package-0` RAPL covers CPU cores including co-running background threads; excludes external DRAM/NVMe), and accumulated SCX health across all 30 SCX enable/disable cycles.
- **Final Verified Result (`results/phase4Ablation.json`, `Linux 6.14.0-37-generic`, `cpu0_sib=0-1 cpu2_sib=2-3 -> hog=(0,2) hot=1`, `RAPL=package-0`, `interleaved_rotated_6x10_under_2T_STREAM_plus_64KiB_hot`, `1,000,000` `INT4` vecs, `Q=8`, `K=10`):**
  - **Coarse IVF -> Vega 3 -> Offline Replay:** `256` buckets (`251.07 KiB` RAM, build `437.95 ms`, select `0.064 ms` -> `125` unique pages) -> Vega 3 -> Offline no-GPU replay **`1/1`** (`1.485 ms`).
  - **Live PMU Calibration:** `cacheHot = 88 misses/ms` vs `STREAM hog = 21907 misses/ms` -> `hogThresh = 5564 misses/ms`.
  - **6-Arm Interleaved Ablation (`N=10` matched rounds, `95%` Student-t CI around mean; note realized hog BW varies by scheduler policy):**
    - `A1` Pipelined `2x` POSIX+Staging (`EEVDF`): `255.678 ms` (`CI [248.194, 263.161]`, `p50=259.111`, `p95=266.415`, `max=266.528 ms`, `31.29 QPS`, `336.26 mJ/q`, `hot=729.52 Mops/s`, `hog=25.669 GB/s`)
    - `A2` `udmabuf` Unverified (`EEVDF`): `92.328 ms` (`CI [86.171, 98.484]`, `p50=93.881`, `p95=101.305`, `max=101.338 ms`, `86.65 QPS`, `114.12 mJ/q`, `hot=728.76 Mops/s`, `hog=25.729 GB/s`)
    - `A3` `udmabuf` + `4T` `SHA-NI` (`EEVDF`): `102.380 ms` (`CI [97.616, 107.143]`, `p50=100.779`, `p95=112.223`, `max=112.573 ms`, `78.14 QPS`, `124.97 mJ/q`, `hot=543.50 Mops/s`, `hog=22.219 GB/s`)
    - `A4a` `BWLOCK++` Blanket (no verifier favor): `109.500 ms` (`CI [106.455, 112.546]`, `p50=109.564`, `p95=115.587`, `max=116.286 ms`, `73.06 QPS`, `119.38 mJ/q`, `hot=135.92 Mops/s`, `hog=6.373 GB/s`, `throttles=3638`, `cleanExits=10/10`)
    - `A4b` Blanket + Verifiers Favored (PMU classification bypassed): `48.840 ms` (`CI [47.852, 49.828]`, `p50=49.046`, `p95=50.695`, `max=50.735 ms`, `163.80 QPS`, `58.70 mJ/q`, `hot=83.15 Mops/s` = `15.30%` of `A3`, `hog=2.885 GB/s`, `throttles=476`, `cleanExits=10/10`)
    - **`A5` Full `Vela-UMA` (3-DSQ PMU `scxVela`):** **`53.378 ms`** (`CI [51.135, 55.621]`, `p50=53.591`, `p95=58.066`, `max=61.045 ms`, **`149.88 QPS`**, **`63.71 mJ/q`**, **`hot=327.65 Mops/s`** = **`60.28%`** of `A3` = **`3.94x`** vs `A4b`, `hog=2.388 GB/s`, `throttles=274`, `cleanExits=10/10`)
  - **Matched-Round Paired `A5` Latency Reduction (`(1 - A5/Ax)*100%`, positive = faster, `95%` Student-t CI):** vs `A1` = **`+79.08%`** (`CI [+77.83%, +80.32%]`), vs `A3` = **`+47.76%`** (`CI [+45.56%, +49.96%]`), vs `A4a` = **`+51.21%`** (`CI [+49.09%, +53.33%]`), vs `A4b` = `-9.34%` (`CI [-13.89%, -4.78%]`, i.e. `+4.54 ms` slower than blanket `A4b` in exchange for **`3.94x`** higher innocent cache-hot bystander throughput).
  - **Exactness & Cumulative Health:** `60/60` bit-exact Top-10 scans, `hookErrCnt=0`, `cumMuxDrops=0`, `cumTimerFails=0`, `30/30` clean `SCX_EXIT_UNREG` exits `[PASS]`.
- **Unit Tests:** `testCore` `14/14` (`+testVelaIndexCoarse` `[PASS]`).

## v2.0 Upgrade - Milestones 2A, 2B, 2C (`[PASS]`, `2026-12-18`)
- **Objective:** Evolve `velaUma` from a synthetic `128-d` prototype into a daily non-root local semantic RAG file-search and verifiable vector reranking engine supporting real `nomic-embed` (`768-d`) local files and real `SIFT-1M` (`128-d`), closing all cryptographic, performance, scheduler, and baseline findings from the 4-specialist hostile swarm review.
- **Milestone 2A (v2 Format + 64-Page Subtree Merkle + 768-d Tiled Shaders + AVX2 + Coalesced Rerank):**
  - Replaced `v1` metadata with 192-byte `VelaMetaHdr` / `VelaProofHdr` bound by single 32-byte `anchorHash = SHA-256(0x02 || bytes[0..159])` committing `fmt`, `dim` (`128..768`), `vecsPerPage`, `nVecs`, `nPages`, `scale`, `rootHash`, `idxHash`, and `docsHash`; added `volatile` constant-time `sha256Equal`, parent-dir `fsync`, `O_NOFOLLOW`, `.fvecs`/`F32` calibrated import, and `merkleVerifyAligned64` (`13.5x` fewer internal node hashes per 256 KiB slot).
  - Added tiled `2 KiB`/`4 KiB` LDS shaders (`shaders/velaInt4.comp`, `shaders/velaInt8.comp`) with static slab descriptors (`velaVkBindRing`, monotonic `ringId`), single query upload (`velaVkUploadQueries`), `io_uring` `COOP_TASKRUN` + `IOSQE_FIXED_FILE` + `velaRingReapBatch`, coherent x86-64 UMA sync, AVX2 Top-K scanner + AVX2 4T CPU oracle, and coalesced batched `velaPipeCandRerank`.
  - **Refreshed Phase 1 (`results/phase1Storage.json`):** raw `io_uring` `O_DIRECT` `1566.64 MiB/s`; `1T` verified `1345.78 MiB/s`; `2T` verified **`1562.14 MiB/s`** (`CI [1561.95, 1562.33]`); `4T` verified **`1561.30 MiB/s`** (`CI [1560.97, 1561.62]`, `4T` paired auth tax **`+0.34%`** `CI [+0.32%, +0.36%]`).
  - **Refreshed Phase 2 (`results/phase2Rerank.json`, `1M` `128-d`, `Q=8`, `K=10`):** honest AVX2 `4T` CPU `INT4` `112.748 ms` / `INT8` `88.814 ms`; pipelined POSIX+staging `68.081 ms`; `Vela-UMA` unverified `39.393 ms`; **`Vela-UMA` FULL verified `INT4`** **`39.938 ms`** (`CI [39.890, 39.987]`, `25.640 GMAC/s`, `1528.23 MiB/s`, paired verify tax **`+1.38%`** `CI [+1.19%, +1.58%]`, **`2.82x`** vs AVX2 `4T` CPU, **`1.70x`** vs pipelined POSIX+staging); **`INT8` FULL verified** **`78.850 ms`** (`1548.13 MiB/s`, `1.13x` vs AVX2 `4T` CPU).
- **Milestone 2B (Cluster-Packed Lloyd's k-means IVF + `.vdocs` + Full IVF+Rerank `.vprf` + Pure-C `nomic-embed` Client + Non-Root `velaQuery`):**
  - Implemented multi-threaded cluster-packed Lloyd's k-means (`velaIndexPackClusteredF32`, `.vidx` v2 compact routing block + `origIdsHash` chain, `O(nPages/8)` bitset dedup), authenticated `.vdocs` (`velaDocsBuilderWrite` / `velaDocsLoad` with 512 MiB cap & strict bounds/NUL checks), full `v2` IVF routing + rerank `.vprf` proofs (`velaProofWriteEx`, `velaProofVerifyOffline`, `velaReplay --nprobe N --require-ivf`), loopback-only pure-C11 `llama-server` client (`velaEmbed` with strict HTTP/chunked parser, `PR_SET_PDEATHSIG`, pre-fork `execve`), `dirfd`/`openat(O_NOFOLLOW|O_NONBLOCK)` `velaPack ingest`, and non-root `velaQuery` (default distinct-file dedup + `--chunks` + ASCII-sanitized output).
- **Milestone 2C (`scxVela` v2 + Un-Whitelisted G5 + 7-Arm `A1b` Ablation + Real `SIFT-1M` & `nomic-embed` Benchmarks):**
  - Upgraded `scxVela` to lock-free per-CPU `BPF_MAP_TYPE_PERCPU_ARRAY` (`VelaCpuStats`), separated `VELA_ROLE_CRIT` (`VELA_DSQ_FAST`) from `VELA_ROLE_VERIFY` (`VELA_DSQ_NORM`, hog-exempt), removed spoofable `comm == "sshd"`, added `prev->pid == 0` guard, added `4`-dispatch anti-starvation ceiling for `VELA_DSQ_NORM`, added `kickAllCpus(SCX_KICK_IDLE)` on `VELA_DSQ_NORM` with `4 ms` normal slice, and removed `hotTid` from `gateG5Scx.c` whitelist.
  - **Gate G5 v2 (`results/gateG5Scx.json`, un-whitelisted `hotTid`):** `EEVDF` `18.128 GB/s` (`hot=709.54 Mops/s`, `hog=14.818 GB/s`) -> `scxVela` v2 **`25.852 GB/s`** (`28.119 GB/s` med, **`+42.61%`** mean GPU gain, `hog=7.722 GB/s`) with un-whitelisted `64 KiB` cache-hot bystander at **`760.88 Mops/s` (`107.24%` of EEVDF)**, `0` mux/ring/timer fails, clean `SCX_EXIT_UNREG (64)` `[PASS]`.
  - **Phase 4 7-Arm Ablation (`results/phase4Ablation.json`, `interleaved_rotated_7x10`, adding `A1b` `io_uring O_DIRECT` 48-slot + Vulkan Staging + EEVDF):**
    - `A1` POSIX+staging (`EEVDF`): `241.614 ms` (`33.11 QPS`, `319.48 mJ/q`, `hot=720.07 Mops/s`, `hog=25.619 GB/s`)
    - `A1b` `io_uring O_DIRECT` 48-slot + staging (`EEVDF`): `114.046 ms` (`70.15 QPS`, `161.18 mJ/q`, `hot=727.93 Mops/s`, `hog=25.600 GB/s`)
    - `A2` `udmabuf` unverified (`EEVDF`): `62.450 ms` (`128.10 QPS`, `81.86 mJ/q`, `hog=25.464 GB/s`, paired drop vs `A1b` **`+43.40%`** `CI [+31.80%, +55.00%]`)
    - `A3` `udmabuf+SHA-NI` (`EEVDF`): `65.983 ms` (`121.24 QPS`, `84.99 mJ/q`, `hot=497.16 Mops/s`, `hog=22.473 GB/s`)
    - `A4a` `BWLOCK++` blanket: `69.636 ms` (`114.88 QPS`, `74.61 mJ/q`, `hot=141.84 Mops/s`, `hog=5.685 GB/s`)
    - `A4b` blanket + `ROLE_VERIFY`: `41.579 ms` (`192.40 QPS`, `54.63 mJ/q`, `hot=184.46 Mops/s` = `37.10%` of `A3`, `hog=6.777 GB/s`)
    - **`A5` Full `Vela-UMA` (`scxVela` v2):** **`41.000 ms`** (`CI [40.405, 41.594]`, `p50=40.690`, `p95=42.251 ms`, **`195.12 QPS`**, **`52.88 mJ/q`**, **`hot=742.55 Mops/s`** = **`4.03x`** vs `A4b` and **`103.1%`** of `A1`, `hog=4.418 GB/s`), matched-round drop **`+83.00%`** vs `A1`, **`+63.09%`** vs `A1b`, **`+36.44%`** vs `A3`, **`+40.73%`** vs `A4a`, `+1.31%` (`CI [-1.32%, +3.94%]`, statistical tie) vs `A4b`, `70/70` exact, `30/30` clean `SCX_EXIT_UNREG` `[PASS]`.
  - **Real `SIFT-1M` (`results/v2Sift1m.json`, `1,000,000 x 128`, non-root `uid=1000`, `K=256` on NVMe, `N=100` queries, exact L2 ground truth):** `INT8` Recall@10 `77.90%` (`5.241 ms`, `nProbe=4`), `86.30%` (`9.515 ms`, `nProbe=8`), **`88.20%`** (`18.563 ms`, `nProbe=16`), **`88.60%`** (`35.694 ms`, `nProbe=32`); `INT4` Recall@10 `30.70-31.60%` (`3.036-19.001 ms`, non-negative `[0..218]` SIFT uses only 3 positive bits in signed `INT4`); `8/8` query-0 offline full IVF+rerank `.vprf` proofs verified (`2.882-35.977 ms`, no GPU) `[PASS]`.
  - **Real `nomic-embed-text-v1.5` (`results/v2NomicBench.json`, `768-d`, non-root, `54` files, `929` chunks, `K=32`, warm local `llama-server`, `10` queries, Overlap@10 vs `INT8` full):** `INT4` full **`92.0%`** (`3.98 ms` rerank, `10/10` top-1 inside ref top-10), `INT4` `nProbe=16` **`89.0%`** (`3.74 ms` rerank, `156.85 ms` total incl. `102.77 ms` CPU embed), `INT4` `nProbe=8` `83.0%` (`4.61 ms` rerank), `INT8` `nProbe=16` **`95.0%`** (`4.75 ms` rerank), `2/2` query-0 offline full IVF+rerank `.vprf` proofs verified (`0.730 ms` mean, no GPU) `[PASS]`.
- **Unit Tests:** `testCore` `16/16` `[PASS]`.

## v2.1.0 Release - Hardened Interactive REPL, Multi-Drive Ingestion & VMAN v2 (`[PASS]`, `2026-12-19`)
- **Objective:** Harden the pure-C11 `llama-server` embedder (`velaEmbed`), multi-drive incremental ingester (`velaPack`), and interactive search REPL (`velaQuery`) for daily offline non-root use on `zero`, resolving all P0/P1 findings from the 5-bot and static security reviews while keeping v2 `anchorHash` wire compatibility intact.
- **Hardening Applied (`astra_v21_hardened.patch`, `sha256=a9e999ac...`):**
  - `velaEmbed`: strict HTTP/1.1 framing (rejects ambiguous `Content-Length`/`Transfer-Encoding`, bounded headers/body, `MSG_NOSIGNAL`, `EINTR`-safe connect/poll), invalid UTF-8 -> `U+FFFD` JSON sanitizer (preventing HTTP 400 on non-UTF-8 snippets), `VEMB_GGUF_V2` fingerprinting of `/v1/models` `data[0].id` (immune to per-second `"created"` timestamp churn), explicit `-ngl` propagation (default `0`, optional `VELA_LLAMA_NGL=99` for Vulkan ingest), and `waitid(WNOWAIT)` + `kill(-pgid)` orphan-free shutdown.
  - `velaPack`: `VMAN v2` 56-byte manifest (`O(1)` open-addressing hash table, `embedBackend` + `modelId` invalidation, trailing SHA-256), `realpath()` symlink resolution for GGUF models, `fork+execve` sandboxed PDF/DOCX/PPTX extractors (`RLIMIT_AS=1 GiB`, `RLIMIT_CPU=120 s`, `RLIMIT_CORE=0`, bounded zip/member limits + XXE rejection), adaptive proportional line chunking (`<= 1024 B`, `trimUtf8Tail`), and overlapping/nested `--dir` rejection.
  - `velaQuery`: `ppoll` interactive REPL (no `O_NONBLOCK` mutation on shared TTY), single-Ctrl+C cancel + double-Ctrl+C (`< 1.5 s`) clean exit on both TTY and pipes, `--root-dir` `openat(O_NOFOLLOW)` confinement for `/open`, and private `0700` `mkdtemp` directory for `/proof`.
- **Final Verified Result on `zero` (`Linux 6.14.0-37-generic`, `Mesa 25.0.7`, `Athlon 200GE 2C/4T`, `sched_ext=disabled`, `wifiStat=OFF`):**
  - **Build & Unit Tests:** `49/49` `-O2 -Wall -Wextra -Werror` build; `ctest --verbose` -> `testCore` **`16/16`** in `0.65 s` `[PASS]`.
  - **653-File Multi-Drive Vulkan Re-Ingest (`VELA_LLAMA_SERVER=/home/zero/.local/velaLlamaVk/llama-server VELA_LLAMA_NGL=99`):**
    - Run 1 (cold `VMAN v2` rebuild): `files=653 chunks=2594 (cachedFiles=0 newChunks=2594)` `dim=768 pages=260 clusters=64 fmt=int4 scale=0.018042` (`extract: ok=45 truncated=0 failed=0 timeout=0`, `1,400.8 s` / `23m20.8s`, `anchor=4e82531e312dcc6d284bb6a90bbf2531d2d87d5612ab5a4fd8b7da53b390efa7`).
    - Run 2 (cached): `cachedFiles=653 newChunks=0`, bit-identical anchor `4e82531e...` in **`24.04 s`** (`24,040 ms`).
    - Live Vulkan ingest snapshot: `velaPack` `VmHWM=13,248 kB`; Vulkan `llama-server` `VmSize=2,052,528 kB` (`2,004 MiB` VA), `VmHWM=171,292 kB`, DRM `VRAM=142,798,848 B` (`136.2 MiB`), `GTT=349,339,648 B` (`333.2 MiB`), `k10temp=45.75 C`.
  - **Verification, Query, REPL & Signal Suite:**
    - `velaPack verify --anchor`: **`260/260`** pages verified (`idx=OK docs=OK pinned=YES`) `[PASS]`.
    - One-shot CPU `velaQuery` (`"how does udmabuf sync"`): `pages=41/260 embed=67.23 ms ivf=0.06 ms rerank=2.90 ms total=70.19 ms` `[PASS]`.
    - Interactive PTY session (2 queries `71 ms` / `69 ms`, rerank `3.3 ms` / `0.8 ms` + `/open 1` + `/proof` **`0.86 ms`** offline no-GPU + `/stats` + `/quit`): `exit=0`; during query `velaQuery` `VmHWM=79,020 kB`, CPU `llama-server` `VmHWM=178,540 kB` (`VmSize=1,174,288 kB`), `free -m` avail `6,955 MiB` `[PASS]`.
    - Piped & PTY signals **`5/5`**: piped double-SIGINT (`rc=0`), `--text` SIGINT (`130`), `--text` SIGTERM (`143`), PTY single-Ctrl+C + recover (`rc=0`), PTY double-Ctrl+C `< 1.5 s` (`rc=0`) `[PASS]`.
    - `--embed-url` 2-run cache hit across `/v1/models` `created=1797648880 -> 1797648882`: Run 1 `cachedFiles=0 newChunks=4` -> Run 2 `cachedFiles=4 newChunks=0`, identical anchor `0fc35ce0...` `[PASS]`.
    - Post-run hygiene: `free -m` avail `6,953 MiB`, DRM baseline `VRAM=20,267,008 B` / `GTT=12,800,000 B`, `0` orphan processes `[PASS]`.
