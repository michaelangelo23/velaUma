# Problems & Resolution Log

## 1. Scheduler Scope Conflict (`full SCX` vs `SCX_OPS_SWITCH_PARTIAL`) -- `[RESOLVED in Gate G5, updated v2.0]`
- **Symptom:** Original proof specified full SCX switching while plan specified `SCX_OPS_SWITCH_PARTIAL` alongside throttling background `SCHED_OTHER` streaming hogs.
- **Root Cause:** Under `SCX_OPS_SWITCH_PARTIAL`, un-tagged `SCHED_OTHER` tasks stay on EEVDF and cannot be throttled by `scx_vela`.
- **Measured Resolution (`Gate G5 v2`, `results/gateG5Scx.json`):** Implemented full SCX switching (`SCX_OPS_ENQ_LAST`, exempting `PF_WQ_WORKER | PF_IO_WORKER | PF_KTHREAD` and assigning explicit `VELA_ROLE_CRIT`/`VELA_ROLE_VERIFY` TIDs in `favoredPidMap`; `v2.0` removed spoofable `comm=="sshd"` matching and un-whitelisted `hotTid`), recovering `+42.61%` mean GPU bandwidth (`18.128 -> 25.852 GB/s`, median `28.119 GB/s`) with `107.24%` un-whitelisted bystander retention and clean `SCX_EXIT_UNREG` (`64`).

## 2. Non-Root RAPL Read Permission -- `[RESOLVED in Phase 4, updated v2.0]`
- **Symptom:** `/sys/class/powercap/intel-rapl:0/energy_uj` (AMD RAPL-compatible `powercap` driver interface on `zero`) is `0400 root:root` (Platypus mitigation).
- **Measured Resolution (`Phase 4 v2`, `results/phase4Ablation.json`):** Confirmed `/sys/class/powercap/intel-rapl:0/name == package-0` (`max_energy_range_uj = 65,532,610,987 uJ`) and read wrap-safe package energy directly under `sudo ./build/benchPhase4Ablate` (`319.48 mJ/q` `A1` -> `161.18 mJ/q` `A1b` -> `52.88 mJ/q` `A5`).

## 3. Linux 6.14 `sched_ext` Lacks `bpf_perf_event_read_value` -- `[RESOLVED in Gate G5, updated v2.0]`
- **Symptom:** Calling `bpf_perf_event_read_value` inside `scx` `struct_ops` hooks fails BPF verification on kernel `6.14` (`kernel/sched/ext.c#L5537`).
- **Measured Resolution (`Gate G5 v2` & `Phase 4 v2`):** Companion `tp_btf/sched_switch` (with `prev->pid != 0` guard) reads `PERF_EVENT_ARRAY` (`BPF_F_CURRENT_CPU`) into `BPF_MAP_TYPE_TASK_STORAGE` (`3250 vs 21863 misses/ms` in G5; `133 vs 21843 misses/ms` in Phase 4; `0` mux drops) with 3:1 EWMA `onPmuOverflow` attached as a fallback for unswitched CPU-bound hogs (`pmuOvfSampleCntPhaseB=0` in G5 because `4 ms`/`250 us` slicing regularly switches hogs).

## 4. `G4` `INT8 x INT8` Throughput vs Plain Exact `FP32` -- `[RESOLVED]`
- **Symptom:** Theoretical estimates (`~96 GMAC/s` for 4-way `INT8_FP16x2` vs `~192 GMAC/s` for exact `INT8_FP32` vs `~384 GMAC/s` for `INT4_FP16x2`) predicted 4-way `INT8_FP16x2` would be slower than `INT8_FP32`.
- **Measured Resolution (`Gate G4`, `results/gateG4Shader.json`):** Confirmed on live Vega 3 (`128-d` AoS, `Q=8` batch, DDR4/layout-bounded): `INT8_FP32` (`40.27 GMAC/s`, `20` VGPRs) beats 4-way `INT8_FP16x2` (`27.40 GMAC/s`, `84` VGPRs), while native `INT4_FP16x2` wins (`81.05 GMAC/s`, `36` VGPRs, `7` subgroups/SIMD, `2x` less DDR4 traffic).

## 5. `G3` RADV 25.0.7 `DEVICE_LOCAL` vs `GTT_WC` Label Mismatch -- `[RESOLVED]`
- **Symptom:** On Mesa 25.0.7 RADV, `DEVICE_LOCAL` maps to the `256 MiB` UMA VRAM carve-out, while USWC is `GTT_WC` (`HOST_VISIBLE | HOST_COHERENT`, non-`HOST_CACHED`).
- **Measured Resolution (`Gate G3`, `results/gateG3SnoopBw.json`):** Benchmarked all 4 paths separately (`DEV_LOCAL` `36.34`, `GTT_WC` `34.79`, `udmabuf` `34.17`, `hostPtr` `33.97 GB/s`); `udmabuf` achieves `98.18%` clean-snoop parity while avoiding the `>400x` USWC CPU-read cliff.

## 6. Un-Whitelisted `hotTid` Throughput Drop on SMT Sibling Core (`Gate G5 v2`) -- `[RESOLVED in v2.0]`
- **Symptom:** Removing `hotTid` from `favoredPidMap` in `gateG5Scx.c` initially caused the un-whitelisted `64 KiB` cache-hot bystander on `cpu1` (SMT sibling of `hog0` on `cpu0`, sharing L1D/L2/L3) to drop to `63-74%` of EEVDF throughput (and `39%` at higher threshold).
- **Root Cause:** Two distinct bugs exposed by removing the whitelist: (1) `scxVela_enqueue` inserted `VELA_DSQ_NORM` tasks with a tiny `1 ms` slice and no `kickAllCpus(SCX_KICK_IDLE)`, starving idle CPUs waiting on `VELA_DSQ_NORM`, and (2) `hog0` streaming on `cpu0` evicted Core 0's shared `512 KiB` L2, lifting `hot`'s cache-miss floor from `~95/ms` to `~4,238/ms` while 2T contested hogs drop to `~10-13k/ms`.
- **Measured Resolution (`Gate G5 v2` & `Phase 4 v2`):** Added `kickAllCpus(SCX_KICK_IDLE)` for `VELA_DSQ_NORM` + `4 ms` normal slice + `calSleepMs = 1` on `calHog` + `thresh = (2*calibHot + calibHog) / 3` (`~7-9k/ms`). Un-whitelisted bystander retention jumped to **`107.24%`** in `gateG5Scx` (`760.88` vs `709.54 Mops/s`, GPU `+42.61%`, hog `14.818 -> 7.722 GB/s`) and **`742.55 Mops/s`** (`103.1%` of `A1`, `4.03x` vs `A4b`, hog `25.619 -> 4.418 GB/s`) in 7-arm `benchPhase4Ablate`.

## 7. Signed Symmetric `INT4` Precision on Non-Negative `SIFT-1M` vs Zero-Centered `nomic-embed` -- `[RESOLVED in v2.0]`
- **Symptom:** Real `SIFT-1M` (`[0..218]` non-negative descriptors, exact Euclidean L2 ground truth) achieved `88.60%` Recall@10 in `INT8` (`nProbe=32`) but only `30.70-31.60%` in signed symmetric `INT4`.
- **Root Cause:** Non-negative SIFT histograms occupy only `[0..+7]` (`3` bits = `8` positive quantization levels) in signed two's-complement `INT4` (`[-8..+7]`), and Vega 3 reranks via integer dot product rather than exact L2 distance (though SIFT norms are tight at `508.64 +/- 0.67`). By contrast, zero-centered neural embeddings (`nomic-embed-text-v1.5`, unit-normalized signed floats) use both positive and negative `INT4` levels.
- **Measured Resolution (`results/v2Sift1m.json` & `results/v2NomicBench.json`):** Documented honestly and verified both formats natively: use `--fmt int8` for non-negative SIFT-like descriptors (**`88.20-88.60%`** Recall@10 vs exact L2 ground truth in `18.56-35.69 ms`) and `--fmt int4` or `--fmt int8` for signed neural embeddings (`nomic-embed` `768-d`: `INT4` full achieves **`92.0%`** Overlap@10 vs `INT8` full in `3.98 ms` rerank; `INT4` `nProbe=16` achieves **`89.0%`** Overlap@10 in `3.74 ms` rerank; `INT8` `nProbe=16` achieves **`95.0%`** in `4.75 ms` rerank, all with `10/10` top-1 inside reference top-10).

## 8. `/v1/models` Timestamp Churn & Foreign-Server Manifest Cache Miss -- `[RESOLVED in v2.1.0]`
- **Symptom:** Hashing the raw `/v1/models` JSON response body caused every `--embed-url` run to miss `.vmanifest` because `llama-server` embeds a per-second `"created": <unix_ts>` field (`1797648880 -> 1797648882`).
- **Resolution (`v2.1.0`):** `velaEmbedFingerprint()` extracts only `data[0].id` via `jsonExtractFirstModelId()`, hashes readable local GGUF files under domain `"VEMB_GGUF_V2"` matching `computeLocalModelId()`, and stores `embedBackend` (`CPU`/`VK`/`EXT`) separately in the 56-byte `VMAN v2` header. Live 2-run `--embed-url` verification hit `4/4` cached files (`0` new chunks) across changing `"created"` timestamps.

## 9. Interactive REPL Shared-TTY `O_NONBLOCK` & Signal Hygiene -- `[RESOLVED in v2.1.0]`
- **Symptom:** Toggling `O_NONBLOCK` on `STDIN_FILENO` mutates the shared TTY open file description, risking `EAGAIN` on `stdout`/`stderr` or leaving the user's shell non-blocking after `Ctrl+Z` or a crash.
- **Resolution (`v2.1.0`):** Removed `fcntl(..., O_NONBLOCK)` on `STDIN_FILENO` and `shardFd`, relying on signal-masked `ppoll()` + single-reader `read()` with `SIGINT`/`SIGTERM` handlers. Verified `5/5` piped and PTY single/double-Ctrl+C and `SIGTERM` tests with `0` orphan `llama-server` processes.

## 10. Adaptive Chunk Overlap Collapse on Long Lines -- `[RESOLVED in v2.1.0]`
- **Symptom:** When a long-line window shrank to `span <= overlap`, stepping `l1 - overlap` collapsed the step to 1 line and duplicated chunks `2-6x`.
- **Resolution (`v2.1.0`):** Replaced fixed overlap subtraction with proportional `effOv = (overlap * span) / chunkLines` (clamped `< span` with `nextL0 > l0` guard). Verified clean `653` files -> `2,594` chunks across all drives.

## 11. Deferred `v2.1.0` Low-Severity Hardening Items -- `[RESOLVED in v2.2.0]`
All 6 low-severity items identified during `v2.1.0` static review (`tools/velaPack.c`) were resolved in `v2.2.0`:
1. Bound post-EOF extractor `waitpid` by `deadline`/`gPackStop` via a `waitid(WEXITED | WNOHANG | WNOWAIT)` loop.
2. Remove the post-reap `kill(-pid, SIGKILL)` call after `waitpid` (signal the process group strictly before reaping).
3. Classify `WIFSIGNALED(wst) && WTERMSIG(wst) == SIGXCPU` as `EXT_TIMEOUT` rather than `EXT_FAILED`.
4. Recompute and verify embedder identity if lazy `velaEmbedOpenEx()` attaches to a pre-running foreign server (`emb.serverPid < 0`).
5. Enforce an explicit `2 GiB` file-size cap on `.vmanifest` in `manLoad()`.
6. Reject UTF-16 XML payloads (BOM `0xFF 0xFE`/`0xFE 0xFF` or embedded NULs) before ASCII `<!doctype`/`<!entity` checks in the DOCX/PPTX extractor.
## 12. Child Soft `RLIMIT_AS` Inheritance on Vulkan & ONNX Workers -- `[RESOLVED in v2.2.0]`
- **Symptom:** The Python orchestrator (`tools/velaV22Ingest.py`) sets a `384 MiB` soft `RLIMIT_AS` cap on itself, which caused spawned children without an explicit `--as` override (Vulkan `llama-server` mapping `2,004 MiB` VA and ONNX/RapidOCR workers) to inherit `384 MiB` and crash on startup.
- **Resolution (`v2.2.0`):** `limited_command()` and `FALLBACK_LIMITER` now explicitly restore child soft `RLIMIT_AS` to the hard limit (`prlimit --as=unlimited` when `hard == RLIM_INFINITY`, else `--as=<hard>:<hard>`) whenever `as_mib == 0`, while capping parent + child `VmRSS + DRM VRAM + GTT <= 4,096 MiB` via `rss_monitor()`. Verified live across the full 784-PDF run (`peak_rss_vram_gtt=1,024.6 MiB`).

## 13. Poppler 24.02 `pdfimages -png -j` 1-to-1 Row Emission & Loose-Image `0/0` Packing -- `[RESOLVED in v2.2.0]`
- **Symptom:** Two live empirical discoveries on `zero`: (1) Poppler `24.02` `pdfimages -png -j` emits a separate `image-NNN.<ext>` file for every `pdfimages -list` row (`32,107` `image`, `8,744` `smask`, `401` `stencil` across `/mnt/hd2/thesis`), so skipping `smask` before incrementing `page_counts[page]` shifted `k` indices and triggered `Unexpected extra extracted images`; (2) `velaPackVisualVecs` rejected `startLine == 0` for standalone loose-image `.vis.tsv` rows (`0\t0`).
- **Resolution (`v2.2.0`):** Incremented `page_counts[page]` on every `pdfimages -list` row before filtering `kind != "image"` (keeping numeric/ppi parsing strictly after `kind != "image"` and restoring exact `sorted(files) == list(range(expected_count))` plus numeric `img-<N>` matching in `velaVisQuery.c`), bumped `PLAN_REV` to `"v22-pdf-5"`, and relaxed `velaBundleOps.c` to allow `startLine == 0 && endLine == 0` while rejecting `startLine == 0 && endLine != 0` or `endLine < startLine`. Verified with `0` issues across all 784 PDFs and 2 loose `.jpg` files.

## 14. Cross-Modality Visual Quantization Rescale & Centering Calibration -- `[RESOLVED in v2.2.0]`
- **Symptom:** Visual embeddings (`nomic-embed-vision-v1.5-int8`) and text queries (`nomic-embed-text-v1.5`) share a `768-d` space with narrow cross-modal cosines (`~0.08-0.12`), and spiky queries quantized with `docScale` can saturate `>= 1%` of dimensions.
- **Resolution (`v2.2.0`):** Implemented B1 `<1%` clamp detection in `velaVisQuantizeQuery()` with dynamic `qScale` rescaling (forcing visual full scan `nProbe=0` whenever rescaled) and deterministic `p95` negative-pair calibration (`seed=42`, `200 x 50 = 10,000` pairs -> `visCosTau=0.077412`). Measured `INT8` vs `FP32` `Overlap@10 = 0.9000` on 20 captions, `19/20` above-`tau`, CLI `R@3 = 13/20`, and `20/20` above-`tau` coverage win/tie with centering enabled (noting honestly that scalar mean subtraction is near-neutral on unthresholded rank/SNR because `nomic-embed-text-v1.5` already has near-zero coordinate mean).

## 15. Pre-Existing GCC 13.3 (`_FORTIFY_SOURCE=3`) False-Positive in `gates/benchPhase2Rerank.c` -- `[NOTE]`
- **Symptom:** On a clean full-tree build (`rm -rf build && cmake -B build && cmake --build build`), Ubuntu 24.04 GCC `13.3.0-6ubuntu2~24.04.2` with `-O2 -Werror` and default `_FORTIFY_SOURCE=3` emits a false-positive `-Werror=stringop-overflow=` on the unmodified legacy `pread(a->fd, chunk + got, need - got, ...)` loop at `gates/benchPhase2Rerank.c:84`.
- **Workaround / Status:** All core, v2.2, and test targets (`velaCore`, `velaPack`, `velaQuery`, `velaReplay`, `testCore`, `testV22`) compile cleanly with `0` warnings under `-std=c11 -O2 -Wall -Wextra -Werror`. Legacy `gates/benchPhase2Rerank.c` was left untouched in `v2.2.0`.

## 16. Built-In `CONFIG_UDMABUF=y` Reboot Reset of `size_limit_mb` -- `[NOTE]`
- **Symptom:** On `zero` (`Linux 6.14.0-37-generic`), `CONFIG_UDMABUF=y` is compiled built-in rather than as a loadable module, so `/etc/modprobe.d/99-zero-udmabuf.conf` is not applied on boot and `/sys/module/udmabuf/parameters/size_limit_mb` reverts to `64`. Under that default, `testCore` passes `15/16`, failing only `testDmaArenaGuardsAndLoop:189` (`128 MiB` `UDMABUF_CREATE` allocation; passes `16/16` in `0.61 s` when set to `256`).
- **Workaround / Status:** Production search (`velaQuery`, `8 MiB` ring) works cleanly even at `64 MiB`. To persist `256 MiB` across reboots for `testCore` 16/16 and 128 MiB storage benchmarks, pass `udmabuf.size_limit_mb=256` on the kernel command line or configure a `systemd-tmpfiles` `w` rule for `/sys/module/udmabuf/parameters/size_limit_mb`.
