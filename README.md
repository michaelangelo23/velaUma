# velaUma

An experimental Linux storage-to-iGPU compute project running standalone on my headless desktop node (`zero`: AMD Athlon 200GE, Radeon Vega 3 `gfx902`, 8 GB DDR4-2400, Kingston NVMe, Linux 6.14).

## Why I'm Building This

On a cheap shared-memory APU, the CPU and integrated GPU literally sit on the same DDR4 RAM, yet normal storage-to-GPU pipelines still copy the same pages multiple times, skip page verification under `O_DIRECT` (since `fs-verity` does not support `O_DIRECT`), and get stalled whenever background CPU work floods the shared memory bus.

`velaUma` explores four ideas working together on that hardware:
- Sharing pinned `memfd` + `/dev/udmabuf` pages directly across NVMe `io_uring` (`O_DIRECT`), CPU verification, and Mesa RADV Vulkan with zero staging copies.
- Verifying every 4 KB page inline using the Athlon 200GE's hardware `SHA-NI` before the GPU reads it.
- Keeping GPU dot-product rankings bit-identical and replayable regardless of out-of-order async I/O completions.
- Using a custom Linux `6.14` `sched_ext` eBPF scheduler driven by `gpu_scheduler` and `io_uring` tracepoints so background DDR4 hogs do not starve the GPU or the hash verifier.

## Current Status

Working through Phase 0 hardware proof gates (`G1` to `G5`) step by step before building the full runtime.

- **[PASS] Gate G1 (DDR4 bus contention):** On `zero`, Vega 3 solo copy bandwidth holds steady at `32.00 GB/s` (`0.02%` drift), and drops **`-44.2%` to `-48.6%`** (`17.46` / `16.47 GB/s`) when concurrent CPU STREAM runs on the shared DDR4-2400 bus.
- **[NEXT] Gate G2:** Zero-copy `memfd` + `io_uring` `O_DIRECT` + `/dev/udmabuf` into RADV Vulkan DMA-BUF + stale-cache reuse test.
- **[PENDING] Gates G3-G5:** Snooped vs USWC read bandwidth, exact FP32/FP16x2 shader correctness & ISA audit, and `sched_ext` + `tp_btf` eBPF probe.

## Repo Layout

- `include/`, `src/` -- modular C11 core (`vkCtx`, `gateStats`, and upcoming arena/io/crypto modules)
- `gates/` -- standalone Phase 0 hardware proof binaries (`gateG1Bus.c`, ...)
- `shaders/` -- GLSL/SPIR-V compute kernels
- `bpf/` -- Linux `6.14` `sched_ext` eBPF code
- `tests/` -- unit and live Vulkan leak/guard tests (`testCore.c`)
- `results/` -- raw measured JSON outputs
- `docs/` -- experiment log (`pocLog.md`) and issues log (`problems.md`)

## Build & Test (on `zero`)

```bash
cmake -S . -B build -G Ninja -DCMAKE_C_COMPILER=clang
cmake --build build -j2
ctest --test-dir build --output-on-failure
./build/gateG1Bus
```

## Notes

- Built with short `camelCase` naming and small modular files.
- `zero` stays offline and holds no GitHub credentials; commits happen locally on `zero` (mirrored to `/mnt/hd2/velaArchive/velaUma.git`) and get pushed to GitHub from my laptop.
