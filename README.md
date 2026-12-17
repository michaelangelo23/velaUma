# velaUma

simple c11 + vulkan 1.4 + linux 6.14 storage-to-igpu compute runtime built for a shared-memory amd apu.

- share pinned `memfd` + `udmabuf` pages directly across nvme `io_uring` (`O_DIRECT`), cpu `sha-ni`, and mesa radv vulkan with zero staging copies.
- verify every 4 kb page inline using hardware `sha-ni` before the gpu reads it, and keep dot-product rankings bit-identical.
- use a lightweight linux 6.14 `sched_ext` ebpf arbiter so background ddr4 streaming does not starve the igpu or hash workers.
- built around clean version-controlled milestones and raw benchmark logs tied directly to the target hardware (`zero`).

## reference host (`zero`)
- gigabyte ga-a320m-s2h rev 1.1 (linux mint 22.3, kernel 6.14.0-37-generic)
- amd athlon 200ge (2c/4t zen 1, avx2, sha-ni `5.68 gb/s`) + radeon vega 3 (`gfx902`, 3 cus, radv vulkan 1.4, `768 gflops` fp16)
- 8 gb dual-channel ddr4-2400 + kingston 256 gb nvme (`183k` 4k iops) + `hd1` 1 tb / `hd2` 500 gb

## measured gates (phase 0)
- gate g1 (`256 mib` ddr4 copy, 30 interleaved trials): vega 3 solo `32.00 gb/s` (`0.02%` drift) -> `-44.2%` with 2t stream (`17.46 gb/s`), `-48.6%` with 4t stream (`16.47 gb/s`) `[PASS]`
- gate g2 (`32 mib` zero-copy + `256 kib` sub-l2 compute reuse): `memfd` -> `udmabuf` -> radv (`memType=5`, `HOST_CACHED`), `0/8192` page-cache pages, `-EFAULT` on pfnmap gup, gen-1 + gen-2 compute & copy `0` stale bytes `[PASS]`
- gate g3 (`64 mib` coalesced compute read, 30 balanced trials): clean gpu `udmabuf` `34.17 gb/s` vs `GTT_WC` `34.79 gb/s` (`98.2%` parity, `[PASS]` go); dirty-line gpu `19.24 gb/s`; scalar cpu read-back `14.97 gb/s` wb vs `0.04 gb/s` uswc (`413.8x` cliff)
- gate g4 (`128-d` exact dot products + aco isa, 24 counterbalanced trials): `0` bit-errors (`524k+` exhaustive/tail checks), `0` spills, native `v_pk_fma_f16`; batch q=8 `int4_fp16x2` **`82.98 gmac/s`** (`36` vgprs, `7` subgrp/simd) vs `int8_fp32` **`41.28 gmac/s`** (`20` vgprs) vs `int8_fp16x2` `26.78 gmac/s` (`84` vgprs) `[PASS]`
- gate g5 (`sched_ext` + `tp_btf` probe): pending

## quick start
```bash
cmake -S . -B build -G Ninja -DCMAKE_C_COMPILER=clang
cmake --build build -j2
ctest --test-dir build --output-on-failure
./build/gateG1Bus
./build/gateG2DmaBuf
./build/gateG3SnoopBw
./build/gateG4Shader
```
