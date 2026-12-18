# velaUma

simple c11 + vulkan 1.4 + linux 6.14 storage-to-igpu compute runtime built for a shared-memory amd apu.

- share pinned `memfd` + `udmabuf` pages directly across nvme `io_uring` (`O_DIRECT`), cpu `sha-ni`, and mesa radv vulkan with zero staging copies.
- verify every 4 kb page inline using hardware `sha-ni` before the gpu reads it, and aim for bit-identical dot-product rankings.
- add a lightweight linux 6.14 `sched_ext` ebpf arbiter (gate g5) so background ddr4 streaming does not starve the igpu or hash workers.
- built around clean version-controlled milestones and raw benchmark logs tied directly to the target hardware (`zero`).

## reference host (`zero`)
- gigabyte ga-a320m-s2h rev 1.1 (linux mint 22.3, kernel 6.14.0-37-generic)
- amd athlon 200ge (2c/4t zen 1, avx2, sha-ni `5.68 gb/s`) + radeon vega 3 (`gfx902`, 3 cus, radv vulkan 1.4, `768 gflops` fp16)
- 8 gb dual-channel ddr4-2400 + kingston 256 gb nvme (`183k` 4k iops) + `hd1` 1 tb / `hd2` 500 gb

## measured gates (phase 0)
- gate g1 (`256 mib` ddr4 copy, 30 interleaved trials): vega 3 solo `32.00 gb/s` (`0.021%` drift) -> `-44.23%` with 2t stream (`17.85 gb/s`), `-48.55%` with 4t stream (`16.48 gb/s`) `[PASS]`
- gate g2 (`32 mib` zero-copy + `256 kib` sub-l2 compute reuse): `memfd` -> `udmabuf` -> radv (`memType=5`, `HOST_CACHED`), `0/8192` page-cache pages, `-EFAULT` on pfnmap gup, gen-1 + gen-2 compute & copy `0` stale bytes `[PASS]`
- gate g3 (`64 mib` coalesced compute read, 30 balanced trials): clean gpu `udmabuf` `34.17 gb/s` vs `GTT_WC` `34.79 gb/s` (`98.2%` clean-snoop parity, `[PASS]` go); dirty-line gpu `19.24 gb/s` (`55.5%`); scalar cpu read-back `14.97 gb/s` wb vs `0.036 gb/s` uswc (`~415.9x` from rounded JSON, `413.8x` unrounded)
- gate g4 (`128-d` exact dot products + aco isa, 24 crossed trials): `0` bit-errors (`524k+` exhaustive + full tail checks), `0` spills, native `v_pk_fma_f16`; batch q=8 `int4_fp16x2` **`81.05 gmac/s`** (`36` vgprs, `7` subgrp/simd) vs `int8_fp32` **`40.27 gmac/s`** (`20` vgprs) vs `int8_fp16x2` `27.40 gmac/s` (`84` vgprs) `[PASS]`
- gate g5 (`sched_ext` + `tp_btf` + pmu probe, abba `n=30`/sched trials): `tp_btf` + `perf_event` overhead `+28.08 us` (`0` ring/mux drops); `sched_idle` control `18.176 gb/s`, `eevdf` `18.281 gb/s` (`18.338` med) -> `scxVela` **`26.963 gb/s`** (`26.885` med, **`+47.50%`** mean gpu gain), `64 kib` l2-resident cache-hot retained `102.83%`, clean `SCX_EXIT_UNREG` (`64`) `[PASS]`


## measured runtime phases
- phase 1 (`128 mib` `velaRing` + `sha-ni` rfc 9162 storage, rotated `n=10`): raw `io_uring` `O_DIRECT` `1566.33 mib/s` -> 4t `sha-ni` verified **`1551.89 mib/s`** (`1556.49` med, `ci [1543.47, 1560.30]`, paired auth tax `+0.92%`), `0/0` cached pages, `5/5` shard + `3/3` meta tamper caught `[PASS]`

## quick start
```bash
cmake -S . -B build -G Ninja -DCMAKE_C_COMPILER=clang
cmake --build build -j2
ctest --test-dir build --output-on-failure
./build/gateG1Bus
./build/gateG2DmaBuf
./build/gateG3SnoopBw
./build/gateG4Shader
sudo ./build/gateG5Scx
./build/benchPhase1Scan
```
