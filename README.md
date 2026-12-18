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
- gate g5 (`sched_ext` 3-dsq + `tp_btf` + pmu probe, abba `n=30`/sched trials): `tp_btf` + `perf_event` overhead `+5.48 us` (`0` ring/mux drops); `sched_idle` control `18.391 gb/s`, `eevdf` `18.204 gb/s` (`18.362` med) -> `scxVela` **`27.757 gb/s`** (`28.763` med, **`+52.48%`** mean gpu gain), `64 kib` l2-resident cache-hot retained `103.45%`, clean `SCX_EXIT_UNREG` (`64`) `[PASS]`


## measured runtime phases
- phase 1 (`128 mib` `velaRing` + `sha-ni` rfc 9162 storage, `122.07 mib` `int8` / `61.04 mib` `int4`, rotated `n=10`): raw `io_uring` `O_DIRECT` `1563.28 mib/s` -> 4t `sha-ni` verified **`1551.23 mib/s`** (`1558.28` med, `ci [1541.39, 1561.07]`, paired auth tax `+0.77%` `ci [+0.01%, +1.53%]`), `0/0` cached pages, `6/6` clean controls, `5/5` shard + `3/3` meta tamper caught, `6` real gpu quarantine refusals `[PASS]`

- phase 2 (`velaVk` + `velaPipe` + `velaReplay`, `1m` vecs `q=8` `k=10`, rotated `6x10`): `int4` `61.04 mib` full verified **`49.27 ms`** (`20.79 gmac/s`, `1239.3 mib/s`, paired **`4.89x`** `ci [4.76, 5.02]` vs 4t cpu `240.58 ms`, **`1.75x`** `ci [1.70, 1.81]` vs pipelined posix+staging `86.31 ms`, verify tax `+14.97%` `ci [+11.87%, +18.07%]`); `int8` `122.07 mib` **`79.61 ms`** (`1533.4 mib/s`, `2.08x` `ci [2.04, 2.12]` vs 4t cpu); `60/60` bit-exact, `100/100` ooo replay, `6/6` `.vprf` tamper caught, `cached4=0/0`, `cached8=0/0` `[PASS]`

- phases 3-4 (`velaScx` + `velaIndex` + 6-arm interleaved ablation under `2t` stream + `64 kib` bystander, `n=10` rounds, `1m` `int4` `q=8`): `a1` posix-pipe `255.68 ms` (`336.3 mj/q`) -> `a3` `eevdf` verified `102.38 ms` -> `a4a` `bwlock++` blanket `109.50 ms` -> `a4b` blanket+fav `48.84 ms` (`hot=15.3%`) -> **`a5` full `velaUma`** **`53.38 ms`** (`p95=58.07 ms`, `149.9 qps`, `63.7 mj/q` pkg rapl, paired latency reduction `+79.1%` vs `a1`, `+47.8%` vs `a3`, `+51.2%` vs `a4a`, `hot=60.3%` = `3.94x` vs `a4b`), `60/60` exact, ivf `251.1 kib` + offline replay `1/1` `[PASS]`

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
./build/benchPhase2Rerank
sudo ./build/benchPhase4Ablate
```
