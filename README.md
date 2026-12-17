# velaUma

simple c11 + vulkan 1.4 + linux 6.14 storage-to-igpu compute runtime built for a shared-memory amd apu.

- share pinned `memfd` + `udmabuf` pages directly across nvme `io_uring` (`O_DIRECT`), cpu `sha-ni`, and mesa radv vulkan with zero staging copies.
- verify every 4 kb page inline using hardware `sha-ni` before the gpu reads it, and keep dot-product rankings bit-identical.
- use a lightweight linux 6.14 `sched_ext` ebpf arbiter so background ddr4 streaming does not starve the igpu or hash workers.

## reference host (`zero`)
- gigabyte ga-a320m-s2h rev 1.1 (linux mint 22.3, kernel 6.14.0-37-generic)
- amd athlon 200ge (2c/4t zen 1, avx2, sha-ni `5.68 gb/s`) + radeon vega 3 (`gfx902`, 3 cus, radv vulkan 1.4, `768 gflops` fp16)
- 8 gb dual-channel ddr4-2400 + kingston 256 gb nvme (`183k` 4k iops) + `hd1` 1 tb / `hd2` 500 gb

## measured gates (phase 0)
- gate g1 (`256 mib` ddr4 copy, 30 interleaved trials): vega 3 solo `32.00 gb/s` (`0.02%` drift) -> `-44.2%` with 2t stream (`17.46 gb/s`), `-48.6%` with 4t stream (`16.47 gb/s`) `[PASS]`
- gates g2-g5 (`udmabuf` zero-copy, snoop vs uswc bw, exact shader math, `sched_ext` probe): pending

## quick start
```bash
cmake -S . -B build -G Ninja -DCMAKE_C_COMPILER=clang
cmake --build build -j2
ctest --test-dir build --output-on-failure
./build/gateG1Bus
```

## version control
commits are made locally on `zero` (mirrored to `/mnt/hd2/velaArchive/velaUma.git`) and pushed to github from my laptop so `zero` stays offline with no cloud credentials.
