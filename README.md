# velaUma

simple c11 + vulkan 1.4 + linux 6.14 zero-copy local semantic search and verifiable vector reranking engine for a shared-memory amd apu.

- share pinned `memfd` + `udmabuf` pages directly across nvme `io_uring` (`O_DIRECT`, `IOSQE_FIXED_FILE`), cpu `sha-ni` 64-page aligned subtree verification, and mesa radv vulkan (`128-d` to `768-d`) with zero staging copies.
- bind dataset format, dimension, counts, quantization scale, rfc 9162 merkle root, cluster-packed ivf routing table (`.vidx`), and file/line/snippet store (`.vdocs`) under a single 32-byte `v2` `anchorHash`.
- run daily local `nomic-embed` `768-d` file search completely non-root via `velaPack ingest` and `velaQuery` (distinct-file ranking + `--chunks` + offline full ivf+rerank `.vprf` proofs verified with no gpu by `velaReplay`).
- optionally pair with a lightweight linux 6.14 `sched_ext` ebpf arbiter (`scxVela`, per-cpu stats, `ROLE_CRIT`/`ROLE_VERIFY`, anti-starvation ceiling) so background ddr4 streaming does not starve the igpu or innocent cache-hot bystanders.

## reference host (`zero`)
- gigabyte ga-a320m-s2h rev 1.1 (linux mint 22.3, kernel 6.14.0-37-generic)
- amd athlon 200ge (2c/4t zen 1, avx2, sha-ni `5.68 gb/s`) + radeon vega 3 (`gfx902`, 3 cus, radv vulkan 1.4, `768 gflops` fp16)
- 8 gb dual-channel ddr4-2400 + kingston 256 gb nvme (`183k` 4k iops) + `hd1` 1 tb / `hd2` 500 gb

## measured gates (phase 0 + v2 g5)
- gate g1 (`256 mib` ddr4 copy, 30 interleaved trials): vega 3 solo `32.00 gb/s` (`0.021%` drift) -> `-44.23%` with 2t stream (`17.85 gb/s`), `-48.55%` with 4t stream (`16.48 gb/s`) `[PASS]`
- gate g2 (`32 mib` zero-copy + `256 kib` sub-l2 compute reuse): `memfd` -> `udmabuf` -> radv (`memType=5`, `HOST_CACHED`), `0/8192` page-cache pages, `-EFAULT` on pfnmap gup, gen-1 + gen-2 compute & copy `0` stale bytes `[PASS]`
- gate g3 (`64 mib` coalesced compute read, 30 balanced trials): clean gpu `udmabuf` `34.17 gb/s` vs `GTT_WC` `34.79 gb/s` (`98.2%` clean-snoop parity); dirty-line gpu `19.24 gb/s` (`55.5%`); scalar cpu read-back `14.97 gb/s` wb vs `0.036 gb/s` uswc (`~415.9x`) `[PASS]`
- gate g4 (`128-d` exact dot products + aco isa, 24 crossed trials): `0` bit-errors (`524k+` exhaustive + tail checks), `0` spills, native `v_pk_fma_f16`; batch q=8 `int4_fp16x2` **`81.05 gmac/s`** (`36` vgprs, `7` subgrp/simd) vs `int8_fp32` **`40.27 gmac/s`** (`20` vgprs) vs `int8_fp16x2` `27.40 gmac/s` (`84` vgprs) `[PASS]`
- gate g5 (`scxVela` v2 un-whitelisted bystander, abba `n=30`/sched): `tp_btf` + `perf_event` overhead `+24.72 us` (`0` ring/mux drops); `sched_idle` ctrl `18.245 gb/s`, `eevdf` `18.128 gb/s` (`18.273` med, hog `14.818 gb/s`) -> `scxVela` **`25.852 gb/s`** (`28.119` med, **`+42.61%`** mean gpu gain, hog throttled to `7.722 gb/s`), un-whitelisted `64 kib` l2-resident bystander retained **`107.24%`** (`760.88` vs `709.54 mops/s`), clean `SCX_EXIT_UNREG` (`64`) `[PASS]`

## measured runtime (v2.0)
- phase 1 (`128 mib` `velaRing` + 64-page aligned subtree `sha-ni` rfc 9162, `122.07 mib` `int8` / `61.04 mib` `int4`, rotated `n=10`): raw `io_uring` `O_DIRECT` `1566.64 mib/s` -> 1t verified `1345.78 mib/s`, 2t verified **`1562.14 mib/s`** (`ci [1561.95, 1562.33]`), 4t verified **`1561.30 mib/s`** (`ci [1560.97, 1561.62]`, 4t paired auth tax **`+0.34%`** `ci [+0.32%, +0.36%]`), `0/0` cached pages, `6/6` clean controls, `5/5` shard + `3/3` meta tamper caught, `6` gpu quarantine refusals `[PASS]`
- phase 2 (tiled `768-d`-ready shaders + static slab descriptors + avx2 top-k & avx2 4t cpu baseline, `1m` `128-d` `q=8` `k=10`, rotated `6x10`): `int4` `61.04 mib` full verified **`39.94 ms`** (`ci [39.89, 39.99]`, `25.64 gmac/s`, `1528.23 mib/s`, paired **`2.82x`** vs avx2 4t cpu `112.75 ms`, **`1.70x`** vs pipelined posix+staging `68.08 ms`, verify tax **`+1.38%`** `ci [+1.19%, +1.58%]`); `int8` `122.07 mib` **`78.85 ms`** (`1548.13 mib/s`, `1.13x` vs avx2 4t cpu `88.81 ms`); `60/60` exact, `100/100` ooo replay, `6/6` `.vprf` tamper caught `[PASS]`
- phase 4 (7-arm interleaved ablation under `2t` stream + `64 kib` bystander, `n=10` rounds, `1m` `int4` `q=8`): `a1` posix-pipe `241.61 ms` (`319.48 mj/q`, hog `25.62 gb/s`) -> `a1b` `io_uring` 48-slot+staging `114.05 ms` (`161.18 mj/q`) -> `a2` `udmabuf` unver `62.45 ms` (`+43.40%` `ci [+31.80%, +55.00%]` vs `a1b`) -> `a3` `udmabuf+sha-ni` `eevdf` `65.98 ms` -> `a4a` blanket `69.64 ms` -> `a4b` blanket+verif `41.58 ms` (`hot=184.46 mops/s`, `37.1%`) -> **`a5` full `velaUma` (`scxVela` v2)** **`41.00 ms`** (`p50=40.69`, `p95=42.25 ms`, `195.12 qps`, `52.88 mj/q` pkg rapl, hog `4.42 gb/s`, paired drop **`+83.00%`** vs `a1`, **`+63.09%`** vs `a1b`, **`+36.44%`** vs `a3`, **`+40.73%`** vs `a4a`, `+1.31%` `ci [-1.32%, +3.94%]` tie vs `a4b`, `hot=742.55 mops/s` = **`4.03x`** vs `a4b`), `70/70` exact, `30/30` clean `SCX_EXIT_UNREG` `[PASS]`
- real `sift-1m` (`1,000,000 x 128`, non-root `uid=1000`, `k=256` cluster-packed lloyd's k-means on nvme, `n=100` queries, exact l2 gt): `int8` recall@10 `nprobe=4` `77.9%` (`5.24 ms`), `nprobe=8` `86.3%` (`9.52 ms`), `nprobe=16` **`88.2%`** (`18.56 ms`), `nprobe=32` **`88.6%`** (`35.69 ms`); `int4` recall@10 `30.7-31.6%` (`3.04-19.00 ms`, non-negative `[0..218]` histogram uses only 3 positive bits in signed `int4`); `8/8` query-0 offline full ivf+rerank `.vprf` proofs verified (`2.88-35.98 ms`, no gpu) `[PASS]`
- real `nomic-embed-text-v1.5` (`768-d`, non-root, `54` files, `929` chunks, `k=32`, warm local `llama-server`, `10` queries, overlap@10 vs `int8` full): `int4` full **`92.0%`** (`3.98 ms` rerank, `10/10` top-1 in ref top-10), `int4` `nprobe=16` **`89.0%`** (`3.74 ms` rerank, `156.85 ms` total incl. `102.77 ms` cpu embed), `int4` `nprobe=8` `83.0%` (`4.61 ms` rerank), `int8` `nprobe=16` **`95.0%`** (`4.75 ms` rerank), `2/2` query-0 offline full ivf+rerank `.vprf` proofs verified (`0.73 ms` mean, no gpu) `[PASS]`
- v2.1 hardened multi-drive + interactive repl (`653` files, `2,594` chunks, `45` extracted docs, `k=64`, `int4` `768-d`, non-root, `wifiStat=OFF`): vulkan `-ngl 99` run 1 `23m20.8s` (`anchor=4e82531e...`), cached `vman v2` run 2 **`24.04 s`** (`653/653` files cached, identical anchor); cpu one-shot query `70.19 ms` (`embed=67.23 ms`, `ivf=0.06 ms`, `rerank=2.90 ms`), interactive pty `69-71 ms` (`0.8-3.7 ms` rerank) with `/open`, `/proof` (`0.71-0.86 ms` offline no-gpu), `5/5` piped+pty ctrl+c/sigterm checks, `0` orphans `[PASS]`

## quick start
```bash
cmake -S . -B build -G Ninja -DCMAKE_C_COMPILER=clang
cmake --build build -j2
ctest --test-dir build --output-on-failure

# daily non-root local semantic file search (nomic-embed 768-d)
./build/velaPack ingest --dir /path/to/repo --fmt int4 --clusters 32 --out /tmp/myRepo
ANCHOR=$(./build/velaPack verify --prefix /tmp/myRepo | sed -n 's/.*anchor=\([0-9a-f]\{64\}\).*/\1/p')
./build/velaQuery --index /tmp/myRepo --anchor "$ANCHOR" --text "zero copy udmabuf sync" --top 5 --nprobe 8 --proof /tmp/q.vprf
./build/velaReplay --proof /tmp/q.vprf --anchor "$ANCHOR" --nprobe 8 --require-ivf
# interactive repl with confined /open previews and private /proof verification
./build/velaQuery --index /tmp/myRepo --anchor "$ANCHOR" --root-dir /path/to/repo --interactive

# benchmarks (benchV2Real / benchPhase1Scan / benchPhase2Rerank run non-root; G5 & Phase 4 need root for sched_ext)
./build/benchPhase1Scan
./build/benchPhase2Rerank
./build/benchV2Real
sudo ./build/gateG5Scx
sudo ./build/benchPhase4Ablate
```
