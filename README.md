# velaUma

This is my local hybrid semantic + exact-symbol search engine for `zero`,
written in C11 with Vulkan and Linux 6.14. I wanted a way to search my code,
notes, PDFs, and figures offline without cloud APIs or copying everything back
and forth over the same shared memory.

`v2.3.0` is the current version. Queries run completely off the NVMe with zero
HDD wakeups (`0 B` read from `/dev/sd*`).

## How it works

The engine maps shared `memfd`/`udmabuf` pages directly across NVMe `io_uring`,
CPU `SHA-NI` Merkle verification, and Vulkan RADV (`INT4`/`INT8`, up to 768-d)
so data stays in place on the APU. Indexes and bundles carry SHA-256
commitments (`anchorHash` and `bundleHash`), and dense queries can output `.vprf`
proofs that verify offline without a GPU.

Alongside the dense `nomic-embed-text-v1.5` and `nomic-embed-vision-v1.5-int8`
indexes, `velaPack` builds a checksummed `.vlex` sidecar (pinned to `anchorHash` and `docsHash`) storing
`zlib`-compressed chunk bodies and a 4-field BM25F inverted index. `velaQuery`
pins exact identifiers (`camelCase`/`snake_case`), hex constants (`0x530`),
part numbers (`74LS138`), file paths, and quoted phrases above semantic 3-way
RRF hits, groups hits by file, and serves `/open N` and `/why N` from NVMe
cache without spinning up `/mnt/hd1` or `/mnt/hd2`. Incremental reindexing runs
manually via `vela reindex` (and during `zero`'s nightly `04:00` backup window).
There is also an optional `sched_ext` scheduler (`scxVela`) to keep background
reads from starving the iGPU.

## Hardware

Built for `zero` -- a Gigabyte GA-A320M-S2H rev 1.1 with an Athlon 200GE
(2C/4T), Radeon Vega 3 (3 CUs), 8 GB DDR4-2400, a 256 GB NVMe, and two hard
drives (1 TB + 500 GB), running Linux Mint 22.3 (kernel 6.14) offline by
default.

## More info

Raw benchmark and test outputs are in `results/`.
