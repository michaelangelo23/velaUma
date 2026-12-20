# velaUma

This is my local semantic search engine for `zero`, written in C11 with Vulkan
and Linux 6.14. I wanted a way to search my code, notes, PDFs, and figures
offline without cloud APIs or copying everything back and forth over the same
shared memory.

`v2.2.0` is the final version. It works well enough for what I need, so I'm
leaving it as is unless something breaks.

## How it works

The engine maps shared `memfd`/`udmabuf` pages directly across NVMe `io_uring`,
CPU `SHA-NI` Merkle verification, and Vulkan RADV (`INT4`/`INT8`, up to 768-d)
so data stays in place on the APU. Indexes and bundles carry SHA-256
commitments (`anchorHash` and `bundleHash`), and queries can output `.vprf`
proofs that verify offline without a GPU.

On top of that, it indexes code, docs, CSV/DOCX/PPTX, PDFs, PDF figures, and
loose images using `nomic-embed-text-v1.5`, `nomic-embed-vision-v1.5-int8`,
and optional `RapidOCR`. There is no background daemon; reindexing is manual
and incremental. There is also an optional `sched_ext` scheduler (`scxVela`)
to keep background reads from starving the iGPU.

## Hardware

Built for `zero` -- a Gigabyte GA-A320M-S2H rev 1.1 with an Athlon 200GE
(2C/4T), Radeon Vega 3 (3 CUs), 8 GB DDR4-2400, a 256 GB NVMe, and two hard
drives (1 TB + 500 GB), running Linux Mint 22.3 (kernel 6.14) offline by
default.

## More info

Raw benchmark and test outputs are in `results/`.
