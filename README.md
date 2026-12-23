# velaUma

This is my local hybrid BM25F+dense search engine for `zero`, written in C11
with Vulkan and Linux 6.14. I wanted a way to search my code, notes, PDFs, and
figures offline without cloud APIs or copying everything back and forth over the
same shared memory.

`v2.4.1` is the current version. Queries run completely off the NVMe with zero
HDD wakeups (`0 B` read from `/dev/sd*`).

## How it works

The engine maps shared `memfd`/`udmabuf` pages directly across NVMe `io_uring`,
CPU `SHA-NI` Merkle verification, and Vulkan RADV (`INT4`/`INT8`, up to 768-d)
so data stays in place on the APU. Indexes and bundles carry SHA-256
commitments (`anchorHash` and `bundleHash`), and dense queries can output `.vprf`
proofs that verify offline without a GPU.

Alongside the dense `nomic-embed-text-v1.5` and `nomic-embed-vision-v1.5-int8`
indexes, `velaPack` builds a checksummed `.vlex` v3 sidecar (pinned to
`anchorHash`, `docsHash`, and `nFiles`) storing `zlib`-compressed chunk bodies,
`simhash64` signatures, per-file `mtime` timestamps, and a 4-field BM25F
inverted index with compound tokens (`zero-fan-curve`, `zero-power-governor.service`),
plus a static `.vgraph` v2 cross-file link sidecar (`#include`, markdown links,
part/hex refs). Source files (`.c`/`.h`/`.py`/`.sh`/`.comp`/`.ts`/`.tsx`/`.java`/`.v`/`.sv`/`.ps1`)
use structural boundary chunking. `velaQuery` pins exact identifiers, compound
tokens, hex constants (`0x530`), part numbers (`74LS138`), file paths, and
quoted phrases above semantic 3-way RRF hits, breaks ties by file `mtime`,
collapses near-duplicate files via `simhash64`, groups hits by file, flags weak
out-of-domain queries (`[LOW CONFIDENCE]`), and serves `/open N`, `/next`,
`/prev`, `/why N`, and `/related N` from NVMe cache without spinning up
`/mnt/hd1` or `/mnt/hd2`. Incremental reindexing runs manually via `vela reindex`
(and during `zero`'s nightly `04:00` backup window), with an optional
`.vmanifest` export/import bridge (`tools/velaColabBridge.py`) for bulk GPU
re-embeds. There is also an optional `sched_ext` scheduler (`scxVela`) to keep
background reads from starving the iGPU.

## CLI & JSON Flags (for scripting and AI agents)

- `vela --text "query" --json --top N`: structured output with `query_class`,
  `missed_exact`, `low_confidence`, `relaxed`, `near_dups_collapsed`, `timing`
  (`embed_ms`, `lex_ms`, `ivf_ms`, `rerank_ms`, `vis_ms`, `fuse_ms`,
  `total_ms`), `hdd_read_bytes`, and per-hit `mtime`, `scores`, and `window`.
- Filtering & exclusion (CLI flags or inline): `--ext EXT` (`ext:c`),
  `--path SUB` (`path:Silia`), `--kind src|md|pdf|csv|doc|img` (`kind:pdf`),
  `--newer YYYY-MM-DD` (`newer:2026-12-20`), and `-exclude` negation tokens
  (with progressive filter relaxation when zero hits match).
- `vela --text "query" --explain` / interactive `/why N` and `/related N`:
  per-field BM25F/rank decomposition and `.vgraph` cross-file links.
- `vela eval` (`tools/velaEval.py` on `eval/golden.jsonl`): golden retrieval
  benchmark (`MRR@10`, `Recall@5`, OOD reject accuracy, `p50`/`p95`, `0 B` HDD).
- `vela status`: NVMe index/model, RADV GPU, and rotational HDD counter check.

## Build & Test

Dependencies on Ubuntu/Mint (`x86_64`, Linux 6.14+):
`cmake`, `gcc`, `pkg-config`, `libvulkan-dev`, `liburing-dev`, `libbpf-dev`,
`glslang-tools`, `spirv-tools`, `bpftool`, and `zlib1g-dev`.

```bash
cmake -B build
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

## Hardware

Built for `zero` -- a Gigabyte GA-A320M-S2H rev 1.1 with an Athlon 200GE
(2C/4T), Radeon Vega 3 (3 CUs), 8 GB DDR4-2400, a 256 GB NVMe, and two hard
drives (1 TB + 500 GB), running Linux Mint 22.3 (kernel 6.14) offline by
default.

## More info

Raw benchmark and test outputs are in `results/`.
