# velaUma

> **Offline-first, zero-copy C11 + Vulkan hybrid search engine for Linux UMA APUs — `~85 ms` p50 retrieval, SHA-256 Merkle proofs, and `0 B` rotational HDD wake.**

![Version](https://img.shields.io/badge/version-v2.4.1-blue)
![Language](https://img.shields.io/badge/language-C11%20%2B%20GLSL-orange)
![Compute](https://img.shields.io/badge/GPU-Vulkan%20RADV%20(INT4%2FINT8)-red)
![Kernel](https://img.shields.io/badge/Linux-6.14%2B%20(io__uring%20%7C%20udmabuf%20%7C%20sched__ext)-brightgreen)
![HDD Wake](https://img.shields.io/badge/HDD%20wake-0%20B-success)
![License](https://img.shields.io/badge/license-MIT%20(Modified)-lightgrey)

`velaUma` is a local hybrid **BM25F + dense text + vision** search engine built from scratch in **C11**, **Vulkan compute shaders**, and **Linux 6.14** primitives (`io_uring`, `memfd`/`udmabuf`, `SHA-NI`, `sched_ext`). It searches codebases, notes, PDFs, schematics, and figures completely offline on a low-power AMD APU (`zero`) without cloud APIs, host-to-device memory copies, or waking sleeping archive hard drives.

---

## Architecture: Zero-Copy UMA Pipeline

```text
  NVMe (.vidx / .vlex v3 / .vgraph v2)
          │
          ▼  io_uring (async direct I/O, 0 B from /dev/sd*)
  Shared memfd / udmabuf Pages  ◄──►  CPU SHA-NI Merkle Verification
          │                           (anchorHash / bundleHash / .vprf)
          ▼  zero-copy import
  Vulkan RADV Compute (INT4 / INT8, 768-d)
    ├─ Dense Text  (nomic-embed-text-v1.5)
    ├─ Dense Vision (nomic-embed-vision-v1.5-int8)
    └─ 4-Field BM25F + Exact Pinning + .vgraph Links + simhash64 Dedup
          │
          ▼  3-Way RRF + OOD Confidence Gate ([LOW CONFIDENCE])
  CLI / Structured JSON (--json) / Interactive (/open /why /related)
```

---

## Verified `v2.4.1` Benchmarks (on `zero`)

Measured on `zero` (**AMD Athlon 200GE 2C/4T**, **Radeon Vega 3 (3 CUs)**, **8 GB DDR4-2400**, **256 GB NVMe**, Linux 6.14) over **`3,222` text files (`99,196` chunks)** and **`479` visual files (`7,163` vectors)**:

| Suite | Queries / Checks | `MRR@10` | `Recall@5` | OOD Reject | Latency (`p50` / `p95`) | HDD Read |
|---|---:|---:|---:|---:|---:|---:|
| **`eval_300.jsonl`** (`evalPhaseBV241.json`) | `331` | **`0.8269`** | **`0.9595`** | **`94.3%`** | **`85.1 ms` / `135.8 ms`** | **`0 B`** |
| **`eval/golden.jsonl`** (`evalGoldenV241.json`) | `69` | **`0.7730`** | **`0.9219`** | **`100.0%`** | **`~85 ms`** | **`0 B`** |
| **`ctest` Unit & Integrity Suite** | `3 / 3` | — | — | — | — | **`0 B`** |
| **`stress_v24.py` Adversarial Suite** | `42 / 42` | — | — | — | — | **`0 B`** |

Raw JSON benchmark outputs are archived in `results/`.

---

## Key Engineering Highlights

- **True Zero-Copy on Unified Memory:** Maps `memfd`/`udmabuf` pages directly across NVMe `io_uring`, CPU `SHA-NI` verification, and Vulkan RADV compute shaders so vectors stay in place on the APU.
- **Cryptographic Integrity & Offline Proofs:** Every index and bundle carries SHA-256 commitments (`anchorHash`, `bundleHash`); dense queries can emit `.vprf` proofs verifiable offline without a GPU.
- **Precision-First Hybrid Retrieval:**
  - `.vlex` v3 sidecar stores `zlib`-compressed chunk bodies, `simhash64` near-duplicate signatures, per-file `mtime`, and a 4-field BM25F inverted index with compound-token preservation (`zero-fan-curve`, `zero-power-governor.service`).
  - Structural boundary chunking for source files (`.c`, `.h`, `.py`, `.sh`, `.comp`, `.ts`, `.tsx`, `.java`, `.v`, `.sv`, `.ps1`).
  - Exact pinning for identifiers, compound tokens, hex constants (`0x530` with C suffix canonicalization), part numbers (`74LS138`), file paths, and quoted phrases above 3-way RRF semantic hits.
  - `.vgraph` v2 static cross-file link graph (`#include`, markdown links, part/hex references) powering `/related N` and `--explain`.
- **Zero-Spindown Archive Guarantee:** Serves `/open N`, `/next`, `/prev`, `/why N`, and `/related N` entirely from NVMe cache (`0 B` read from `/dev/sda` or `/dev/sdb`).
- **Optional `sched_ext` & Colab Bulk Bridge:** Includes `scxVela` (`sched_ext` BPF scheduler) to prevent background reads from starving the iGPU, plus `tools/velaColabBridge.py` (`VMAN v2`) for optional bulk GPU re-embedding of non-private files.

---

## CLI & Agent-Ready JSON Interface

Designed for both interactive terminal use and scripting / AI agents:

```bash
# Structured JSON retrieval (for scripts & coding agents)
vela --text "0x530 74LS138 address decode" --json --top 5

# Inline or flag filtering + negation (ext and kind can relax, the folder never does)
vela --text "ext:c path:Silia -test timer interrupt" --explain

# Golden benchmark & system health check
vela eval
vela status
```

- **Filters:** `--ext EXT` (`ext:c`), `--path SUB` (`path:Silia`), `--kind src|md|pdf|csv|doc|img` (`kind:pdf`), `--newer YYYY-MM-DD` (`newer:2026-12-20`), and `-exclude` negation tokens. `path:` matches whole folder or file names, and a shortened name only counts when no whole name exists.
- **JSON telemetry:** Returns `query_class`, `missed_exact`, `low_confidence`, `relaxed`, `near_dups_collapsed`, per-stage `timing` (`embed_ms`, `lex_ms`, `ivf_ms`, `rerank_ms`, `vis_ms`, `fuse_ms`, `total_ms`), `hdd_read_bytes`, and per-hit `mtime`, `scores`, and `window`.
- **Interactive commands:** `/open N`, `/next`, `/prev`, `/why N` (per-field BM25F/rank decomposition), and `/related N` (`.vgraph` cross-file links).

---

## Build & Test

Dependencies on Ubuntu / Linux Mint (`x86_64`, Linux `6.14+`):

```bash
sudo apt install cmake gcc pkg-config libvulkan-dev liburing-dev \
  libbpf-dev glslang-tools spirv-tools bpftool zlib1g-dev
```

Build and run the test suite:

```bash
cmake -B build
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

---

## Target Hardware (`zero`)

Built and tuned for `zero` — a budget offline home-lab APU box:
- **Board / CPU / iGPU:** Gigabyte `GA-A320M-S2H` rev 1.1, AMD Athlon 200GE (`2C/4T`), Radeon Vega 3 (`3 CUs`)
- **Memory / Storage:** `8 GB` DDR4-2400, `256 GB` NVMe (active index + cache), `1 TB` + `500 GB` rotational HDDs (sleeping archive)
- **OS:** Linux Mint 22.3 (`kernel 6.14`), offline by default (`wifiOff`)

---

## Security & License

- **Security:** Offline-by-default design with SHA-256 index commitments and non-loopback `http://` guards in bridge tooling. See [`SECURITY.md`](SECURITY.md).
- **License:** MIT License with explicit exclusion addendum. See [`LICENSE`](LICENSE).
