# velaUma

`velaUma` is a C11, Vulkan 1.4, and Linux 6.14 zero-copy local semantic search and verifiable vector reranking engine built for a shared-memory AMD APU (`zero`).

## Overview

- **Zero-Copy Verified Datapath:** Shares pinned `memfd` + `udmabuf` pages directly across NVMe `io_uring` (`O_DIRECT`, `IOSQE_FIXED_FILE`), CPU `SHA-NI` 64-page subtree Merkle verification, and Mesa RADV Vulkan (`128-d` to `768-d`, `INT4`/`INT8`) without host-to-GPU staging copies.
- **Cryptographic Commitments & Offline Proofs:** Commits dataset metadata, Merkle roots, cluster-packed IVF routing tables (`.vidx`), and document metadata (`.vdocs`) under a 32-byte `v2` `anchorHash`, and couples text and visual sub-indexes into a 192-byte `.vbundle` (`bundleHash`, integrity digest pinned via `--bundle-hash`). Every query can emit offline `.vprf` proofs verified bit-identically without a GPU.
- **Offline Multimodal Multi-Drive Search:** Indexes source code, docs, CSV/DOCX/PPTX, PDFs, PDF figures, and standalone images (`.png`, `.jpg`, `.jpeg`, `.webp`) across local drives using `nomic-embed-text-v1.5` (`768-d`), `nomic-embed-vision-v1.5-int8` (`768-d`), and optional `RapidOCR` (`--ocr`), with incremental `VMAN v2` + SQLite checkpointing, interactive REPL (`vela`), compact ranked reference retrieval (`vela refs`), and SHA-256 provenance checks (`/open`).
- **Optional `sched_ext` Arbiter:** Pairs with a lightweight Linux 6.14 eBPF `sched_ext` scheduler (`scxVela`) to protect iGPU DDR4 bandwidth and cache-hot bystanders under background streaming load.

## Reference Host (`zero`)

- Gigabyte GA-A320M-S2H rev 1.1 running Linux Mint 22.3 (`6.14.0-37-generic`, Mesa 25.0.7 RADV)
- AMD Athlon 200GE (2C/4T Zen 1, AVX2, SHA-NI) with Radeon Vega 3 (`gfx902`, 3 CUs, Vulkan 1.4)
- 8 GB dual-channel DDR4-2400, 256 GB NVMe, `hd1` 1 TB, and `hd2` 500 GB (offline by default)

## Documentation & Results

- Full engineering log, architecture milestones, and measured benchmark/release results: `docs/pocLog.md`
- Operational issues, caveats, and verified resolutions: `docs/problems.md`
- Raw machine-readable gate and benchmark outputs: `results/`
