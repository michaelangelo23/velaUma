# velaUma

Standalone verified storage-to-iGPU compute runtime for `zero` (AMD Athlon 200GE Zen 1 + Radeon Vega 3 `gfx902`, Linux `6.14`, Mesa `25.0.7` RADV).

## Layout
- `include/` ? shared ABI and cache-line-aligned structs (`velaTypes.h`)
- `src/` ? modular C23 subsystems (`vk/`, `arena/`, `io/`, `crypto/`, `index/`, `verify/`)
- `shaders/` ? GLSL/SPIR-V Wave64 `v_pk_fma_f16` compute kernels
- `bpf/` ? Linux `6.14` `sched_ext` + `tp_btf` eBPF bus arbiter
- `gates/` ? Phase 0 Go/No-Go hardware proof micro-benchmarks (`G1`?`G5`)
- `docs/` ? `pocLog.md` and `problems.md`
- `results/` ? raw measured JSON artifacts

## Coding Conventions
- Short `camelCase` identifiers and filenames, modular single-responsibility files
- Short, concrete comments explaining hardware contracts and invariants
- No emojis; use `[PASS]`, `[FAIL]`, `[NOTE]`, `[WARNING]`
- Build parallelism capped at `-j2` (`2C/4T` host)

## Git Workflow (Credential-Free on `zero`)
- Commit locally on `zero` and mirror off-NVMe to `/mnt/hd2/velaArchive/velaUma.git` (`git push hd2 main --tags`).
- Push to GitHub from Windows laptop via `git pull ssh://zero/home/zero/velaUma main`.
