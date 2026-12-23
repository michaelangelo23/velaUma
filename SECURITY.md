# Security Policy

## Threat Model & Defaults

`velaUma` is designed as an **offline-by-default** local search engine for `zero`:

- **Cryptographic Integrity:** `.vbundle`, `.vshard`, `.vmeta`, `.vidx`, `.vdocs`, `.vlex` v3, and `.vgraph` v2 artifacts carry `SHA-256` commitments (`anchorHash`, `docsHash`, `payloadHash`, `bundleHash`). Tampered or mismatched sidecars are rejected on load.
- **File & Memory Hardening:** Sidecars are written atomically with `0600` permissions (`mkostemp` + `fsyncParentDir`) and loaded with `O_NOFOLLOW | O_NONBLOCK`, strict size caps, and sorted-table validation.
- **Zero-HDD-Wake Query Path:** Standard `vela --text`, `--explain`, `--json`, `/why`, `/related`, `/open`, `/next`, and `/prev` read exclusively from NVMe sidecars (`hdd_read_bytes = 0`).
- **Loopback-Only Embedding Bridge:** `tools/velaColabBridge.py` defaults to `http://127.0.0.1:8080` and rejects non-loopback plaintext `http://` endpoints unless `VELA_ALLOW_REMOTE_HTTP=1` is explicitly set. Only export non-private directories when using external GPU runtimes.

## Reporting a Vulnerability

Open a private security advisory or contact the repository maintainer directly with reproduction steps.
