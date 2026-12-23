#!/usr/bin/env python3
"""Optional Google Colab GPU embedding bridge for velaUma (produces exact VMAN .vmanifest seeds).

Usage:
  1) On zero (or laptop with copied files):
     python3 tools/velaColabBridge.py export --dirs /home/zero/velaUma --out /tmp/colab_chunks.jsonl
     (Only exports non-private paths you pass; never auto-scans private dirs.)
  2) On Google Colab (T4 / L4 GPU running llama-server on nomic-embed-text-v1.5.Q8_0.gguf):
     python3 velaColabBridge.py embed --in colab_chunks.jsonl --url http://127.0.0.1:8080 \
         --model-id 596552d7fff0ea62c2183eb01aca794ac2f8308d1e18e7b6da26eddd3f8c2cb0 \
         --backend 1 --out colab.vmanifest
  3) Back on zero:
     vela reindex --seed-manifest /tmp/colab.vmanifest
"""

import argparse
import hashlib
import json
import struct
import urllib.request
from pathlib import Path

VMAN_VERSION = 1
DIM = 768


def compute_gguf_model_id(gguf_path: Path, dim: int = DIM) -> bytes:
    h = hashlib.sha256()
    with gguf_path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return hashlib.sha256(b"VEMB_GGUF_V2\x00" + struct.pack("<I", dim) + h.digest()).digest()


def chunk_code_or_text(path: Path, chunk_lines: int = 24, overlap: int = 4) -> list[str]:
    raw = path.read_bytes()
    if not raw or b"\x00" in raw:
        return []
    txt = raw.decode("utf-8", errors="replace")
    lines = txt.splitlines(keepends=True)
    if not lines:
        return []
    disp = str(path)
    if len(disp) > 256:
        disp = disp[-256:]
    out = []
    l0 = 0
    n = len(lines)
    while l0 < n:
        l1 = min(n, l0 + chunk_lines)
        while l1 > l0 + 1 and sum(len(lines[k].encode("utf-8")) for k in range(l0, l1)) > 1024:
            l1 -= 1
        body = "".join(lines[l0:l1])
        if body.strip():
            out.append(f"search_document: {disp}\n{body}")
        if l1 >= n:
            break
        span = l1 - l0
        ov = (overlap * span) // chunk_lines
        if ov >= span:
            ov = max(0, span - 1)
        nxt = l1 - ov
        l0 = nxt if nxt > l0 else l0 + 1
    return out


def cmd_export(args) -> int:
    rows = 0
    with args.out.open("w", encoding="utf-8") as out_f:
        for d in args.dirs:
            root = Path(d)
            for p in sorted(root.rglob("*")):
                if not p.is_file():
                    continue
                if p.suffix.lower() not in (".c", ".h", ".py", ".sh", ".md", ".txt", ".comp"):
                    continue
                chunks = chunk_code_or_text(p)
                if not chunks:
                    continue
                h = hashlib.sha256()
                for c in chunks:
                    h.update(c.encode("utf-8"))
                out_f.write(json.dumps({
                    "path": str(p),
                    "hash": h.hexdigest(),
                    "chunks": chunks,
                }) + "\n")
                rows += 1
    print(f"[PASS] Exported {rows} files -> {args.out}")
    return 0


def post_embed_batch(url: str, texts: list[str]) -> list[list[float]]:
    payload = json.dumps({"input": texts}).encode("utf-8")
    req = urllib.request.Request(
        url.rstrip("/") + "/embedding",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if isinstance(data, list):
        vecs = []
        for item in sorted(data, key=lambda x: x.get("index", 0)):
            emb = item["embedding"]
            if emb and isinstance(emb[0], list):
                emb = emb[0]
            vecs.append(emb)
        return vecs
    if isinstance(data, dict) and "data" in data:
        return [d["embedding"] for d in sorted(data["data"], key=lambda x: x.get("index", 0))]
    raise RuntimeError(f"Unexpected /embedding response shape: {type(data)}")


def cmd_embed(args) -> int:
    model_id = bytes.fromhex(args.model_id) if args.model_id else compute_gguf_model_id(args.gguf, DIM)
    if len(model_id) != 32:
        raise ValueError("model_id must be 32 bytes")

    entries = []
    with args.infile.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            chunks = obj["chunks"]
            all_vecs = []
            for i in range(0, len(chunks), args.batch):
                batch_vecs = post_embed_batch(args.url, chunks[i:i + args.batch])
                for v in batch_vecs:
                    if len(v) != DIM:
                        raise RuntimeError(f"Expected dim={DIM}, got {len(v)}")
                    all_vecs.extend(v)
            entries.append((bytes.fromhex(obj["hash"]), len(chunks), all_vecs))

    hctx = hashlib.sha256()
    hdr = struct.pack("<4sIIIII32s", b"VMAN", VMAN_VERSION, DIM, len(entries), args.backend, 0, model_id)
    hctx.update(hdr)
    with args.out.open("wb") as out_f:
        out_f.write(hdr)
        for fhash, nc, vecs in entries:
            rec = fhash + struct.pack("<I", nc) + struct.pack(f"<{len(vecs)}f", *vecs)
            hctx.update(rec)
            out_f.write(rec)
        out_f.write(hctx.digest())
    print(f"[PASS] Wrote {len(entries)} entries -> {args.out} ({args.out.stat().st_size} B)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Optional Colab GPU .vmanifest bridge for velaUma")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("export")
    pe.add_argument("--dirs", nargs="+", required=True)
    pe.add_argument("--out", type=Path, required=True)

    pm = sub.add_parser("embed")
    pm.add_argument("--in", dest="infile", type=Path, required=True)
    pm.add_argument("--url", default="http://127.0.0.1:8080")
    pm.add_argument("--model-id", default=None)
    pm.add_argument("--gguf", type=Path, default=None)
    pm.add_argument("--backend", type=int, default=1, help="1=VK, 0=CPU")
    pm.add_argument("--batch", type=int, default=16)
    pm.add_argument("--out", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "export":
        return cmd_export(args)
    return cmd_embed(args)


if __name__ == "__main__":
    raise SystemExit(main())
