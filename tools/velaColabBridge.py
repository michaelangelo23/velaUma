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
import os
import struct
import urllib.parse
import urllib.request
from pathlib import Path

VMAN_VERSION = 2
DIM = 768
CODE_EXTS = {
    ".c", ".h", ".cc", ".cpp", ".hpp", ".py", ".sh", ".comp", ".glsl",
    ".rs", ".go", ".js", ".ts", ".tsx", ".java", ".v", ".sv", ".ps1",
}
SKIP_DIRS = {".git", "build", "node_modules", "__pycache__", "results", "target", ".cache"}


def compute_gguf_model_id(gguf_path: Path, dim: int = DIM) -> bytes:
    h = hashlib.sha256()
    with gguf_path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return hashlib.sha256(b"VEMB_GGUF_V2\x00" + struct.pack("<I", dim) + h.digest()).digest()


def _is_comment_or_doc_line(line: str) -> bool:
    s = line.lstrip(" \t")
    if not s or s[0] in ("\n", "\r"):
        return False
    return s.startswith(("@", "*", "//", "/*"))


def _is_code_boundary_line(line: str) -> bool:
    if len(line) < 6 or line[0].isspace() or line[0] in ("}", "#", "/"):
        return False
    if line.startswith(("def ", "async def ", "class ", "function ")):
        return True
    trim = line.rstrip()
    ends_semi = trim.endswith(";")
    if "(" in line and not ends_semi:
        return True
    if not ends_semi and line.startswith(("struct ", "enum ")) and "{" in line:
        return True
    return False


def chunk_code_or_text(path: Path, chunk_lines: int = 24, overlap: int = 6) -> list[str]:
    raw = path.read_bytes()
    if not raw or b"\x00" in raw:
        return []
    txt = raw.decode("utf-8", errors="replace")
    # Split strictly on '\n' to match C chunkTextBuffer
    lines = [ln + ("\n" if i < txt.count("\n") else "") for i, ln in enumerate(txt.split("\n"))]
    if lines and lines[-1] == "":
        lines.pop()
    if not lines:
        return []
    disp_b = str(path).encode("utf-8")
    if len(disp_b) > 256:
        disp_b = disp_b[-256:]
    disp = disp_b.decode("utf-8", errors="ignore")
    code_struct = path.suffix.lower() in CODE_EXTS
    line_bytes = [len(ln.encode("utf-8")) for ln in lines]
    pref = [0]
    for lb in line_bytes:
        pref.append(pref[-1] + lb)
    out = []
    l0 = 0
    n = len(lines)
    while l0 < n:
        l1 = min(n, l0 + chunk_lines)
        while l1 > l0 + 1 and (pref[l1] - pref[l0]) > 1024:
            l1 -= 1
        hit_struct = False
        if code_struct and l1 > l0 + 12:
            for lk in range(l0 + 12, l1):
                b_span = pref[lk] - pref[l0]
                if b_span >= 384 and _is_code_boundary_line(lines[lk]):
                    bk = lk
                    for _ in range(4):
                        if bk > l0 + 8 and _is_comment_or_doc_line(lines[bk - 1]):
                            bk -= 1
                        else:
                            break
                    l1 = bk
                    hit_struct = True
                    break
        body = "".join(lines[l0:l1])
        if body.strip():
            out.append(f"search_document: {disp}\n{body}")
        if l1 >= n:
            break
        span = l1 - l0
        ov = 0 if hit_struct else (overlap * span) // chunk_lines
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
                if any(part in SKIP_DIRS or part.startswith(".") for part in p.parts):
                    continue
                if p.suffix.lower() not in (".c", ".h", ".py", ".sh", ".md", ".txt", ".comp", ".v", ".sv", ".java", ".tsx", ".ts", ".cpp", ".ps1"):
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
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "http" and host not in ("127.0.0.1", "localhost", "::1"):
        if os.environ.get("VELA_ALLOW_REMOTE_HTTP") != "1":
            raise RuntimeError(
                f"Refusing plaintext HTTP to non-loopback host {host!r}; "
                "use https:// or set VELA_ALLOW_REMOTE_HTTP=1"
            )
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
        vecs = []
        for d in sorted(data["data"], key=lambda x: x.get("index", 0)):
            emb = d["embedding"]
            if emb and isinstance(emb[0], list):
                raise RuntimeError("Per-token nested embedding not supported; enable --pooling mean")
            vecs.append(emb)
        return vecs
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
                sub = chunks[i:i + args.batch]
                batch_vecs = post_embed_batch(args.url, sub)
                if len(batch_vecs) != len(sub):
                    raise RuntimeError(f"Batch size mismatch: requested {len(sub)}, got {len(batch_vecs)}")
                for v in batch_vecs:
                    if len(v) != DIM:
                        raise RuntimeError(f"Expected dim={DIM}, got {len(v)}")
                    all_vecs.extend(v)
            if len(all_vecs) != len(chunks) * DIM:
                raise RuntimeError("Total vector element mismatch")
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
