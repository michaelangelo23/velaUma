#!/usr/bin/env python3
"""Golden retrieval benchmark harness for velaUma (zero-HDD-wake, per-query regression diffs)."""

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path


def match_rel(path: str, rels: list[str], qclass: str = "") -> bool:
    pl = path.lower().replace("\\", "/")
    base = pl.rsplit("/", 1)[-1]
    for r in rels:
        rl = r.lower().replace("\\", "/")
        if qclass == "PATH":
            if rl.startswith("/"):
                if pl == rl:
                    return True
            elif "/" in rl:
                if pl.endswith("/" + rl) or pl == rl:
                    return True
            else:
                if base == rl:
                    return True
        else:
            if rl in pl:
                return True
    return False


def run_one(vela_bin: str, q: str, top: int, extra_args: list[str]) -> dict:
    cmd = [vela_bin, "--text", q, "--json", "--top", str(top)] + extra_args
    t0 = time.monotonic()
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall_ms = (time.monotonic() - t0) * 1000.0
    if res.returncode != 0:
        raise RuntimeError(f"vela failed ({res.returncode}) on {q!r}: {res.stderr.strip()}")
    data = json.loads(res.stdout)
    data["_wall_ms"] = round(wall_ms, 2)
    return data


def main() -> int:
    ap = argparse.ArgumentParser(description="Run golden retrieval evaluation on velaUma")
    ap.add_argument("--golden", type=Path, default=Path("eval/golden.jsonl"))
    ap.add_argument("--vela", default="vela")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--compare", type=Path, default=None, help="Baseline eval JSON for per-query diff")
    ap.add_argument("--min-recall5", type=float, default=0.85)
    ap.add_argument("--max-p95-ms", type=float, default=150.0)
    ap.add_argument("--fail-on-hdd", action="store_true", default=True)
    ap.add_argument("--fail-on-regression", action="store_true", default=False)
    args = ap.parse_args()

    if not args.golden.is_file():
        print(f"[FAIL] Missing golden file: {args.golden}", file=sys.stderr)
        return 1

    raw_bytes = args.golden.read_bytes()
    golden_sha = hashlib.sha256(raw_bytes).hexdigest()
    rows = []
    for ln_no, line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        for req_k in ("id", "q", "class", "relevant", "neg"):
            if req_k not in obj:
                raise RuntimeError(f"{args.golden}:{ln_no} missing key {req_k!r}")
        rows.append(obj)

    if not rows:
        print("[FAIL] Empty golden dataset", file=sys.stderr)
        return 1

    per_query = []
    mrr10_list = []
    rec5_list = []
    exact1_list = []
    q_lat_ms = []
    hdd_total = 0
    forbidden_hits = 0
    ood_low_conf_hits = 0
    ood_total = 0

    for row in rows:
        data = run_one(args.vela, row["q"], args.top, [])
        hdd_b = int(data.get("hdd_read_bytes", 0))
        hdd_total += hdd_b
        results = data.get("results", [])
        paths = [r.get("path", "") for r in results]

        embed_ms = float(data.get("embed_ms", 0.0))
        lex_ms = float(data.get("lex_ms", 0.0))
        ivf_ms = float(data.get("ivf_ms", 0.0))
        rerank_ms = float(data.get("rerank_ms", 0.0))
        fuse_ms = float(data.get("fuse_ms", 0.0))
        vis_ms = float(data.get("vis_ms", 0.0))
        total_ms = embed_ms + lex_ms + ivf_ms + rerank_ms + fuse_ms + vis_ms
        q_lat_ms.append(total_ms)

        forb = row.get("forbidden", [])
        forb_bad = any(match_rel(p, forb, "") for p in paths) if forb else False
        if forb_bad:
            forbidden_hits += 1

        if row["neg"]:
            ood_total += 1
            low_c = bool(data.get("low_confidence", False))
            exact_any = any(bool(r.get("exact", False)) for r in results)
            if low_c and not exact_any:
                ood_low_conf_hits += 1
            per_query.append({
                "id": row["id"],
                "class": row["class"],
                "q": row["q"],
                "neg": True,
                "low_confidence": low_c,
                "exact_any": exact_any,
                "total_ms": round(total_ms, 2),
                "hdd_read_bytes": hdd_b,
                "top_path": paths[0] if paths else "",
            })
            continue

        rr = 0.0
        for idx, p in enumerate(paths[:10], start=1):
            if match_rel(p, row["relevant"], row["class"]):
                rr = 1.0 / idx
                break
        hit5 = 1.0 if any(match_rel(p, row["relevant"], row["class"]) for p in paths[:5]) else 0.0
        ex1 = 1.0 if (paths and match_rel(paths[0], row["relevant"], row["class"]) and not forb_bad) else 0.0

        mrr10_list.append(rr)
        rec5_list.append(hit5)
        exact1_list.append(ex1)
        per_query.append({
            "id": row["id"],
            "class": row["class"],
            "q": row["q"],
            "neg": False,
            "rr10": round(rr, 4),
            "hit5": int(hit5),
            "hit1": int(ex1),
            "forbidden_hit": forb_bad,
            "total_ms": round(total_ms, 2),
            "lex_ms": round(lex_ms, 2),
            "hdd_read_bytes": hdd_b,
            "top_path": paths[0] if paths else "",
        })

    q_lat_sorted = sorted(q_lat_ms)
    p50 = statistics.median(q_lat_sorted)
    p95_idx = min(len(q_lat_sorted) - 1, max(0, math.ceil(0.95 * len(q_lat_sorted)) - 1))
    p95 = q_lat_sorted[p95_idx]

    summary = {
        "golden_file": str(args.golden),
        "golden_sha256": golden_sha,
        "total_queries": len(rows),
        "pos_queries": len(mrr10_list),
        "ood_queries": ood_total,
        "optimizing_metric": "mrr_at_10",
        "mrr_at_10": round(sum(mrr10_list) / len(mrr10_list), 4),
        "recall_at_5": round(sum(rec5_list) / len(rec5_list), 4),
        "top1_acc": round(sum(exact1_list) / len(exact1_list), 4),
        "ood_reject_acc": round(ood_low_conf_hits / ood_total, 4) if ood_total else None,
        "forbidden_hits": forbidden_hits,
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "hdd_read_bytes_total": hdd_total,
    }

    by_class = {}
    for item in per_query:
        c = item["class"]
        by_class.setdefault(c, []).append(item)
    summary["by_class"] = {}
    for c, items in sorted(by_class.items()):
        if items[0]["neg"]:
            summary["by_class"][c] = {
                "n": len(items),
                "ood_reject_acc": round(sum(1 for x in items if x["low_confidence"] and not x["exact_any"]) / len(items), 4),
            }
        else:
            summary["by_class"][c] = {
                "n": len(items),
                "mrr10": round(sum(x["rr10"] for x in items) / len(items), 4),
                "hit5": round(sum(x["hit5"] for x in items) / len(items), 4),
                "hit1": round(sum(x["hit1"] for x in items) / len(items), 4),
            }

    out_obj = {"summary": summary, "queries": per_query}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")

    print(
        f"[EVAL] n={summary['total_queries']} MRR@10={summary['mrr_at_10']:.4f} (opt) | "
        f"Recall@5={summary['recall_at_5']:.4f} Top1={summary['top1_acc']:.4f} "
        f"OOD={summary['ood_reject_acc']} p50={summary['p50_ms']:.1f}ms "
        f"p95={summary['p95_ms']:.1f}ms hdd={hdd_total}B forb={forbidden_hits}"
    )
    for c, st in summary["by_class"].items():
        print(f"  class={c:7s} {st}")

    misses = [x for x in per_query if not x["neg"] and x["hit5"] == 0]
    if misses:
        print(f"  [MISSES@5] {len(misses)}:")
        for m in misses:
            print(f"    - {m['id']} ({m['class']}): {m['q']!r} -> top={m['top_path']}")

    regressions = 0
    if args.compare and args.compare.is_file():
        base = json.loads(args.compare.read_text(encoding="utf-8"))
        base_map = {q["id"]: q for q in base.get("queries", [])}
        bs = base.get("summary", {})
        print(
            f"[DIFF vs {args.compare}] MRR@10: {bs.get('mrr_at_10')} -> {summary['mrr_at_10']} | "
            f"Recall@5: {bs.get('recall_at_5')} -> {summary['recall_at_5']} | "
            f"p95: {bs.get('p95_ms')} -> {summary['p95_ms']}ms"
        )
        for cur in per_query:
            prev = base_map.get(cur["id"])
            if not prev:
                continue
            if not cur["neg"] and (cur["rr10"] != prev.get("rr10") or cur["hit5"] != prev.get("hit5")):
                delta = cur["rr10"] - prev.get("rr10", 0.0)
                tag = "IMPROVED" if delta > 0 else "REGRESSED"
                if delta < -0.1 or (prev.get("hit5", 0) == 1 and cur["hit5"] == 0):
                    regressions += 1
                print(f"  [{tag}] {cur['id']}: rr10 {prev.get('rr10')} -> {cur['rr10']} ({cur['top_path']})")

    if args.fail_on_hdd and hdd_total != 0:
        print(f"[FAIL] HDD read bytes non-zero: {hdd_total}", file=sys.stderr)
        return 1
    if forbidden_hits > 0:
        print(f"[FAIL] Forbidden negated hits returned: {forbidden_hits}", file=sys.stderr)
        return 1
    if summary["recall_at_5"] < args.min_recall5:
        print(f"[FAIL] Recall@5 {summary['recall_at_5']:.4f} < {args.min_recall5:.4f}", file=sys.stderr)
        return 1
    if summary["p95_ms"] > args.max_p95_ms:
        print(f"[FAIL] p95 {summary['p95_ms']:.1f}ms > {args.max_p95_ms:.1f}ms", file=sys.stderr)
        return 1
    if args.fail_on_regression and regressions > 0:
        print(f"[FAIL] {regressions} per-query regressions detected", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
