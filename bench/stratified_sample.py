# -*- coding: utf-8 -*-
"""按真实 query 难度分布对 19 数据集做分层抽样，产出评测集清单。

流程：
  1. 读 bench/results 答案矩阵（load_matrix），用「锚模型答对比例」给每题打难度档（易/中/难）；
  2. 汇总「当前评测集」难度分布，与「真实 query」目标分布对比；
  3. 分层抽样：按目标分布给每档分配题量，各档内随机抽（种子固定，可复现）；
  4. 产出清单（dataset / index / tier / 锚答对比例 / 题面摘要），并打印「当前 vs 目标」对比。

难度档位（对齐 bench/difficulty.py）：锚答对比例 = (edge + cloud) 两模型答对数 / 2，
即 IRT「答错比例」的 2 模型近似（端侧 27B 出一个卷面、云侧 Flash 出一个卷面）：
  rate=1.0（都对）→ easy；rate=0.5（仅云对）→ medium；rate=0.0（都对错）→ hard。

用法：
  python bench/stratified_sample.py --results bench/results \
      --target easy:0.60,medium:0.30,hard:0.10 --total 1000 --out sampled.jsonl
  python bench/stratified_sample.py --synthetic               # 冒烟：合成矩阵演示（无真实结果时）
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from difficulty import (  # noqa: E402
    TIERS, TIER_LABELS, correctness_to_tier, fmt_distribution,
    normalize_distribution, target_counts, tier_distribution,
)


def anchor_rate(q) -> float:
    """单题锚答对比例：端/云两模型答对数 / 2（0, 0.5, 1）。"""
    return (float(q.edge.quality) + float(q.cloud.quality)) / 2.0


def assign_tiers(queries):
    """返回 {tier: [query, ...]}，按 anchor_rate 分档。"""
    buckets = {t: [] for t in TIERS}
    for q in queries:
        buckets[correctness_to_tier(anchor_rate(q))].append(q)
    return buckets


def sample_manifest(queries, target_dist, total, seed=42):
    """分层抽样 → (rows, stats)。rows 每行是清单 dict；stats 含当前分布/目标分布/每档余量信息。"""
    queries = list(queries)
    buckets = assign_tiers(queries)
    tgt = target_counts(target_dist, total)
    rng = np.random.default_rng(seed)

    rows = []
    for t in TIERS:
        pool = buckets[t]
        k = min(tgt[t], len(pool))
        picked = list(rng.choice(pool, size=k, replace=False)) if k else []
        for q in picked:
            rows.append({
                "dataset": q.dataset,
                "index": q.index,
                "tier": t,
                "anchor_rate": round(anchor_rate(q), 2),
                "edge_correct": float(q.edge.quality),
                "cloud_correct": float(q.cloud.quality),
                "query": (q.origin_query or q.prompt or "").strip(),
            })

    stats = {
        "total_available": len(queries),
        "target_total": total,
        "target_dist": normalize_distribution(target_dist),
        "target_counts": tgt,
        "current_dist": tier_distribution(correctness_to_tier(anchor_rate(q)) for q in queries),
        "pool_sizes": {t: len(buckets[t]) for t in TIERS},
        "sampled_counts": {t: tgt[t] - max(0, tgt[t] - len(buckets[t])) for t in TIERS},
    }
    return rows, stats


def render_stats(stats) -> str:
    lines = []
    lines.append(f"总题库 {stats['total_available']} 题 → 目标抽样 {stats['target_total']} 题\n")
    lines.append("当前评测集难度分布  : " + fmt_distribution(stats["current_dist"]))
    lines.append("真实 query 目标分布  : " + fmt_distribution(stats["target_dist"]))
    lines.append("各档题量（目标/可抽/实抽）:")
    for t in TIERS:
        short = stats["target_counts"][t] - stats["pool_sizes"][t]
        note = f"（短缺 {short} 题，已取尽可抽池）" if short > 0 else ""
        lines.append(
            f"  {TIER_LABELS[t]:>2}({t:>6}): 目标 {stats['target_counts'][t]} / "
            f"可抽 {stats['pool_sizes'][t]} / 实抽 {stats['sampled_counts'][t]}{note}"
        )
    return "\n".join(lines)


def render_dataset_table(rows) -> str:
    """把清单聚合成「数据集 × 档位 → 题数」表。"""
    agg = defaultdict(lambda: Counter())
    for r in rows:
        agg[r["dataset"]][r["tier"]] += 1
    datasets = sorted(agg)
    header = ["数据集"] + [f"{TIER_LABELS[t]}({t})" for t in TIERS] + ["合计"]
    lines = [" | ".join(header), " | ".join(["---"] * len(header))]
    for ds in datasets:
        cells = [str(agg[ds].get(t, 0)) for t in TIERS]
        lines.append(" | ".join([ds] + cells + [str(agg[ds].total())]))
    lines.append(" | ".join(["**合计**"] + [str(sum(r['tier'] == t for r in rows)) for t in TIERS]
                             + [str(len(rows))]))
    return "\n".join(lines)


def write_manifest(rows, out: Path):
    out = Path(out)
    if out.suffix == ".csv":
        keys = ["dataset", "index", "tier", "anchor_rate", "edge_correct", "cloud_correct", "query"]
        with out.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    else:
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n清单已写入 {out}（{len(rows)} 行）")


def parse_target(spec: str):
    """解析 ``easy:0.6,medium:0.3,hard:0.1`` 或 JSON 文件路径。"""
    sp = Path(spec)
    if sp.exists():
        return json.loads(sp.read_text(encoding="utf-8"))
    dist = {}
    for part in spec.split(","):
        k, v = part.split(":")
        dist[k.strip()] = float(v)
    return dist


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--results", help="bench/results 目录（真实答案矩阵）")
    src.add_argument("--synthetic", action="store_true", help="用合成矩阵冒烟演示")
    ap.add_argument("--target", default="easy:0.60,medium:0.30,hard:0.10",
                    help="目标难度分布（k:v,... 或 JSON 文件路径）")
    ap.add_argument("--total", type=int, default=1000, help="目标评测集总题数")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="", help="输出清单路径（.jsonl 或 .csv，缺省不落盘）")
    ap.add_argument("--max-query-len", type=int, default=140, help="清单里题面摘录长度")
    args = ap.parse_args()

    if args.synthetic:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from eval.matrix import synthetic_matrix
        queries = synthetic_matrix(n=2000).ordered()
    else:
        from load_matrix import load_xbb
        matrix, ts = load_xbb(Path(args.results))
        queries = matrix.ordered()
        print(f"载入答案矩阵 {len(queries)} 题（端/云已对齐）")

    rows, stats = sample_manifest(queries, parse_target(args.target), args.total, args.seed)
    print(render_stats(stats))
    print("\n" + render_dataset_table(rows))

    for r in rows:
        r["query"] = r["query"][:args.max_query_len]
    if args.out:
        write_manifest(rows, Path(args.out))


if __name__ == "__main__":
    main()