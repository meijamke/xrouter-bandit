# -*- coding: utf-8 -*-
"""edge 评测「真实分布加权」最终指标（按题目级难度分层，而非靠题量堆覆盖）。

对每个数据集：把题目按难度锚（默认 cloud.jsonl 的 is_correct）分成易/中/难三档，
逐档算准确率，再用各档权重加权汇总：

    final = Σ_tier w_tier * acc_tier / Σ_tier w_tier          （只对「有题目」的档归一化）

权重默认「易/中/难等权」（w = 1/3 各档）。拿到 WildChat 题目级难度分布后，把
``DEFAULT_TIER_WEIGHTS`` 换成该分布下 easy/medium/hard 的占比（或 ``--weights-file``
传 JSON ``{"easy":..,"medium":..,"hard":..}``）。这是**唯一接入点**：见
``DEFAULT_TIER_WEIGHTS`` 与 ``load_weights()``。

准确率口径与 ``bench/load_matrix.py`` 一致：is_correct==1 → 对；0 / None(超时) → 错。

用法：
    python weighted_metric.py                                  # 扫 bench/results，cloud 当锚，全量题
    python weighted_metric.py --manifest results/edge_subsample.json   # 只用缩减后的 60-70 题
    python weighted_metric.py --anchors cloud,edge             # 多模型 → 分出「中」档
    python weighted_metric.py --weights-file wildchat_weights.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edge_subsample import RESULTS, classify_difficulty, load_jsonl  # noqa: E402

# 默认：易/中/难等权。
# TODO(WildChat)：拿到题目级难度分布后，替换为各档真实占比（或 --weights-file 传入）。
DEFAULT_TIER_WEIGHTS = {"easy": 1 / 3, "medium": 1 / 3, "hard": 1 / 3}


def load_weights(path: Path | None) -> dict[str, float]:
    """读权重 JSON（可选），缺档补默认值后归一化。"""
    weights = dict(DEFAULT_TIER_WEIGHTS)
    if path and path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        for t in DEFAULT_TIER_WEIGHTS:
            if t in raw:
                try:
                    weights[t] = float(raw[t])
                except (TypeError, ValueError):
                    pass
    s = sum(weights.values())
    if s <= 0:
        return dict(DEFAULT_TIER_WEIGHTS)
    return {t: v / s for t, v in weights.items()}


def _acc(records: list[dict]) -> float:
    """is_correct==1 → 对；0/None → 错。无题返回 NaN。"""
    if not records:
        return float("nan")
    ok = sum(1 for r in records if r.get("is_correct") in (1, 1.0, True))
    return ok / len(records)


def _weighted(per_tier: dict[str, list[dict]], weights: dict[str, float]) -> dict:
    """逐档准确率 + 加权汇总（只对「有题目」的档归一化）。"""
    acc = {t: _acc(per_tier.get(t, [])) for t in ("easy", "medium", "hard")}
    present = {t: a for t, a in acc.items() if a == a}  # 非 NaN
    num = sum(weights[t] * acc[t] for t in present)
    den = sum(weights[t] for t in present)
    return {
        "per_tier_acc": {t: (None if a != a else a) for t, a in acc.items()},
        "per_tier_n": {t: len(per_tier.get(t, [])) for t in ("easy", "medium", "hard")},
        "weighted_acc": (num / den) if den > 0 else float("nan"),
        "effective_weights": {t: (weights[t] / den if t in present and den > 0 else 0.0)
                              for t in ("easy", "medium", "hard")},
    }


def compute_dataset(dataset: str, edge_recs: dict[int, dict], cloud_recs: dict[int, dict],
                    indices: list[int], weights: dict[str, float],
                    anchor_records: dict[str, dict[int, dict]] | None = None) -> dict:
    """算一个数据集的分档准确率与加权最终指标（edge / cloud 各一）。

    anchor_records: {model: {index: record}} 难度锚；缺省用 cloud 当锚。
    """
    if anchor_records is None:
        anchor_records = {"cloud": cloud_recs}
    tiers = classify_difficulty(anchor_records)
    per_tier = {"edge": {t: [] for t in ("easy", "medium", "hard")},
                "cloud": {t: [] for t in ("easy", "medium", "hard")}}
    for i in indices:
        t = tiers.get(i, "hard")
        if i in edge_recs:
            per_tier["edge"][t].append(edge_recs[i])
        if i in cloud_recs:
            per_tier["cloud"][t].append(cloud_recs[i])
    return {
        "dataset": dataset,
        "n": len(indices),
        "edge": _weighted(per_tier["edge"], weights),
        "cloud": _weighted(per_tier["cloud"], weights),
    }


def _dataset_dirs(results_root: Path) -> list[Path]:
    if not results_root.exists():
        return []
    return sorted(d for d in results_root.iterdir() if d.is_dir())


def main() -> None:
    ap = argparse.ArgumentParser(description="edge 评测：按难度分层加权的最终指标")
    ap.add_argument("--results", default=str(RESULTS), help="结果根目录（缺省 bench/results）")
    ap.add_argument("--anchors", default="cloud", help="逗号分隔的锚文件名，如 cloud,edge")
    ap.add_argument("--manifest", default="", help="缩减清单 edge_subsample.json；缺省用全量交集题")
    ap.add_argument("--weights-file", default="", help="WildChat 难度权重 JSON {easy,medium,hard}")
    ap.add_argument("--out", default="", help="可选：把结果写为 JSON")
    args = ap.parse_args()

    weights = load_weights(Path(args.weights_file) if args.weights_file else None)
    results_root = Path(args.results)
    anchors = [a.strip() for a in args.anchors.split(",") if a.strip()]

    manifest = {}
    if args.manifest:
        p = Path(args.manifest)
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            for ds, m in raw.get("datasets", {}).items():
                manifest[ds] = sorted(int(i) for i in m.get("indices", []))

    rows = []
    for ds_dir in _dataset_dirs(results_root):
        ds = ds_dir.name
        edge = load_jsonl(ds_dir / "edge.jsonl")
        cloud = load_jsonl(ds_dir / "cloud.jsonl")
        if not edge and not cloud:
            continue
        anchor_records = {a: load_jsonl(ds_dir / f"{a}.jsonl") for a in anchors}
        anchor_records = {a: r for a, r in anchor_records.items() if r}
        if ds in manifest:
            indices = manifest[ds]
        else:
            # 全量：端/云两侧都有的题（与 load_matrix.py 对齐）
            indices = sorted(set(edge) & set(cloud))
        rows.append(compute_dataset(ds, edge, cloud, indices, weights, anchor_records))

    if not rows:
        print(f"未在 {results_root} 找到结果，无法计算。")
        return

    print(f"加权权重（易/中/难）：{weights}")
    print(f"{'dataset':14} {'n':>4}  {'edge 加权':>9}  {'cloud 加权':>10}  "
          f"{'edge 易/中/难':>18}  {'cloud 易/中/难':>18}")
    for r in rows:
        e = r["edge"]["per_tier_acc"]
        c = r["cloud"]["per_tier_acc"]
        e_str = "/".join("—" if v is None else f"{v:.2f}" for v in (e["easy"], e["medium"], e["hard"]))
        c_str = "/".join("—" if v is None else f"{v:.2f}" for v in (c["easy"], c["medium"], c["hard"]))
        print(f"{r['dataset']:14} {r['n']:4}  {r['edge']['weighted_acc']:9.3f}  "
              f"{r['cloud']['weighted_acc']:10.3f}  {e_str:>18}  {c_str:>18}")

    def _macro(side: str) -> str:
        vals = [r[side]["weighted_acc"] for r in rows]
        vals = [v for v in vals if v == v]  # 去 NaN
        return f"{sum(vals) / len(vals):.3f}（{len(vals)} 集）" if vals else "—（0 集）"

    print(f"\n宏平均（各数据集等权）：edge {_macro('edge')} / cloud {_macro('cloud')}")

    if args.out:
        Path(args.out).write_text(json.dumps({"weights": weights, "rows": rows},
                                             ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()