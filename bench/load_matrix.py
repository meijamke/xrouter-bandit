# -*- coding: utf-8 -*-
"""把 XRouterBanditBench/results 的 JSONL 结果转成 xrouter-bandit 的 AnswerMatrix。

- timeout（is_correct=None）→ quality=0.0（选项②：超时当失败），并单独统计超时题数；
- 成本：edge 免费；cloud 按 ¥2.0 in / ¥8.0 out /M token 计。
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 仓根，取本仓自己的 eval.matrix
from eval.matrix import AnswerMatrix, Outcome, Query  # noqa: E402

CLOUD_IN_PRICE = 2.0    # ¥/M prompt token
CLOUD_OUT_PRICE = 8.0   # ¥/M completion token


def _load(path):
    recs = {}
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                d = json.loads(ln)
                recs[d["index"]] = d
    return recs


def _quality(d):
    """is_correct: 1.0→1.0；0.0→0.0；None(超时/判分失败)→0.0（当失败）。"""
    return 1.0 if d.get("is_correct") == 1.0 else 0.0


def _cloud_cost(d):
    pt = int(d.get("prompt_tokens") or 0)
    ct = int(d.get("completion_tokens") or 0)
    return (pt * CLOUD_IN_PRICE + ct * CLOUD_OUT_PRICE) / 1_000_000.0


def load_xbb(results_root):
    """返回 (AnswerMatrix, timeout_stat)。timeout_stat: {(dataset, model): 超时题数}。"""
    results_root = Path(results_root)
    queries = []
    timeout_stat = Counter()
    for ds_dir in sorted(results_root.iterdir()):
        if not ds_dir.is_dir():
            continue
        edge = _load(ds_dir / "edge.jsonl")
        cloud = _load(ds_dir / "cloud.jsonl")
        for idx in sorted(set(edge) & set(cloud)):
            e, c = edge[idx], cloud[idx]
            prompt = e.get("prompt") or c.get("prompt") or e.get("origin_query", "")
            oq = e.get("origin_query") or c.get("origin_query") or prompt
            if e.get("timed_out"):
                timeout_stat[(ds_dir.name, "edge")] += 1
            if c.get("timed_out"):
                timeout_stat[(ds_dir.name, "cloud")] += 1
            queries.append(Query(
                key=(ds_dir.name, idx), dataset=ds_dir.name, index=idx,
                prompt=prompt, origin_query=oq,
                edge=Outcome(_quality(e), 0.0),
                cloud=Outcome(_quality(c), _cloud_cost(c)),
            ))
    return AnswerMatrix(queries), dict(timeout_stat)


def _is_valid(d):
    """有效判定：is_correct ∈ {0.0, 1.0}（truncated/timed_out/skipped 都不算）。"""
    v = d.get("is_correct")
    return (v is not None) and (v == 0.0 or v == 1.0)


def load_xbb_valid(results_root):
    """WO-3 口径：只收两侧都是有效判定的题；未知/截断/超时单独计数进 stats。

    返回 (AnswerMatrix, stats)。stats：unknown / truncated / timeout。
    ``load_xbb`` 旧口径（None→0）保留兼容，不做改动。
    """
    results_root = Path(results_root)
    queries = []
    stats = Counter()
    for ds_dir in sorted(results_root.iterdir()):
        if not ds_dir.is_dir():
            continue
        edge = _load(ds_dir / "edge.jsonl")
        cloud = _load(ds_dir / "cloud.jsonl")
        for idx in sorted(set(edge) & set(cloud)):
            e, c = edge[idx], cloud[idx]
            if not (_is_valid(e) and _is_valid(c)):
                stats["unknown"] += 1
                if e.get("truncated") or c.get("truncated"):
                    stats["truncated"] += 1
                if e.get("timed_out") or c.get("timed_out"):
                    stats["timeout"] += 1
                continue
            prompt = e.get("prompt") or c.get("prompt") or e.get("origin_query", "")
            oq = e.get("origin_query") or c.get("origin_query") or prompt
            queries.append(Query(
                key=(ds_dir.name, idx), dataset=ds_dir.name, index=idx,
                prompt=prompt, origin_query=oq,
                edge=Outcome(_quality(e), 0.0),
                cloud=Outcome(_quality(c), _cloud_cost(c)),
            ))
    return AnswerMatrix(queries), dict(stats)


if __name__ == "__main__":
    matrix, ts = load_xbb(Path(__file__).resolve().parent / "results")
    print(f"载入 {len(matrix)} 题")
    edge_t = sum(v for (_, m), v in ts.items() if m == "edge")
    cloud_t = sum(v for (_, m), v in ts.items() if m == "cloud")
    print(f"超时：edge {edge_t} 题 / cloud {cloud_t} 题")
    if ts:
        for (ds, m), v in sorted(ts.items()):
            print(f"  {ds}/{m}: {v}")
