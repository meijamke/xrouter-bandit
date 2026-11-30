# -*- coding: utf-8 -*-
"""工单⑥：离线回放 + 汇总 + 反事实最优阈值 C*。"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from arms import capability_threshold
from eval.matrix import AnswerMatrix


@dataclass
class ReplayRow:
    dataset: str
    index: int
    tier: str
    side: str
    correct: float
    cost: float
    propensity: float
    false_esc: int
    missed_esc: int
    code: str = ""


def replay(matrix: AnswerMatrix, policy, tier_fn: Optional[Callable[[str], str]] = None) -> List[ReplayRow]:
    """忠实在线回放：每 query 只观察被服务侧的 (quality, cost)。"""
    rows: List[ReplayRow] = []
    for q in matrix.ordered():
        step = policy.decide(q)
        side = step.side
        out = q.edge if side == "edge" else q.cloud
        policy.observe(q, step, out.quality, out.cost)
        tier = step.tier or (tier_fn(q.prompt) if tier_fn else "")
        edge_ok = q.edge.quality > 0.5
        cloud_ok = q.cloud.quality > 0.5
        false_esc = 1 if (side == "cloud" and edge_ok) else 0
        missed_esc = 1 if (side == "edge" and not edge_ok and cloud_ok) else 0
        rows.append(ReplayRow(dataset=q.dataset, index=q.index, tier=tier, side=side,
                              correct=out.quality, cost=out.cost, propensity=step.propensity,
                              false_esc=false_esc, missed_esc=missed_esc, code=step.code))
    return rows


def summarize(rows: List[ReplayRow], name: str = "") -> Dict:
    n = len(rows)
    acc = sum(r.correct for r in rows) / n if n else 0.0
    edge_n = sum(1 for r in rows if r.side == "edge")
    cost = sum(r.cost for r in rows)
    false_esc = sum(r.false_esc for r in rows)
    missed_esc = sum(r.missed_esc for r in rows)
    tier_stat = defaultdict(lambda: [0, 0.0, 0, 0])   # [count, correct, false_esc, missed_esc]
    for r in rows:
        s = tier_stat[r.tier]
        s[0] += 1
        s[1] += r.correct
        s[2] += r.false_esc
        s[3] += r.missed_esc
    return {
        "name": name, "n": n, "acc": acc, "edge_n": edge_n, "cloud_n": n - edge_n,
        "cost": cost, "false_esc": false_esc, "missed_esc": missed_esc,
        "codes": dict(Counter(r.code for r in rows if r.code)),
        "tier": {t: {"count": c, "correct": s, "false_esc": f, "missed_esc": m}
                 for t, (c, s, f, m) in tier_stat.items()},
    }


def true_capability(matrix: AnswerMatrix, tier_fn: Callable[[str], str], *,
                    quality_gate: float = 0.7, tolerance: float = 0.05) -> str:
    """反事实最优阈值 C*：由两侧答案矩阵算每 tier 端/云质量，再单调收口。"""
    eq_sum: Dict[str, float] = defaultdict(float)
    cq_sum: Dict[str, float] = defaultdict(float)
    eq_n: Dict[str, int] = defaultdict(int)
    cq_n: Dict[str, int] = defaultdict(int)
    for q in matrix.ordered():
        t = tier_fn(q.prompt)
        eq_sum[t] += q.edge.quality
        cq_sum[t] += q.cloud.quality
        eq_n[t] += 1
        cq_n[t] += 1
    edge_q = {t: eq_sum[t] / eq_n[t] for t in eq_n if eq_n[t] > 0}
    cloud_q = {t: cq_sum[t] / cq_n[t] for t in cq_n if cq_n[t] > 0}
    return capability_threshold(edge_q, cloud_q, quality_gate=quality_gate, tolerance=tolerance)