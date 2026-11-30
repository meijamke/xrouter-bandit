# -*- coding: utf-8 -*-
"""工单④b：奖励 + 观测模型（ADR-5：quality/cost 分离，λ 只在打分时乘入）。"""
from __future__ import annotations

from dataclasses import dataclass

COST_REF_USD = 0.005   # 对齐冻结 bandit 的 costRefUsd


@dataclass(frozen=True)
class ObservationRecord:
    """一条观察：质量与成本分开存（λ 不进入存储）。"""

    tier: str
    side: str
    quality: float
    cost_usd: float


def reward(quality: float, cost_usd: float, lam: float, cost_ref_usd: float = COST_REF_USD) -> float:
    """``r = quality − λ·cost/cost_ref``。λ=0 退化为纯质量；λ 打分时才乘入。"""
    if lam < 0:
        raise ValueError(f"lam 必须 >= 0，得到 {lam}")
    if cost_ref_usd <= 0:
        raise ValueError("cost_ref_usd 必须 > 0")
    return float(quality) - float(lam) * float(cost_usd) / float(cost_ref_usd)