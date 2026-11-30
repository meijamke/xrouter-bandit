# -*- coding: utf-8 -*-
"""工单④a：臂 + 价目 + 单调阈值 C（ADR-4：臂 = 端/云，替代写死 MEDIUM）。"""
from __future__ import annotations

from typing import Mapping, Optional

ARMS = ("edge", "cloud")

TIER_ORDER = ["SIMPLE", "MEDIUM", "COMPLEX", "RESEARCH", "REASONING"]


def tier_rank(tier: str) -> int:
    return TIER_ORDER.index(tier) if tier in TIER_ORDER else -1


# 价目（美元 / 1M token）；edge 免费，cloud 对齐 XRouter 云侧 DeepSeek 的 2/8 价。
PRICING = {
    "edge": {"input_usd_per_1m": 0.0, "output_usd_per_1m": 0.0},
    "cloud": {"input_usd_per_1m": 2.0, "output_usd_per_1m": 8.0},
}


def route(tier: str, capability: str) -> str:
    """档位 → 侧：``tier ≤ capability → edge``，否则 cloud。"""
    c = tier_rank(capability)
    if c < 0:
        raise ValueError(f"unknown capability tier: {capability}")
    return "edge" if tier_rank(tier) <= c else "cloud"


def capability_threshold(
    edge_quality: Mapping[str, float],
    cloud_quality: Optional[Mapping[str, float]] = None,
    *,
    quality_gate: float = 0.7,
    tolerance: float = 0.05,
) -> str:
    """单调阈值 C = 端侧仍「可接受」的最高档位（质量门控 + 允许落后 tolerance）。

    - ``edge_quality``：档位 → 端侧平均质量；``cloud_quality`` 可选。
    - 可接受 = ``edge_q ≥ quality_gate`` 且（无云数据 或 ``edge_q ≥ cloud_q − tolerance``）。
    - 端侧能力随难度单调递减：某档不可接受即更高档更不可能 → break。
    - 全无数据时保守返回 SIMPLE。
    """
    cloud_quality = cloud_quality or {}
    best = TIER_ORDER[0]
    for t in TIER_ORDER:
        eq = edge_quality.get(t)
        if eq is None:
            continue
        cq = cloud_quality.get(t)
        ok = eq >= quality_gate and (cq is None or eq >= cq - tolerance)
        if not ok:
            break
        best = t
    return best