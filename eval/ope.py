# -*- coding: utf-8 -*-
"""工单⑥：离线策略评估（OPE）：IPS / SNIPS / DR + 自助置信区间 + 有效样本量。"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np


@dataclass
class LoggedRow:
    """一行已记录决策：logged_arm 实际选的、target_arm 候选策略会选的、propensity 是 logged 的。"""

    logged_arm: str
    target_arm: str
    propensity: float
    reward: float


def ips(rows: List[LoggedRow]) -> float:
    """重要性采样：V̂ = (1/N) Σ I{target==logged}·reward/propensity。"""
    s = 0.0
    for r in rows:
        if r.target_arm == r.logged_arm and r.propensity > 0:
            s += r.reward / r.propensity
    return s / len(rows) if rows else 0.0


def snips(rows: List[LoggedRow]) -> float:
    """自归一化 IPS：V̂ = Σ w·r / Σ w。"""
    sw = swt = 0.0
    for r in rows:
        if r.target_arm == r.logged_arm and r.propensity > 0:
            w = 1.0 / r.propensity
            sw += w * r.reward
            swt += w
    return sw / swt if swt else 0.0


def mean_reward_model(rows: List[LoggedRow]) -> Dict[str, float]:
    """直接法基线：每臂平均奖励（上下文无关的 reward model）。"""
    s: Dict[str, float] = defaultdict(float)
    c: Dict[str, int] = defaultdict(int)
    for r in rows:
        s[r.logged_arm] += r.reward
        c[r.logged_arm] += 1
    return {a: s[a] / c[a] for a in c if c[a] > 0}


def dr(rows: List[LoggedRow], reward_model: Dict[str, float]) -> float:
    """双重稳健：V̂ = mean( μ̂(target) + I{target==logged}/p · (r − μ̂(logged)) )。"""
    total = 0.0
    for r in rows:
        mu_t = reward_model.get(r.target_arm, 0.0)
        if r.target_arm == r.logged_arm and r.propensity > 0:
            mu_l = reward_model.get(r.logged_arm, 0.0)
            total += mu_t + (r.reward - mu_l) / r.propensity
        else:
            total += mu_t
    return total / len(rows) if rows else 0.0


def effective_sample_size(rows: List[LoggedRow]) -> float:
    w = np.array([1.0 / r.propensity if (r.target_arm == r.logged_arm and r.propensity > 0) else 0.0
                  for r in rows])
    s = float(w.sum())
    ss = float(w @ w)
    return (s * s / ss) if ss > 0 else 0.0


def bootstrap_ci(est: Callable[[List[LoggedRow]], float], rows: List[LoggedRow], *,
                 n: int = 200, seed: int = 0, alpha: float = 0.05) -> tuple:
    """自助置信区间（分位法）。"""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(rows))
    vals = [est([rows[i] for i in rng.integers(0, len(rows), len(rows))]) for _ in range(n)]
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)