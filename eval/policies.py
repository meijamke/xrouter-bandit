# -*- coding: utf-8 -*-
"""工单⑥：离线回放用「决策策略」（新 LinUCB 路由 + Oracle/Random/固定侧 通用基线）。

「旧 XRouter（无/带 bandit）」对拍基线只在本地使用，不随本仓库发布。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from router import RouteDecision


@dataclass
class Step:
    """一次决策（回放用，最小字段）。"""

    side: str
    tier: str = ""
    propensity: float = 1.0
    code: str = ""
    features: object = None


class RouterPolicy:
    """把 BanditRouter 包成回放策略（在线：只观察被服务侧）。"""

    def __init__(self, router) -> None:
        self.router = router

    def decide(self, q):
        d = self.router.route(q.prompt, q.origin_query)
        return Step(side=d.side, tier=d.tier, propensity=d.realized_propensity, features=d.features)

    def observe(self, q, step, quality, cost):
        d = RouteDecision(tier=step.tier, side=step.side, features=step.features,
                          realized_propensity=step.propensity, scores={}, cost=cost)
        self.router.observe(d, quality, cost=cost)


class OraclePolicy:
    """上界：谁答对就用谁；都错走零成本端侧（与原始 eval 的 Oracle 口径一致）。"""

    def decide(self, q):
        if q.edge.quality > 0.5:
            side = "edge"
        elif q.cloud.quality > 0.5:
            side = "cloud"
        else:
            side = "edge"
        return Step(side=side, tier="", propensity=1.0)

    def observe(self, q, step, quality, cost):
        return None


class RandomPolicy:
    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)

    def decide(self, q):
        side = "edge" if self._rng.random() < 0.5 else "cloud"
        return Step(side=side, tier="", propensity=0.5)

    def observe(self, q, step, quality, cost):
        return None


class FixedSidePolicy:
    def __init__(self, side: str) -> None:
        self.side = side

    def decide(self, q):
        return Step(side=self.side, tier="", propensity=1.0)

    def observe(self, q, step, quality, cost):
        return None