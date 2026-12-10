# -*- coding: utf-8 -*-
"""工单⑤：决策链编排（classify → featurize → decide → route）+ 决策日志。

在线路由由 bandit 直接决定 edge/cloud（**无写死阈值**）；分类器 tier 只作日志/归因，
`current_capability()` 用 ``capability_threshold`` 把臂的胜负按 tier 聚合成「等效能力边界 C」，
用于解释与验收（替代旧 XRouter 的写死 MEDIUM，ADR-4）。
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Mapping, Optional

import numpy as np

from arms import PRICING, capability_threshold
from features import featurize
from logstore import DecisionRow, LogStore
from reward import COST_REF_USD, reward as reward_fn


def default_classifier(prompt: str, *, medium: int = 80, complex_: int = 400, research: int = 1200) -> str:
    """MVP 默认分类器（词数分档，确定性）；真实启发式/LLM 分类器可注入替换。"""
    n = len((prompt or "").split())
    if n >= research:
        return "RESEARCH"
    if n >= complex_:
        return "COMPLEX"
    if n >= medium:
        return "MEDIUM"
    return "SIMPLE"


@dataclass
class RouteDecision:
    tier: str
    side: str
    features: np.ndarray          # 供 observe 回填用（不含 prompt 原文）
    realized_propensity: float
    scores: Mapping[str, float]
    cost: float


def estimate_cost(side: str, prompt: str, pricing: Mapping = PRICING) -> float:
    """粗略成本（输入 token ≈ 字符/4，输出按等量估）；edge 免费。仅路由成本项，非精确计费。"""
    p = pricing[side]
    tok = max(1, len(prompt or "") // 4)
    return (tok * p["input_usd_per_1m"] + tok * p["output_usd_per_1m"]) / 1_000_000.0


class BanditRouter:
    """决策链：classify → featurize → (policy).decide → side；观察回流更新后验并回填 reward。"""

    def __init__(self, policy, classifier: Optional[Callable[[str], str]] = None, *,
                 dim: int, lam: float = 0.2, cost_ref_usd: float = COST_REF_USD,
                 pricing: Mapping = PRICING) -> None:
        self.policy = policy
        self.classifier = classifier or default_classifier
        self.dim = int(dim)
        self.lam = float(lam)
        self.cost_ref_usd = float(cost_ref_usd)
        self.pricing = pricing
        self.log = LogStore()
        self._tier_tally = defaultdict(lambda: {"edge": [0, 0], "cloud": [0, 0]})  # [wins, pulls]

    def route(self, prompt: str) -> RouteDecision:
        """输入完整 ``prompt``（含固定前缀/system/few-shot/历史）。

        决策链：classifier(prompt) 判难度 tier（仅日志/归因）→ featurize(prompt) 取
        全 prompt 特征 → policy.decide(x) 决定端/云。固定前缀是各 query 共有的常量成分，
        在线性模型里作为共模量被吸收，不干扰逐题区分。"""
        tier = self.classifier(prompt)
        x = featurize(prompt, dim=self.dim)
        d = self.policy.decide(x)
        side = d.arm
        cost = estimate_cost(side, prompt, self.pricing)
        rp = d.realized_propensity()
        self.log.append(DecisionRow(tier=tier, features=x.tolist(), arm=side,
                                    realized_propensity=rp, policy_version=self.version(),
                                    cost=cost, reward=0.0))
        return RouteDecision(tier=tier, side=side, features=x, realized_propensity=rp,
                             scores=d.scores, cost=cost)

    def observe(self, decision: RouteDecision, quality: float, cost: Optional[float] = None) -> float:
        """观察回流：quality 已知后算 reward → 更新后验 → 回填日志 → 更新 tier 胜负。
        ``cost`` 缺省用 decision.cost（在线估计）；离线回放可传答案矩阵的真实成本。"""
        c = decision.cost if cost is None else float(cost)
        r = reward_fn(quality, c, self.lam, self.cost_ref_usd)
        self.policy.update(decision.features, decision.side, r)
        self._tally(decision.tier, decision.side, quality)
        if self.log.rows:                     # route→observe 顺序契约：回填最近一行
            self.log.rows[-1].reward = r
        return r

    def current_capability(self, *, quality_gate: float = 0.7, tolerance: float = 0.05) -> str:
        """由各 tier 的臂胜负聚合成等效能力边界 C（替代写死 MEDIUM）。"""
        edge_q: dict = {}
        cloud_q: dict = {}
        for t, tally in self._tier_tally.items():
            ew, ep = tally["edge"]
            cw, cp = tally["cloud"]
            if ep > 0:
                edge_q[t] = ew / ep
            if cp > 0:
                cloud_q[t] = cw / cp
        return capability_threshold(edge_q, cloud_q, quality_gate=quality_gate, tolerance=tolerance)

    def version(self) -> str:
        kind = type(self.policy).__name__
        alpha = getattr(self.policy, "alpha", None)
        gamma = getattr(self.policy, "gamma", None)
        return f"{kind}-a{alpha}-g{gamma}-l{self.lam}"

    def _tally(self, tier: str, side: str, quality: float) -> None:
        cell = self._tier_tally[tier][side]
        cell[0] += 1.0 if quality >= 0.5 else 0.0
        cell[1] += 1