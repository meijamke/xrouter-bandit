# -*- coding: utf-8 -*-
"""工单②：线性上下文 bandit 核心（disjoint LinUCB + Thompson + discounted ridge + propensity floor）。

对齐 ``架构方案设计.md`` §6.1 / ADR-3 / ADR-6：

- ``gamma=1, lam_reg>0`` 是教科书 disjoint LinUCB；
- ``gamma<1`` 是 discounted ridge（环境非平稳）：旧证据按半衰期衰减，
  ``(1−γ)·λ_reg·I`` 防止后验向 0 坍缩、让「停止被刷新的方向」重新变宽（探索自动重启）；
- ``propensity_floor`` 保证每臂保持最小被测量概率（bandit-llm-router ADR 0006 语义）；
- ``alpha=0 且 floor=0`` 退化为确定性 argmax（纯 exploit）。

只依赖 numpy；特征维度通常在数十~数百，用小矩阵即可。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Union

import numpy as np


@dataclass(frozen=True)
class Decision:
    """一次决策结果。"""

    arm: str
    propensities: Mapping[str, float]   # 每臂采样概率（和 = 1）
    scores: Mapping[str, float]         # 原始评分（LinUCB：UCB 值；Thompson：MC 胜率）

    def realized_propensity(self) -> float:
        return float(self.propensities[self.arm])


def _as_vec(x: Sequence[float]) -> np.ndarray:
    return np.asarray(x, dtype=float)


class _RidgeBandit:
    """disjoint 线性带臂：每臂维护 discounted ridge 后验 ``(A_a, b_a)``。"""

    def __init__(self, arms: Sequence[str], dim: int, *, lam_reg: float = 1.0,
                 gamma: float = 1.0, rng: Optional[Union[int, np.random.Generator]] = None) -> None:
        arms = list(arms)
        if not arms or len(arms) != len(set(arms)):
            raise ValueError("arms 必须非空且两两不同")
        if dim <= 0:
            raise ValueError("dim 必须 > 0")
        if lam_reg <= 0:
            raise ValueError("lam_reg 必须 > 0（ridge 正则）")
        if not 0.0 < gamma <= 1.0:
            raise ValueError("gamma 必须在 (0, 1]")
        self.arms = arms
        self.dim = int(dim)
        self.lam_reg = float(lam_reg)
        self.gamma = float(gamma)
        self._rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        eye = np.eye(self.dim)
        self._A: Dict[str, np.ndarray] = {a: self.lam_reg * eye.copy() for a in arms}
        self._Ainv: Dict[str, np.ndarray] = {a: eye.copy() / self.lam_reg for a in arms}  # A⁻¹ = I/λ_reg
        self._b: Dict[str, np.ndarray] = {a: np.zeros(self.dim) for a in arms}
        self._pulls: Dict[str, int] = {a: 0 for a in arms}

    # ---- 后验 ----
    def theta(self, arm: str) -> np.ndarray:
        """θ̂_a = A_a⁻¹ b_a（用增量维护的 A⁻¹）。"""
        return self._Ainv[arm] @ self._b[arm]

    def a_inv(self, arm: str) -> np.ndarray:
        """A_a⁻¹（增量维护，无每次 O(d³) 求逆）。"""
        return self._Ainv[arm]

    def pulls(self, arm: str) -> int:
        return self._pulls[arm]

    # ---- 更新 ----
    def update(self, x: Sequence[float], arm: str, reward: float) -> None:
        """ADR-3：``A ← γ·A + (1−γ)·λ_reg·I + x xᵀ``；``b ← γ·b + x·r``。"""
        if arm not in self._A:
            raise KeyError(f"unknown arm: {arm}")
        xv = _as_vec(x)
        if xv.shape != (self.dim,):
            raise ValueError(f"特征维度应为 {self.dim}，得到 {xv.shape}")
        A = self._A[arm]
        A_new = self.gamma * A + (1.0 - self.gamma) * self.lam_reg * np.eye(self.dim) + np.outer(xv, xv)
        self._A[arm] = A_new
        # A⁻¹ 增量维护：γ=1 用 Sherman-Morrison（O(d²)）；γ<1 含对角平移，显式重求逆
        if self.gamma >= 1.0 - 1e-12:
            Ainv = self._Ainv[arm]
            v = Ainv @ xv
            self._Ainv[arm] = Ainv - np.outer(v, v) / (1.0 + float(xv @ v))
        else:
            self._Ainv[arm] = np.linalg.inv(A_new)
        self._b[arm] = self.gamma * self._b[arm] + float(reward) * xv
        self._pulls[arm] += 1

    # ---- 采样辅助 ----
    @staticmethod
    def _validate_floor(floor: float, n_arms: int) -> float:
        floor = float(floor)
        if not 0.0 <= floor <= 1.0 / n_arms:
            raise ValueError(f"propensity_floor 必须在 [0, 1/{n_arms}]")
        return floor

    def _mix_floor(self, dist: Mapping[str, float], floor: float) -> Dict[str, float]:
        """p_a = (1 − k·floor)·dist_a + floor（floor=0 时原样返回 dist）。"""
        probs = {a: float(dist[a]) for a in self.arms}
        if floor <= 0.0:
            return probs
        k = len(self.arms)
        return {a: (1.0 - k * floor) * probs[a] + floor for a in self.arms}

    def _sample(self, probs: Mapping[str, float]) -> str:
        p = np.array([probs[a] for a in self.arms], dtype=float)
        p = p / p.sum()  # 防浮点误差，确保归一
        idx = int(self._rng.choice(len(self.arms), p=p))
        return self.arms[idx]


class LinUCB(_RidgeBandit):
    """disjoint LinUCB：``score = xᵀθ̂ + α·√(xᵀ A⁻¹ x)``。"""

    def __init__(self, arms: Sequence[str], dim: int, *, alpha: float = 1.0, lam_reg: float = 1.0,
                 gamma: float = 1.0, propensity_floor: float = 0.0,
                 rng: Optional[Union[int, np.random.Generator]] = None) -> None:
        super().__init__(arms, dim, lam_reg=lam_reg, gamma=gamma, rng=rng)
        self.alpha = float(alpha)
        self.propensity_floor = self._validate_floor(propensity_floor, len(self.arms))

    def decide(self, x: Sequence[float]) -> Decision:
        xv = _as_vec(x)
        if xv.shape != (self.dim,):
            raise ValueError(f"特征维度应为 {self.dim}，得到 {xv.shape}")
        scores: Dict[str, float] = {}
        for a in self.arms:
            Ainv = self.a_inv(a)
            q = float(xv @ (Ainv @ self._b[a]))          # xᵀθ̂
            bonus = self.alpha * float(np.sqrt(xv @ Ainv @ xv))
            scores[a] = q + bonus
        if self.propensity_floor <= 0.0:
            best = max(scores, key=scores.get)
            probs = {a: (1.0 if a == best else 0.0) for a in self.arms}
        else:
            vals = np.array([scores[a] for a in self.arms])
            vals = vals - vals.max()                     # 数值稳定
            e = np.exp(vals)
            soft = e / e.sum()
            probs = self._mix_floor(dict(zip(self.arms, soft)), self.propensity_floor)
        arm = self._sample(probs)
        return Decision(arm=arm, propensities=probs, scores=scores)


class ThompsonSampling(_RidgeBandit):
    """后验采样（TS）：从 ``𝒩(θ̂_a, A_a⁻¹)`` 采样 θ̃，argmax ``xᵀθ̃``；propensity 用 MC 计票。

    采样 argmax 无闭式 propensity，按 Monte-Carlo 计票（对齐 bandit-llm-router ADR 0003）。
    """

    def __init__(self, arms: Sequence[str], dim: int, *, lam_reg: float = 1.0, gamma: float = 1.0,
                 propensity_floor: float = 0.0, n_mc: int = 200,
                 rng: Optional[Union[int, np.random.Generator]] = None) -> None:
        super().__init__(arms, dim, lam_reg=lam_reg, gamma=gamma, rng=rng)
        self.n_mc = int(n_mc)
        if self.n_mc <= 0:
            raise ValueError("n_mc 必须 > 0")
        self.propensity_floor = self._validate_floor(propensity_floor, len(self.arms))

    def decide(self, x: Sequence[float]) -> Decision:
        xv = _as_vec(x)
        if xv.shape != (self.dim,):
            raise ValueError(f"特征维度应为 {self.dim}，得到 {xv.shape}")
        mu = {a: self.theta(a) for a in self.arms}
        cov = {a: self.a_inv(a) for a in self.arms}
        wins = {a: 0 for a in self.arms}
        for _ in range(self.n_mc):
            best_a: Optional[str] = None
            best_v = -np.inf
            for a in self.arms:
                th = self._rng.multivariate_normal(mu[a], cov[a])
                v = float(xv @ th)
                if v > best_v:
                    best_v, best_a = v, a
            wins[best_a] += 1
        raw = {a: wins[a] / self.n_mc for a in self.arms}
        probs = self._mix_floor(raw, self.propensity_floor)
        arm = self._sample(probs)
        return Decision(arm=arm, propensities=probs, scores=raw)