# -*- coding: utf-8 -*-
"""工单② 单测（合成流）：覆盖 详细开发步骤.md 工单② 的四条验收。"""
import numpy as np
import pytest

from bandit_lin import LinUCB, ThompsonSampling


# ---- 验收 1：确定性可复现 ----
def test_reproducible_with_same_seed():
    a = LinUCB(["edge", "cloud"], 2, alpha=0.5, rng=42)
    b = LinUCB(["edge", "cloud"], 2, alpha=0.5, rng=42)
    rng = np.random.default_rng(0)
    for t in range(200):
        x = list(rng.normal(size=2))
        da, db = a.decide(x), b.decide(x)
        assert da.arm == db.arm
        assert da.scores == pytest.approx(db.scores)
        a.update(x, da.arm, 1.0 if da.arm == "edge" else 0.0)
        b.update(x, db.arm, 1.0 if db.arm == "edge" else 0.0)


# ---- 验收 3a：gamma=1 与教科书 disjoint LinUCB 更新一致 ----
def test_gamma_one_matches_textbook_linucb():
    dim = 3
    lam = 2.0
    pol = LinUCB(["a", "b"], dim, alpha=1.0, gamma=1.0, lam_reg=lam, rng=0)
    rng = np.random.default_rng(1)
    A_manual = {a: lam * np.eye(dim) for a in ["a", "b"]}
    b_manual = {a: np.zeros(dim) for a in ["a", "b"]}
    for t in range(30):
        x = rng.normal(size=dim)
        arm = ["a", "b"][t % 2]
        r = float(rng.normal())
        pol.update(x, arm, r)
        A_manual[arm] += np.outer(x, x)
        b_manual[arm] += r * x
    for a in ["a", "b"]:
        assert np.allclose(pol._A[a], A_manual[a])
        assert np.allclose(pol._b[a], b_manual[a])
        assert np.allclose(pol.theta(a), np.linalg.solve(A_manual[a], b_manual[a]))


# ---- 验收 3b：gamma<1 遗忘旧证据更快（叠加后验均值更快下降） ----
def test_discounted_forgets_stale_evidence_faster():
    def mean_after(gamma):
        pol = LinUCB(["a"], 1, alpha=0.0, gamma=gamma, lam_reg=1.0, rng=0)
        for t in range(80):
            r = 1.0 if t < 40 else 0.0   # 前 40 次高分、后 40 次低分
            pol.update([1.0], "a", r)
        return float(pol.theta("a")[0])

    mu_stat = mean_after(1.0)
    mu_disc = mean_after(0.9)
    assert mu_stat == pytest.approx(0.4938, abs=1e-3)   # 40/81 的教科书值（sanity）
    assert mu_disc < mu_stat                             # 打折更快遗忘旧高分


# ---- 验收 3b：非平稳翻转后，打折策略更快转向新的最优臂 ----
def test_discounted_recovers_to_new_best_faster():
    N_PRE, N_POST = 400, 800
    env = np.random.default_rng(123)
    edge = (env.random(N_PRE + N_POST) < [0.85] * N_PRE + [0.15] * N_POST).astype(float)
    cloud = (env.random(N_PRE + N_POST) < 0.5).astype(float)

    def run(gamma):
        pol = LinUCB(["edge", "cloud"], 1, alpha=0.2, gamma=gamma, lam_reg=1.0, rng=9)
        post_cloud = 0
        for t in range(N_PRE + N_POST):
            d = pol.decide([1.0])
            r = edge[t] if d.arm == "edge" else cloud[t]
            pol.update([1.0], d.arm, r)
            if t >= N_PRE and d.arm == "cloud":
                post_cloud += 1
        return post_cloud

    assert run(0.95) > run(1.0)


# ---- 验收 4：propensity 和为 1 且每臂 ≥ floor ----
def test_propensity_floor_and_normalization():
    pol = LinUCB(["a", "b", "c"], 2, alpha=1.0, propensity_floor=0.1, rng=5)
    x = [1.0, 0.5]
    for _ in range(20):
        d = pol.decide(x)
        ps = d.propensities
        assert sum(ps.values()) == pytest.approx(1.0)
        for a in pol.arms:
            assert ps[a] >= 0.1 - 1e-9
        assert d.realized_propensity() == pytest.approx(ps[d.arm])
        pol.update(x, d.arm, 1.0)


# ---- 验收 4：alpha=0 且 floor=0 → 确定性 argmax（纯 exploit） ----
def test_alpha_zero_and_no_floor_is_greedy_argmax():
    pol = LinUCB(["edge", "cloud"], 1, alpha=0.0, propensity_floor=0.0, rng=1)
    pol.update([1.0], "edge", 0.3)
    pol.update([1.0], "cloud", 0.9)
    d = pol.decide([1.0])
    assert d.arm == "cloud"
    assert d.propensities == {"edge": 0.0, "cloud": 1.0}
    # dim=1, x=[1], A=2, b=0.9 → θ=a.b/2；score=q=0.45；edge=0.15
    assert d.scores["cloud"] == pytest.approx(0.45)
    assert d.scores["edge"] == pytest.approx(0.15)


# ---- 验收 2（臂级）：学到更好的臂、误升级（把本可 edge 的题升云）下降 ----
def test_learns_better_arm_and_reduces_escalation():
    env = np.random.default_rng(2024)
    edge = (env.random(2000) < 0.8).astype(float)
    cloud = (env.random(2000) < 0.4).astype(float)
    pol = LinUCB(["edge", "cloud"], 1, alpha=1.0, propensity_floor=0.0, rng=0)
    cloud_pulls = 0
    for t in range(2000):
        d = pol.decide([1.0])
        if d.arm == "cloud":
            cloud_pulls += 1
        r = edge[t] if d.arm == "edge" else cloud[t]
        pol.update([1.0], d.arm, r)
    assert cloud_pulls < 250                      # 误升级（升云）总数受控
    assert pol.pulls("edge") > pol.pulls("cloud")
    assert float(pol.theta("edge")[0]) > float(pol.theta("cloud")[0])   # 学到 edge 更优


# ---- Thompson：propensity 和为 1、floor 生效、可复现 ----
def test_thompson_propensities_and_floor():
    pol = ThompsonSampling(["a", "b", "c"], 2, propensity_floor=0.05, n_mc=100, rng=3)
    x = [1.0, 0.2]
    pol.update(x, "a", 1.0)
    pol.update(x, "b", 0.2)
    d = pol.decide(x)
    ps = d.propensities
    assert sum(ps.values()) == pytest.approx(1.0, abs=1e-6)
    for a in pol.arms:
        assert ps[a] >= 0.05 - 1e-9
    assert d.realized_propensity() == pytest.approx(ps[d.arm])
    assert sum(d.scores.values()) == pytest.approx(1.0, abs=1e-6)   # MC 胜率也归一


# ---- 参数校验 ----
def test_rejects_bad_args():
    with pytest.raises(ValueError):
        LinUCB([], 1)
    with pytest.raises(ValueError):
        LinUCB(["a", "a"], 1)
    with pytest.raises(ValueError):
        LinUCB(["a"], 1, propensity_floor=1.5)   # > 1 / n_arms
    with pytest.raises(ValueError):
        LinUCB(["a"], 1, gamma=1.5)
    with pytest.raises(ValueError):
        LinUCB(["a"], 1, lam_reg=0.0)
    with pytest.raises(ValueError):
        ThompsonSampling(["a"], 1, n_mc=0)
    with pytest.raises(KeyError):
        LinUCB(["a"], 1).update([1.0], "b", 0.5)
    with pytest.raises(ValueError):
        LinUCB(["a"], 2).update([1.0], "a", 0.5)   # 维度不符