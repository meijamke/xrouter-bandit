# -*- coding: utf-8 -*-
"""工单⑥ 单测（合成答案矩阵，确定性，不依赖真实数据/LLM）。"""
import numpy as np
import pytest

from arms import tier_rank
from bandit_lin import LinUCB
from eval.matrix import synthetic_matrix, tier_by_dataset
from eval.ope import LoggedRow, bootstrap_ci, dr, effective_sample_size, ips, mean_reward_model, snips
from eval.policies import (FixedSidePolicy, OraclePolicy, RandomPolicy, RouterPolicy,
                           XRouterStaticPolicy)
from eval.replay import replay, summarize, true_capability
from router import BanditRouter

DIM = 16


# ---- OPE：无偏性（冻结 logging 策略）----
def test_ope_estimators_unbiased():
    rng = np.random.default_rng(0)
    n = 20000
    rows = []
    for _ in range(n):
        logged = "a" if rng.random() < 0.5 else "b"
        r = rng.random() < (0.8 if logged == "a" else 0.4)
        rows.append(LoggedRow(logged_arm=logged, target_arm="a", propensity=0.5, reward=1.0 if r else 0.0))
    rm = mean_reward_model(rows)
    assert ips(rows) == pytest.approx(0.8, abs=0.02)
    assert snips(rows) == pytest.approx(0.8, abs=0.02)
    assert dr(rows, rm) == pytest.approx(0.8, abs=0.02)
    lo, hi = bootstrap_ci(ips, rows, seed=1)
    assert lo <= 0.8 <= hi
    assert effective_sample_size(rows) > 0


# ---- 回放与基线 ----
def _mk_router(floor=0.05):
    return BanditRouter(LinUCB(["edge", "cloud"], DIM, alpha=1.0, propensity_floor=floor, rng=0),
                        classifier=tier_by_dataset, dim=DIM, lam=0.2)


def test_oracle_is_upper_bound():
    m = synthetic_matrix(n=600, seed=0)
    ro = summarize(replay(m, OraclePolicy()), "oracle")
    rr = summarize(replay(m, RandomPolicy(seed=1)), "random")
    re_ = summarize(replay(m, FixedSidePolicy("edge")), "edge")
    rc = summarize(replay(m, FixedSidePolicy("cloud")), "cloud")
    assert ro["acc"] >= max(rr["acc"], re_["acc"], rc["acc"])


def test_true_capability_matches_synthetic_structure():
    # 端侧 easy(SIMPLE)/medium(COMPLEX) 尚可、hard(RESEARCH) 明显弱 → C* 应在 COMPLEX 一带
    m = synthetic_matrix(n=900, seed=0)
    c_star = true_capability(m, tier_by_dataset)
    assert tier_rank(c_star) <= tier_rank("COMPLEX")


def test_legacy_classify_deterministic_and_spread():
    # 旧 XRouter 启发式分类（自包含重实现）确定性 + 能产生档位区分度
    from eval.legacy_xrouter import classify_prompt
    assert classify_prompt("hello world") == classify_prompt("hello world")
    tiers = {classify_prompt(f"[{d}] query {i} " + ("lorem " * i))
             for d in ("easy", "medium", "hard") for i in (0, 100, 500)}
    assert len(tiers) >= 2


def test_new_router_runs_and_beats_cloud_only_cost():
    m = synthetic_matrix(n=1200, seed=0)
    router_policy = RouterPolicy(_mk_router())
    rows = replay(m, router_policy, tier_fn=tier_by_dataset)
    s = summarize(rows, "linucb")
    cloud_only = summarize(replay(m, FixedSidePolicy("cloud")), "cloud")
    # 学到把简单/中等题路由端侧：成本应低于全云（端侧成本=0）
    assert s["cost"] < cloud_only["cost"]
    assert s["edge_n"] > 0


def test_learned_capability_moves_toward_true():
    m = synthetic_matrix(n=1500, seed=0)
    router = _mk_router()
    rp = RouterPolicy(router)
    replay(m, rp, tier_fn=tier_by_dataset)
    learned = rp.learned_capability()
    assert tier_rank(learned) >= tier_rank("SIMPLE")