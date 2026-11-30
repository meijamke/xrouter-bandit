# -*- coding: utf-8 -*-
"""工单⑤ 单测（决策链集成 + 日志）。"""
import numpy as np
import pytest

from bandit_lin import LinUCB
from logstore import DecisionRow, LogStore
from reward import reward
from router import BanditRouter, RouteDecision, default_classifier, estimate_cost

DIM = 16


def make_router(floor=0.05):
    policy = LinUCB(["edge", "cloud"], DIM, alpha=1.0, propensity_floor=floor, rng=0)
    return BanditRouter(policy, dim=DIM, lam=0.2)


def test_end_to_end_chain():
    r = make_router()
    for p in ["hello", "what is 2+2?", "x" * 500]:
        d = r.route(p)
        assert d.side in ("edge", "cloud")
        assert 0.0 <= d.realized_propensity <= 1.0
    assert len(r.log) == 3


def test_log_records_tier_and_propensity():
    r = make_router()
    p = "word " * 500   # 500 词 → COMPLEX
    d = r.route(p)
    row = r.log.rows[-1]
    assert row.tier == default_classifier(p)
    assert row.arm == d.side
    assert row.realized_propensity == pytest.approx(d.realized_propensity)


def test_prompt_not_persisted():
    r = make_router()
    r.route("secret prompt abc")
    row = r.log.rows[-1]
    assert all(isinstance(v, (int, float)) for v in row.features)
    assert "secret" not in row.tier


def test_observe_updates_policy_and_fills_reward():
    r = make_router()
    d = r.route("question?")
    n_before = r.policy.pulls(d.side)
    r.observe(d, quality=1.0)
    assert r.policy.pulls(d.side) == n_before + 1
    assert r.log.rows[-1].reward == pytest.approx(reward(1.0, d.cost, 0.2))


def test_current_capability_starts_conservative_and_moves():
    r = make_router()
    assert r.current_capability() == "SIMPLE"
    for _ in range(10):
        d = RouteDecision(tier="COMPLEX", side="edge", features=np.zeros(DIM),
                          realized_propensity=0.5, scores={}, cost=0.0)
        r.observe(d, quality=1.0)
    assert r.current_capability() == "COMPLEX"


def test_edge_cost_zero_cloud_positive():
    assert estimate_cost("edge", "x" * 400) == 0.0
    assert estimate_cost("cloud", "x" * 400) > 0.0


def test_logstore_iter_len():
    s = LogStore()
    s.append(DecisionRow(tier="SIMPLE", features=[0.0], arm="edge",
                         realized_propensity=1.0, policy_version="v", cost=0.0))
    assert len(s) == 1
    assert len(list(s)) == 1