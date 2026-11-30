# -*- coding: utf-8 -*-
"""工单④b 单测。"""
import pytest

from reward import COST_REF_USD, ObservationRecord, reward


def test_lambda_zero_is_pure_quality():
    assert reward(0.8, 0.01, 0.0) == pytest.approx(0.8)


def test_zero_cost_ignores_lambda():
    for lam in (0.0, 0.2, 0.9):
        assert reward(0.8, 0.0, lam) == pytest.approx(0.8)


def test_reward_monotone_decreasing_in_lambda():
    # 同一份观测，λ 越大 reward 越低（成本侧），曲线单调；观测无需重采
    obs = ObservationRecord(tier="COMPLEX", side="cloud", quality=0.8, cost_usd=COST_REF_USD)
    rs = [reward(obs.quality, obs.cost_usd, lam) for lam in (0.0, 0.1, 0.2, 0.5)]
    assert rs == sorted(rs, reverse=True)
    assert rs[0] == pytest.approx(0.8)
    assert rs[-1] == pytest.approx(0.3)   # 0.8 − 0.5·(0.005/0.005)


def test_observation_separates_quality_cost():
    o = ObservationRecord(tier="MEDIUM", side="edge", quality=0.9, cost_usd=0.0)
    assert o.quality == 0.9 and o.cost_usd == 0.0


def test_reward_rejects_bad_args():
    with pytest.raises(ValueError):
        reward(0.8, 0.01, -0.1)
    with pytest.raises(ValueError):
        reward(0.8, 0.01, 0.2, cost_ref_usd=0.0)