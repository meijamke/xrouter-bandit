# -*- coding: utf-8 -*-
"""难度分层 + 分层抽样单测（不依赖真实结果/LLM，确定性）。"""
import pytest

from bench import difficulty
from bench import stratified_sample
from eval.matrix import Outcome, Query


def _q(dataset, index, edge_ok, cloud_ok):
    return Query(key=(dataset, index), dataset=dataset, index=index,
                 prompt=f"[{dataset}] q{index}", origin_query=f"q{index}",
                 edge=Outcome(edge_ok, 0.0), cloud=Outcome(cloud_ok, 0.002))


# ---- 档位阈值 ----
def test_correctness_to_tier():
    assert difficulty.correctness_to_tier(1.0) == "easy"
    assert difficulty.correctness_to_tier(0.8) == "easy"
    assert difficulty.correctness_to_tier(0.79) == "medium"
    assert difficulty.correctness_to_tier(0.4) == "medium"
    assert difficulty.correctness_to_tier(0.39) == "hard"
    assert difficulty.correctness_to_tier(0.0) == "hard"
    assert difficulty.correctness_to_tier(None) == "hard"


def test_tier_distribution_sums_to_one_and_empty():
    d = difficulty.tier_distribution(["easy", "easy", "medium"])
    assert d == {"easy": 2 / 3, "medium": 1 / 3, "hard": 0.0}
    assert difficulty.tier_distribution([]) == {"easy": 0.0, "medium": 0.0, "hard": 0.0}


def test_normalize_distribution_fills_missing_and_scales():
    assert difficulty.normalize_distribution({"easy": 2, "medium": 2, "hard": 1}) == \
        {"easy": 0.4, "medium": 0.4, "hard": 0.2}
    assert difficulty.normalize_distribution({"easy": 0.6})["medium"] == 0.0
    with pytest.raises(ValueError):
        difficulty.normalize_distribution({"easy": 0.0, "medium": 0.0, "hard": 0.0})


def test_target_counts_exact_and_rounding():
    assert difficulty.target_counts({"easy": 0.6, "medium": 0.3, "hard": 0.1}, 100) == \
        {"easy": 60, "medium": 30, "hard": 10}
    c = difficulty.target_counts({"easy": 0.6, "medium": 0.3, "hard": 0.1}, 5)
    assert sum(c.values()) == 5
    assert c["easy"] >= 3


# ---- 抽样 ----
def test_sample_manifest_counts_and_tiers():
    qs = ([_q("A", i, 1.0, 1.0) for i in range(3)]       # easy（都对）
          + [_q("B", i, 0.0, 1.0) for i in range(2)]     # medium（仅云对）
          + [_q("C", i, 0.0, 0.0) for i in range(1)])    # hard（都对错）
    rows, stats = stratified_sample.sample_manifest(
        qs, {"easy": 0.6, "medium": 0.3, "hard": 0.1}, total=6, seed=42)
    # 池：easy 3 / medium 2 / hard 1；目标 60/30/10 → 实抽受池约束
    assert stats["pool_sizes"] == {"easy": 3, "medium": 2, "hard": 1}
    assert len(rows) == sum(min(stats["target_counts"][t], stats["pool_sizes"][t]) for t in difficulty.TIERS)
    for r in rows:
        assert r["tier"] == difficulty.correctness_to_tier(r["anchor_rate"])
        assert r["dataset"] in ("A", "B", "C")


def test_sample_manifest_deterministic():
    qs = [_q("D", i, (i % 2), 1.0) for i in range(50)]
    r1, _ = stratified_sample.sample_manifest(qs, {"easy": 0.5, "medium": 0.5}, total=30, seed=7)
    r2, _ = stratified_sample.sample_manifest(qs, {"easy": 0.5, "medium": 0.5}, total=30, seed=7)
    assert sorted((r["dataset"], r["index"]) for r in r1) == \
        sorted((r["dataset"], r["index"]) for r in r2)


def test_sample_manifest_reports_shortfall():
    qs = [_q("E", i, 1.0, 1.0) for i in range(10)]  # 只有 easy
    rows, stats = stratified_sample.sample_manifest(
        qs, {"easy": 0.2, "medium": 0.4, "hard": 0.4}, total=20, seed=0)
    # 目标：easy 4 / medium 8 / hard 8；medium、hard 池为空 → 实抽 0、短缺 8；easy 实抽 4
    assert stats["target_counts"] == {"easy": 4, "medium": 8, "hard": 8}
    assert stats["sampled_counts"]["medium"] == 0
    assert stats["sampled_counts"]["hard"] == 0
    assert stats["sampled_counts"]["easy"] == 4
    assert len(rows) == 4
