# -*- coding: utf-8 -*-
"""工单④a 单测。"""
import pytest

from arms import ARMS, PRICING, TIER_ORDER, capability_threshold, route, tier_rank


def test_tier_rank():
    assert tier_rank("SIMPLE") == 0
    assert tier_rank("REASONING") == 4
    assert tier_rank("BOGUS") == -1


def test_route_threshold():
    assert route("SIMPLE", "MEDIUM") == "edge"
    assert route("MEDIUM", "MEDIUM") == "edge"
    assert route("COMPLEX", "MEDIUM") == "cloud"
    assert route("REASONING", "MEDIUM") == "cloud"


def test_capability_threshold_moves_with_edge_quality():
    edge = {"SIMPLE": 0.95, "MEDIUM": 0.85, "COMPLEX": 0.5}
    cloud = {"COMPLEX": 0.9}
    assert capability_threshold(edge, cloud) == "MEDIUM"
    # 端侧在 COMPLEX 也追到云侧（0.88 ≥ 0.9−0.05）→ C 上移到 COMPLEX
    edge2 = {"SIMPLE": 0.95, "MEDIUM": 0.85, "COMPLEX": 0.88}
    assert capability_threshold(edge2, cloud, tolerance=0.05) == "COMPLEX"


def test_capability_threshold_conservative_when_empty():
    assert capability_threshold({}) == TIER_ORDER[0]


def test_pricing_edge_free_cloud_costly():
    assert PRICING["edge"]["input_usd_per_1m"] == 0.0
    assert PRICING["cloud"]["input_usd_per_1m"] > 0.0
    assert ARMS == ("edge", "cloud")


def test_route_rejects_unknown_capability():
    with pytest.raises(ValueError):
        route("SIMPLE", "BOGUS")