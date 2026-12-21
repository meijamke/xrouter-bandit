# -*- coding: utf-8 -*-
"""edge 缩减方案单测：分层抽样 + 加权指标（纯函数，不依赖真实数据/LLM）。"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))

import edge_subsample as es  # noqa: E402
import weighted_metric as wm  # noqa: E402


# ---- 难度分类 ----
def _rec(v):
    return {"is_correct": v}


def test_classify_single_anchor_easy_hard():
    tiers = es.classify_difficulty({
        "cloud": {0: _rec(1.0), 1: _rec(0.0), 2: _rec(None), 3: {}},
    })
    assert tiers[0] == "easy"
    assert tiers[1] == "hard"
    assert tiers[2] == "hard"  # 超时无票 → 保守当难
    assert tiers[3] == "hard"  # 缺 is_correct → 保守当难


def test_classify_multi_anchor_yields_medium():
    tiers = es.classify_difficulty({
        "cloud": {0: _rec(1.0), 1: _rec(0.0), 2: _rec(1.0), 3: _rec(None)},
        "edge": {0: _rec(1.0), 1: _rec(0.0), 2: _rec(0.0), 3: _rec(1.0)},
    })
    assert tiers[0] == "easy"    # 都对
    assert tiers[1] == "hard"    # 都错
    assert tiers[2] == "medium"  # 有对有错
    assert tiers[3] == "easy"    # cloud 超时不计票，edge 对 → 易


# ---- 分配 ----
def test_allocate_sums_to_target_and_floors_each_tier():
    counts = {"easy": 160, "hard": 40}  # 80% 易 / 20% 难
    alloc = es.allocate(counts, 64)
    assert sum(alloc.values()) == 64
    assert alloc["easy"] >= 1 and alloc["hard"] >= 1
    assert alloc["easy"] > alloc["hard"]  # 按占比，易多难少


def test_allocate_small_target_one_per_tier():
    alloc = es.allocate({"easy": 10, "hard": 5, "medium": 3}, 2)
    assert sum(alloc.values()) == 2
    assert len([k for k, v in alloc.items() if v > 0]) == 2


# ---- 分层抽样 ----
def test_stratified_pick_hits_target_and_represents_tiers():
    # 前 150 题易、后 50 题难（直接取前 N 会全取易）
    tiers = {i: ("easy" if i < 150 else "hard") for i in range(200)}
    picked = es.stratified_pick(tiers, 64, seed=42)
    assert sum(len(v) for v in picked.values()) == 64
    assert len(picked["easy"]) > 0 and len(picked["hard"]) > 0  # 难档被覆盖
    assert max(picked["hard"]) >= 150  # 抽到的难题确实来自难区


def test_stratified_pick_reproducible():
    tiers = {i: ("easy" if i % 3 else "hard") for i in range(200)}
    a = es.stratified_pick(tiers, 60, seed=7)
    b = es.stratified_pick(tiers, 60, seed=7)
    assert a == b


def test_stratified_pick_never_exceeds_pool():
    tiers = {i: "hard" for i in range(10)}
    picked = es.stratified_pick(tiers, 64, seed=1)
    assert sum(len(v) for v in picked.values()) == 10


# ---- 清单 ----
def test_build_manifest_end_to_end(tmp_path):
    rng = np.random.default_rng(3)
    for ds, p in (("ds_easy", 0.8), ("ds_hard", 0.3)):
        (tmp_path / ds).mkdir()
        with (tmp_path / ds / "cloud.jsonl").open("w", encoding="utf-8") as f:
            for i in range(200):
                f.write('{"index": %d, "is_correct": %s}\n' % (i, 1.0 if rng.random() < p else 0.0))
    m = es.build_manifest(tmp_path, ["cloud"], es.TARGETS, es.DEFAULT_SEED)
    assert set(m["datasets"]) == {"ds_easy", "ds_hard"}
    for meta in m["datasets"].values():
        assert 60 <= len(meta["indices"]) <= 70
        assert meta["target"] == len(meta["indices"])
        # 清单下标均在池内且升序无重复
        idx = meta["indices"]
        assert idx == sorted(set(idx))
        assert all(0 <= i < 200 for i in idx)
    # 同输入+种子可复现
    m2 = es.build_manifest(tmp_path, ["cloud"], es.TARGETS, es.DEFAULT_SEED)
    assert m == m2


# ---- 加权指标 ----
def _mk_recs(correct_idx, n):
    return {i: {"index": i, "is_correct": (1.0 if i in correct_idx else 0.0)} for i in range(n)}


def test_weighted_metric_matches_hand_computed():
    # 易档 30 题 edge 对 24；难档 30 题 edge 对 12；等权 → 0.4+0.2=0.6
    cloud = _mk_recs(set(range(30)), 60)          # 前 30 题 cloud 对（易），后 30 错（难）
    edge_correct = set(range(24)) | set(range(30, 42))  # 易对 24/30，难对 12/30
    edge = _mk_recs(edge_correct, 60)
    weights = {"easy": 1 / 3, "medium": 1 / 3, "hard": 1 / 3}
    res = wm.compute_dataset("ds", edge, cloud, list(range(60)), weights)
    assert res["edge"]["per_tier_acc"]["easy"] == pytest.approx(24 / 30)
    assert res["edge"]["per_tier_acc"]["hard"] == pytest.approx(12 / 30)
    assert res["edge"]["per_tier_acc"]["medium"] is None
    assert res["edge"]["weighted_acc"] == pytest.approx((24 / 30 + 12 / 30) / 2)


def test_load_weights_normalizes_and_fills_defaults(tmp_path):
    wf = tmp_path / "w.json"
    wf.write_text('{"easy": 0.6, "hard": 0.2}', encoding="utf-8")
    w = wm.load_weights(wf)
    raw_sum = 0.6 + wm.DEFAULT_TIER_WEIGHTS["medium"] + 0.2
    assert w["easy"] == pytest.approx(0.6 / raw_sum)
    assert w["medium"] == pytest.approx(wm.DEFAULT_TIER_WEIGHTS["medium"] / raw_sum)
    assert w["hard"] == pytest.approx(0.2 / raw_sum)
    assert abs(sum(w.values()) - 1.0) < 1e-12
