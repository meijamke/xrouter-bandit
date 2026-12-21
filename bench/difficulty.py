# -*- coding: utf-8 -*-
"""评测集难度分层：锚模型正确率 → 易/中/难三档 + 分布工具。

难度代理：用一个「锚模型」（云端 DeepSeek-V4.1-Flash，即 AnswerMatrix 的 cloud 列）
        的正确率衡量题难度。锚模型答对 → 题偏易；答错 → 题偏难。
        「答错比例 = 1 − 锚正确率」等价于把锚模型当作唯一「标准考生」的 IRT 答错比例
        （IRT 的简化单锚形式）。真实 query 与 19 数据集必须用同一个锚模型打分，
        两者分布才在同一尺度上可比。

真实 query 难度分布基准（先验）：真实用户 query 的易/中/难占比。默认值取自
MixEval / WildChat / LMSYS-Chat-1M 的公开结论——真实流量明显比 benchmark 更偏「易」：
日常写作、简单代码、翻译、闲聊、头脑风暴占主体，强锚模型大部分都能答对。
这是**先验**，应被 `bench/score_real_queries.py` 在 2k~5k 条真实 query 上的实测值替换。
"""
from __future__ import annotations

from typing import Dict, Iterable, Sequence

# 三档（易/中/难），按「强锚模型」正确率阈值标定：
#   easy   : anchor correctness >= 0.8 —— 强锚基本稳答对（真实流量主体）
#   medium : 0.4 <= correctness < 0.8  —— 强锚部分答对
#   hard   : correctness < 0.4         —— 连强锚都多数答错（硬 benchmark 题）
TIERS: Sequence[str] = ("easy", "medium", "hard")
TIER_LABELS: Dict[str, str] = {"easy": "易", "medium": "中", "hard": "难"}

EASY_THRESHOLD = 0.8
HARD_THRESHOLD = 0.4

# 真实 query 难度分布默认值（先验，待实测替换）。依据见模块 docstring 与 docs/评测集分层抽样方案.md。
REAL_DISTRIBUTION_DEFAULT: Dict[str, float] = {"easy": 0.60, "medium": 0.30, "hard": 0.10}


def correctness_to_tier(correctness: float) -> str:
    """锚模型正确率 → 易/中/难档位。None（超时/判分失败）按最难保守处理。"""
    if correctness is None:
        return "hard"
    if correctness >= EASY_THRESHOLD:
        return "easy"
    if correctness < HARD_THRESHOLD:
        return "hard"
    return "medium"


def tier_distribution(tiers: Iterable[str]) -> Dict[str, float]:
    """把一串档位聚合成 {tier: 占比}，缺档补 0、和恒为 1。"""
    counts = {t: 0 for t in TIERS}
    n = 0
    for t in tiers:
        if t not in counts:
            raise ValueError(f"未知档位: {t}")
        counts[t] += 1
        n += 1
    if n == 0:
        return {t: 0.0 for t in TIERS}
    return {t: counts[t] / n for t in TIERS}


def normalize_distribution(dist: Dict[str, float]) -> Dict[str, float]:
    """归一化到各档权重和=1，缺档补 0；全 0 报错。"""
    out = {t: max(0.0, float(dist.get(t, 0.0))) for t in TIERS}
    s = sum(out.values())
    if s <= 0.0:
        raise ValueError("目标难度分布权重全为 0")
    return {t: out[t] / s for t in TIERS}


def target_counts(dist: Dict[str, float], total: int) -> Dict[str, int]:
    """按占比把 `total` 题分配到三档（最大余数法，保证总和 = total）。"""
    if total < 0:
        raise ValueError("total 不能为负")
    norm = normalize_distribution(dist)
    exact = {t: norm[t] * total for t in TIERS}
    base = {t: int(exact[t]) for t in TIERS}
    rem = total - sum(base.values())
    order = sorted(TIERS, key=lambda t: exact[t] - base[t], reverse=True)
    for i in range(rem):
        base[order[i]] += 1
    return base


def fmt_distribution(dist: Dict[str, float]) -> str:
    """分布 → 人类可读字符串，如 ``易 60.0% / 中 30.0% / 难 10.0%``。"""
    norm = normalize_distribution(dist)
    return " / ".join(f"{TIER_LABELS[t]} {norm[t] * 100:.1f}%" for t in TIERS)