# -*- coding: utf-8 -*-
"""WO-1: 从 logprobs 列表计算置信度信号（纯函数，离线，无网络/模型调用）。

输入形状 = ``bench.logprobs.logprobs_to_list`` 的输出：
``[{"token","logprob","top_logprobs":[{"token","logprob"},...]}, ...]``

信号（每条题一个标量）:
- mean_logprob   : 序列平均 token logprob
- min_logprob    : 最低单 token logprob
- mean_entropy   : 每个位置用 top_logprobs 归一化后的熵，再对位置求平均
- mean_margin    : 每个位置 top1−top2 的 logprob 差，再对位置求平均
- frac_low_conf  : 单 token logprob < -1.0 的比例
- geom_prob      : exp(mean_logprob)，长度归一化的几何平均概率
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence


def _top_logprobs(tok: Dict[str, Any]) -> List[float]:
    return [float(x.get("logprob", 0.0)) for x in (tok.get("top_logprobs") or [])]


def mean_logprob(lp: Sequence[Dict[str, Any]]) -> Optional[float]:
    xs = [float(t.get("logprob", 0.0)) for t in lp or []]
    return sum(xs) / len(xs) if xs else None


def min_logprob(lp: Sequence[Dict[str, Any]]) -> Optional[float]:
    xs = [float(t.get("logprob", 0.0)) for t in lp or []]
    return min(xs) if xs else None


def sum_logprob(lp: Sequence[Dict[str, Any]]) -> Optional[float]:
    xs = [float(t.get("logprob", 0.0)) for t in lp or []]
    return sum(xs) if xs else None


def geom_prob(lp: Sequence[Dict[str, Any]]) -> Optional[float]:
    m = mean_logprob(lp)
    return None if m is None else math.exp(m)


def _entropy_from_logprobs(lps: Sequence[float]) -> float:
    """把一组 logprob 归一化成分布后求熵（nats）；len<2 时返回 0。"""
    if len(lps) < 2:
        return 0.0
    m = max(lps)
    exps = [math.exp(x - m) for x in lps]
    s = sum(exps)
    if s <= 0:
        return 0.0
    probs = [e / s for e in exps]
    return -sum(p * math.log(p) for p in probs if p > 0.0)


def mean_entropy(lp: Sequence[Dict[str, Any]]) -> Optional[float]:
    vals = [_entropy_from_logprobs(_top_logprobs(t)) for t in (lp or [])]
    return sum(vals) / len(vals) if vals else None


def mean_margin(lp: Sequence[Dict[str, Any]]) -> Optional[float]:
    vals = []
    for t in (lp or []):
        top = sorted(_top_logprobs(t), reverse=True)
        vals.append(top[0] - top[1] if len(top) >= 2 else 0.0)
    return sum(vals) / len(vals) if vals else None


def frac_low_conf(lp: Sequence[Dict[str, Any]], thresh: float = -1.0) -> Optional[float]:
    xs = [float(t.get("logprob", 0.0)) for t in (lp or [])]
    if not xs:
        return None
    return sum(1 for x in xs if x < thresh) / len(xs)


def summarize_logprobs(lp: Optional[Sequence[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    """一条题的全部标量信号；空则返回 None。"""
    if not lp:
        return None
    return {
        "n_tokens": len(lp),
        "mean_logprob": mean_logprob(lp),
        "min_logprob": min_logprob(lp),
        "sum_logprob": sum_logprob(lp),
        "geom_prob": geom_prob(lp),
        "mean_entropy": mean_entropy(lp),
        "mean_margin": mean_margin(lp),
        "frac_low_conf": frac_low_conf(lp),
    }
