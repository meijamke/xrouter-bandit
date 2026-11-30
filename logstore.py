# -*- coding: utf-8 -*-
"""工单⑤：决策日志（供 OPE）。prompt 原文不落盘，只存定长数值特征。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class DecisionRow:
    """一行决策（对齐 架构方案设计.md §5 DecisionRow）。reward 由观察回流时回填。"""

    tier: str
    features: list
    arm: str
    realized_propensity: float
    policy_version: str
    cost: float
    reward: float = 0.0


class LogStore:
    """决策日志的内存实现；工单⑥ 离线回放会读它做 OPE。"""

    def __init__(self) -> None:
        self.rows: List[DecisionRow] = []

    def append(self, row: DecisionRow) -> None:
        self.rows.append(row)

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)