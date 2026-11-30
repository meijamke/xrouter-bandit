# -*- coding: utf-8 -*-
"""工单⑥：报告渲染（文本/markdown）。"""
from __future__ import annotations

from typing import Dict, List


def render_report(results: List[Dict], *, true_c_star: str = "", learned_c: str = "") -> str:
    L = ["# XRouter-bandit 离线回放报告", ""]
    L.append("| 策略 | 正确率 | 端侧题数 | 云侧题数 | 总成本(¥) | 误升级 | 漏升级 |")
    L.append("|---|---|---|---|---|---|---|")
    for r in results:
        L.append(f"| {r['name']} | {r['acc']*100:.2f}% | {r['edge_n']} | {r['cloud_n']} | "
                 f"{r['cost']:.4f} | {r['false_esc']} | {r['missed_esc']} |")
    L.append("")
    if true_c_star or learned_c:
        L.append(f"- 反事实最优阈值 C* = **{true_c_star}**；在线学到的等效边界 C = **{learned_c}**")
        L.append("")
    # 按档位归因（取前两个策略：新路由 vs 旧 XRouter）
    from arms import tier_rank
    L.append("| 策略 | 档位 | 题数 | 误升级 | 漏升级 |")
    L.append("|---|---|---|---|---|")
    for r in results[:2]:
        for t in sorted(r.get("tier", {}), key=lambda x: tier_rank(x)):
            st = r["tier"][t]
            L.append(f"| {r['name']} | {t} | {st['count']} | {st['false_esc']} | {st['missed_esc']} |")
    L.append("")
    for r in results:
        if r.get("codes"):
            L.append(f"- {r['name']} bandit 处置码："
                     + "、".join(f"{k}={v}" for k, v in sorted(r["codes"].items())))
    return "\n".join(L)