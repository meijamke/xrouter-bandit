# -*- coding: utf-8 -*-
"""工单⑥：报告渲染（文本/markdown）。"""
from __future__ import annotations

from typing import Dict, List


def render_report(results: List[Dict]) -> str:
    L = ["# XRouter-bandit 离线回放报告", ""]
    L.append("| 策略 | 正确率 | 端侧题数 | 云侧题数 | 总成本(¥) | 误升级 | 漏升级 |")
    L.append("|---|---|---|---|---|---|---|")
    for r in results:
        L.append(f"| {r['name']} | {r['acc']*100:.2f}% | {r['edge_n']} | {r['cloud_n']} | "
                 f"{r['cost']:.4f} | {r['false_esc']} | {r['missed_esc']} |")
    L.append("")
    # 按档位归因（新路由）
    from arms import tier_rank
    r = results[0]
    L.append("| 策略 | 档位 | 题数 | 误升级 | 漏升级 |")
    L.append("|---|---|---|---|---|")
    for t in sorted(r.get("tier", {}), key=lambda x: tier_rank(x)):
        st = r["tier"][t]
        L.append(f"| {r['name']} | {t} | {st['count']} | {st['false_esc']} | {st['missed_esc']} |")
    return "\n".join(L)