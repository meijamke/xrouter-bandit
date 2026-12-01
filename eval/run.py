# -*- coding: utf-8 -*-
"""工单⑥ CLI：对真实 LLMRouterBench 答案矩阵跑离线回放 + 通用基线。

用法：``python -m eval.run --data-root D:\\dsh_space\\LLMRouterBench``
（旧 XRouter 对拍仅在本地进行，不随本仓库发布。）
"""
from __future__ import annotations

import argparse

from bandit_lin import LinUCB
from eval.matrix import load_llmrouterbench
from eval.policies import FixedSidePolicy, OraclePolicy, RandomPolicy, RouterPolicy
from eval.replay import replay, summarize
from eval.report import render_report
from router import BanditRouter, default_classifier

DIM = 256


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--lam", type=float, default=0.2)
    ap.add_argument("--dim", type=int, default=DIM)
    args = ap.parse_args()

    matrix = load_llmrouterbench(args.data_root)
    print(f"[load] {len(matrix)} 题（端/云均具备）", flush=True)

    router = BanditRouter(
        LinUCB(["edge", "cloud"], args.dim, alpha=1.0, propensity_floor=0.05, rng=0),
        classifier=default_classifier, dim=args.dim, lam=args.lam)
    router_policy = RouterPolicy(router)

    baselines = {
        "新LinUCB": router_policy,
        "端侧单模型": FixedSidePolicy("edge"),
        "云侧单模型": FixedSidePolicy("cloud"),
        "Oracle(上界)": OraclePolicy(),
        "Random(50/50)": RandomPolicy(seed=0),
    }

    results = []
    for name, policy in baselines.items():
        print(f"[run] {name}", flush=True)
        rows = replay(matrix, policy, tier_fn=default_classifier)
        results.append(summarize(rows, name=name))

    print(render_report(results))


if __name__ == "__main__":
    main()