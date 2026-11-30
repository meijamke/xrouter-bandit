# -*- coding: utf-8 -*-
"""工单⑥ CLI：对真实 LLMRouterBench 答案矩阵跑离线回放 + 对照基线。

用法：``python -m eval.run --data-root D:\\dsh_space\\LLMRouterBench``
"""
from __future__ import annotations

import argparse

from bandit_lin import LinUCB
from eval.legacy_xrouter import classify_prompt
from eval.matrix import load_llmrouterbench
from eval.policies import (FixedSidePolicy, OraclePolicy, RandomPolicy, RouterPolicy,
                           XRouterStaticPolicy)
from eval.replay import replay, summarize, true_capability
from eval.report import render_report
from router import BanditRouter

DIM = 256


def tier_fn(prompt: str) -> str:
    """旧 XRouter 启发式分类（自包含重实现，与旧 XRouter 一致）。"""
    return classify_prompt(prompt)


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
        classifier=tier_fn, dim=args.dim, lam=args.lam)
    router_policy = RouterPolicy(router)

    baselines = {
        "新LinUCB": router_policy,
        "旧XRouter无bandit": XRouterStaticPolicy(),
        "端侧单模型": FixedSidePolicy("edge"),
        "云侧单模型": FixedSidePolicy("cloud"),
        "Oracle(上界)": OraclePolicy(),
        "Random(50/50)": RandomPolicy(seed=0),
    }

    results = []
    for name, policy in baselines.items():
        print(f"[run] {name}", flush=True)
        rows = replay(matrix, policy, tier_fn=tier_fn)
        results.append(summarize(rows, name=name))

    c_star = true_capability(matrix, tier_fn)
    learned_c = router_policy.learned_capability()
    print(render_report(results, true_c_star=c_star, learned_c=learned_c))


if __name__ == "__main__":
    main()