# -*- coding: utf-8 -*-
"""本地对拍用：帕累托前沿（正确率 vs 成本）。不随发布仓提交。

特征与 λ 无关，故先预计算一次；λ 扫描直接走 LinUCB 决策环（等价于 RouterPolicy）。
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bandit_lin import LinUCB
from eval.matrix import load_llmrouterbench
from eval.policies import FixedSidePolicy, OraclePolicy, RandomPolicy
from eval.replay import replay, summarize
from features import featurize
from reward import reward as reward_fn

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DIM = 64   # 快速近似（DIM=256 的精确 λ=0.2 = 83.65% @ ¥2.71）
LAMS = [0.0, 0.05, 0.1, 0.2, 0.4, 0.8]


def run_linucb(matrix, features, lam):
    policy = LinUCB(["edge", "cloud"], DIM, alpha=1.0, propensity_floor=0.05, rng=0)
    acc = cost = 0.0
    n = 0
    for q in matrix.ordered():
        d = policy.decide(features[q.key])
        out = q.edge if d.arm == "edge" else q.cloud
        policy.update(features[q.key], d.arm, reward_fn(out.quality, out.cost, lam))
        acc += out.quality
        cost += out.cost
        n += 1
    return acc / n * 100.0, cost


def run_policy(matrix, policy):
    s = summarize(replay(matrix, policy))
    return s["acc"] * 100.0, s["cost"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    args = ap.parse_args()
    matrix = load_llmrouterbench(args.data_root)
    print(f"[load] {len(matrix)} 题", flush=True)

    features = {q.key: featurize(q.origin_query, dim=DIM) for q in matrix.ordered()}
    print("[featurize done]", flush=True)

    new_pts = []
    for lam in LAMS:
        a, c = run_linucb(matrix, features, lam)
        new_pts.append((a, c))
        print(f"lambda={lam}: acc={a:.2f}% cost={c:.4f}", flush=True)

    edge = run_policy(matrix, FixedSidePolicy("edge"))
    cloud = run_policy(matrix, FixedSidePolicy("cloud"))
    oracle = run_policy(matrix, OraclePolicy())
    rnd = run_policy(matrix, RandomPolicy(seed=0))

    old_static = (85.88, 5.3820)   # 本地 850 回放记录
    old_bandit = (85.88, 5.45)     # 带 bandit ≈ 无 bandit（空转）

    fig, ax = plt.subplots(figsize=(8.4, 6.2))
    xs = [c for _, c in new_pts]
    ys = [a for a, _ in new_pts]
    ax.plot(xs, ys, "-o", color="#c05621", lw=1.8, ms=5, label="新 LinUCB（λ 扫描）")
    for (a, c), lam in zip(new_pts, LAMS):
        ax.annotate(f"λ={lam}", (c, a), textcoords="offset points", xytext=(7, -3),
                    fontsize=8, color="#c05621")

    ax.scatter([edge[1]], [edge[0]], marker="s", s=90, color="#2b6cb0", label="端侧单模型")
    ax.scatter([cloud[1]], [cloud[0]], marker="s", s=90, color="#6b46c1", label="云侧单模型")
    ax.scatter([oracle[1]], [oracle[0]], marker="*", s=230, color="#c53030", label="Oracle（上界）")
    ax.scatter([rnd[1]], [rnd[0]], marker="D", s=70, color="#718096", label="Random 50/50")
    ax.scatter([old_static[1]], [old_static[0]], marker="^", s=120, color="#2f855a", label="旧 XRouter 无 bandit")
    ax.scatter([old_bandit[1]], [old_bandit[0]], marker="^", s=120, facecolors="none",
               edgecolors="#2f855a", label="旧 XRouter 带 bandit（空转）")

    ax.annotate("旧 XRouter\n（写死 MEDIUM）", (old_static[1], old_static[0]),
                textcoords="offset points", xytext=(12, -20), fontsize=8, color="#2f855a")
    ax.annotate("Oracle（上界）", (oracle[1], oracle[0]),
                textcoords="offset points", xytext=(9, 3), fontsize=8, color="#c53030")

    ax.set_xlabel("总成本 (¥)")
    ax.set_ylabel("正确率 (%)")
    ax.set_title("端云路由：正确率 vs 成本（Pareto 前沿）")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig("docs/pareto_frontier.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved docs/pareto_frontier.png", flush=True)


if __name__ == "__main__":
    main()