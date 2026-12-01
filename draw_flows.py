# -*- coding: utf-8 -*-
"""用 matplotlib 画新实现（LinUCB 替换 bandit）的 query 流转图。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ORANGE = "#c05621"
ORANGE_FILL = "#fdf1e7"
GRAY = "#444"


def draw_flow(filename, title, nodes, loop_to, color, fill):
    n = len(nodes)
    fig, ax = plt.subplots(figsize=(8.8, n * 1.02 + 0.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=14, color=color)

    box_w = 0.80
    top = 0.90
    bottom = 0.05
    step = (top - bottom) / n
    centers = []
    for i, label in enumerate(nodes):
        y = top - step * (i + 0.5)
        lines = label.count("\n") + 1
        h = 0.030 * lines + 0.034
        box = FancyBboxPatch((0.5 - box_w / 2, y - h / 2), box_w, h,
                             boxstyle="round,pad=0.012,rounding_size=0.012",
                             linewidth=1.4, edgecolor=color, facecolor=fill)
        ax.add_patch(box)
        ax.text(0.5, y, label, ha="center", va="center", fontsize=9.5, color="#1a202c")
        centers.append((y, h))

    for i in range(n - 1):
        y0, h0 = centers[i]
        y1, h1 = centers[i + 1]
        ax.annotate("", xy=(0.5, y1 + h1 / 2), xytext=(0.5, y0 - h0 / 2),
                    arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.5, mutation_scale=15))

    # 回流（虚线，右侧）
    y_last, _ = centers[-1]
    y_loop, _ = centers[loop_to]
    x_edge = 0.5 + box_w / 2
    ax.annotate("", xy=(x_edge, y_loop), xytext=(x_edge, y_last),
                arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=-0.42",
                                color="#888888", lw=1.3, linestyle="dashed", mutation_scale=15))
    ax.text(x_edge + 0.06, (y_last + y_loop) / 2, "下一题\n回流", fontsize=8.5,
            color="#666666", va="center", ha="left")

    fig.savefig(filename, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved", filename)


flow = [
    "query（格式化 prompt）",
    "① featurize(prompt)\n-> hashed n-gram 特征 x\n（classifier -> tier 仅日志，不进决策）",
    "② LinUCB（臂 = edge / cloud）\nUCB = x·θ + α·sqrt(x A^-1 x)\npropensity floor -> 采样 arm",
    "③ side = arm（直接就是端/云）",
    "④ logstore.append\n(tier, 特征, arm, propensity, cost)",
    "⑤ observe(quality, cost)\nreward = quality - λ·cost\nLinUCB.update(x, arm)",
]

draw_flow("docs/flow_xrouter_mine.png", "XRouter-bandit 新实现：query 流转", flow,
          loop_to=1, color=ORANGE, fill=ORANGE_FILL)
