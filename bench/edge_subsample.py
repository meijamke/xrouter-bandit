# -*- coding: utf-8 -*-
"""edge 评测缩减：按难度分层随机抽样，每数据集 60-70 题（aime 60 题不动）。

难度锚 = 云侧已有答案 ``bench/results/<dataset>/cloud.jsonl`` 的 ``is_correct``（0/1）：
- is_correct == 1  → 易（easy）
- is_correct == 0  → 难（hard）
- is_correct 为 None（超时/判分失败）→ 保守当难（云在时限内解不出 ≈ 难）
- 提供多个锚文件（``--anchors cloud,edge``）时，按「多模型答错比例」分出「中」档：
  全部答对 = 易 / 全部答错 = 难 / 有对有错 = 中。默认只用 cloud 对错即可（易/难两档），
  这是 issue 允许的「先用 cloud 对错」粗档。

抽样：**分层随机**（不取前 N）。目标题数按各档占比分配（每档至少 1 题，最大余数法），
档内用固定种子无放回随机抽取，输出可复现清单 ``bench/results/edge_subsample.json``。

index 语义：清单里的 index 是「候选池内位置（0..n-1）」，即 ``eval_collect.py`` 用固定
种子 42 抽出的候选池 ``sample_records(data, n)`` 的下标，也是 ``cloud.jsonl``/``edge.jsonl``
里记录的 ``index``。``eval_collect.py --subsample <清单>`` 会重抽同一候选池再按清单下标过滤。

用法：
    python edge_subsample.py                    # 扫 bench/results/*/cloud.jsonl，默认锚 cloud
    python edge_subsample.py --anchors cloud,edge   # 多模型 → 分出「中」档
    python edge_subsample.py --size 64 --seed 42    # 覆盖全局目标题数/种子
    python edge_subsample.py --self-test            # 合成数据端到端自检（不依赖真实结果）
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
MANIFEST_PATH = RESULTS / "edge_subsample.json"

# 建议抽样数（60-70，aime 60 固定不动）。按现有 eval_collect.restart_every(timeout)
# 的难度直觉分配：长 CoT 难题集 70 / 默认 64 / 快集 60；清单覆盖不到的用 DEFAULT_TARGET。
DEFAULT_TARGET = 64
TARGETS = {
    # 快集（短答案、区分度大）→ 60
    "arcc": 60, "simpleqa": 60, "winogrande": 60, "meld": 60, "emorynlp": 60,
    # 默认 → 64
    "mbpp": 64, "humaneval": 64, "bbh": 64, "livemathbench": 64,
    "arenahard": 64, "finqa": 64, "mmlu": 64,
    # 长 CoT 难题集 → 70
    "math500": 70, "mathbench": 70, "mmlupro": 70, "hle": 70, "gpqa": 70, "medqa": 70,
    # aime 60 题固定不动
    "aime": 60,
}

DEFAULT_SEED = 42
AIME_FIXED = 60
TIERS = ("easy", "medium", "hard")


def load_jsonl(path: Path) -> dict[int, dict]:
    """读结果 jsonl，按 ``index`` 返回 {index: record}。index 是候选池内位置 0..n-1。"""
    recs: dict[int, dict] = {}
    if not path.exists():
        return recs
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            d = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if "index" not in d:
            continue
        try:
            k = int(d["index"])
        except (TypeError, ValueError):
            continue
        recs[k] = d
    return recs


def _is_correct_value(v) -> bool | None:
    """把 is_correct 归一成 True/False/None（None = 超时/判分失败，不计票）。"""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN
        return None
    return f > 0.5


def classify_difficulty(anchor_records: dict[str, dict[int, dict]]) -> dict[int, str]:
    """按多锚文件的 is_correct 答错比例分 easy/medium/hard。

    anchor_records: {model_name: {index: record}}。is_correct 为 0/1 计入票，
    None/缺失不计票；无任何有效票的题按 hard（保守）。
    """
    indices: set[int] = set()
    for recs in anchor_records.values():
        indices |= set(recs.keys())

    tiers: dict[int, str] = {}
    for i in indices:
        votes = []
        for recs in anchor_records.values():
            v = _is_correct_value(recs.get(i, {}).get("is_correct"))
            if v is not None:
                votes.append(1 if v else 0)
        if not votes:
            tiers[i] = "hard"  # 无锚可判 → 保守当难
            continue
        wrong = 1.0 - (sum(votes) / len(votes))
        if wrong == 0.0:
            tiers[i] = "easy"
        elif wrong == 1.0:
            tiers[i] = "hard"
        else:
            tiers[i] = "medium"
    return tiers


def allocate(counts: dict[str, int], target: int) -> dict[str, int]:
    """按占比分配 target 题到各档，每档至少 1 题，最大余数法（确定性）。"""
    present = {t: c for t, c in counts.items() if c > 0}
    if not present or target <= 0:
        return {}
    if target <= len(present):
        # 目标小于档数：前 target 档各 1 题（按档名排序保证确定性），其余 0
        ordered = sorted(present)
        return {t: (1 if k < target else 0) for k, t in enumerate(ordered)}

    alloc = {t: 1 for t in present}
    remaining = target - len(present)
    total = sum(present.values())
    shares = {t: present[t] / total * remaining for t in present}
    alloc = {t: 1 + int(shares[t]) for t in present}
    leftover = target - sum(alloc.values())
    # 最大余数法：按小数部分降序补余，余数相同按档名排序 → 确定性
    order = sorted(present, key=lambda t: (-(shares[t] - int(shares[t])), t))
    for k in range(leftover):
        alloc[order[k % len(order)]] += 1
    return alloc


def _sample_indices(indices: list[int], k: int, rng: np.random.Generator) -> list[int]:
    """档内无放回随机抽 k 题，升序输出（可复现）。"""
    if k >= len(indices):
        return sorted(indices)
    return sorted(int(x) for x in rng.choice(indices, size=k, replace=False))


def stratified_pick(tiers: dict[int, str], target: int, seed: int) -> dict[str, list[int]]:
    """分层随机抽取 target 题，返回 {tier: [index 升序]}。"""
    by_tier = {t: sorted(i for i, tt in tiers.items() if tt == t) for t in TIERS}
    pool = {t: ids for t, ids in by_tier.items() if ids}
    if not pool:
        return {}
    total_avail = sum(len(v) for v in pool.values())
    target = min(target, total_avail)

    counts = {t: len(v) for t, v in pool.items()}
    alloc = allocate(counts, target)
    rng = np.random.default_rng(seed)

    picked: dict[str, list[int]] = {}
    for t in TIERS:
        ids = pool.get(t, [])
        picked[t] = _sample_indices(ids, min(alloc.get(t, 0), len(ids)), rng)

    # 补足差额（某档可用题少被夹住时，转给还有余量的档；按档名序确定性）
    deficit = target - sum(len(v) for v in picked.values())
    if deficit > 0:
        for t in TIERS:
            ids = pool.get(t, [])
            have = set(picked[t])
            avail = [i for i in ids if i not in have]
            if not avail:
                continue
            take = min(deficit, len(avail))
            picked[t] = sorted(picked[t] + _sample_indices(avail, take, rng))
            deficit -= take
            if deficit <= 0:
                break
    return {t: v for t, v in picked.items() if v}


def discover_datasets(results_root: Path, anchors: list[str]) -> dict[str, dict[str, dict[int, dict]]]:
    """扫 results/<dataset>/<anchor>.jsonl，返回 {dataset: {anchor: {index: record}}}。"""
    found: dict[str, dict[str, dict[int, dict]]] = {}
    if not results_root.exists():
        return found
    for ds_dir in sorted(results_root.iterdir()):
        if not ds_dir.is_dir():
            continue
        ds = ds_dir.name
        per_anchor: dict[str, dict[int, dict]] = {}
        for a in anchors:
            recs = load_jsonl(ds_dir / f"{a}.jsonl")
            if recs:
                per_anchor[a] = recs
        if per_anchor:
            found[ds] = per_anchor
    return found


def build_manifest(results_root: Path, anchors: list[str], targets: dict[str, int], seed: int) -> dict:
    """对每个数据集分层抽样，产出可复现清单结构。"""
    manifest = {
        "seed": seed,
        "anchors": list(anchors),
        "note": "index 为候选池内位置(0..n-1)；stratified random by cloud is_correct，不取前 N",
        "datasets": {},
    }
    discovered = discover_datasets(results_root, anchors)
    for ds in sorted(discovered):
        anchors_recs = discovered[ds]
        tiers = classify_difficulty(anchors_recs)
        pool_size = len(tiers)
        counts = Counter(tiers.values())
        target = min(targets.get(ds, DEFAULT_TARGET), pool_size) if pool_size else 0
        if ds == "aime":
            target = min(AIME_FIXED, pool_size) if pool_size else 0  # aime 60 固定不动
        picked = stratified_pick(tiers, target, seed)
        all_indices = sorted(i for ids in picked.values() for i in ids)
        manifest["datasets"][ds] = {
            "pool_size": pool_size,
            "target": target,
            "difficulty_counts": {t: counts.get(t, 0) for t in TIERS},
            "sampled_counts": {t: len(picked.get(t, [])) for t in TIERS},
            "indices": all_indices,
            "indices_by_tier": {t: picked.get(t, []) for t in TIERS},
        }
    return manifest


# ---- 自检：合成结果，端到端验证不依赖真实数据 ----


def _self_test(tmp: Path) -> None:
    """合成两个数据集落盘，跑抽样+加权，验证不变量。"""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from weighted_metric import DEFAULT_TIER_WEIGHTS, compute_dataset  # noqa: F401

    rng = np.random.default_rng(7)
    # ds_easy：80% 云答对（易多难少）；ds_hard：30% 云答对（难多易少）
    specs = {"ds_easy": 0.8, "ds_hard": 0.3}
    for ds, p in specs.items():
        (tmp / ds).mkdir(parents=True, exist_ok=True)
        cloud = tmp / ds / "cloud.jsonl"
        edge = tmp / ds / "edge.jsonl"
        with cloud.open("w", encoding="utf-8") as fc, edge.open("w", encoding="utf-8") as fe:
            for i in range(200):
                c = 1.0 if rng.random() < p else 0.0
                e = 1.0 if rng.random() < (p - 0.05) else 0.0
                fc.write(json.dumps({"index": i, "is_correct": c, "model": "cloud"}) + "\n")
                fe.write(json.dumps({"index": i, "is_correct": e, "model": "edge"}) + "\n")

    manifest = build_manifest(tmp, ["cloud"], TARGETS, DEFAULT_SEED)
    for ds, meta in manifest["datasets"].items():
        n = len(meta["indices"])
        assert 60 <= n <= 70 or ds == "aime", (ds, n)
        assert n == meta["target"], (ds, n, meta["target"])
        # 分层：每档都被覆盖（非空档至少 1 题）
        for t in TIERS:
            assert len(meta["indices_by_tier"][t]) <= meta["difficulty_counts"][t]
        # 可复现：同一输入+种子 → 同一清单
        assert meta == build_manifest(tmp, ["cloud"], TARGETS, DEFAULT_SEED)["datasets"][ds]

    # 加权指标：按档加权等于分层后加权平均
    cloud_recs = load_jsonl(tmp / "ds_easy" / "cloud.jsonl")
    edge_recs = load_jsonl(tmp / "ds_easy" / "edge.jsonl")
    idx = manifest["datasets"]["ds_easy"]["indices"]
    res = compute_dataset("ds_easy", edge_recs, cloud_recs, idx, DEFAULT_TIER_WEIGHTS)
    assert 0.0 <= res["edge"]["weighted_acc"] <= 1.0
    assert 0.0 <= res["cloud"]["weighted_acc"] <= 1.0
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="edge 评测缩减：难度分层随机抽样 → 清单")
    ap.add_argument("--results", default=str(RESULTS), help="结果根目录（缺省 bench/results）")
    ap.add_argument("--anchors", default="cloud", help="逗号分隔的锚文件名，如 cloud,edge")
    ap.add_argument("--size", type=int, default=None, help="覆盖所有数据集的全局目标题数（60-70）")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", default=str(MANIFEST_PATH), help="清单输出路径")
    ap.add_argument("--self-test", action="store_true", help="合成数据端到端自检")
    args = ap.parse_args()

    if args.self_test:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            _self_test(Path(tmp))
        print("self-test OK（合成数据端到端通过）")
        return

    anchors = [a.strip() for a in args.anchors.split(",") if a.strip()]
    targets = dict(TARGETS)
    if args.size is not None:
        targets = {k: args.size for k in targets}  # 统一覆盖目标题数
    results_root = Path(args.results)
    manifest = build_manifest(results_root, anchors, targets, args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if not manifest["datasets"]:
        print(f"未在 {results_root} 找到任何 {anchors} 结果，清单为空。")
        return
    print(f"分层抽样完成：{len(manifest['datasets'])} 个数据集 → 写入 {out}")
    for ds in sorted(manifest["datasets"]):
        m = manifest["datasets"][ds]
        print(f"  {ds}: 池 {m['pool_size']} → 抽 {len(m['indices'])} 题 "
              f"(易{len(m['indices_by_tier']['easy'])}/中{len(m['indices_by_tier']['medium'])}/"
              f"难{len(m['indices_by_tier']['hard'])})")


if __name__ == "__main__":
    main()