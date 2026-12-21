# -*- coding: utf-8 -*-
"""工单⑥：答案矩阵（每 query 的端/云真实对错与成本），离线回放输入。"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

EDGE_MODEL = "Qwen3.8-27B-4bit"
CLOUD_MODEL = "DeepSeek-V4.1-Flash-1017"


@dataclass(frozen=True)
class Outcome:
    quality: float
    cost: float


@dataclass(frozen=True)
class Query:
    key: Tuple[str, int]
    dataset: str
    index: int
    prompt: str          # 完整格式化题干（供分类器分档）
    origin_query: str    # 原始题目（供 featurize，信号更干净）
    edge: Outcome
    cloud: Outcome


class AnswerMatrix:
    def __init__(self, queries: List[Query]) -> None:
        self._order = sorted(queries, key=lambda q: (q.dataset, q.index))

    def __len__(self) -> int:
        return len(self._order)

    def ordered(self) -> List[Query]:
        return self._order


def load_llmrouterbench(data_root: str, edge_model: str = EDGE_MODEL,
                        cloud_model: str = CLOUD_MODEL) -> AnswerMatrix:
    """读 ``results/bench/*/test/<model>/*.json``，按 (dataset, index) 对齐端/云。

    自包含加载，不依赖 LLMRouterBench 包；只保留端/云两侧都有的 query。
    """
    root = Path(data_root) / "results" / "bench"

    def load(model: str) -> Dict[Tuple[str, int], tuple]:
        recs: Dict[Tuple[str, int], tuple] = {}
        for f in root.rglob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if data.get("model_name") != model:
                continue
            ds = data.get("dataset_name")
            for r in data.get("records", []):
                key = (ds, r["index"])
                prompt = str(r.get("prompt") or r.get("origin_query") or "")
                query = str(r.get("origin_query") or r.get("prompt") or "")
                quality = 1.0 if float(r.get("score", 0.0) or 0.0) > 0 else 0.0
                cost = float(r.get("cost", 0.0) or 0.0)
                recs[key] = (quality, cost, prompt, query)
        return recs

    edge = load(edge_model)
    cloud = load(cloud_model)
    queries: List[Query] = []
    for key in sorted(set(edge) & set(cloud)):
        ds, idx = key
        eq, ec, ep, eqry = edge[key]
        cq, cc, cp, cqry = cloud[key]
        queries.append(Query(key=key, dataset=ds, index=idx, prompt=ep or cp,
                             origin_query=eqry or cqry,
                             edge=Outcome(eq, ec), cloud=Outcome(cq, cc)))
    return AnswerMatrix(queries)


def synthetic_matrix(n: int = 2000, seed: int = 0) -> AnswerMatrix:
    """确定性合成矩阵：三档难度，端侧简单/中等接近云、困难明显弱于云（单调阈值结构）。"""
    rng = np.random.default_rng(seed)
    queries: List[Query] = []
    for i in range(n):
        ds = ("easy", "medium", "hard")[i % 3]
        if ds == "easy":
            e_p, c_p = 0.9, 0.9
        elif ds == "medium":
            e_p, c_p = 0.78, 0.85
        else:
            e_p, c_p = 0.55, 0.85
        e_ok = 1.0 if rng.random() < e_p else 0.0
        c_ok = 1.0 if rng.random() < c_p else 0.0
        prompt = f"[{ds}] query {i} " + ("lorem " * i)
        queries.append(Query(key=(ds, i), dataset=ds, index=i, prompt=prompt,
                             origin_query=prompt,
                             edge=Outcome(e_ok, 0.0), cloud=Outcome(c_ok, 0.002)))
    return AnswerMatrix(queries)


def tier_by_dataset(prompt: str) -> str:
    """合成矩阵的档位：按 dataset 名映射（easy→SIMPLE、medium→COMPLEX、hard→RESEARCH）。"""
    if prompt.startswith("[easy]"):
        return "SIMPLE"
    if prompt.startswith("[medium]"):
        return "COMPLEX"
    return "RESEARCH"
