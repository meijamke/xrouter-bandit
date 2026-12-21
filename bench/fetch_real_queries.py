# -*- coding: utf-8 -*-
"""采样公开真实 query 语料（WildChat / LMSYS-Chat-1M），输出 JSONL 供 score_real_queries.py 打分。

用 HuggingFace `datasets` 流式读取（不整库下载），随机/顺序抽取 N 条，抽取每条对话的
用户侧文本作为「真实 query」。需要能访问 huggingface.co。

用法：
  python bench/fetch_real_queries.py --source wildchat --n 3000 --out real_queries.jsonl
  python bench/fetch_real_queries.py --source lmsys --n 2000 --out real_queries.jsonl --seed 7
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _extract_wildchat(rec) -> str:
    """WildChat：字段 conversation（list[{role,content}]），取第一条 user 消息。"""
    for turn in rec.get("conversation", []) or []:
        if isinstance(turn, dict) and turn.get("role") == "user":
            return str(turn.get("content", "")).strip()
    return ""


def _extract_lmsys(rec) -> str:
    """LMSYS-Chat-1M：字段 conversation（list），用户消息 role=='user' 且 content 非空。"""
    for turn in rec.get("conversation", []) or []:
        if isinstance(turn, dict) and turn.get("role") == "user" and str(turn.get("content", "")).strip():
            return str(turn.get("content", "")).strip()
    return ""


SOURCES = {
    "wildchat": dict(path="allenai/WildChat", split="train", extract=_extract_wildchat),
    "lmsys": dict(path="lmsys/lmsys-chat-1m", split="train", extract=_extract_lmsys),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=sorted(SOURCES), default="wildchat")
    ap.add_argument("--n", type=int, default=3000, help="抽取条数（2k~5k）")
    ap.add_argument("--out", default="real_queries.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-len", type=int, default=8, help="过滤过短 query")
    args = ap.parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("缺少 datasets 依赖：pip install -r bench/requirements-bench.txt")

    src = SOURCES[args.source]
    ds = load_dataset(src["path"], split=src["split"], streaming=True)
    # 流式打乱需要先 buffer；用随机 seed 近似抽样（真随机可用 .shuffle(buffer_size=10000)）
    ds = ds.shuffle(buffer_size=10000, seed=args.seed)

    written = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for rec in ds:
            q = src["extract"](rec)
            if len(q) < args.min_len:
                continue
            f.write(json.dumps({"id": rec.get("conversation_id") or rec.get("conversation_hash") or written,
                                "prompt": q[:4000]}, ensure_ascii=False) + "\n")
            written += 1
            if written % 200 == 0:
                print(f"  已抽取 {written}/{args.n}", flush=True)
            if written >= args.n:
                break
    print(f"完成：{written} 条真实 query 写入 {args.out}")


if __name__ == "__main__":
    main()