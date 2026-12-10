# -*- coding: utf-8 -*-
"""XRouterBanditBench 评测采集：端侧 jiuwen 27B + 云侧 DeepSeek-V4.1-Flash，20 数据集，断点续跑。

- 端侧：http://192.168.3.5:8081/v1  /Users/jiuwen/Models/Qwen3.8-27B-4bit
- 云侧：https://113.46.219.251/v1  DeepSeek-V4.1-Flash-1017
- 采样：慢集 100 / 其余 200（种子 42）；逐数据集超时；并发 3；逐题落盘续跑
- timeout 单独标记（is_correct=None），不记入对错

用法：
    python eval_collect.py --datasets medqa,hle,gpqa          # 指定数据集
    python eval_collect.py --limit 2                          # 每集限 2 题（冒烟）
    python eval_collect.py --concurrency 3
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from openai import OpenAI


def _load_api_key() -> str:
    """云侧 API key：优先环境变量 DEEPSEEK_FLASH_API_KEY，其次 bench/.env（不进 git）。"""
    k = os.environ.get("DEEPSEEK_FLASH_API_KEY", "").strip()
    if k:
        return k
    env_file = Path(__file__).resolve().parent / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("DEEPSEEK_FLASH_API_KEY="):
                return line.split("=", 1)[1].strip()
    return ""


LLMRB = Path(__file__).resolve().parent / "vendor"  # 本仓 bench/vendor 的 LLMRouterBench 评估框架
os.chdir(LLMRB)  # evaluator 用相对路径 data/...，需在 vendor 根目录
sys.path.insert(0, str(LLMRB))

# LLM 判分器（judge）：默认 172.30.4.29 不可达，改指云侧可用的 DeepSeek-V4-Pro
os.environ.setdefault("GRADER_MODEL_NAME", "DeepSeek-V4-Pro")
os.environ.setdefault("GRADER_BASE_URL", "https://113.46.219.251/v1")
os.environ.setdefault("GRADER_API_KEY", _load_api_key())
os.environ.setdefault("ARENA_GRADER_MODEL_NAME", "DeepSeek-V4-Pro")
os.environ.setdefault("ARENA_GRADER_BASE_URL", "https://113.46.219.251/v1")
os.environ.setdefault("ARENA_GRADER_API_KEY", _load_api_key())

from evaluation.factory import EvaluatorFactory  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"

MODELS = {
    "edge": dict(base_url="http://192.168.3.5:8081/v1",
                 model="/Users/jiuwen/Models/Qwen3.8-27B-4bit", api_key="EMPTY"),
    "cloud": dict(base_url="https://113.46.219.251/v1",
                  model="DeepSeek-V4.1-Flash-1017",
                  api_key=_load_api_key()),
}

# (dataset_id, split, 采样数, 超时秒) —— 慢集 100，其余 200
DATASETS = [
    ("medqa", "test", 100, 1800),
    ("hle", "test", 100, 1500),
    ("gpqa", "test", 100, 1200),
    ("finqa", "test", 100, 480),
    ("mmlu", "test", 100, 360),
    ("aime", "hybrid", 100, 300),
    ("mbpp", "test", 200, 300),
    ("humaneval", "test", 200, 180),
    ("bbh", "test", 200, 180),
    ("livemathbench", "test", 200, 180),
    ("arcc", "test", 200, 180),
    ("mathbench", "test", 200, 180),
    ("math500", "test", 200, 180),
    ("mmlupro", "test", 200, 180),
    ("simpleqa", "test", 200, 180),
    ("winogrande", "valid", 200, 180),
    ("meld", "test", 200, 180),
    ("emorynlp", "test", 200, 180),
    ("arenahard", "test", 200, 180),
]


def _as_list(data):
    if hasattr(data, "select"):  # HuggingFace Dataset
        return [data[i] for i in range(len(data))]
    return list(data)


def sample_records(data, n, seed=42):
    recs = _as_list(data)
    if len(recs) <= n:
        return recs
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(recs), size=n, replace=False)
    idx = sorted(idx.tolist())
    return [recs[i] for i in idx]


def run_once(client, model, prompt, timeout):
    """返回 (output, latency, timed_out, prompt_tokens, completion_tokens)。超时/异常→timed_out。"""
    t0 = time.time()
    try:
        r = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}],
            max_tokens=8192, timeout=timeout)
        u = r.usage
        pt = int(u.prompt_tokens) if u else 0
        ct = int(u.completion_tokens) if u else 0
        return r.choices[0].message.content or "", time.time() - t0, False, pt, ct
    except Exception as e:
        return f"__ERROR__: {type(e).__name__} {str(e)[:120]}", time.time() - t0, True, 0, 0


def load_done(path):
    done = set()
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done.add(json.loads(ln)["index"])
                except Exception:
                    pass
    return done


def process_model(dataset_id, split, records, model_name, timeout, concurrency):
    """对一批题目跑一个模型，逐题落盘（断点续跑）。"""
    cfg = MODELS[model_name]
    client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"], timeout=timeout + 10)
    out_path = RESULTS / dataset_id / f"{model_name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out_path)
    todo = [(i, r) for i, r in enumerate(records) if i not in done]
    if not todo:
        print(f"  [{model_name}] {dataset_id}/{split}: 已全部完成 ({len(records)} 题)", flush=True)
        return
    print(f"  [{model_name}] {dataset_id}/{split}: 待跑 {len(todo)}/{len(records)} 题", flush=True)

    evaluator = EvaluatorFactory().get_evaluator(dataset_id)

    def work(item):
        i, rec = item
        prompt = rec.get("prompt") or rec.get("formatted_prompt") or rec.get("origin_query", "")
        output, lat, timed_out, pt, ct = run_once(client, cfg["model"], prompt, timeout)
        is_correct = None
        prediction = ground_truth = ""
        if not timed_out:
            try:
                er = evaluator.evaluate(rec, output)
                v = er.get("is_correct")
                is_correct = None if v is None else (1.0 if v is True else (0.0 if v is False else float(v)))
                prediction = str(er.get("prediction", ""))
                ground_truth = str(er.get("ground_truth", ""))
            except Exception as e:
                is_correct = None
                prediction = f"__judge_error__: {e}"
        return i, {
            "index": i, "dataset": dataset_id, "model": model_name,
            "prompt": prompt[:8000],
            "origin_query": str(rec.get("origin_query", ""))[:4000],
            "output": output[:8000], "is_correct": is_correct,
            "prediction": prediction[:2000], "ground_truth": ground_truth[:2000],
            "latency_seconds": round(lat, 2), "timed_out": timed_out,
            "prompt_tokens": pt, "completion_tokens": ct,
        }

    with out_path.open("a", encoding="utf-8") as f:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(work, item) for item in todo]
            for fut in as_completed(futs):
                i, row = fut.result()
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
    print(f"  [{model_name}] {dataset_id}/{split}: 完成 {len(todo)} 题", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="", help="逗号分隔，缺省全部")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help=">0 时每集限题数（冒烟）")
    args = ap.parse_args()

    sel = {d.strip() for d in args.datasets.split(",") if d.strip()}
    for dataset_id, split, n, timeout in DATASETS:
        if sel and dataset_id not in sel:
            continue
        print(f"=== {dataset_id}/{split} (n={n}, timeout={timeout}s) ===", flush=True)
        evaluator = EvaluatorFactory().get_evaluator(dataset_id)
        data = evaluator.load_data(split)
        recs = sample_records(data, n)
        if args.limit > 0:
            recs = recs[:args.limit]
        print(f"  载入 {len(recs)} 题", flush=True)
        for m in ("edge", "cloud"):
            process_model(dataset_id, split, recs, m, timeout, args.concurrency)


if __name__ == "__main__":
    main()
