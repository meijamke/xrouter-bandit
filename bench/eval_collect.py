# -*- coding: utf-8 -*-
"""XRouterBanditBench 评测采集：端侧 jiuwen 27B + 云侧 DeepSeek-V4.1-Flash，20 数据集，断点续跑。

- 端侧：见 bench/.env 的 EDGE_BASE_URL（jiuwen 27B）
- 云侧：见 bench/.env 的 CLOUD_BASE_URL（DeepSeek-V4.1-Flash-1214）
- 采样：慢集 100 / 其余 200（种子 42）作为「候选池」；逐数据集超时；并发 3；逐题落盘续跑
- 缩减到 60-70 题：先用 `bench/edge_subsample.py` 按难度分层抽样出清单，
  再 `--subsample results/edge_subsample.json` 只跑清单内题目（端/云同题对齐）。
- timeout 单独标记（is_correct=None），不记入对错

用法：
    python eval_collect.py --datasets medqa,hle,gpqa          # 指定数据集
    python eval_collect.py --limit 2                          # 每集限 2 题（冒烟）
    python eval_collect.py --concurrency 3
    python eval_collect.py --subsample results/edge_subsample.json   # 只跑缩减后的 60-70 题
"""
import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from openai import OpenAI

_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))
from logprobs import logprobs_to_list  # noqa: E402


def _load_env(name: str) -> str:
    """读环境变量或 bench/.env 里的一个值（不进 git）。"""
    v = os.environ.get(name, "").strip()
    if v:
        return v
    env_file = Path(__file__).resolve().parent / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith(name + "="):
                return line.split("=", 1)[1].strip()
    return ""


def _load_api_key() -> str:
    """云侧 API key（进 .env，不进 git）。"""
    return _load_env("DEEPSEEK_FLASH_API_KEY")


LLMRB = Path(__file__).resolve().parent / "vendor"  # 本仓 bench/vendor 的 LLMRouterBench 评估框架
os.chdir(LLMRB)  # evaluator 用相对路径 data/...，需在 vendor 根目录
sys.path.insert(0, str(LLMRB))

# LLM 判分器（judge）：默认内网判分端点不可达，改指云侧 DeepSeek-V4-Pro（baseurl 见 .env）
os.environ.setdefault("GRADER_MODEL_NAME", "DeepSeek-V4-Pro")
os.environ.setdefault("GRADER_BASE_URL", _load_env("CLOUD_BASE_URL"))
os.environ.setdefault("GRADER_API_KEY", _load_api_key())
os.environ.setdefault("ARENA_GRADER_MODEL_NAME", "DeepSeek-V4-Pro")
os.environ.setdefault("ARENA_GRADER_BASE_URL", _load_env("CLOUD_BASE_URL"))
os.environ.setdefault("ARENA_GRADER_API_KEY", _load_api_key())

from evaluation.factory import EvaluatorFactory  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"

MODELS = {
    "edge": dict(base_url=_load_env("EDGE_BASE_URL"),
                 model="/Users/jiuwen/Models/Qwen3.8-27B-4bit", api_key="EMPTY"),
    "cloud": dict(base_url=_load_env("CLOUD_BASE_URL"),
                  model="DeepSeek-V4.1-Flash-1214",
                  api_key=_load_api_key()),
}

# (dataset_id, split, 候选池大小 n, 超时秒) —— 慢集 100，其余 200。
# n 是「候选池」大小（种子 42 固定抽取），不是最终评测题数；最终 60-70 题由
# bench/edge_subsample.py 按难度分层抽样出清单，再用 --subsample 过滤到清单下标。
DATASETS = [
    ("medqa", "test", 100, 1800),
    ("hle", "test", 100, 1500),
    ("gpqa", "test", 100, 1200),
    ("finqa", "test", 100, 480),
    ("mmlu", "test", 100, 360),
    ("aime", "hybrid", 100, 1500),
    ("mbpp", "test", 200, 600),
    ("humaneval", "test", 200, 600),
    ("bbh", "test", 200, 600),
    ("livemathbench", "test", 200, 600),
    ("arcc", "test", 200, 180),
    ("mathbench", "test", 200, 1200),
    ("math500", "test", 200, 1200),
    ("mmlupro", "test", 200, 900),
    ("simpleqa", "test", 200, 180),
    ("winogrande", "valid", 200, 180),
    ("meld", "test", 200, 180),
    ("emorynlp", "test", 200, 180),
    ("arenahard", "test", 200, 600),
]

# edge 减采样上限：只减端侧题数（edge 跑 recs[:limit]，cloud 仍跑全量 recs），
# 保持端/云同题对齐（recs[i] 在两侧是同一题）。不改 n——改 n 会让 numpy 随机采样整体偏移，导致错位。
EDGE_LIMIT = {
    "math500": 100,
    "mathbench": 100,
    "mmlupro": 100,
    "bbh": 150,
    "humaneval": 150,
    "arenahard": 150,
    "livemathbench": 100,
}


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


EDGE_SSH = dict(host=_load_env("JIUWEN_SSH_HOST"), user=_load_env("JIUWEN_SSH_USER"),
                pwd=_load_env("JIUWEN_SSH_PWD"))
def restart_every(timeout: int) -> int:
    """按数据集超时（≈生成长度）决定 edge 重启频率：长 CoT 每题重启清 Metal buffer，短答案多题才重启省开销。"""
    if timeout >= 900:
        return 1      # 难题集（aime/math500/mathbench/mmlupro/hle/gpqa/medqa）
    if timeout >= 360:
        return 5      # 默认（mbpp/humaneval/bbh/livemathbench/arenahard/finqa/mmlu）
    return 10         # 快集（arcc/simpleqa/winogrande/meld/emorynlp）


def restart_edge_server():
    """SSH 重启 27B mlx_lm.server；连不上则每 10 分钟重试（设备可能自愈），直到成功。"""
    import paramiko
    while True:
        try:
            c = paramiko.SSHClient()
            c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            c.connect(EDGE_SSH["host"], username=EDGE_SSH["user"], password=EDGE_SSH["pwd"], timeout=20)
            c.exec_command("pkill -f 'mlx_lm.server.*Qwen3.8-27B'", timeout=15)
            time.sleep(3)
            c.exec_command("nohup /opt/homebrew/bin/mlx_lm.server --model /Users/jiuwen/Models/Qwen3.8-27B-4bit "
                           "--host 0.0.0.0 --port 8081 > ~/mlx-27b.log 2>&1 &", timeout=15)
            c.close()
            time.sleep(12)
            return
        except Exception as e:
            print(f"  [edge] 重启 27B 失败（{type(e).__name__}），10 分钟后重试…", flush=True)
            time.sleep(600)


@dataclass
class RunResult:
    """一次 chat completion 的结果（含 finish_reason / reasoning_content / truncated）。"""

    output: str
    latency: float
    timed_out: bool
    prompt_tokens: int
    completion_tokens: int
    logprobs: object = None
    finish_reason: object = None
    reasoning_content: object = None
    truncated: bool = False


def _reasoning_of(message):
    """从 OpenAI SDK message 里取 reasoning_content（兼容 model_extra）。"""
    rc = getattr(message, "reasoning_content", None)
    if rc is None:
        me = getattr(message, "model_extra", None) or {}
        rc = me.get("reasoning_content") if isinstance(me, dict) else None
    return rc


def trim_reasoning(rc, limit: int = 4000):
    """reasoning_content 落盘前 head+tail 截断，避免单行数十 KB。"""
    if rc is None:
        return None
    s = str(rc)
    if len(s) <= limit:
        return s
    half = limit // 2
    return s[:half] + f" …[snip {len(s) - limit} chars]… " + s[-half:]


def should_evaluate(res) -> bool:
    """只有拿到非超时、非截断的 completion 才允许调 evaluator（截断→is_correct=None）。"""
    return (not res.timed_out) and (not res.truncated)


def run_once(client, model, prompt, timeout, want_logprobs=False, max_tokens=8192):
    """一次 chat completion。返回 RunResult。

    - 超时/异常 → timed_out=True
    - want_logprobs=True → 带 top-5 token logprobs（只对端侧用）
    - finish_reason == 'length' 且 content 为空 → truncated=True（调用方不得把 is_correct 记 0）
    """
    t0 = time.time()
    try:
        extra = {}
        if want_logprobs:
            extra["logprobs"] = True
            extra["top_logprobs"] = 5
        r = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens, timeout=timeout, **extra)
        choice = r.choices[0]
        u = r.usage
        pt = int(u.prompt_tokens) if u else 0
        ct = int(u.completion_tokens) if u else 0
        lp = logprobs_to_list(getattr(choice, "logprobs", None)) if want_logprobs else None
        content = choice.message.content or ""
        finish_reason = getattr(choice, "finish_reason", None)
        return RunResult(
            output=content, latency=time.time() - t0, timed_out=False,
            prompt_tokens=pt, completion_tokens=ct, logprobs=lp,
            finish_reason=finish_reason, reasoning_content=_reasoning_of(choice.message),
            truncated=(finish_reason == "length" and not content.strip()),
        )
    except Exception as e:
        return RunResult(f"__ERROR__: {type(e).__name__} {str(e)[:120]}", time.time() - t0,
                         True, 0, 0)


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


def load_subsample(path):
    """读 bench/edge_subsample.py 生成的缩减清单，返回 {dataset: [候选池下标升序]}。"""
    p = Path(path)
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for ds, meta in raw.get("datasets", {}).items():
        out[ds] = sorted(int(i) for i in meta.get("indices", []))
    return out


def process_model(dataset_id, split, records, model_name, timeout, concurrency, indices=None,
                  max_tokens=8192):
    """对一批题目跑一个模型，逐题落盘（断点续跑）。

    ``indices`` 是每题的候选池下标（缺省 0..len(records)-1）。带 ``--subsample`` 时传
    缩减清单的候选池下标，保证结果里的 ``index`` 与缩减清单/难度锚保持一致（候选池位置，
    而非过滤后的紧凑位置）。
    """
    cfg = MODELS[model_name]
    client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"], timeout=timeout + 10)
    out_path = RESULTS / dataset_id / f"{model_name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if indices is None:
        indices = list(range(len(records)))
    done = load_done(out_path)
    todo = [(indices[k], r) for k, r in enumerate(records) if indices[k] not in done]
    if not todo:
        print(f"  [{model_name}] {dataset_id}/{split}: 已全部完成 ({len(records)} 题)", flush=True)
        return
    print(f"  [{model_name}] {dataset_id}/{split}: 待跑 {len(todo)}/{len(records)} 题", flush=True)

    evaluator = EvaluatorFactory().get_evaluator(dataset_id)

    def work(item):
        i, rec = item
        prompt = rec.get("prompt") or rec.get("formatted_prompt") or rec.get("origin_query", "")
        res = run_once(client, cfg["model"], prompt, timeout,
                       want_logprobs=(model_name == "edge"), max_tokens=max_tokens)
        output, lat, timed_out, pt, ct = res.output, res.latency, res.timed_out, res.prompt_tokens, res.completion_tokens
        is_correct = None
        prediction = ground_truth = ""
        if should_evaluate(res):
            try:
                er = evaluator.evaluate(rec, output)
                v = er.get("is_correct")
                is_correct = None if v is None else (1.0 if v is True else (0.0 if v is False else float(v)))
                prediction = str(er.get("prediction", ""))
                ground_truth = str(er.get("ground_truth", ""))
            except Exception as e:
                is_correct = None
                prediction = f"__judge_error__: {e}"
        row = {
            "index": i, "dataset": dataset_id, "model": model_name,
            "prompt": prompt[:8000],
            "origin_query": str(rec.get("origin_query", ""))[:4000],
            "output": output[:8000], "is_correct": is_correct,
            "prediction": prediction[:2000], "ground_truth": ground_truth[:2000],
            "latency_seconds": round(lat, 2), "timed_out": timed_out,
            "prompt_tokens": pt, "completion_tokens": ct,
            "finish_reason": res.finish_reason, "truncated": bool(res.truncated),
        }
        if res.logprobs is not None:
            row["logprobs"] = res.logprobs
        if res.reasoning_content is not None:
            row["reasoning_content"] = trim_reasoning(res.reasoning_content)
            row["reasoning_chars"] = len(str(res.reasoning_content))
        return i, row

    if model_name == "edge":
        # 27B Metal buffer 会累积超限（499000），按生成长度分级重启清缓存；
        # 顺序执行：每个 case 确认成功再下一个；失败重试最多 5 次，5 次仍失败则跳过。
        every = restart_every(timeout)
        with out_path.open("a", encoding="utf-8") as f:
            for idx, item in enumerate(todo):
                i, rec = item
                if idx % every == 0:
                    print(f"  [edge] 重启 27B（第 {idx + 1}/{len(todo)} 题前）", flush=True)
                    restart_edge_server()
                row = None
                for attempt in range(5):
                    _, row = work(item)
                    if not row["timed_out"] and (row.get("truncated") or row["is_correct"] is not None):
                        break  # 成功：判分成功，或判为截断（不是失败，不重试）
                    if attempt < 4:
                        print(f"  [edge] {dataset_id} idx={i} 第 {attempt + 1} 次失败，重启 27B 后重试…", flush=True)
                        restart_edge_server()
                row["attempts"] = attempt + 1
                if row["timed_out"] or (row["is_correct"] is None and not row.get("truncated")):
                    row["skipped"] = True  # 5 次失败跳过
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                tag = "截断" if row.get("truncated") else ("成功" if not row.get("skipped") else "跳过（5 次失败）")
                print(f"  [edge] {dataset_id} idx={i} {tag}", flush=True)
    else:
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
    ap.add_argument("--subsample", default="", help="缩减清单 edge_subsample.json；给定则只跑清单内题目")
    ap.add_argument("--max-tokens", type=int, default=8192, help="chat completion max_tokens（默认 8192）")
    args = ap.parse_args()

    subsample = load_subsample(args.subsample) if args.subsample else {}
    sel = {d.strip() for d in args.datasets.split(",") if d.strip()}
    for dataset_id, split, n, timeout in DATASETS:
        if sel and dataset_id not in sel:
            continue
        print(f"=== {dataset_id}/{split} (n={n}, timeout={timeout}s) ===", flush=True)
        evaluator = EvaluatorFactory().get_evaluator(dataset_id)
        data = evaluator.load_data(split)
        recs = sample_records(data, n)
        indices = list(range(len(recs)))
        if dataset_id in subsample:
            keep = set(subsample[dataset_id])
            before = len(recs)
            pairs = [(i, r) for i, r in enumerate(recs) if i in keep]
            indices = [i for i, _ in pairs]
            recs = [r for _, r in pairs]
            print(f"  应用缩减清单：{before} → {len(recs)} 题", flush=True)
        if args.limit > 0:
            indices = indices[:args.limit]
            recs = recs[:args.limit]
        print(f"  载入 {len(recs)} 题", flush=True)
        for m in ("edge", "cloud"):
            if m == "edge":
                lim = EDGE_LIMIT.get(dataset_id, len(recs))
                if args.subsample:
                    lim = len(recs)  # 清单已对齐端/云，不再额外减端侧
                process_model(dataset_id, split, recs[:lim], m, timeout, args.concurrency, indices[:lim],
                              max_tokens=args.max_tokens)
            else:
                process_model(dataset_id, split, recs, m, timeout, args.concurrency, indices,
                              max_tokens=args.max_tokens)


if __name__ == "__main__":
    main()
