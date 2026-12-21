# -*- coding: utf-8 -*-
"""给真实用户 query 打难度分：锚模型答对比例 → 易/中/难，输出真实难度分布。

真实 query 无标准答案，用「锚模型作答 + 强 judge 判对错」得到 0/1，多模型/多次采样求
答对比例 rate（等价 IRT 答错比例 = 1 − rate），再套 bench/difficulty.py 的阈值分三档。

求 rate 的方式：对每条 query 共作答/判分 `--samples` 次（temperature>0），在「已配置的模型端点」间
轮转作答（.env 配了 edge+cloud 就端/云交替，只配 cloud 则单锚重复采样），judge 逐次判对错 →
rate = 判对次数 / samples（与 19 数据集的「锚答对比例」同尺度）。

judge 用云侧 DeepSeek-V4-Pro（GRADER_*），baseurl/api key 读 bench/.env 或环境变量。

用法：
  python bench/score_real_queries.py --input real_queries.jsonl --out difficulty.jsonl \
      --samples 3 --summary real_dist.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from difficulty import TIERS, correctness_to_tier, fmt_distribution, tier_distribution  # noqa: E402

BENCH = Path(__file__).resolve().parent

JUDGE_PROMPT = (
    "你是判分器。给定一道用户问题和一份模型回答，判断回答是否「正确、可用地」解答了该问题"
    "（日常问答/写作/代码等开放式问题按内容质量判断是否满足请求，不苛求格式）。"
    "只输出一个 JSON 对象，格式 {{\"is_correct\": true}} 或 {{\"is_correct\": false}}，不要输出其它文字。\n\n"
    "[用户问题]\n{question}\n\n[模型回答]\n{answer}\n"
)


def _load_env(name: str) -> str:
    v = os.environ.get(name, "").strip()
    if v:
        return v
    env_file = BENCH / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith(name + "="):
                return line.split("=", 1)[1].strip()
    return ""


def _clients():
    """返回 {model: (OpenAI client, model_name)}。edge/cloud 配置同 eval_collect.py。"""
    from openai import OpenAI
    cfg = {
        "edge": dict(base_url=_load_env("EDGE_BASE_URL"),
                     model="/Users/jiuwen/Models/Qwen3.8-27B-4bit", api_key="EMPTY"),
        "cloud": dict(base_url=_load_env("CLOUD_BASE_URL"),
                      model="DeepSeek-V4.1-Flash-1214", api_key=_load_env("DEEPSEEK_FLASH_API_KEY")),
    }
    out = {}
    for name, c in cfg.items():
        if name == "edge" and os.environ.get("SCORE_USE_EDGE", "0") != "1":
            continue  # 默认只用云侧单锚（避免与 edge 评测抢设备）；需要端侧锚时设 SCORE_USE_EDGE=1
        if not c["base_url"]:
            continue
        out[name] = (OpenAI(base_url=c["base_url"], api_key=c["api_key"], timeout=300), c["model"])
    return out


def _ask(client, model, prompt, temperature):
    r = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}],
        max_tokens=2048, temperature=temperature)
    return r.choices[0].message.content or ""


def _judge(client, model, question, answer):
    try:
        out = _ask(client, model, JUDGE_PROMPT.format(question=question, answer=answer), 0.0)
        # 容错：允许模型在 JSON 前后夹带少量文字
        start, end = out.find("{"), out.rfind("}")
        obj = json.loads(out[start:end + 1] if 0 <= start <= end else "{}")
        return 1.0 if obj.get("is_correct") is True else 0.0
    except Exception:
        return 0.0  # judge 判分失败按错处理（保守）


def score_one(clients, judge, question, samples):
    """返回该 query 的答对比例 rate。"""
    total = 0.0
    n = 0
    for i in range(samples):
        # 交替用端/云作答，答对比例 = 两模型（多采样）综合；单模型时 samples 控制采样次数
        name = list(clients)[i % len(clients)]
        client, model = clients[name]
        answer = _ask(client, model, question, 0.7)
        total += _judge(judge[0], judge[1], question, answer)
        n += 1
    return total / n if n else 0.0


def load_queries(path: Path):
    out = []
    for i, ln in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        ln = ln.strip()
        if not ln:
            continue
        d = json.loads(ln)
        q = d.get("prompt") or d.get("question") or d.get("conversation") or ""
        if not q:
            continue
        out.append((d.get("id", i), q))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="真实 query JSONL（每行 {id,prompt}）")
    ap.add_argument("--out", default="difficulty.jsonl", help="逐题难度输出（JSONL）")
    ap.add_argument("--summary", default="", help="真实难度分布输出（JSON 文件）")
    ap.add_argument("--samples", type=int, default=3, help="总作答/判分次数（>=1）")
    ap.add_argument("--concurrency", type=int, default=3)
    args = ap.parse_args()

    clients = _clients()
    if not clients:
        sys.exit("未配置任何模型端点：请在 bench/.env 设 CLOUD_BASE_URL/DEEPSEEK_FLASH_API_KEY（或 EDGE_*）")
    judge = clients.get("cloud") or next(iter(clients.values()))
    questions = load_queries(Path(args.input))
    print(f"载入 {len(questions)} 条真实 query，judge={judge[1]}，每 query {args.samples} 次作答")

    rows = [None] * len(questions)

    def work(item):
        i, qid_, q = item
        try:
            rate = score_one(clients, judge, q, args.samples)
            return i, {"id": qid_, "rate": rate}
        except Exception as e:  # 单条 query 失败（如内容审核 400）不应拖垮整批
            return i, {"id": qid_, "rate": None, "error": f"{type(e).__name__}: {str(e)[:200]}"}

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(work, (i, questions[i][0], questions[i][1])) for i in range(len(questions))]
        for fut in as_completed(futs):
            i, rec = fut.result()
            rec["prompt"] = questions[i][1][:4000]
            if rec.get("rate") is None:
                rec["tier"] = None
                rows[i] = rec
                print(f"  [{i + 1}/{len(questions)}] SKIP ({rec.get('error')})", flush=True)
                continue
            rec["tier"] = correctness_to_tier(rec["rate"])
            rows[i] = rec
            print(f"  [{i + 1}/{len(questions)}] rate={rec['rate']:.2f} tier={rec['tier']}", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ok_rows = [r for r in rows if r.get("tier") is not None]
    dist = tier_distribution(r["tier"] for r in ok_rows)
    print(f"\n真实 query 难度分布（n={len(ok_rows)} 成功，{len(rows) - len(ok_rows)} 条失败跳过）: {fmt_distribution(dist)}")
    if args.summary:
        Path(args.summary).write_text(json.dumps(dist, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"分布已写入 {args.summary}")
    print(f"逐题结果已写入 {args.out}")


if __name__ == "__main__":
    main()