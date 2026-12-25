# -*- coding: utf-8 -*-
"""WO-5: 强模型 ceiling 重测（在 WO-4 修正后的 23 道真 both-wrong 上）。

模型：DeepSeek-V4-Pro / Qwen4-Max / GLM-5.4（--models 可改）
输入：bench/logs/truncation_audit/bothwrong_after_wo4.json（23 题，来自 WO-4 后结果）
输出：bench/logs/ceiling_wo5/<model>.jsonl（逐题：is_correct / finish_reason / truncated / tokens / latency）
"""
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BENCH = Path(r'D:\dsh_superagent\xrouter-bandit\bench')
sys.path.insert(0, str(BENCH))
import eval_collect as ec
from evaluation.factory import EvaluatorFactory
from openai import OpenAI

AUDIT = BENCH / 'logs' / 'truncation_audit'
OUTDIR = BENCH / 'logs' / 'ceiling_wo5'
BW = AUDIT / 'bothwrong_after_wo4.json'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='DeepSeek-V4-Pro,Qwen4-Max,GLM-5.4')
    ap.add_argument('--max-tokens', type=int, default=16384)
    ap.add_argument('--concurrency', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    bw = [tuple(x) for x in json.loads(BW.read_text(encoding='utf-8'))]
    if args.limit:
        bw = bw[:args.limit]
    print('bothwrong n', len(bw), flush=True)

    meta = {d[0]: d for d in ec.DATASETS}
    # dataset -> recs (once)
    ds_recs = {}
    for ds in sorted(set(d for d, _ in bw)):
        _, split, n, timeout = meta[ds]
        ev = EvaluatorFactory().get_evaluator(ds)
        ds_recs[ds] = (ev, ec.sample_records(ev.load_data(split), n))

    for model in [m.strip() for m in args.models.split(',') if m.strip()]:
        outp = OUTDIR / (model.replace('/', '_') + '.jsonl')
        done = set()
        if outp.exists():
            for l in outp.read_text(encoding='utf-8').splitlines():
                if l.strip():
                    r = json.loads(l)
                    done.add((r['dataset'], r['index']))
        todo = [(ds, i) for ds, i in bw if (ds, i) not in done]
        print(model, 'todo', len(todo), flush=True)
        client = OpenAI(base_url=ec.MODELS['cloud']['base_url'], api_key=ec.MODELS['cloud']['api_key'], timeout=2400)

        def work(ds, i):
            _, _, n, timeout = meta[ds]
            ev, recs = ds_recs[ds]
            rec = recs[i]
            prompt = rec.get('prompt') or rec.get('formatted_prompt') or rec.get('origin_query', '')
            try:
                res = ec.run_once(client, model, prompt, timeout, want_logprobs=False, max_tokens=args.max_tokens)
                is_correct = None
                if ec.should_evaluate(res):
                    er = ev.evaluate(rec, res.output)
                    v = er.get('is_correct')
                    is_correct = None if v is None else (1.0 if v is True else (0.0 if v is False else float(v)))
                return {'dataset': ds, 'index': i, 'model': model, 'is_correct': is_correct,
                        'finish_reason': res.finish_reason, 'truncated': bool(res.truncated),
                        'completion_tokens': res.completion_tokens, 'prompt_tokens': res.prompt_tokens,
                        'latency_seconds': round(res.latency, 2), 'output': res.output[:8000],
                        'has_reasoning': res.reasoning_content is not None,
                        'reasoning_chars': len(str(res.reasoning_content)) if res.reasoning_content else None}
            except Exception as e:
                return {'dataset': ds, 'index': i, 'model': model, 'error': f'{type(e).__name__}: {str(e)[:200]}'}

        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [ex.submit(work, ds, i) for ds, i in todo]
            for fut in as_completed(futs):
                r = fut.result()
                with outp.open('a', encoding='utf-8') as f:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
                print(model, r['dataset'], r['index'], r.get('is_correct'), r.get('finish_reason'), r.get('truncated'), flush=True)


if __name__ == '__main__':
    main()
