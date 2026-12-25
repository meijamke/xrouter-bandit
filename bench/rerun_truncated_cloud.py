# -*- coding: utf-8 -*-
"""WO-2（step B）：重跑 cloud 的截断空输出（wo2 重分类后 is_correct is None & truncated）。

用 eval_collect.run_once（WO-1）: max_tokens 更大（默认 16384）→ 再 evaluator.evaluate。
写回 cloud.jsonl 对应行（备份已在 logs/truncation_audit/pre_reclass_*）。
"""
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BENCH = Path(r'D:\dsh_superagent\xrouter-bandit\bench')
sys.path.insert(0, str(BENCH))
import eval_collect as ec
from evaluation.factory import EvaluatorFactory
from openai import OpenAI

ROOT = BENCH / 'results'
LOGS = BENCH / 'logs'
AUDIT = LOGS / 'truncation_audit'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-tokens', type=int, default=16384)
    ap.add_argument('--limit', type=int, default=0, help='only N (pilot)')
    ap.add_argument('--concurrency', type=int, default=4)
    ap.add_argument('--out', default=str(AUDIT / 'rerun_cloud.jsonl'))
    args = ap.parse_args()

    man = json.loads((ROOT / 'edge_subsample.json').read_text(encoding='utf-8'))['datasets']
    meta = {d[0]: d for d in ec.DATASETS}

    todo = {}  # ds -> [(index, row)]
    for ds, m in man.items():
        idx = set(m['indices'])
        f = ROOT / ds / 'cloud.jsonl'
        rows = {}
        for l in f.read_text(encoding='utf-8').splitlines():
            if l.strip():
                r = json.loads(l)
                rows[r['index']] = r
        sel = [(i, rows[i]) for i in sorted(idx & set(rows))
               if rows[i].get('truncated') and rows[i].get('is_correct') is None]
        if sel:
            todo[ds] = sel
    print({k: len(v) for k, v in todo.items()}, 'total', sum(len(v) for v in todo.values()), flush=True)
    if args.limit:
        limited = {}
        left = args.limit
        for ds in list(todo):
            take = todo[ds][:left]
            if take:
                limited[ds] = take
            left -= len(take)
            if left <= 0:
                break
        todo = limited

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if outp.exists():
        for l in outp.read_text(encoding='utf-8').splitlines():
            if l.strip():
                r = json.loads(l)
                if r.get('ok'):
                    done.add((r['dataset'], r['index']))
    print('already done', len(done), flush=True)

    client = OpenAI(base_url=ec.MODELS['cloud']['base_url'], api_key=ec.MODELS['cloud']['api_key'], timeout=2400)

    for ds, items in todo.items():
        _, split, n, timeout = meta[ds]
        ev = EvaluatorFactory().get_evaluator(ds)
        recs = ec.sample_records(ev.load_data(split), n)
        items = [(i, row) for i, row in items if (ds, i) not in done]

        def work(i, row):
            rec = recs[i]
            prompt = rec.get('prompt') or rec.get('formatted_prompt') or rec.get('origin_query', '')
            t0 = time.time()
            try:
                res = ec.run_once(client, ec.MODELS['cloud']['model'], prompt, timeout,
                                  want_logprobs=False, max_tokens=args.max_tokens)
                if res.timed_out:
                    return {'dataset': ds, 'index': i, 'ok': False, 'error': 'timed_out', 'lat': round(time.time()-t0,1)}
                is_correct = None
                prediction = ground_truth = ''
                if ec.should_evaluate(res):
                    er = ev.evaluate(rec, res.output)
                    v = er.get('is_correct')
                    is_correct = None if v is None else (1.0 if v is True else (0.0 if v is False else float(v)))
                    prediction = str(er.get('prediction', ''))
                    ground_truth = str(er.get('ground_truth', ''))
                return {'dataset': ds, 'index': i, 'ok': True,
                        'output': res.output[:8000], 'is_correct': is_correct,
                        'prediction': prediction[:2000], 'ground_truth': ground_truth[:2000],
                        'finish_reason': res.finish_reason, 'truncated': bool(res.truncated),
                        'reasoning_chars': len(str(res.reasoning_content)) if res.reasoning_content is not None else None,
                        'completion_tokens': res.completion_tokens, 'prompt_tokens': res.prompt_tokens,
                        'latency_seconds': round(res.latency, 2),
                        'replaced_orig_completion_tokens': row.get('completion_tokens')}
            except Exception as e:
                return {'dataset': ds, 'index': i, 'ok': False, 'error': f'{type(e).__name__}: {str(e)[:200]}'}

        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [ex.submit(work, i, row) for i, row in items]
            for fut in as_completed(futs):
                r = fut.result()
                with outp.open('a', encoding='utf-8') as f:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
                print('rerun', r['dataset'], r['index'], 'ok' if r.get('ok') else ('ERR ' + r.get('error','')[:80]),
                      'correct', r.get('is_correct'), 'trunc', r.get('truncated'), flush=True)


if __name__ == '__main__':
    main()
