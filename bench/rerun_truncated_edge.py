# -*- coding: utf-8 -*-
"""WO-2（step C）：重跑 edge 的 241 条截断空输出（周末真机，27B）。

前置（手动或排程）：探测 jiuwen 空闲 → 清理 → 拉起 27B → /v1/models + chat 验证。
本脚本假定环境已就绪，逐 dataset 用 eval_collect.restart_edge_server() 做分级重启。
"""
import argparse, json, sys, time
from pathlib import Path

BENCH = Path(r'D:\dsh_superagent\xrouter-bandit\bench')
sys.path.insert(0, str(BENCH))
import eval_collect as ec
from evaluation.factory import EvaluatorFactory
from openai import OpenAI

ROOT = BENCH / 'results'
AUDIT = BENCH / 'logs' / 'truncation_audit'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-tokens', type=int, default=16384)
    ap.add_argument('--timeout-multiplier', type=float, default=1.0,
                    help='把 DATASETS 的 timeout 乘以该系数（max_tokens 从 8192→16384 时用 2）')
    ap.add_argument('--datasets', default='', help='逗号分隔，只跑这些 datasets（缺省全部）')
    ap.add_argument('--max-attempts', type=int, default=5, help='单题最多尝试次数')
    ap.add_argument('--adaptive-max-tokens', action='store_true',
                    help='按该行旧 completion_tokens*2 设置 max_tokens（4096→8192，8192→16384）')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default=str(AUDIT / 'rerun_edge.jsonl'))
    args = ap.parse_args()

    man = json.loads((ROOT / 'edge_subsample.json').read_text(encoding='utf-8'))['datasets']
    meta = {d[0]: d for d in ec.DATASETS}
    todo = {}
    old_ct = {}
    for ds, m in man.items():
        idx = set(m['indices'])
        rows = {}
        for l in (ROOT / ds / 'edge.jsonl').read_text(encoding='utf-8').splitlines():
            if l.strip():
                r = json.loads(l)
                rows[r['index']] = r
        sel = sorted(i for i in idx & set(rows) if rows[i].get('truncated') and rows[i].get('is_correct') is None)
        if sel:
            todo[ds] = sel
            for i in sel:
                old_ct[(ds, i)] = int(rows[i].get('completion_tokens') or 8192)
    if args.datasets:
        keep = [d.strip() for d in args.datasets.split(',') if d.strip()]
        todo = {d: todo[d] for d in keep if d in todo}

    outp = Path(args.out)
    done = set()
    if outp.exists():
        for l in outp.read_text(encoding='utf-8').splitlines():
            if l.strip():
                r = json.loads(l)
                done.add((r['dataset'], r['index']))
    print('todo', {k: len(v) for k, v in todo.items()}, 'total', sum(map(len, todo.values())), 'done', len(done), flush=True)

    client = OpenAI(base_url=ec.MODELS['edge']['base_url'], api_key='EMPTY', timeout=2400)

    for ds, idxs in todo.items():
        idxs = [i for i in idxs if (ds, i) not in done]
        if not idxs:
            continue
        if args.limit:
            idxs = idxs[:args.limit]
        _, split, n, timeout = meta[ds]
        timeout = max(1, int(timeout * args.timeout_multiplier))
        ev = EvaluatorFactory().get_evaluator(ds)
        recs = ec.sample_records(ev.load_data(split), n)
        every = ec.restart_every(timeout)
        for k, i in enumerate(idxs):
            if k % every == 0:
                print(f'[edge] 重启 27B（{ds} 第 {k+1}/{len(idxs)} 题前）', flush=True)
                ec.restart_edge_server()
            rec = recs[i]
            prompt = rec.get('prompt') or rec.get('formatted_prompt') or rec.get('origin_query', '')
            mt = old_ct.get((ds, i), 8192) * 2 if args.adaptive_max_tokens else args.max_tokens
            row = None
            for attempt in range(args.max_attempts):
                res = ec.run_once(client, ec.MODELS['edge']['model'], prompt, timeout,
                                  want_logprobs=False, max_tokens=mt)
                if res.timed_out:
                    if attempt < args.max_attempts - 1:
                        ec.restart_edge_server()
                        continue
                    row = {'dataset': ds, 'index': i, 'ok': False, 'error': 'timed_out',
                           'attempts': attempt + 1}
                    break
                is_correct = None
                pred = gt = ''
                if ec.should_evaluate(res):
                    er = ev.evaluate(rec, res.output)
                    v = er.get('is_correct')
                    is_correct = None if v is None else (1.0 if v is True else (0.0 if v is False else float(v)))
                    pred = str(er.get('prediction', ''))
                    gt = str(er.get('ground_truth', ''))
                row = {'dataset': ds, 'index': i, 'ok': True, 'output': res.output[:8000],
                       'is_correct': is_correct, 'prediction': pred[:2000], 'ground_truth': gt[:2000],
                       'finish_reason': res.finish_reason, 'truncated': bool(res.truncated),
                       'completion_tokens': res.completion_tokens, 'prompt_tokens': res.prompt_tokens,
                       'latency_seconds': round(res.latency, 2),
                       'reasoning_chars': len(str(res.reasoning_content)) if res.reasoning_content is not None else None,
                       'attempts': attempt + 1}
                if not (is_correct is None and not res.truncated) or attempt == args.max_attempts - 1:
                    break
                ec.restart_edge_server()
            with outp.open('a', encoding='utf-8') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
            print(ds, i, 'ok', row.get('ok'), 'correct', row.get('is_correct'), 'trunc', row.get('truncated'), flush=True)


if __name__ == '__main__':
    main()
