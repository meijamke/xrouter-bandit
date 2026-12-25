# -*- coding: utf-8 -*-
"""WO-3: merge rerun_edge.jsonl into edge.jsonl and recompute repaired outcome matrix.

用法（周末 edge 重跑完跑）：
    python bench/apply_edge_rerun_and_outcome.py
"""
import argparse, json, shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

BENCH = Path(r'D:\dsh_superagent\xrouter-bandit\bench')
ROOT = BENCH / 'results'
AUDIT = BENCH / 'logs' / 'truncation_audit'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rerun', default=str(AUDIT / 'rerun_edge.jsonl'))
    ap.add_argument('--out', default=str(AUDIT / 'outcome_matrix_after_repair.json'))
    ap.add_argument('--no-apply', action='store_true')
    args = ap.parse_args()

    rr = {}
    p = Path(args.rerun)
    if p.exists():
        for l in p.read_text(encoding='utf-8').splitlines():
            if l.strip():
                r = json.loads(l)
                if r.get('ok'):
                    rr.setdefault(r['dataset'], {})[r['index']] = r
    print('rerun ok', sum(len(v) for v in rr.values()))

    if not args.no_apply and rr:
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        bak = AUDIT / ('pre_edge_merge_' + ts)
        bak.mkdir(parents=True, exist_ok=True)
        n = 0
        for ds, items in rr.items():
            fp = ROOT / ds / 'edge.jsonl'
            bfp = bak / ds / 'edge.jsonl'
            bfp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fp, bfp)
            out = []
            for l in fp.read_text(encoding='utf-8').splitlines():
                if not l.strip():
                    continue
                r = json.loads(l)
                x = items.get(r['index'])
                if x is not None and x.get('ok'):
                    r['output'] = x.get('output', '')
                    r['is_correct'] = x.get('is_correct')
                    r['prediction'] = x.get('prediction', '')
                    r['ground_truth'] = x.get('ground_truth', '')
                    r['finish_reason'] = x.get('finish_reason')
                    r['truncated'] = bool(x.get('truncated'))
                    r['completion_tokens'] = x.get('completion_tokens')
                    r['prompt_tokens'] = x.get('prompt_tokens')
                    r['latency_seconds'] = x.get('latency_seconds', r.get('latency_seconds'))
                    r['attempts'] = x.get('attempts', r.get('attempts'))
                    r['rerun_edge_from_truncated'] = True
                    n += 1
                out.append(json.dumps(r, ensure_ascii=False))
            fp.write_text('\n'.join(out) + '\n', encoding='utf-8')
        print('updated edge rows', n, 'backup', bak)

    man = json.loads((ROOT / 'edge_subsample.json').read_text(encoding='utf-8'))['datasets']
    cnt = Counter()
    for ds, m in man.items():
        idx = set(m['indices'])
        e, c = {}, {}
        for side, st in (('edge', e), ('cloud', c)):
            for l in (ROOT / ds / f'{side}.jsonl').read_text(encoding='utf-8').splitlines():
                if l.strip():
                    r = json.loads(l)
                    if r['index'] in idx:
                        st[r['index']] = r
        for i in idx & set(e) & set(c):
            eq = e[i].get('is_correct')
            cq = c[i].get('is_correct')
            if eq is None or cq is None:
                k = 'invalid'
            elif eq > 0 and cq > 0:
                k = 'both_ok'
            elif cq > 0:
                k = 'rescue'
            elif eq > 0:
                k = 'harm'
            else:
                k = 'both_wrong'
            cnt[k] += 1
    v = sum(cnt.values()) - cnt['invalid']
    res = dict(cnt); res['valid'] = v
    res['edge_acc'] = round((cnt['both_ok'] + cnt['harm']) / v * 100, 2) if v else None
    res['cloud_acc'] = round((cnt['both_ok'] + cnt['rescue']) / v * 100, 2) if v else None
    res['oracle_acc'] = round((cnt['both_ok'] + cnt['rescue'] + cnt['harm']) / v * 100, 2) if v else None
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print(res)


if __name__ == '__main__':
    main()
