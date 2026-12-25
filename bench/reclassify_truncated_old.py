# -*- coding: utf-8 -*-
"""WO-2（step A）：旧行截断启发式重分类。

规则：对 721 covered 行，若 output 为空且 completion_tokens ∈ {4096, 8192}
→ truncated=True, is_correct=None（不当作答错）。
先备份原文件到 bench/logs/truncation_audit/。
"""
import json, shutil
from pathlib import Path
from datetime import datetime

ROOT = Path(r'D:\dsh_superagent\xrouter-bandit\bench\results')
LOGS = Path(r'D:\dsh_superagent\xrouter-bandit\bench\logs')
man = json.loads((ROOT / 'edge_subsample.json').read_text(encoding='utf-8'))['datasets']

# covered = manifest indices present in both edge and cloud
cov = {}
for ds, m in man.items():
    idx = set(m['indices'])
    e = {json.loads(l)['index']: json.loads(l) for l in (ROOT / ds / 'edge.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()}
    c = {json.loads(l)['index']: json.loads(l) for l in (ROOT / ds / 'cloud.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()}
    cov[ds] = sorted(idx & set(e) & set(c))
print('covered', sum(len(v) for v in cov.values()))

ts = datetime.now().strftime('%Y%m%d_%H%M%S')
backup = LOGS / 'truncation_audit' / ('pre_reclass_' + ts)
backup.mkdir(parents=True, exist_ok=True)

stats = {'edge': {'got':0,'marked':0}, 'cloud': {'got':0,'marked':0}}
affected = []
for ds, idxs in cov.items():
    idxs = set(idxs)
    for side in ('edge', 'cloud'):
        fp = ROOT / ds / f'{side}.jsonl'
        bfp = backup / ds / f'{side}.jsonl'
        bfp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fp, bfp)
        lines = fp.read_text(encoding='utf-8').splitlines()
        out_lines = []
        for l in lines:
            if not l.strip():
                continue
            r = json.loads(l)
            if r['index'] in idxs:
                stats[side]['got'] += 1
                if (not (r.get('output') or '').strip()) and r.get('completion_tokens') in (4096, 8192):
                    r['truncated'] = True
                    r['is_correct'] = None
                    stats[side]['marked'] += 1
                    affected.append({'dataset': ds, 'index': r['index'], 'side': side,
                                     'completion_tokens': r.get('completion_tokens')})
            out_lines.append(json.dumps(r, ensure_ascii=False))
        fp.write_text('\n'.join(out_lines) + '\n', encoding='utf-8')

(LOGS / 'truncation_reclassify_report.json').write_text(
    json.dumps({'ts': ts, 'backup': str(backup), 'stats': stats, 'affected': affected}, ensure_ascii=False, indent=1), encoding='utf-8')
print('backup', backup)
print('stats', stats)
print('affected', len(affected))
