# -*- coding: utf-8 -*-
"""清理 edge.jsonl 里的 timed_out 记录，使断点续跑能重跑这些题。"""
import glob
import json
import os
from pathlib import Path

root = Path(__file__).resolve().parent / "results"
total_removed = 0
for f in glob.glob(str(root / "*" / "edge.jsonl")):
    kept = []
    removed = 0
    for ln in open(f, encoding="utf-8"):
        ln = ln.strip()
        if not ln:
            continue
        d = json.loads(ln)
        if d.get("timed_out"):
            removed += 1
        else:
            kept.append(ln)
    if not removed:
        continue
    # 原子替换：先写临时文件再 os.replace，避免中途崩溃截断原文件
    tmp = f + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("\n".join(kept) + ("\n" if kept else ""))
    os.replace(tmp, f)
    total_removed += removed
    print(f"{os.path.basename(os.path.dirname(f))}: 移除 {removed} 条超时记录")
print("总共移除:", total_removed)
