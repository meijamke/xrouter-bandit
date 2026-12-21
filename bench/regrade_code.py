# -*- coding: utf-8 -*-
"""用修好的 Windows 代码判分执行器，重评 humaneval / mbpp 的已存输出（不重新调用模型）。

- 读 bench/results/<ds>/<side>.jsonl 的 `output` 字段，按 index 对齐原采样记录
- 调 evaluator.evaluate(rec, output) 重算 is_correct / prediction
- 原文件备份为 <side>.jsonl.bak
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_collect as ec  # noqa: E402  (sets cwd to vendor + sys.path)

from evaluation.factory import EvaluatorFactory  # noqa: E402


def regrade(ds, n):
    evaluator = EvaluatorFactory().get_evaluator(ds)
    data = evaluator.load_data("test")
    recs = ec.sample_records(data, n)
    print(f"=== {ds}: recs={len(recs)} ===", flush=True)
    for side in ("edge", "cloud"):
        f = ec.RESULTS / ds / f"{side}.jsonl"
        lines = [ln for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rows = [json.loads(ln) for ln in lines]
        old_ok = sum(1 for r in rows if r.get("is_correct") is not None and r["is_correct"] > 0.5)
        n_eval = 0
        for r in rows:
            i = r["index"]
            if i >= len(recs):
                continue
            rec = recs[i]
            out = r.get("output") or ""
            try:
                er = evaluator.evaluate(rec, out)
                v = er.get("is_correct")
                r["is_correct"] = None if v is None else (1.0 if v is True else (0.0 if v is False else float(v)))
                r["prediction"] = str(er.get("prediction", ""))[:2000]
                r["ground_truth"] = str(er.get("ground_truth") or "")[:2000]
                n_eval += 1
            except Exception as e:  # noqa: BLE001
                r["is_correct"] = None
                r["prediction"] = f"__regrade_error__: {type(e).__name__}: {e}"[:2000]
        new_ok = sum(1 for r in rows if r.get("is_correct") is not None and r["is_correct"] > 0.5)
        bak = f.with_suffix(f.suffix + ".bak")
        if not bak.exists():
            bak.write_text("\n".join(lines) + "\n", encoding="utf-8")
        f.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        print(f"  {side}: n={len(rows)} 重评={n_eval} old_ok={old_ok} new_ok={new_ok}", flush=True)


if __name__ == "__main__":
    targets = [("humaneval", 200), ("mbpp", 200)]
    for ds, n in targets:
        regrade(ds, n)
