# WO-2 截断修复报告（2026-12-25）

对应 `docs/修复截断与判分伪影落地工单拆解.md` 的 WO-2（241 edge / 92 cloud 空输出重分类 + 重跑）。

## 1. 启发式重分类（已完成）
- 规则（旧行无 finish_reason）：`output 为空` 且 `completion_tokens ∈ {4096, 8192}`
  → `truncated = true`、`is_correct = null`。
- 结果：**edge 241 条 / cloud 92 条** 被标记（共 333 条按行记录）。
- 备份：`bench/logs/truncation_audit/pre_reclass_20261225_170057/`
- 重分类后有效 outcome（721 covered）：**both_ok 429 / rescue 8 / harm 12 / both_wrong 31**；invalid(truncated) 241。
  → 端 91.88% / 云 91.04% / Oracle 93.54%（仅有效判定为分母，测试口径，不是最终结论）。

## 2. cloud 92 条重跑（已完成）
- 脚本 `bench/rerun_truncated_cloud.py`，用 WO-1 `eval_collect.run_once`：`max_tokens=16384`，
  判分通过 `evaluator.evaluate(rec, output)`，结果写 `bench/logs/truncation_audit/rerun_cloud.jsonl`。
- **92/92 全部 ok**：**40 条变对**、26 条仍错、**26 条仍截断**（truncated）。
- 回填 `bench/results/*/cloud.jsonl`（92 行）；备份 `truncation_audit/pre_cloud_merge_20261225_182130/`。
- 注：这 92 条的 edge 侧仍 `is_correct=null`（同一条 edge 也截断）；等 edge 重跑后才会有新的四类 outcome 矩阵。
- 局限：重跑结果只写了 `reasoning_chars`，未把 reasoning 文本落盘（脚本没存）——只影响后续要从 reasoning 取答案的分析。

## 3. edge 241 条重跑（待周末）
- 脚本 `bench/rerun_truncated_edge.py` 已就绪（`max_tokens=16384`，沿用 `restart_every` / `restart_edge_server`）。
- 等 12-26（周六）00:00 起的真机排程（先探测空闲 → 清理 → 部署 27B → chat 验证 → 运行）。
- 之后做 WO-3（outcome 重算）与 WO-4/5。


## 补记：云侧多轮加大 max_tokens（2026-12-26）

- 16384 首次重跑后仍有 26 条 truncated（hle 19, aime 3, gpqa 2, finqa 1, mbpp 1）。
- **32768**（26 条）：11 对 / 9 错 / 6 仍截断（全为 hle 34,59,81,83,95,97）。
- **65536**（6 条）：3 对 / 2 错 / **1 仍截断（hle 97）**。
- **131072**（hle 97，1 条）：HLE timeout（1500s，等 3243s 超时返回），无结果 → 保持 	runcated:true / is_correct:null。
- 累计：原 92 条云截断中，**91 条已得有效判定（54 对 / 37 错），1 条 unknown**；云侧 is_correct=None 从 92 → 26 → 6 → 1。
- 备份：pre_cloud_round2_merge_20261226_122101、pre_cloud_round3_merge_20261226_123800；日志：
erun_cloud_round2.jsonl / 
ound3 / 
ound4。
- 结论：**加大 max_tokens 确实能回收大部分**（92→91），hle 97 是唯一残留，先记为 unknown（不进分母）。
