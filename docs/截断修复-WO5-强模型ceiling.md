# WO-5 强模型 ceiling 初步测试（2026-12-25）

范围：WO-4 判分修正之后的 **23 道「真 both-wrong」**（边缘与云都答错、两侧非空、有效）。
数据来源：`bench/logs/truncation_audit/bothwrong_after_wo4.json`。

## 协议
- 模型：**DeepSeek-V4-Pro、Qwen4-Max、GLM-5.4**（cloud 端点）
- `bench/ceiling_strong_models.py`：`eval_collect.run_once(..., max_tokens=16384, want_logprobs=False)`；
  判分走现有 `evaluator.evaluate(rec, output)`（与 WO-4 修正后口径一致）。
- 输出：`bench/logs/ceiling_wo5/<model>.jsonl`（is_correct / finish_reason / truncated / tokens / latency / has_reasoning）
- 并发 4；全部 23×3 = 69 次调用完成，**0 truncated**（16384 对这三个模型在 23 题上够用）。

## 逐数据集结果（23 道：finqa 10, bbh 3, hle 2, humaneval 2, mmlu 2, arcc 1, gpqa 1, livemathbench 1, medqa 1）

| 模型 | 正确/23 | 正确率 | 正确分布 |
|---|---:|---:|---|
| **Qwen4-Max** | **6** | **26.1%** | finqa 2, bbh 2, humaneval 1, hle 1 |
| GLM-5.4 | 4 | 17.4% | finqa 2, bbh 1, humaneval 1 |
| DeepSeek-V4-Pro | 1 | 4.3% | hle 1 |

- 强烈对比：**同一批 23 道，边缘/云都错。最强（本轮）的 Qwen4-Max 也只救回 6 道**。
- 若在 baseline（after WO-4, 480 有效）上把 Qwen4-Max 当作「third tier」对 23 道重答：
  正确率从 93.54%→ **94.79%**（+1.25pp，=6/480），算上额外强模型成本后才谈得上值不值。

## 值得记的两个「疑似 gold 噪声」
- **arcc 48**：三模型都答 `B = texture`；gold 是 `D = origin`。地质学上 gabbro/basalt 的鉴定特征是 texture → gold 可能错（不改数据，保留原判）。
- **finqa 28**：三模型都答 `-30.4%`；gold `30.4%`（符号约定/口径）→ 疑似判分假阴性（WO-4 保守未改）。
- 这两题提示：remaining 23 里还有 label noise，不全是「模型无能」。

## 结论
- **WO-5 初步结论**：强模型天花板有限：在这批「两边都错」里，最好的强模型只救 26%，并不能「解决」both-wrong 问题；
  继续加长 max_tokens（16384）对这三个模型的这 23 题够用（0 截断），**「reasoning_content 取答案」的回收路径目前不需要依赖**。
- 若要把强模型作为第三层：对 23 道应选 Qwen4-Max（6/23），但整体提升 +1.25pp，需要把成本算进去。
