# WO-4 判分假阴性复核（2026-12-25）

对象：721 covered 重分类后的 **31 道「真 both-wrong」**（两边 output 非空、原 is_correct=0）。

## 结论

- 逐条查看 31 道的 GT / 端答 / 云答 / 原判。
- 找出 8 题 / 16 个 side 记录存在「明确等价」假阴性候选：
  - **ARCC answerKey 数值乱码（2 条）**：`arcc 60`、`arcc 71` 的 GT 是 `'2'`（数字，表示第 2 个选项 → B），模型答 `B` 被字面比较 `'2'=='B'` 判错。
    - 全 ARCC 200 条里还有 idx 20(`'2'`)、93(`'4'`) 两条数值 answerKey（不在 721 内）。
    - 修：`bench/vendor/evaluation/ARCC/arcc.py → _norm_answer()` 把数字 1–5 归一化为 A–E；旧记录手工改判。
  - **livemathbench 等价格式（7 条）**：`22`(sufficient but not necessary ↔ 充分不必要条件)、`31`(π/4 ↔ 45°)、`61`(路程速度表述)、`98`(log₂(3/√7)=½log₂(9/7))、`108`(n=18 ↔ 18) 两侧均等价；`50`（2 or 2√3）仅 **edge** 等价（cloud 只答 `2√3` 漏了 `2`，judge=false，不改）。
- 用 **DeepSeek-V4-Pro 独立 judge** 复核 16 个 side 记录：15 个 `equivalent=true`，1 个 false（`livemathbench 50 cloud`）。之后才改 `is_correct`（guard：原值必须为 0）。

## 改判操作

- 备份：`bench/logs/truncation_audit/pre_wo4_equiv_20261225_182921/`
- 对 15 个 side 记录：`is_correct` 0.0→1.0，保存 `is_correct_orig=0.0`、`wo4_equiv_fix='V4-Pro judge confirmed equivalent (WO-4)'`
- 详细 judge 输出：`bench/logs/truncation_audit/wo4_judge.jsonl`

## 改判后 outcome 矩阵（721 covered，含 WO-2 cloud 重跑/重分类）

| | both_ok | rescue | harm | both_wrong | invalid(truncated) |
|---|---:|---:|---:|---:|---:|
| 改判前 | 429 | 8 | 12 | 31 | 241 |
| **WO-4 后** | **436** | **8** | **13** | **23** | **241** |

（`lm50` 由 both_wrong→harm，其余 7 道 both_wrong→both_ok。）

## 限制

- 只改「明确等价」项；其余 23 道 both-wrong 原判保留（含疑似 ARC label 噪声如 arcc48，不当数据改）。
- V4-Pro 复核是单模型 judge，不是人工。
- 尚未做 WO-3 的最终矩阵重算（要等 12-26 00:00 的 edge 241 重跑 → 之后才有新 valid 集）。
