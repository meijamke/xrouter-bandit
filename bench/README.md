# bench/：edge 评测缩减与加权指标

`eval_collect.py` 负责 edge（端侧 27B）/ cloud（云侧 DeepSeek-V4.1-Flash）双跑 19 个数据集。
本目录新增两个脚本，落地「每数据集 60-70 题 + 题目级难度分层加权」的缩减方案：

- `edge_subsample.py`：按难度**分层随机抽样**，产出可复现清单 `results/edge_subsample.json`。
- `weighted_metric.py`：按难度档**加权**计算最终指标（而非靠题量堆覆盖）。

## 1. 建议抽样数（60-70，aime 60 不动）

抽样数按现有 `eval_collect.restart_every(timeout)` 的难度直觉分配，见
`edge_subsample.py` 顶部 `TARGETS`：

| 档位 | 数据集 | 建议题数 |
| --- | --- | --- |
| 快集（短答案、区分度大） | arcc / simpleqa / winogrande / meld / emorynlp | 60 |
| 默认 | mbpp / humaneval / bbh / livemathbench / arenahard / finqa / mmlu | 64 |
| 长 CoT 难题集 | math500 / mathbench / mmlupro / hle / gpqa / medqa | 70 |
| aime | —— | 60（固定不动） |

`60-70` 题足以把「80% 良」与「50% 差」区分开（比例为 0.8 vs 0.5、95% 置信度的
双样本比例检验所需样本量约 20-30/组）。每个数据集最终抽出的实际题数不超过它的候选池大小。

## 2. 难度锚与分层抽样

**难度锚** = 云侧已有答案 `results/<dataset>/cloud.jsonl` 的 `is_correct`（0/1）：

- `is_correct == 1` → 易（easy）；`is_correct == 0` → 难（hard）。
- `is_correct == None`（超时/判分失败）→ 保守当难。
- 传 `--anchors cloud,edge` 时按「多模型答错比例」分出「中」档：全对=易 / 全错=难 / 有对有错=中。
  默认只用 cloud 对错（易/难两档），符合「先用 cloud 对错即可」的粗档；后续想细分「中」档，
  加锚文件即可，脚本无需改动。

**抽样 = 分层随机，不取前 N**：目标题数按各档占比分配到各难度档（每档至少 1 题，最大余数法），
档内用固定种子（缺省 42）无放回随机抽取。这样不会像「直接取前 N」那样把难度排序带偏。

清单里的 `index` 是**候选池内位置（0..n-1）**，即 `eval_collect.sample_records(data, n)`
固定种子 42 抽出的候选池下标，与 `cloud.jsonl`/`edge.jsonl` 里记录的 `index` 一致。

```powershell
# 在已有 cloud.jsonl 的机器上执行一次，产出可复现清单
python bench/edge_subsample.py                 # 扫 bench/results/*/cloud.jsonl
python bench/edge_subsample.py --anchors cloud,edge --seed 42
python bench/edge_subsample.py --self-test      # 合成数据端到端自检（无需真实结果）
```

## 3. 跑缩减后的评测

```powershell
python bench/eval_collect.py --subsample bench/results/edge_subsample.json
```

`--subsample` 让 `eval_collect.py` 重抽同一候选池后过滤到清单下标，端/云同题对齐；
此时 `EDGE_LIMIT`（此前的临时端侧减采样）不再额外生效。

## 4. 真实分布加权最终指标

`weighted_metric.py` 对每个数据集按难度档分别算准确率，再加权汇总：

```
final = Σ_tier w_tier · acc_tier / Σ_tier w_tier       （只对「有题目」的档归一化）
```

默认「易/中/难等权」（`w = 1/3` 各档）。**WildChat 权重接入点在**
`weighted_metric.py` 顶部 `DEFAULT_TIER_WEIGHTS` 与 `load_weights()`：
拿到 WildChat 题目级难度分布后，把该分布的 easy/medium/hard 占比写进这里（或
`--weights-file` 传 JSON）。

```powershell
python bench/weighted_metric.py                                   # 全量题，cloud 当锚
python bench/weighted_metric.py --manifest bench/results/edge_subsample.json  # 只用缩减后题目
python bench/weighted_metric.py --weights-file wildchat_weights.json
```

注意：用单锚（cloud）分档时不存在「中」档（medium 为空），此时等权在「有数据」的
易/难档间归一化（各记 1/2）。等接入多模型锚或 WildChat 权重后，「中」档才有题目/权重，
无需改脚本口径。

另：难度锚是 cloud 时，cloud 自身的分档准确率天然是「易 100% / 难 0%」，其加权值恒为
0.5（等权下），属预期退化；有诊断意义的是被评测模型的加权准确率（上表中的 edge 列）。