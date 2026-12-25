# WildChat 真实 query「难易分布」评估方法审视报告

> 工单：审视 WildChat 真实 query 难易分布评估方法并给出改进建议（GitHub issue #7）。
> 审视对象：`bench/score_real_queries.py`、`bench/fetch_real_queries.py`、`bench/difficulty.py`、
> `bench/stratified_sample.py`、`bench/weighted_metric.py`，以及 2000 条实测结果
> （易 61.2% / 中 0% / 难 38.8%）。
> 结论性质：**方法审视 + 建议**，不改动实现代码（代码级修复建议见 §7）。

---

## 0. 摘要（TL;DR）

当前这套「锚模型作答 + 判对率分档」的方法骨架可用，但**本次 2000 条实测结果不可作为可信难度分布使用**，核心原因有四个、且相互叠加：

1. **同模型自判**：锚模型（DeepSeek-V4.1-Flash-1214）作答后，由**同一个 Flash 客户端**判对错。LLM 判自己答案存在系统性自偏好（高估「正确」），会把分布整体推向「易」。
2. **samples=1 结构性抹掉「中」档**：rate 只能是 0 或 1，`0.4≤rate<0.8` 的「中」档永远为空。报告里的「中 0%」是**方法假象**，不是真实分布。
3. **口径不一致**：19 数据集用「端+云双锚」分档（中=仅云答对），真实 query 用「单锚多采样+自判」，两者根本不是同一把尺子，`0.8/0.4` 阈值也未做校准来桥接。
4. **抽样有偏**：只抽 shard0（约 8.8 万）+ 流式 `buffer_size=10000` 局部洗牌，不是对全量的均匀随机抽样；且未按语言分层。

关于 **6:3:1 临时先验**：方向（真实流量比 benchmark 偏易）有文献支撑，**作为临时占位可以接受**，但要满足三个前提（见 §5）。此外发现一个落地缺口：`REAL_DISTRIBUTION_DEFAULT`（6:3:1）**没有任何脚本引用**（死常量），真正做「1228 题难度加权」的 `weighted_metric.py` 默认仍用**等权 1/3**——也就是说用户以为「先按 6:3:1 用着」，实际上最终加权指标还没接上这个先验。

---

## 1. 方法回顾

| 环节 | 现状 | 文件/位置 |
| --- | --- | --- |
| 数据源 | `allenai/WildChat`，本次只抽 shard0（88,238 条） | `fetch_real_queries.py` |
| 抽样 | 流式 `shuffle(buffer_size=10000, seed)` 后取前 N | `fetch_real_queries.py:59` |
| 锚模型 | 云侧 `DeepSeek-V4.1-Flash-1214`，temperature 0.7，max_tokens 2048 | `score_real_queries.py:53-69` |
| judge | **同一个 cloud client（= 锚模型自判）** | `score_real_queries.py:131` |
| 判分 | JUDGE_PROMPT 要求输出 `{"is_correct": true/false}`，temperature 0.0 | `score_real_queries.py:32-37,81` |
| rate | 判对次数 / samples；本次 samples=1 | `score_real_queries.py:90-101` |
| 分档 | rate≥0.8 易 / 0.4≤rate<0.8 中 / <0.4 难 | `difficulty.py:26-27,33-41` |
| 产物 | `bench/results/real_difficulty_2000_final.jsonl`、`real_dist_2000_final.json`（运行时产物，不在仓库） | — |

---

## 2. 问题清单

按严重程度排序（P0 = 会直接推翻当前结论）。

### P0-1 同模型自判（self-judge）：judge = 锚模型

`score_real_queries.py:131` 实际执行：

```python
judge = clients.get("cloud") or next(iter(clients.values()))
```

而 `_clients()` 里 `cloud` 就是锚模型 `DeepSeek-V4.1-Flash-1214`。所以**作答者与判分者是同一个模型**。

- LLM 判分自己生成的答案存在**自偏好/自增强偏差**（LLM-as-a-judge 文献中的 known issue：evaluator 倾向给自己的生成打高分）。后果是「对」的比例系统性偏高 → **「易」被高估**。
- 更隐蔽的是：模块 docstring（`score_real_queries.py:11`）已经写着 *「judge 用云侧 DeepSeek-V4-Pro（GRADER_*）」*，但代码里**根本没有读 GRADER_\* 配置，也没有 V4-Pro 客户端**。即「换独立 judge」这件事在文档里被当作已完成，实际未实现——这是文档与实现不一致，也直接误导了对结果可信度的判断。

**结论**：换独立 judge（更强模型，如 DeepSeek-V4-Pro）是必须的，不是「可选优化」。

### P0-2 samples=1：结构上不可能出现「中」档

samples=1 时 `rate = 判对次数/1 ∈ {0, 1}`，阈值 `[0.4, 0.8)` 永远取不到 → 只有 easy/hard。「中 0%」是方法产物，不是数据事实。

- 即使把 samples 提到 3，单模型可取的 rate 只有 `{0, ⅓, ⅔, 1}`，落在「中」的只有 `⅔` 一个点；samples=5 也只有 `0.4/0.6` 两个点，仍很粗。
- 更关键：**对同一个模型重复采样，测的是「该模型作答的随机性（temperature 0.7 抖动）」，不是「端↔云能力分水岭」**。路由真正关心的「中」档是「端侧答不对、云侧答得对」的那批题；单锚重复采样永远还原不出这个分水岭。

**结论**：要得到路由有意义的「中」档，应引入**第二个锚（端侧 27B）**，而不是对单一 Flash 模型重复采样。见 §4-3。

### P1-3 阈值 0.8/0.4 未校准，且与 19 数据集口径不是同一把尺子

两套「锚答对率」定义不同：

| 场景 | 锚 | rate 取值 | 「中」的含义 |
| --- | --- | --- | --- |
| 19 数据集（`stratified_sample.py:38-40`） | 端 27B + 云 Flash 双锚 | `(edge+cloud)/2 ∈ {0, 0.5, 1}` | 仅云答对 = 端↔云分水岭 |
| 真实 query（`score_real_queries.py`） | 云 Flash 单锚 + 自判 | `正确次数/samples` | （若出现）「云有时答错」的随机抖动 |

- 前者「中」有明确路由语义；后者「中」没有。`0.8/0.4` 阈值当初是为「把双锚三值 `{1.0,0.5,0.0}` 包进连续区间」而设，但对单锚概率 `p_i=P(云答对题 i)` 而言只是两个**任意切点**，没有任何校准或业务依据。
- 结论：两者**不是同一把尺子**，直接把真实 query 的单锚分布当作 19 数据集的加权权重，口径不一致。

### P1-4 抽样偏差：只抽 shard0 + 流式局部洗牌

- WildChat 是多 shard 存储。只抽 shard0（88,238）默认它代表全量，**这个假设未被验证**；若 shard 按采集时间/语言/地区切分，shard0 会有系统性偏。
- `fetch_real_queries.py:59` 用 `ds.shuffle(buffer_size=10000, seed)` 后取前 N：流式 buffer 洗牌只在**滑动窗口 1 万条内**打乱，取前 2000 实际是「从流头部约 1 万条里近似随机抽」，**不是对 88,238（更不是全量）的均匀抽样**。若流内部有顺序结构（时间/语言），会偏向头部。

### P1-5 语言 mix 未分层

英文 53% / 中文 22.7% + 其他语言混在一起，出一个全局比例。难度分布按语言差异很大（写作/代码/翻译在不同语言下难度不同）。**一个全局 6:3:1 无法匹配任何具体部署的语言配比**。应分层报告，再按目标部署的语言 mix 加权。

### P2-6 judge 失败/解析失败一律记「错」→ 膨胀「难」档

`score_real_queries.py:79-87`：

```python
def _judge(...):
    try:
        ...
        return 1.0 if obj.get("is_correct") is True else 0.0
    except Exception:
        return 0.0  # judge 判分失败按错处理（保守）
```

judge 的 JSON 解析失败、网络失败、内容审核拒绝，统统变成 `is_correct=false`。在 samples=1 下，一次 judge 解析失败就把整条 query 判成「难」。这会把「中/难」系统性推高。

另一处不一致：`difficulty.py:34-36` 把 `correctness=None` 当作「难（保守）」，而 `score_real_queries.py:150-155` 对失败的 query 标 `tier=None` 并**从分布里剔除**。两条路径对「失败」的处理口径不统一。

### P2-7 内容审核 400 剔除是非随机缺失

9/2000（0.45%）被内容审核 400 剔除。被审核拦截的 query 往往更「敏感/难」，直接丢弃会带来轻微但方向明确的偏差。应在报告里显式披露，并在需要时补抽以保持 N=2000。

### P2-8 开放题的二元「对/错」定义模糊

真实 query 大量是写作/头脑风暴/闲聊/翻译/开放代码。「是否正确」对这类题没有真值，judge prompt 里「按内容质量判断是否满足请求，不苛求格式」实际上把「难度」偷换成「回答是否达到质量阈值」的主观判断。二元对/错噪声大，且与 19 数据集中代码/数学用**执行/标准答案判分**的「正确」不是一回事。

---

## 3. 对「请审视」六个问题的直接回答

1. **锚模型+自判是否合理？要不要换独立 judge？**
   不合理，**必须换独立 judge**（建议 DeepSeek-V4-Pro 或更强的独立模型），并注意当前代码其实还没实现 docstring 声称的 V4-Pro judge。
2. **samples=1 噪声多大？要出「中」档是否必须 samples≥3？**
   samples=1 噪声 =「一次 0.7 采样 + 一次自判」的双重方差，且**结构上无「中」档**。samples≥3 只是能出现 `⅔` 一个「中」落点，仍粗；真正出路是**加第二个锚（端 27B）**，见 §4-3。
3. **0.8/0.4 阈值合理吗？**
   对单锚概率而言是任意切点、未校准。要么换成「校准/分位点」并给出依据，要么回到「双锚三值」语义（全对=易/仅云对=中/全错=难），后者才有明确意义。
4. **只抽 shard0 是否有偏？语言 mix 怎么处理？**
   有偏风险，需跨 shard 均匀抽样并验证；语言必须**分层报告 + 按目标部署语言 mix 加权**。
5. **与 19 数据集双锚分档是否同一把尺子？如何统一？**
   不是。统一办法是**让真实 query 也用同一锚面板（端 27B + 云 Flash）打分**，使「中=仅云答对」在两处同义。
6. **有没有更好的评估法？**
   有，按性价比排序：①双锚/多锚 panel（与路由语义对齐，成本低）；②独立 judge + 多判取多数；③小样本人工标注校准集（标 judge 偏差与阈值）；④IRT 多锚 panel（更精细，成本高，作为进阶）。见 §6。

---

## 4. 改进建议（按优先级）

### 建议 1（必做）：换独立 judge + 修文档/实现一致
- 在 `score_real_queries.py` 真正引入独立 judge（如 `GRADER_MODEL_NAME=DeepSeek-V4-Pro`，`GRADER_BASE_URL/GRADER_API_KEY`），并让 `judge` 与之绑定，而非 `clients.get("cloud")`。
- 修掉 docstring 与实现不一致，或明确注释「当前为自判，待换独立 judge」。

### 建议 2（必做）：判分失败与「答错」分离
- judge 解析失败/网络失败返回「无效」，单独计 `None`，与 `is_correct=false` 区分；分布统计时统一按「无效剔除并披露」，而不是计入「错/难」。

### 建议 3（核心）：统一锚面板口径
- 真实 query 打分时启用**双锚**（`SCORE_USE_EDGE=1` + 配置端侧 27B），使 rate 回到 `{0, 0.5, 1}` 三值语义，与 19 数据集同尺。
- 若端侧跑 2000 条成本过高，可在 2000 条里再抽 300~500 条跑双锚，用它做「单锚→双锚」的**校准映射**，再外推到全样本。

### 建议 4（必做）：修抽样
- 跨 shard 均匀抽样（非流式全量加载后全局洗牌，或流式 interleave 各 shard + reservoir sampling）。
- 至少做一次「shard0 是否代表全量」的校验（对比各 shard 的语言/长度/主题分布）。

### 建议 5（必做）：语言分层
- 按语言输出各自难度分布（至少英/中两大块），最终权重 = Σ 目标部署语言占比 × 该语言分布。没有目标语言配比时，至少把「全英文」「全中文」「全局」三个分布都报出来供选择。

### 建议 6（强烈建议）：小样本人工校准
- 抽 100~200 条真实 query 做人工标注（easy/medium/hard 或答对/错），用它：① 量化自判偏差大小；② 校准 0.8/0.4 阈值；③ 检验独立 judge 与人工的一致性（Kappa）。

### 建议 7（必做）：报告置信区间 + 敏感性
- 所有占比给 Wilson/bootstrap 95% CI（当前 n=1991 下 ±约 2.1%，但这只是抽样方差，系统偏差更大，需单列说明）。
- 对 `weighted_metric.py` 做**权重敏感性分析**：等权 1/3、6:3:1、实测分布三者分别算最终 weighted_acc，看差距是否影响结论。

### 建议 8（落地缺口）：让先验真正接进加权指标
- `weighted_metric.py` 默认改读 `difficulty.REAL_DISTRIBUTION_DEFAULT`（或显式 `--weights-file`），使「6:3:1 先验」真正作用于 1228 题加权，而不是留在死常量 `REAL_DISTRIBUTION_DEFAULT` 里。

---

## 5. 对 6:3:1 临时先验的评估

**结论：可以接受，但仅作为显式标注、未经验证的占位值，且需满足下面三个前提。**

- **方向正确**：真实流量明显比 benchmark 偏「易」（日常写作/简单代码/翻译/闲聊占主体），与 MixEval / Chatbot Arena / LMSYS-Chat-1M 的公开结论一致。给「易」60% 符合直觉。
- **但三个数字各自的可信度不同**：
  - easy 60%：与本次实测 61.2% 接近，但实测被自判偏差抬高，**真值可能低于 61%**，60% 只能说「碰巧接近」。
  - medium 30%：**没有任何实证支撑**。当前实测给出 0%（方法假象），30% 是纯拍脑袋。
  - hard 10%：与实测 38.8% 差 4 倍。差距主要来自「单采样 + 单次自判把本该是『中』的题全部打成『难』」。
- **三个前提**：
  1. 在代码/文档里把它标注为「临时占位、未验证」并记录理由，避免后人误当实测；
  2. 对最终加权指标跑**敏感性分析**（§4-7），确认 30% 的「中」这一最大不确定项不会翻转结论；
  3. 尽快用 §4 修正后的方法重跑，用实测分布替换它。
- **额外发现的落地缺口**（重要）：`difficulty.REAL_DISTRIBUTION_DEFAULT` 目前**无人引用**，`stratified_sample.py` 的 6:3:1 是硬编码在 `--target` 默认值里，而真正做「难度加权」的 `weighted_metric.py` 默认还是**等权 1/3**。即用户以为「先按 6:3:1 用着」，实际上 1228 题的加权指标**尚未接入这个先验**。这一点必须先修，否则「先用着」并未发生。

---

## 6. 若要重跑的步骤（环境就绪后）

```powershell
# 0) 前置：bench/.env 配 CLOUD_BASE_URL / DEEPSEEK_FLASH_API_KEY，
#        独立 judge 配 GRADER_MODEL_NAME / GRADER_BASE_URL / GRADER_API_KEY（V4-Pro）。
#        可选端侧锚：SCORE_USE_EDGE=1 + EDGE_BASE_URL/EDGE_MODEL。

# 1) 跨 shard 均匀抽真实 query（先修 fetch 的抽样，见 §4-4）
python bench/fetch_real_queries.py --source wildchat --n 3000 --seed 42 --out real_queries.jsonl

# 2) 独立 judge + samples>=3 打分（或启用双锚）
python bench/score_real_queries.py --input real_queries.jsonl --samples 3 \
    --summary real_dist.json --out real_difficulty.jsonl

# 3) 小样本人工校准（可选但强烈建议）：抽 150 条人工标 easy/medium/hard，
#    与脚本输出对比，量化自判/独立 judge 偏差、校准阈值。

# 4) 把实测分布接进最终加权指标（或写进 weighted_metric 默认）
python bench/weighted_metric.py --weights-file real_dist.json

# 5) 敏感性：等权 vs 6:3:1 vs 实测分布，对比 weighted_acc 差异
```

说明：本环境无法访问 huggingface.co，仓库也未提供 DeepSeek API key，以上为环境就绪后的重跑命令，需在评测机执行。

---

## 7. 代码级修复索引（供后续落地，非本工单交付）

| 问题 | 位置 | 建议改法 |
| --- | --- | --- |
| 自判 | `score_real_queries.py:131` | `judge` 绑定独立 GRADER 客户端，勿用 `clients.get("cloud")` |
| 文档/实现不一致 | `score_real_queries.py:11` vs 131 | 实现 V4-Pro judge 或改 docstring 为「自判」并标注待修 |
| 判分失败当错 | `score_real_queries.py:86-87` | 返回 None 而非 0.0，与「错」区分 |
| 失败口径不一致 | `score_real_queries.py:150-155` vs `difficulty.py:34-36` | 统一 None 处理并披露 |
| 抽样非均匀 | `fetch_real_queries.py:59` | 全局洗牌或跨 shard reservoir sampling |
| 先验死常量 | `difficulty.py:30` | 让 `weighted_metric.py` 引用它，或显式 `--weights-file` |
| 加权默认等权 | `weighted_metric.py:34` | 接 `REAL_DISTRIBUTION_DEFAULT`（标注为占位） |
