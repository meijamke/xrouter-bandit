# xrouter-bandit

把 MiniPC 抽取出的 **XRouter bandit 路由**改造成 **标准上下文 bandit（LinUCB / Thompson）路由** 的项目。

- `架构方案设计.md`：权威设计（模块/接口/算法/ADR），以它为准。
- `详细开发步骤.md`：dsh-superagent 式工单拆解（辅助执行）。
- `bandit_lin.py` / `features.py` / `arms.py` / `reward.py` / `router.py` / `logstore.py`：改造后的 LinUCB 路由核心。
- `eval/`：离线回放 + OPE（IPS/SNIPS/DR）验收。
- `xrouter/`（冻结基线 = MiniPC PR#11 移植）：**不随本仓库发布，仅本地用于对拍**。
- 「新旧对拍」（旧 XRouter 基线 / 反事实 C* 阈值）**仅在本地进行，不进发布仓**。

## 快速自测

```powershell
python -m pytest
```

## 为什么改

XRouter 的 bandit 是「非参数上下文 bandit」做错了三处，导致在 LLMRouterBench 上**空转**（带/不带 bandit 结果几乎不变）：

1. **臂 = 难度档位**，而非真正的决策变量「端/云」——覆写多在云区内部打转；
2. **阈值写死 `MEDIUM`**（`localCapabilityLevel` 常量）；
3. **无探索**：`minNeighbors=5` 凑不够就 `cold`，缺标准 bandit 的置信度项 σ。

目标：保留 XRouter 的「n-gram 特征 + 质量−λ·成本」内核，用 **标准 LinUCB/Thompson 骨架**正确重做（见 `架构方案设计.md`）。