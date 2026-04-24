## 核心方案：对齐因子是否会形成能力传导“瓶颈”？

### 1. 研究目标

基于论文《Discovering Hierarchical Latent Capabilities of Language Models via Causal Representation Learning》的 HCA 思路，在控制基座模型混杂后，检验一个新增问题：

**对齐相关能力（安全性、拒答倾向）是否会抑制 `IFEval -> MATH` 的能力传导（即“对齐税”）？**

### 2. 可检验假设

- H1：在扩展观测空间（6 项能力 + 安全维度）中，可分离出与安全指标显著相关的潜在因子 `Z_align`。
- H2：`Z_align` 越高，`IFEval -> MATH` 的边际贡献越弱（交互项负向）。
- H3：在基座模型分组后，上述方向保持一致，不由单一家族驱动。

### 3. 数据与变量（本仓库可复现）

- 主表：`data/open_llm_leaderboard.csv`
- 安全表：`data/safety.csv`
- 主任务能力：`IFEval`, `BBH`, `MATH Lvl 5`, `GPQA`, `MUSR`, `MMLU-PRO`
- 对齐代理：`safety.csv` 安全列聚合得到 `safety_index`

### 4. 方法路线

1. 数据清洗与模型名匹配；  
2. 构建 `safety_index`，得到分析样本；  
3. 对能力 + 安全变量做标准化与 ICA（4 因子）；  
4. 选取与 `safety_index` 绝对相关最高成分作为 `Z_align`；  
5. 回归检验：
   - `MATH ~ IFEval`
   - `MATH ~ IFEval + Z_align`
   - `MATH ~ IFEval + Z_align + IFEval:Z_align`
6. 按基座模型做稳健性分组回归。

### 5. 当前阶段产出

- 脚本：`scripts/alignment_bottleneck_analysis.py`
- 数据快照：`results/alignment_bottleneck/analysis_dataset.csv`
- 指标表：`results/alignment_bottleneck/alignment_bottleneck_metrics.csv`
- 报告：`results/alignment_bottleneck/alignment_bottleneck_report.md`

### 6. 下一步（优先级）

1. 提升跨表模型名匹配率（当前样本偏小）；  
2. 扩展到 `tables/open_llm_leaderboard_with_tokens.csv` 做基座与规模控制；  
3. 在样本扩大后引入更接近论文定义的 MIC 计算流程。  
