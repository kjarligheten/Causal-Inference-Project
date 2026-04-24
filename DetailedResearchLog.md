# 对齐瓶颈研究日志（总日志，持续更新）

这份文档是当前项目唯一日志，后续进展都写在这里。

## 0. 代码结构

主脚本：`causal-eval-main/scripts/alignment_bottleneck_analysis.py`

### 0.1 模块分层

- **数据层**
  - `normalize_name(s)`: 统一模型名，提升跨表匹配率
  - `pick_col(df, name)`: 解决 merge 后列名变化（如 `_lb`）
  - `base_family_name(series)`: 把 `Base Model` 归并到家族级别（如 `qwen`, `meta-llama`）

- **统计层**
  - `fit_linear(y, x_cols)`: 最小二乘回归（返回系数、R2）
  - `bootstrap_interaction(...)`: 普通 bootstrap，评估交互项稳定性
  - `stratified_bootstrap_interaction(...)`: 分层 bootstrap（按 `base_family`），降低样本构成偏移
  - `mic_proxy_score(...)`: MIC 工程化近似（快速量化“结构失配”）

- **主流程层**
  1. 读表并合并；
  2. 构建 `safety_index`（主代理）与 `safety_index_multi`（对照）；
  3. ICA 提取 `Z_align`；
  4. 三组回归；
  5. 普通 + 分层 bootstrap；
  6. base model / base family 分组；
  7. MIC proxy 计算；
  8. 导出结果 `.csv` 和摘要 `.md`。

---

## 1. 关键概念

### 1.1 HCA（论文主线）

可以把 HCA 理解成：  
“不是看某个考试分数高不高，而是看背后几个核心能力是怎么互相带动的。”

论文发现：能力是有层级关系的，不是完全并列。

### 1.2 `Z_align`（我们新增）

`Z_align` 是“对齐/安全倾向”的潜在因子。  
简单说，它不是某一个安全分数，而是从多个指标里抽出来的一种“综合倾向”。

### 1.3 交互项 `IFEval:Z_align`

这是这项研究最核心的一项参数。  
它回答的问题是：

- `IFEval` 提升时，对 `MATH` 的帮助会不会因为 `Z_align` 水平不同而改变？

如果交互项是负的，直观理解就是：  
“对齐倾向越强，指令能力转化成数学能力的效率越低一点。”

### 1.4 MIC（Maximum Inconsistency）

论文里的 MIC 本质上是在问：  
“你现在这个结构假设，和真实跨域结构到底有多不一致？”

通俗比喻：  
你有一张地铁线路图（结构假设），MIC 就像“这张图和真实地铁运行的错位程度”。

### 1.5 MIC proxy（我们当前用的工程化近似）

因为论文里严格 MIC 计算更复杂，我们先用一个可跑的近似：

- 比较“没有对齐因子”的模型 vs “加入对齐因子与交互项”的模型；
- 看误差降了多少（`rel_rmse_drop`）和解释力涨了多少（`r2_gain`）；
- 合成 `mic_proxy`。

它不是论文严格 MIC 的替代品，但很适合作为现阶段协作研究的“早期体温计”。

---

## 2. 我们在研究什么（项目目标）

一句话：  
我们在检验“对齐是否会对能力传导形成瓶颈”。

形式化一点：

- 主链路：`IFEval -> MATH`
- 调节因子：`Z_align`
- 核心检验：`IFEval:Z_align` 的符号、稳定性、分组一致性。

---

## 3. 论文原文总结（和我们工作强关联部分）

论文：`Discovering Hierarchical Latent Capabilities of Language Models via Causal Representation Learning`

我们吸收的重点：

- 用公开观测数据也能做能力结构分析；
- 需要控制基座模型混杂；
- 要看“能力之间怎么传导”，而不只是单一 benchmark；
- 要有结构不一致性的衡量（MIC 思路）。

---

## 4. 每一步怎么对应论文、我们做了哪些创新

### Step A：可复现数据对齐

- 对应论文：观测数据建模前先做规范化和对齐
- 我们做了：
  - leaderboard + safety 合并
  - 模型名清洗与匹配
  - 形成 `analysis_dataset.csv`
- 创新点：把“安全维度”明确并入能力分析框架

### Step B：潜在对齐因子识别

- 对应论文：潜变量分解（ICA/因子思路）
- 我们做了：
  - ICA 提取成分
  - 与安全代理相关性最高成分定义为 `Z_align`
- 创新点：把“对齐税”从概念变成可计算变量

### Step C：能力传导瓶颈检验

- 对应论文：能力结构关系建模
- 我们做了：
  - `MATH ~ IFEval`
  - `MATH ~ IFEval + Z_align`
  - `MATH ~ IFEval + Z_align + IFEval:Z_align`
- 创新点：用交互项直接检验“传导效率是否被对齐调节”

### Step D：稳健性与异质性

- 对应论文：结构关系需跨群体稳定
- 我们做了：
  - 普通 bootstrap
  - 分层 bootstrap（按 `base_family`）
  - 家族分组分析
- 创新点：同时检查“方向稳定性”和“家族差异”

### Step E：MIC 工程化近似

- 对应论文：不一致性度量
- 我们做了：
  - `mic_proxy` + 家族级 proxy
- 创新点：在严格 MIC 前，先提供可运行、可解释、可追踪的中间指标

---

## 5. 结果文件地图（位置 + 用途）

目录：`causal-eval-main/results/alignment_bottleneck/`

- `analysis_dataset.csv`: 清洗后的样本快照
- `alignment_bottleneck_metrics.csv`: 全部核心指标总表
- `bootstrap_interaction_summary.csv`: 普通 bootstrap 结果
- `bootstrap_interaction_summary_stratified.csv`: 分层 bootstrap 结果
- `by_base_model_interaction.csv`: 按基座模型分组
- `by_base_family_interaction.csv`: 按基座家族分组
- `mic_proxy_metrics.csv`: 全样本 MIC proxy
- `mic_proxy_by_base_family.csv`: 家族级 MIC proxy
- `alignment_bottleneck_report.md`: 快速摘要报告
- `StudyPlan_polished_zh.md`: 当前研究计划版本

---

## 6. 最新实验结果

### 6.1 主回归

- 样本：`n=496`
- 交互项：`m3_coef_interaction = -0.0122`（负向）

### 6.2 普通 bootstrap（2000 次）

- 均值：`-0.0105`
- 95% CI：`[-0.0593, 0.0457]`
- `P(交互项<0) = 0.6645`

### 6.3 分层 bootstrap（2000 次，按 `base_family`）

- 均值：`-0.0099`
- 95% CI：`[-0.0570, 0.0416]`
- `P(交互项<0) = 0.6735`

### 6.4 MIC proxy

- `mic_proxy = 0.0882`
- `rel_rmse_drop = 0.0348`
- `r2_gain = 0.0534`

---

## 7. 怎么理解这些结果（通俗 + 严谨）

- **方向上**：普通和分层 bootstrap 都偏向负向，说明“瓶颈趋势”并不是一次偶然波动。
- **强度上**：置信区间仍跨 0，暂时不能说“强显著”。
- **结构上**：加入对齐因子后拟合明显变好，说明它确实解释了一部分原本解释不了的变化。
- **异质性上**：家族差异仍明显，提示效应可能受训练路线/家族特征调节。

当前最稳妥结论：  
**有负向趋势证据，但还不够强，需要加入更多控制变量和更接近论文 MIC 的指标来继续确认。**

---

## 8. 局限与边界

- MIC proxy 不是论文严格 MIC；
- 数据是观测数据，不是干预实验；
- 安全代理存在测量噪声；
- 交互项量级较小，对建模设定敏感。

---

## 9. 下一步研究计划（已开始执行）

### P1（进行中）

- 已完成：`2000+` 普通 bootstrap
- 已完成：`2000+` 分层 bootstrap
- 下一步：比较不同 bootstrap 次数（2000/5000）是否收敛

### P2（下一阶段）

- 引入 `tables/open_llm_leaderboard_with_tokens.csv`
- 增加参数规模 / token / merge 等控制项
- 复跑并对比交互项是否稳定

### P3（并行准备）

- 基于 `scripts/utils_full.py` 推进更接近论文 Definition 2 的 MIC 计算

---

## 10. 实时更新记录

- 已完成：日志结构重排（代码结构前置）；
- 已完成：MIC 等核心概念的通俗解释；
- 已完成：2000 次普通 + 2000 次分层 bootstrap；
- 已完成：结果与结论同步更新到日志与结果文件。
