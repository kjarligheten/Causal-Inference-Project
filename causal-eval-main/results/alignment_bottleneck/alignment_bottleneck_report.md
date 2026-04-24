# Alignment Bottleneck Analysis Report

## Data
- 样本数: 496
- 安全维度特征数: 56

## Latent Factor
- 与 `safety_index` 相关性最高的 ICA 成分: `IC2`
- 相关系数: 0.9501

## Bottleneck Test (`MATH ~ IFEval + Z_align + IFEval:Z_align`)
- R2: 0.2729
- `IFEval` 系数: 0.0326
- `Z_align` 系数: 4.7086
- 交互项系数 `IFEval:Z_align`: -0.0122 (负向)

## Bootstrap Stability (`coef_interaction`)
- 重采样次数: 2000
- 均值: -0.0105
- 标准差: 0.0273
- 95% CI: [-0.0593, 0.0457]
- `P(coef_interaction < 0)`: 0.6645

## Stratified Bootstrap by `base_family`
- 重采样次数: 2000
- 均值: -0.0099
- 标准差: 0.0251
- 95% CI: [-0.0570, 0.0416]
- `P(coef_interaction < 0)`: 0.6735

## MIC Proxy (Practical)
- `mic_proxy`: 0.0882
- `rel_rmse_drop`: 0.0348
- `r2_gain`: 0.0534
- 解释：值越大，说明不引入对齐因子时结构不一致性越明显。

## Interpretation
- 若交互项为负，可视为“对齐越高，IFEval 对 MATH 的边际贡献越弱”的证据。
- 该结论基于观测数据，不代表严格因果识别结论，需要配合后续 SCM/MIC 分析。