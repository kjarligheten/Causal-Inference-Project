# Stage 3 MIC-like Report

## Method
- 以 `stage2_analysis_dataset.csv` 为基础，按 `base_family_clean` 分组。
- 每个组拟合 4 维 ICA，并对齐到全局参考 ICA。
- 参照 `utils_full.py` 的 inexactness 计算流程，估计每个组的 `mic_like_inexactness`。

## Results
- n_groups = 8
- mic_like_max = 0.425264
- mic_like_mean = 0.249439
- mic_like_weighted_mean = 0.246045
- corr(mic_like, group_interaction_coef) = -0.112769

## Interpretation
- 数值越高，表示源噪声纠缠越强，也就是越偏离 exact SCM 的理想条件。
- 如果高 MIC-like 家族同时具有更强负向交互，则支持‘结构失配与对齐瓶颈共现’这一解释。