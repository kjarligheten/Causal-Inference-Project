# Paper Results Index

This index maps paper claims to regenerated result files.

## 1) Baseline bottleneck trend (Stage 1)
- Dataset and baseline metrics:
  - `alignment_bottleneck/analysis_dataset.csv`
  - `alignment_bottleneck/alignment_bottleneck_metrics.csv`
- Summary report:
  - `alignment_bottleneck/alignment_bottleneck_report.md`

## 2) Controlled global model and high-strength resampling (Stage 2)
- Standard controlled run:
  - `alignment_bottleneck_stage2/stage2_model_summary.csv`
  - `alignment_bottleneck_stage2/stage2_bootstrap_convergence.csv`
  - `alignment_bottleneck_stage2/stage2_permutation_test.csv`
- High-precision run (paper main robustness):
  - `alignment_bottleneck_stage2_perm5000/stage2_model_summary.csv`
  - `alignment_bottleneck_stage2_perm5000/stage2_bootstrap_convergence.csv`
  - `alignment_bottleneck_stage2_perm5000/stage2_permutation_test.csv`

## 3) Specification robustness
- `alignment_bottleneck_stage2_specscan/stage2_specscan_summary.csv`
- `alignment_bottleneck_stage2_specscan/stage2_specscan_report.md`

## 4) Leave-one-family-out (LOFO)
- `alignment_bottleneck_stage2_lofo/stage2_lofo_summary.csv`
- `alignment_bottleneck_stage2_lofo/stage2_lofo_report.md`

## 5) MIC-like structure mismatch (Stage 3)
- Main stage3:
  - `alignment_bottleneck_stage3_mic/stage3_mic_summary.csv`
  - `alignment_bottleneck_stage3_mic/stage3_mic_by_base_family.csv`
  - `alignment_bottleneck_stage3_mic/stage3_mic_report.md`
- Sensitivity sweep:
  - `alignment_bottleneck_stage3_sensitivity/sensitivity_summary_table.csv`

## 6) Family-level interaction heterogeneity (key final claim)
- `alignment_bottleneck_family_interaction/family_interaction_summary.csv`
- `alignment_bottleneck_family_interaction/family_interaction_overall.csv`
- `alignment_bottleneck_family_interaction/family_interaction_report.md`
- `alignment_bottleneck_family_interaction/family_interaction_coeffs.png`
