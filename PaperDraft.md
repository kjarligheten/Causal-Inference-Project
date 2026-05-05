# Family-Conditional Alignment Bottleneck in LLMs:
# A Causal Representation Study with a Latent Alignment Factor

## Abstract
Understanding whether alignment introduces a measurable “capability tax” in large language models (LLMs) remains an open problem. Building on Hierarchical Component Analysis (HCA), we study whether an alignment-related latent factor weakens the capability transfer path from instruction following to mathematical reasoning. We construct a unified observational dataset (`n=496`) by combining Open LLM Leaderboard performance with safety-oriented benchmarks, identify a latent alignment factor (`Z_align`) via ICA, and test a bottleneck interaction model: `MATH ~ IFEval + Z_align + IFEval:Z_align`.  
Without extended controls, the interaction is weakly negative (`-0.0122`). After controlling for model size, pretraining tokens, generation, merge status, and base-family effects, the interaction becomes more negative (`-0.0334`), with high bootstrap sign stability (`P(coef<0)=0.9214`, 5000 resamples), while permutation significance remains near threshold (left-tail `p=0.0576`). We then perform specification scans, leave-one-family-out diagnostics, and a MIC-like inexactness analysis inspired by Definition 2 in the HCA paper. The strongest finding is heterogeneity across base-model families: negative and statistically significant effects for `qwen2.5` and `phi-3`, but positive significant effect for `llama-3.1`.  
Our conclusion is that “alignment tax” is not a global constant; it is better modeled as a **family-conditional causal bottleneck**.

## 1. Research Context and Problem
Recent causal representation work on LLM evaluations argues that benchmark scores can be explained by a small number of latent capabilities, with a hierarchical path from general problem solving to instruction-following and then to mathematical reasoning. This line of work provides a strong framework for causal interpretation, but mostly emphasizes positive capability transfer.

In practice, alignment interventions (e.g., stronger safety/refusal behavior) may alter this transfer path. The key question is not whether aligned models sometimes score lower, but whether alignment introduces a structural bottleneck in capability propagation.

We target this question with three goals:
1. Extract a latent alignment factor from safety-related observations.
2. Test whether alignment negatively modulates `IFEval -> MATH` transfer.
3. Determine whether the effect is global or base-family dependent.

## 2. Method and Main Innovations

### 2.1 Data Integration and Variables
We use leaderboard performance dimensions (`IFEval`, `BBH`, `MATH Lvl 5`, `GPQA`, `MUSR`, `MMLU-PRO`) and merge them with safety indicators. The analysis sample contains `496` models after cleaning and matching.

Core variables:
- Outcome: `MATH Lvl 5`
- Main parent: `IFEval`
- Latent moderator: `Z_align`
- Controls: `#Params (B)`, pretraining tokens, generation label, merge indicator, base-family dummies, and missingness indicators for metadata sparsity.

### 2.2 Latent Alignment Factor (`Z_align`)
Following the HCA-style latent perspective, we run ICA over capability + safety dimensions and choose the component most correlated with the safety index as `Z_align`.

### 2.3 Bottleneck Interaction Model
Primary structural test:

\[
\text{MATH} = \beta_0 + \beta_1 \text{IFEval} + \beta_2 Z_{align} + \beta_3 (\text{IFEval}\times Z_{align}) + \Gamma^\top C + \epsilon
\]

`β3 < 0` indicates that stronger alignment tendency weakens instruction-to-math transfer.

### 2.4 Robustness and Stability
We run:
- Ordinary bootstrap and stratified bootstrap
- Large-scale bootstrap/permutation (up to 5000)
- Specification scans under stricter sample filters
- Leave-one-family-out (LOFO) stress tests

### 2.5 MIC-like Inexactness Metric
To move beyond simple fit-based proxies, we implement a MIC-like inexactness pipeline inspired by the paper’s Definition 2 logic (source entanglement under inexact SCM). We estimate family-level inexactness scores and compare them with family-level bottleneck coefficients.

### 2.6 Novelty
Compared with standard HCA-style analyses, this study contributes:
1. Explicit latent alignment factor construction inside capability-causal analysis.
2. Direct interaction-based bottleneck test for transmission efficiency.
3. Family-conditional interpretation of alignment effects instead of global pooling only.
4. MIC-like structure diagnostics connected to inexact SCM intuition.

## 3. Experimental Setup

### 3.1 Pipeline Stages
- **Stage 1:** Base bottleneck analysis (`alignment_bottleneck_analysis.py`)
- **Stage 2:** Controlled regression + high-resampling robustness (`alignment_bottleneck_stage2.py`)
- **Stage 3:** MIC-like inexactness (`alignment_bottleneck_stage3_mic.py`)
- **Heterogeneity diagnostics:** spec scan, LOFO, family interaction modeling

### 3.2 Statistical Settings
- Bootstrap grid up to 5000.
- Permutation test up to 5000 (left-tail and two-sided).
- HC3 robust standard errors for regression reporting.

## 4. Results

### 4.1 Baseline Evidence
From the initial bottleneck model:
- `n=496`
- `IFEval:Z_align = -0.0122`
- bootstrap (2000): mean `-0.0105`, `P(coef<0)=0.6645`

Interpretation: directional evidence is negative but weak.

Evidence files:
- `causal-eval-main/results/alignment_bottleneck/alignment_bottleneck_metrics.csv`
- `causal-eval-main/results/alignment_bottleneck/bootstrap_interaction_summary.csv`
- `causal-eval-main/results/alignment_bottleneck/alignment_bottleneck_report.md`

### 4.2 Controlled Global Model
With extended controls (size/tokens/generation/merge/base-family):
- interaction coefficient: `-0.03335`
- HC3 p-value: `0.1571`
- bootstrap (5000): mean `-0.03270`, 95% CI `[-0.07471, 0.01538]`
- sign probability: `P(coef<0)=0.9214`
- permutation (5000): left-tail `p=0.0576`, two-sided `p=0.113`

Interpretation: effect magnitude and directional stability increase after confounder controls, but global significance remains near (not below) the strict threshold.

Evidence files:
- `causal-eval-main/results/alignment_bottleneck_stage2_perm5000/stage2_model_summary.csv`
- `causal-eval-main/results/alignment_bottleneck_stage2_perm5000/stage2_bootstrap_convergence.csv`
- `causal-eval-main/results/alignment_bottleneck_stage2_perm5000/stage2_permutation_test.csv`
- `causal-eval-main/results/alignment_bottleneck_stage2_perm5000/stage2_report.md`

### 4.3 Specification Robustness
Across multiple data-filtered specifications (S0–S4), controlled interaction remains negative:
- range of controlled coefficients: `-0.0357` to `-0.0517`
- HC3 p-values roughly `0.122` to `0.176`

Interpretation: sign robustness is strong across filters, while significance is moderate.

Evidence files:
- `causal-eval-main/results/alignment_bottleneck_stage2_specscan/stage2_specscan_summary.csv`
- `causal-eval-main/results/alignment_bottleneck_stage2_specscan/stage2_specscan_report.md`

### 4.4 MIC-like Inexactness
Family-level MIC-like summaries:
- `mic_like_mean = 0.2494`
- `mic_like_weighted_mean = 0.2460`
- `mic_like_max = 0.4253`
- correlation with family interaction slopes: `-0.1128`

Interpretation: structural mismatch signal exists, but linear relation to bottleneck strength is weak at current sample resolution.

Evidence files:
- `causal-eval-main/results/alignment_bottleneck_stage3_mic/stage3_mic_summary.csv`
- `causal-eval-main/results/alignment_bottleneck_stage3_mic/stage3_mic_by_base_family.csv`
- `causal-eval-main/results/alignment_bottleneck_stage3_mic/stage3_mic_report.md`

### 4.5 Family Heterogeneity (Key Result)
LOFO analysis:
- all families: `-0.03335`
- removing `qwen2.5`: `+0.01342` (sign flip)
- removing `llama-3.1`: `-0.05290`, `p=0.0185`

Explicit family-interaction model (baseline `qwen2.5`):
- `qwen2.5`: `-0.1046`, `p=2.9e-06`
- `phi-3`: `-0.1374`, `p=0.0124`
- `llama-3.1`: `+0.0995`, `p=0.0123`

This resolves the apparent contradiction in pooled models: the global near-threshold result is a mixture of families with different directional behaviors.

Evidence files:
- `causal-eval-main/results/alignment_bottleneck_stage2_lofo/stage2_lofo_summary.csv`
- `causal-eval-main/results/alignment_bottleneck_stage2_lofo/stage2_lofo_report.md`
- `causal-eval-main/results/alignment_bottleneck_family_interaction/family_interaction_summary.csv`
- `causal-eval-main/results/alignment_bottleneck_family_interaction/family_interaction_overall.csv`
- `causal-eval-main/results/alignment_bottleneck_family_interaction/family_interaction_coeffs.png`
- `causal-eval-main/results/alignment_bottleneck_family_interaction/family_interaction_report.md`

## 5. Discussion
The study supports the existence of an alignment-related modulation effect, but rejects a one-number global “alignment tax” interpretation. Instead, alignment interacts with base-family training dynamics and representation geometry.

Practical implications:
1. Alignment policy evaluation should be family-aware.
2. Post-training plans should estimate family-specific transmission effects, not only pooled leaderboard deltas.
3. Future causal audits should treat family heterogeneity as a first-class variable.

Limitations:
- Observational data only; no randomized intervention.
- MIC is approximated by a practical inexactness implementation.
- Some family strata remain modest in sample size.

## 6. Conclusion
This project completes the planned causal-bottleneck study and yields a consistent final message:
- A latent alignment factor can be identified and used in causal capability modeling.
- Global pooled results show stable negative tendency but borderline significance.
- The strongest robust evidence is **family-conditional heterogeneity**: significant negative bottleneck in some families (`qwen2.5`, `phi-3`) and significant positive effect in another (`llama-3.1`).

Therefore, “alignment tax” is best framed as a **family-conditional causal bottleneck effect**, not a universal global penalty.

## Reproducibility Artifacts
- Main report: `FinalResearchReport.md`
- Running log: `DetailedResearchLog.md`
- Core scripts:
  - `causal-eval-main/scripts/alignment_bottleneck_stage2.py`
  - `causal-eval-main/scripts/alignment_bottleneck_stage2_specscan.py`
  - `causal-eval-main/scripts/alignment_bottleneck_stage2_lofo.py`
  - `causal-eval-main/scripts/alignment_bottleneck_stage3_mic.py`
  - `causal-eval-main/scripts/alignment_bottleneck_family_interaction.py`
- Note: claim-level result files are listed directly in Sections 4.1-4.5.
