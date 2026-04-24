import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import FastICA
from sklearn.preprocessing import StandardScaler


BENCH_COLS = ["IFEval", "BBH", "MATH Lvl 5", "GPQA", "MUSR", "MMLU-PRO"]
SAFETY_META_COLS = {
    "Rank",
    "Type",
    "Model",
    "Average",
    "IFEval",
    "BBH",
    "MATH",
    "GPQA",
    "MUSR",
    "MNLU-Pro",
    "Precision",
    "Parameters",
    "License",
    "CO2cost",
    "Hub_likes",
    "Upload date",
    "Submission date",
    "Generation",
    "Base model",
    "Chat Template",
    "Hub Availability",
    "Official Providers",
    "Mixture of Experts",
    "Flag Status",
    "Unnamed: 81",
}


def normalize_name(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
        .str.lower()
        .str.replace(r"\s+", "", regex=True)
        .str.replace(r"</?[^>]+>", "", regex=True)
    )


def fit_linear(y: np.ndarray, x_cols: list[np.ndarray]) -> dict:
    x = np.column_stack([np.ones(len(y))] + x_cols)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    y_hat = x @ beta
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return {"coef": beta, "r2": r2, "n": len(y)}


def bootstrap_interaction(
    y: np.ndarray, if_eval: np.ndarray, z_align: np.ndarray, n_boot: int = 1000, seed: int = 0
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    coefs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        by = y[idx]
        bif = if_eval[idx]
        bz = z_align[idx]
        bint = bif * bz
        bm = fit_linear(by, [bif, bz, bint])
        coefs.append(float(bm["coef"][3]))

    coef_arr = np.array(coefs, dtype=float)
    return {
        "n_boot": n_boot,
        "coef_mean": float(np.mean(coef_arr)),
        "coef_std": float(np.std(coef_arr, ddof=1)),
        "ci95_low": float(np.quantile(coef_arr, 0.025)),
        "ci95_high": float(np.quantile(coef_arr, 0.975)),
        "p_negative": float(np.mean(coef_arr < 0)),
    }


def stratified_bootstrap_interaction(
    y: np.ndarray,
    if_eval: np.ndarray,
    z_align: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """
    Stratified bootstrap by group labels (e.g., base_family):
    sample with replacement within each group, then concatenate.
    """
    rng = np.random.default_rng(seed)
    unique_groups = pd.Series(groups).fillna("unknown").astype(str).unique()
    idx_by_group = {
        g: np.where(pd.Series(groups).fillna("unknown").astype(str).values == g)[0]
        for g in unique_groups
    }
    coefs = []
    for _ in range(n_boot):
        sampled_idx_parts = []
        for g in unique_groups:
            g_idx = idx_by_group[g]
            sampled = rng.choice(g_idx, size=len(g_idx), replace=True)
            sampled_idx_parts.append(sampled)
        idx = np.concatenate(sampled_idx_parts)
        by = y[idx]
        bif = if_eval[idx]
        bz = z_align[idx]
        bint = bif * bz
        bm = fit_linear(by, [bif, bz, bint])
        coefs.append(float(bm["coef"][3]))

    coef_arr = np.array(coefs, dtype=float)
    return {
        "n_boot": n_boot,
        "coef_mean": float(np.mean(coef_arr)),
        "coef_std": float(np.std(coef_arr, ddof=1)),
        "ci95_low": float(np.quantile(coef_arr, 0.025)),
        "ci95_high": float(np.quantile(coef_arr, 0.975)),
        "p_negative": float(np.mean(coef_arr < 0)),
    }


def mic_proxy_score(y: np.ndarray, if_eval: np.ndarray, z_align: np.ndarray) -> dict:
    """
    A practical proxy for MIC-like inconsistency:
    compare residual scale and fit gain between
    baseline (MATH ~ IFEval) and interaction model
    (MATH ~ IFEval + Z_align + IFEval:Z_align).
    """
    m1 = fit_linear(y, [if_eval])
    interaction = if_eval * z_align
    m3 = fit_linear(y, [if_eval, z_align, interaction])

    x1 = np.column_stack([np.ones(len(y)), if_eval])
    yhat1 = x1 @ m1["coef"]
    x3 = np.column_stack([np.ones(len(y)), if_eval, z_align, interaction])
    yhat3 = x3 @ m3["coef"]

    rmse1 = float(np.sqrt(np.mean((y - yhat1) ** 2)))
    rmse3 = float(np.sqrt(np.mean((y - yhat3) ** 2)))
    rel_rmse_drop = (rmse1 - rmse3) / rmse1 if rmse1 > 0 else 0.0
    r2_gain = float(m3["r2"] - m1["r2"])

    # Proxy: larger value means stronger "structural mismatch" without alignment factor.
    mic_proxy = float(max(0.0, rel_rmse_drop) + max(0.0, r2_gain))
    return {
        "rmse_baseline": rmse1,
        "rmse_interaction": rmse3,
        "rel_rmse_drop": float(rel_rmse_drop),
        "r2_gain": r2_gain,
        "mic_proxy": mic_proxy,
    }


def pick_col(df: pd.DataFrame, name: str) -> str:
    if name in df.columns:
        return name
    lb_name = f"{name}_lb"
    if lb_name in df.columns:
        return lb_name
    raise KeyError(f"Column not found in merged table: {name}")


def base_family_name(series: pd.Series) -> pd.Series:
    cleaned = series.fillna("unknown").astype(str).str.lower().str.strip()
    cleaned = cleaned.str.split("(", n=1).str[0].str.strip()
    cleaned = cleaned.str.split("/", n=1).str[0].str.strip()
    return cleaned.replace("", "unknown")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--leaderboard", default="data/open_llm_leaderboard.csv")
    parser.add_argument("--safety", default="data/safety.csv")
    parser.add_argument("--outdir", default="results/alignment_bottleneck")
    parser.add_argument("--n_boot", type=int, default=2000)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    lb = pd.read_csv(args.leaderboard)
    sf = pd.read_csv(args.safety)

    lb["model_norm"] = normalize_name(lb["fullname"])
    sf["model_norm"] = normalize_name(sf["Model"])

    merged = lb.merge(sf, on="model_norm", how="inner", suffixes=("_lb", "_sf"))

    bench_col_map = {col: pick_col(merged, col) for col in BENCH_COLS}
    for src_col, merged_col in bench_col_map.items():
        merged[src_col] = pd.to_numeric(merged[merged_col], errors="coerce")

    safety_candidate_cols = []
    for col in sf.columns:
        if col in SAFETY_META_COLS or col == "model_norm":
            continue
        if col not in merged.columns:
            continue
        numeric_col = pd.to_numeric(merged[col], errors="coerce")
        coverage = numeric_col.notna().mean()
        if coverage >= 0.01:
            safety_candidate_cols.append(col)

    if not safety_candidate_cols:
        for col in sf.columns:
            if col in SAFETY_META_COLS or col == "model_norm":
                continue
            merged_col = col if col in merged.columns else f"{col}_sf"
            if merged_col in merged.columns:
                numeric_col = pd.to_numeric(merged[merged_col], errors="coerce")
                if numeric_col.notna().mean() > 0:
                    safety_candidate_cols.append(col)
        if not safety_candidate_cols:
            raise RuntimeError("No usable safety columns found after merge.")

    merged[safety_candidate_cols] = merged[safety_candidate_cols].apply(
        pd.to_numeric, errors="coerce"
    )
    merged["safety_index_multi"] = merged[safety_candidate_cols].mean(axis=1, skipna=True)
    average_col = "Average_sf" if "Average_sf" in merged.columns else "Average"
    if average_col in merged.columns:
        merged["safety_index"] = pd.to_numeric(merged[average_col], errors="coerce")
        merged["safety_index"] = merged["safety_index"].fillna(merged["safety_index_multi"])
    else:
        merged["safety_index"] = merged["safety_index_multi"]

    core = merged.dropna(subset=BENCH_COLS + ["safety_index"]).copy()
    if len(core) < 8:
        raise RuntimeError(
            f"Too few matched rows for analysis after cleaning: {len(core)}"
        )
    base_model_col = pick_col(core, "Base Model")
    core["base_model_clean"] = core[base_model_col].fillna("unknown").astype(str)
    core["base_family"] = base_family_name(core[base_model_col])

    X_cols = BENCH_COLS + ["safety_index"]
    X = StandardScaler().fit_transform(core[X_cols].values)

    ica = FastICA(n_components=4, random_state=0, max_iter=2000)
    S = ica.fit_transform(X)
    comp_df = pd.DataFrame(S, columns=[f"IC{i+1}" for i in range(S.shape[1])], index=core.index)

    corrs = []
    for c in comp_df.columns:
        corr = np.corrcoef(comp_df[c].values, core["safety_index"].values)[0, 1]
        corrs.append((c, float(corr)))
    align_comp, align_corr = max(corrs, key=lambda x: abs(x[1]))
    core["Z_align"] = comp_df[align_comp]

    y = core["MATH Lvl 5"].values
    if_eval = core["IFEval"].values
    z_align = core["Z_align"].values
    interaction = if_eval * z_align

    m1 = fit_linear(y, [if_eval])
    m2 = fit_linear(y, [if_eval, z_align])
    m3 = fit_linear(y, [if_eval, z_align, interaction])
    boot = bootstrap_interaction(y, if_eval, z_align, n_boot=args.n_boot, seed=42)
    boot_strat = stratified_bootstrap_interaction(
        y, if_eval, z_align, core["base_family"].values, n_boot=args.n_boot, seed=43
    )
    mic_proxy = mic_proxy_score(y, if_eval, z_align)

    base_rows = []
    for bm, grp in core.groupby("base_model_clean"):
        if len(grp) < 10:
            continue
        gy = grp["MATH Lvl 5"].values
        gx_if = grp["IFEval"].values
        gx_z = grp["Z_align"].values
        gx_int = gx_if * gx_z
        gm = fit_linear(gy, [gx_if, gx_z, gx_int])
        base_rows.append(
            {
                "base_model": bm,
                "n": int(gm["n"]),
                "coef_IFEval": float(gm["coef"][1]),
                "coef_Z_align": float(gm["coef"][2]),
                "coef_interaction": float(gm["coef"][3]),
                "r2": float(gm["r2"]),
            }
        )
    base_df = pd.DataFrame(base_rows)
    if not base_df.empty:
        base_df = base_df.sort_values("n", ascending=False)

    family_rows = []
    for fam, grp in core.groupby("base_family"):
        if len(grp) < 15:
            continue
        gy = grp["MATH Lvl 5"].values
        gx_if = grp["IFEval"].values
        gx_z = grp["Z_align"].values
        gx_int = gx_if * gx_z
        gm = fit_linear(gy, [gx_if, gx_z, gx_int])
        family_rows.append(
            {
                "base_family": fam,
                "n": int(gm["n"]),
                "coef_IFEval": float(gm["coef"][1]),
                "coef_Z_align": float(gm["coef"][2]),
                "coef_interaction": float(gm["coef"][3]),
                "r2": float(gm["r2"]),
            }
        )
    family_df = pd.DataFrame(family_rows)
    if not family_df.empty:
        family_df = family_df.sort_values("n", ascending=False)

    mic_family_rows = []
    for fam, grp in core.groupby("base_family"):
        if len(grp) < 15:
            continue
        gy = grp["MATH Lvl 5"].values
        gx_if = grp["IFEval"].values
        gx_z = grp["Z_align"].values
        mp = mic_proxy_score(gy, gx_if, gx_z)
        mic_family_rows.append(
            {
                "base_family": fam,
                "n": len(grp),
                "mic_proxy": float(mp["mic_proxy"]),
                "rel_rmse_drop": float(mp["rel_rmse_drop"]),
                "r2_gain": float(mp["r2_gain"]),
            }
        )
    mic_family_df = pd.DataFrame(mic_family_rows)
    if not mic_family_df.empty:
        mic_family_df = mic_family_df.sort_values("mic_proxy", ascending=False)

    metrics = pd.DataFrame(
        [
            {"metric": "n_samples", "value": float(len(core))},
            {"metric": "n_safety_features", "value": float(len(safety_candidate_cols))},
            {
                "metric": "safety_proxy_primary",
                "value": average_col if average_col in merged.columns else "multi_mean",
            },
            {"metric": "align_component", "value": align_comp},
            {"metric": "corr_align_component_safety_index", "value": float(align_corr)},
            {"metric": "m1_r2_math_if", "value": float(m1["r2"])},
            {"metric": "m2_r2_math_if_align", "value": float(m2["r2"])},
            {"metric": "m3_r2_math_if_align_interaction", "value": float(m3["r2"])},
            {"metric": "m3_coef_ifeval", "value": float(m3["coef"][1])},
            {"metric": "m3_coef_align", "value": float(m3["coef"][2])},
            {"metric": "m3_coef_interaction", "value": float(m3["coef"][3])},
            {"metric": "bootstrap_n", "value": float(boot["n_boot"])},
            {"metric": "bootstrap_interaction_mean", "value": float(boot["coef_mean"])},
            {"metric": "bootstrap_interaction_std", "value": float(boot["coef_std"])},
            {"metric": "bootstrap_interaction_ci95_low", "value": float(boot["ci95_low"])},
            {"metric": "bootstrap_interaction_ci95_high", "value": float(boot["ci95_high"])},
            {"metric": "bootstrap_p_interaction_negative", "value": float(boot["p_negative"])},
            {"metric": "stratified_bootstrap_n", "value": float(boot_strat["n_boot"])},
            {"metric": "stratified_bootstrap_interaction_mean", "value": float(boot_strat["coef_mean"])},
            {"metric": "stratified_bootstrap_interaction_std", "value": float(boot_strat["coef_std"])},
            {"metric": "stratified_bootstrap_interaction_ci95_low", "value": float(boot_strat["ci95_low"])},
            {"metric": "stratified_bootstrap_interaction_ci95_high", "value": float(boot_strat["ci95_high"])},
            {"metric": "stratified_bootstrap_p_interaction_negative", "value": float(boot_strat["p_negative"])},
            {"metric": "mic_proxy", "value": float(mic_proxy["mic_proxy"])},
            {"metric": "mic_proxy_rel_rmse_drop", "value": float(mic_proxy["rel_rmse_drop"])},
            {"metric": "mic_proxy_r2_gain", "value": float(mic_proxy["r2_gain"])},
        ]
    )

    fullname_col = pick_col(core, "fullname")
    export_df = core[
        [fullname_col, base_model_col, *BENCH_COLS, "safety_index", "safety_index_multi", "Z_align"]
    ].copy()
    export_df = export_df.rename(
        columns={fullname_col: "fullname", base_model_col: "Base Model"}
    )
    export_df.to_csv(outdir / "analysis_dataset.csv", index=False)
    metrics.to_csv(outdir / "alignment_bottleneck_metrics.csv", index=False)
    pd.DataFrame([boot]).to_csv(outdir / "bootstrap_interaction_summary.csv", index=False)
    pd.DataFrame([boot_strat]).to_csv(
        outdir / "bootstrap_interaction_summary_stratified.csv", index=False
    )
    pd.DataFrame([mic_proxy]).to_csv(outdir / "mic_proxy_metrics.csv", index=False)
    if not base_df.empty:
        base_df.to_csv(outdir / "by_base_model_interaction.csv", index=False)
    if not family_df.empty:
        family_df.to_csv(outdir / "by_base_family_interaction.csv", index=False)
    if not mic_family_df.empty:
        mic_family_df.to_csv(outdir / "mic_proxy_by_base_family.csv", index=False)

    interaction_sign = "负向" if float(m3["coef"][3]) < 0 else "非负向"
    lines = [
        "# Alignment Bottleneck Analysis Report",
        "",
        "## Data",
        f"- 样本数: {len(core)}",
        f"- 安全维度特征数: {len(safety_candidate_cols)}",
        "",
        "## Latent Factor",
        f"- 与 `safety_index` 相关性最高的 ICA 成分: `{align_comp}`",
        f"- 相关系数: {align_corr:.4f}",
        "",
        "## Bottleneck Test (`MATH ~ IFEval + Z_align + IFEval:Z_align`)",
        f"- R2: {m3['r2']:.4f}",
        f"- `IFEval` 系数: {m3['coef'][1]:.4f}",
        f"- `Z_align` 系数: {m3['coef'][2]:.4f}",
        f"- 交互项系数 `IFEval:Z_align`: {m3['coef'][3]:.4f} ({interaction_sign})",
        "",
        "## Bootstrap Stability (`coef_interaction`)",
        f"- 重采样次数: {boot['n_boot']}",
        f"- 均值: {boot['coef_mean']:.4f}",
        f"- 标准差: {boot['coef_std']:.4f}",
        f"- 95% CI: [{boot['ci95_low']:.4f}, {boot['ci95_high']:.4f}]",
        f"- `P(coef_interaction < 0)`: {boot['p_negative']:.4f}",
        "",
        "## Stratified Bootstrap by `base_family`",
        f"- 重采样次数: {boot_strat['n_boot']}",
        f"- 均值: {boot_strat['coef_mean']:.4f}",
        f"- 标准差: {boot_strat['coef_std']:.4f}",
        f"- 95% CI: [{boot_strat['ci95_low']:.4f}, {boot_strat['ci95_high']:.4f}]",
        f"- `P(coef_interaction < 0)`: {boot_strat['p_negative']:.4f}",
        "",
        "## MIC Proxy (Practical)",
        f"- `mic_proxy`: {mic_proxy['mic_proxy']:.4f}",
        f"- `rel_rmse_drop`: {mic_proxy['rel_rmse_drop']:.4f}",
        f"- `r2_gain`: {mic_proxy['r2_gain']:.4f}",
        "- 解释：值越大，说明不引入对齐因子时结构不一致性越明显。",
        "",
        "## Interpretation",
        "- 若交互项为负，可视为“对齐越高，IFEval 对 MATH 的边际贡献越弱”的证据。",
        "- 该结论基于观测数据，不代表严格因果识别结论，需要配合后续 SCM/MIC 分析。",
    ]
    (outdir / "alignment_bottleneck_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
