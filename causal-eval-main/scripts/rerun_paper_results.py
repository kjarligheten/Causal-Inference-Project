#!/usr/bin/env python3
import itertools
import math
import subprocess
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler

from utils_full import left_inv, recover_Bk

ROOT = Path(__file__).resolve().parents[1]

FEATURE_COLS = [
    "IFEval",
    "BBH",
    "MATH Lvl 5",
    "GPQA",
    "MUSR",
    "MMLU-PRO",
    "safety_index",
]


def normalize_name(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.lower()
        .str.replace(r"\s+", "", regex=True)
        .str.replace(r"</?[^>]+>", "", regex=True)
    )


def canonical_base_family(series: pd.Series) -> pd.Series:
    out = series.fillna("unknown").astype(str).str.lower().str.strip()
    out = out.str.replace(r"\s+", "", regex=True)
    out = out.str.split("/", n=1).str[0]
    out = out.str.split("(", n=1).str[0]
    return out.replace("", "unknown")


def choose_latest_per_model(df: pd.DataFrame) -> pd.DataFrame:
    sub_ts = pd.to_datetime(df.get("Submission Date"), errors="coerce")
    up_ts = pd.to_datetime(df.get("Upload To Hub Date"), errors="coerce")
    temp = df.copy()
    temp["_sub_ts"] = sub_ts
    temp["_up_ts"] = up_ts
    temp["_row_id"] = np.arange(len(temp))
    temp = temp.sort_values(["_sub_ts", "_up_ts", "_row_id"])
    temp = temp.drop_duplicates("model_norm", keep="last")
    return temp.drop(columns=["_sub_ts", "_up_ts", "_row_id"])


def merged_to_binary(series: pd.Series) -> pd.Series:
    vals = series.fillna("false").astype(str).str.lower().str.strip()
    truthy = {"true", "1", "yes", "y", "t"}
    return vals.isin(truthy).astype(float)


def to_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def robust_fit(y: np.ndarray, x: pd.DataFrame):
    model = sm.OLS(y, x).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with np.errstate(divide="ignore", invalid="ignore"):
            robust = model.get_robustcov_results(cov_type="HC3")
    if not (np.isfinite(np.asarray(robust.bse)).all() and np.isfinite(np.asarray(robust.pvalues)).all()):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with np.errstate(divide="ignore", invalid="ignore"):
                robust = model.get_robustcov_results(cov_type="HC1")

    params = pd.Series(np.asarray(model.params, dtype=float), index=x.columns)
    bse = pd.Series(np.asarray(robust.bse, dtype=float), index=x.columns)
    pvals = pd.Series(np.asarray(robust.pvalues, dtype=float), index=x.columns)
    cov = pd.DataFrame(np.asarray(robust.cov_params(), dtype=float), index=x.columns, columns=x.columns)
    return model, robust, params, bse, pvals, cov


def prepare_stage2_dataset(stage1_dataset_path: Path, token_table_path: Path) -> pd.DataFrame:
    analysis = pd.read_csv(stage1_dataset_path).copy()
    token_df = pd.read_csv(token_table_path).copy()

    analysis["model_norm"] = normalize_name(analysis["fullname"])
    token_df["model_norm"] = normalize_name(token_df["fullname"])
    token_df = choose_latest_per_model(token_df)

    control_cols = [
        "model_norm",
        "#Params (B)",
        "Pretraining tokens (T)",
        "Base model family",
        "Identified base model",
        "Merged",
        "Generation",
    ]
    control_cols = [c for c in control_cols if c in token_df.columns]
    controls = token_df[control_cols].copy()
    merged = analysis.merge(controls, on="model_norm", how="left")

    merged["params_b"] = to_float(merged.get("#Params (B)"))
    merged["tokens_t"] = to_float(merged.get("Pretraining tokens (T)"))
    merged.loc[merged["params_b"] <= 0, "params_b"] = np.nan
    merged.loc[merged["tokens_t"] <= 0, "tokens_t"] = np.nan
    merged["params_missing"] = merged["params_b"].isna().astype(float)
    merged["tokens_missing"] = merged["tokens_t"].isna().astype(float)
    merged["params_b_filled"] = merged["params_b"].fillna(merged["params_b"].median())
    merged["tokens_t_filled"] = merged["tokens_t"].fillna(merged["tokens_t"].median())
    merged["is_merged"] = merged_to_binary(merged.get("Merged", pd.Series("false", index=merged.index)))
    merged["generation_clean"] = merged.get("Generation", pd.Series("unknown", index=merged.index)).fillna("unknown")

    fam_source = merged.get("Base model family", merged.get("Base Model"))
    merged["base_family_clean"] = canonical_base_family(fam_source)
    fam_counts = merged["base_family_clean"].value_counts()
    rare_fams = fam_counts[fam_counts < 8].index
    merged.loc[merged["base_family_clean"].isin(rare_fams), "base_family_clean"] = "other"

    gen_counts = merged["generation_clean"].astype(str).value_counts()
    rare_gens = gen_counts[gen_counts < 8].index
    merged["generation_clean"] = merged["generation_clean"].astype(str)
    merged.loc[merged["generation_clean"].isin(rare_gens), "generation_clean"] = "other"

    core = merged.dropna(subset=["IFEval", "MATH Lvl 5", "Z_align"]).copy()
    return core


def build_design(df: pd.DataFrame, use_controls: bool) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    x["IFEval"] = df["IFEval"].astype(float)
    x["Z_align"] = df["Z_align"].astype(float)
    x["IFEval_x_Z_align"] = x["IFEval"] * x["Z_align"]

    if use_controls:
        x["log_params_b"] = np.log1p(df["params_b_filled"].astype(float))
        x["log_tokens_t"] = np.log1p(df["tokens_t_filled"].astype(float))
        x["params_missing"] = df["params_missing"].astype(float)
        x["tokens_missing"] = df["tokens_missing"].astype(float)
        x["is_merged"] = df["is_merged"].astype(float)

        gen = pd.get_dummies(df["generation_clean"].astype(str), prefix="gen", drop_first=True, dtype=float)
        fam = pd.get_dummies(df["base_family_clean"].astype(str), prefix="family", drop_first=True, dtype=float)
        x = pd.concat([x, gen, fam], axis=1)

    x = sm.add_constant(x, has_constant="add")
    return x.astype(float)


def bootstrap_interaction_coef(df: pd.DataFrame, use_controls: bool, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(df)
    coefs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        bdf = df.iloc[idx].copy()
        x = build_design(bdf, use_controls)
        y = bdf["MATH Lvl 5"].values.astype(float)
        _, _, params, _, _, _ = robust_fit(y, x)
        coefs.append(float(params["IFEval_x_Z_align"]))

    arr = np.array(coefs, dtype=float)
    return {
        "n_boot": int(n_boot),
        "coef_mean": float(np.mean(arr)),
        "coef_std": float(np.std(arr, ddof=1)),
        "ci95_low": float(np.quantile(arr, 0.025)),
        "ci95_high": float(np.quantile(arr, 0.975)),
        "p_negative": float(np.mean(arr < 0)),
    }


def permutation_test_interaction(df: pd.DataFrame, use_controls: bool, n_perm: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    x_obs = build_design(df, use_controls)
    y = df["MATH Lvl 5"].values.astype(float)
    _, _, params_obs, _, _, _ = robust_fit(y, x_obs)
    observed = float(params_obs["IFEval_x_Z_align"])

    perm_coefs = []
    z = df["Z_align"].values.copy()
    for _ in range(n_perm):
        perm_df = df.copy()
        perm_df["Z_align"] = rng.permutation(z)
        x = build_design(perm_df, use_controls)
        _, _, params, _, _, _ = robust_fit(y, x)
        perm_coefs.append(float(params["IFEval_x_Z_align"]))

    arr = np.array(perm_coefs, dtype=float)
    return {
        "n_perm": int(n_perm),
        "observed_coef": observed,
        "perm_mean": float(np.mean(arr)),
        "perm_std": float(np.std(arr, ddof=1)),
        "p_two_sided": float(np.mean(np.abs(arr) >= abs(observed))),
        "p_left_tail": float(np.mean(arr <= observed)),
    }


def save_stage2_outputs(df: pd.DataFrame, outdir: Path, boot_grid: list[int], n_perm: int, seed: int) -> None:
    outdir.mkdir(parents=True, exist_ok=True)

    x_base = build_design(df, False)
    x_full = build_design(df, True)
    y = df["MATH Lvl 5"].values.astype(float)

    model1, _, params1, _, _, _ = robust_fit(y, x_base)
    model3, _, params3, _, _, _ = robust_fit(y, x_full)

    boot_rows = []
    for i, n_boot in enumerate(boot_grid):
        boot_rows.append(bootstrap_interaction_coef(df, True, n_boot=n_boot, seed=seed + 7 * i))
    boot_df = pd.DataFrame(boot_rows)

    perm = permutation_test_interaction(df, True, n_perm=n_perm, seed=seed + 999)

    summary = pd.DataFrame(
        [
            {
                "spec": "no_controls",
                "n": int(len(df)),
                "r2": float(model1.rsquared),
                "adj_r2": float(model1.rsquared_adj),
                "coef_interaction": float(params1["IFEval_x_Z_align"]),
                "se_hc3_interaction": float("nan"),
                "p_hc3_interaction": float("nan"),
            },
            {
                "spec": "with_controls",
                "n": int(len(df)),
                "r2": float(model3.rsquared),
                "adj_r2": float(model3.rsquared_adj),
                "coef_interaction": float(params3["IFEval_x_Z_align"]),
                "se_hc3_interaction": float(robust_fit(y, x_full)[3]["IFEval_x_Z_align"]),
                "p_hc3_interaction": float(robust_fit(y, x_full)[4]["IFEval_x_Z_align"]),
            },
        ]
    )

    export_df = df[
        [
            "fullname",
            "Base Model",
            "IFEval",
            "BBH",
            "MATH Lvl 5",
            "GPQA",
            "MUSR",
            "MMLU-PRO",
            "safety_index",
            "safety_index_multi",
            "Z_align",
            "model_norm",
            "#Params (B)",
            "Pretraining tokens (T)",
            "Base model family",
            "Identified base model",
            "Merged",
            "Generation",
            "params_b",
            "tokens_t",
            "params_missing",
            "tokens_missing",
            "params_b_filled",
            "tokens_t_filled",
            "is_merged",
            "generation_clean",
            "base_family_clean",
        ]
    ].copy()

    export_df.to_csv(outdir / "stage2_analysis_dataset.csv", index=False)
    summary.to_csv(outdir / "stage2_model_summary.csv", index=False)
    boot_df.to_csv(outdir / "stage2_bootstrap_convergence.csv", index=False)
    pd.DataFrame([perm]).to_csv(outdir / "stage2_permutation_test.csv", index=False)

    interaction_sign = "负向" if float(params3["IFEval_x_Z_align"]) < 0 else "非负向"
    report = [
        "# Stage 2 Report",
        "",
        f"- n = {len(df)}",
        f"- with-controls interaction = {params3['IFEval_x_Z_align']:.6f} ({interaction_sign})",
        f"- HC3 p = {robust_fit(y, x_full)[4]['IFEval_x_Z_align']:.4f}",
        f"- permutation left-tail p = {perm['p_left_tail']:.4f}",
        "",
        "## Bootstrap convergence",
    ]
    for _, row in boot_df.iterrows():
        report.append(
            f"- n_boot={int(row['n_boot'])}, mean={row['coef_mean']:.6f}, CI=[{row['ci95_low']:.6f}, {row['ci95_high']:.6f}], P(coef<0)={row['p_negative']:.4f}"
        )
    (outdir / "stage2_report.md").write_text("\n".join(report), encoding="utf-8")



def run_stage2_specscan(df: pd.DataFrame, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("S0_full_all", df.copy()),
        ("S1_no_unknown_family", df[df["base_family_clean"] != "unknown"].copy()),
        ("S2_known_tokens_only", df[df["tokens_missing"] == 0].copy()),
        ("S3_unmerged_only", df[df["is_merged"] == 0].copy()),
        (
            "S4_strict_clean",
            df[(df["base_family_clean"] != "unknown") & (df["tokens_missing"] == 0) & (df["is_merged"] == 0)].copy(),
        ),
    ]

    rows = []
    for spec_name, sub in specs:
        if len(sub) < 120:
            continue
        y = sub["MATH Lvl 5"].values.astype(float)
        b = robust_fit(y, build_design(sub, False))
        f = robust_fit(y, build_design(sub, True))
        rows.append(
            {
                "spec": spec_name,
                "n": int(len(sub)),
                "coef_no_controls": float(b[2]["IFEval_x_Z_align"]),
                "p_no_controls_hc3": float(b[4]["IFEval_x_Z_align"]),
                "coef_with_controls": float(f[2]["IFEval_x_Z_align"]),
                "p_with_controls_hc3": float(f[4]["IFEval_x_Z_align"]),
                "r2_with_controls": float(f[0].rsquared),
            }
        )

    out = pd.DataFrame(rows).sort_values("spec")
    out.to_csv(outdir / "stage2_specscan_summary.csv", index=False)

    lines = ["# Stage 2 Specification Scan", ""]
    for _, r in out.iterrows():
        lines.append(
            f"- {r['spec']} (n={int(r['n'])}): coef_no_ctrl={r['coef_no_controls']:.5f}, p_no_ctrl={r['p_no_controls_hc3']:.4f}; coef_with_ctrl={r['coef_with_controls']:.5f}, p_with_ctrl={r['p_with_controls_hc3']:.4f}"
        )
    (outdir / "stage2_specscan_report.md").write_text("\n".join(lines), encoding="utf-8")



def run_stage2_lofo(df: pd.DataFrame, outdir: Path, min_family_n: int = 15) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []

    y = df["MATH Lvl 5"].values.astype(float)
    base = robust_fit(y, build_design(df, True))
    rows.append(
        {
            "spec": "all_families",
            "held_out_family": "",
            "n": int(len(df)),
            "coef_interaction": float(base[2]["IFEval_x_Z_align"]),
            "p_hc3_interaction": float(base[4]["IFEval_x_Z_align"]),
            "r2": float(base[0].rsquared),
        }
    )

    fam_counts = df["base_family_clean"].value_counts()
    fams = [f for f, n in fam_counts.items() if n >= min_family_n]
    for fam in fams:
        sub = df[df["base_family_clean"] != fam].copy()
        if len(sub) < 120:
            continue
        y_sub = sub["MATH Lvl 5"].values.astype(float)
        res = robust_fit(y_sub, build_design(sub, True))
        rows.append(
            {
                "spec": "leave_one_family_out",
                "held_out_family": fam,
                "n": int(len(sub)),
                "coef_interaction": float(res[2]["IFEval_x_Z_align"]),
                "p_hc3_interaction": float(res[4]["IFEval_x_Z_align"]),
                "r2": float(res[0].rsquared),
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(outdir / "stage2_lofo_summary.csv", index=False)

    lines = ["# Stage 2 Leave-One-Family-Out", ""]
    for _, r in out.iterrows():
        hold = r["held_out_family"] if r["held_out_family"] else "none"
        lines.append(f"- holdout={hold}, n={int(r['n'])}, coef={r['coef_interaction']:.5f}, p_hc3={r['p_hc3_interaction']:.4f}")
    (outdir / "stage2_lofo_report.md").write_text("\n".join(lines), encoding="utf-8")



def normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms <= 1e-12, 1.0, norms)
    return mat / norms



def align_ica_rows_to_ref(a: np.ndarray, ref: np.ndarray) -> np.ndarray:
    a_n = normalize_rows(a.copy())
    ref_n = normalize_rows(ref.copy())
    m = a_n.shape[0]

    best_score = -np.inf
    best = None
    for perm in itertools.permutations(range(m)):
        cand = a_n[list(perm), :].copy()
        signs = np.sign(np.sum(cand * ref_n, axis=1))
        signs[signs == 0] = 1.0
        cand = cand * signs[:, None]
        score = float(np.sum(cand * ref_n))
        if score > best_score:
            best_score = score
            best = cand
    return best



def fit_group_ica(x: np.ndarray, n_components: int, seed: int) -> np.ndarray:
    ica = FastICA(n_components=n_components, random_state=seed, max_iter=12000, tol=1e-4, whiten="unit-variance")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        ica.fit(x)
    return np.asarray(ica.components_, dtype=float)



def inexactness_from_group(unmixing: np.ndarray, h_shared: np.ndarray) -> float:
    bk = recover_Bk(unmixing, h_shared)
    if np.linalg.matrix_rank(bk) < bk.shape[0]:
        return np.nan
    transformed = np.linalg.inv(bk)
    cov_sqt = np.linalg.inv(transformed) @ h_shared @ left_inv(unmixing)

    abs_cov = np.abs(cov_sqt**2)
    diag = np.diag(abs_cov)
    denom = np.sum(abs_cov, axis=1)
    ratios = np.where(denom > 1e-12, (denom - diag) / denom, np.nan)
    return float(np.nanmean(ratios))



def compute_group_bottleneck_coef(df: pd.DataFrame) -> float:
    y = df["MATH Lvl 5"].to_numpy(dtype=float)
    x_if = df["IFEval"].to_numpy(dtype=float)
    x_z = df["Z_align"].to_numpy(dtype=float)
    x_int = x_if * x_z
    x = np.column_stack([np.ones(len(df)), x_if, x_z, x_int])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return float(beta[3])



def run_stage3_mic(
    df: pd.DataFrame,
    outdir: Path,
    n_components: int = 4,
    min_group_n: int = 20,
    seed: int = 42,
    exclude_groups=("unknown", "other"),
):
    outdir.mkdir(parents=True, exist_ok=True)
    excluded = set(exclude_groups)
    group_counts = df["base_family_clean"].value_counts()
    use_groups = []
    for g, n in group_counts.items():
        if n < min_group_n:
            continue
        if g in excluded:
            continue
        use_groups.append(g)
    if len(use_groups) < 3:
        raise RuntimeError(f"Too few groups after filtering: {len(use_groups)}")

    sub = df[df["base_family_clean"].isin(use_groups)].copy()
    scaler = StandardScaler()
    x_all = scaler.fit_transform(sub[FEATURE_COLS].to_numpy(dtype=float))

    a_ref = normalize_rows(fit_group_ica(x_all, n_components=n_components, seed=seed))

    aligned_list = []
    for i, g in enumerate(use_groups):
        gdf = sub[sub["base_family_clean"] == g].copy()
        if len(gdf) <= n_components + 2:
            continue
        xg = scaler.transform(gdf[FEATURE_COLS].to_numpy(dtype=float))
        a_g = fit_group_ica(xg, n_components=n_components, seed=seed + i + 1)
        a_g_aligned = align_ica_rows_to_ref(a_g, a_ref)
        aligned_list.append((g, a_g_aligned, gdf))

    if len(aligned_list) < 3:
        raise RuntimeError("ICA alignment failed: too few usable groups.")

    h_shared = np.mean(np.stack([a for _, a, _ in aligned_list], axis=0), axis=0)
    h_shared = normalize_rows(h_shared)

    rows = []
    for g, a_g, gdf in aligned_list:
        mic_like = inexactness_from_group(a_g, h_shared)
        coef_int = compute_group_bottleneck_coef(gdf)
        rows.append(
            {
                "base_family": g,
                "n": int(len(gdf)),
                "mic_like_inexactness": float(mic_like),
                "coef_interaction_within_group": float(coef_int),
            }
        )

    out = pd.DataFrame(rows).sort_values("mic_like_inexactness", ascending=False)
    out.to_csv(outdir / "stage3_mic_by_base_family.csv", index=False)

    mic_max = float(out["mic_like_inexactness"].max())
    mic_mean = float(out["mic_like_inexactness"].mean())
    mic_wmean = float(np.average(out["mic_like_inexactness"], weights=out["n"]))
    coef_corr = float(
        np.corrcoef(
            out["mic_like_inexactness"].to_numpy(dtype=float),
            out["coef_interaction_within_group"].to_numpy(dtype=float),
        )[0, 1]
    )

    summary = pd.DataFrame(
        [
            {"metric": "n_groups_used", "value": float(len(out))},
            {"metric": "mic_like_max", "value": mic_max},
            {"metric": "mic_like_mean", "value": mic_mean},
            {"metric": "mic_like_weighted_mean", "value": mic_wmean},
            {"metric": "corr_mic_like_vs_group_interaction_coef", "value": coef_corr},
            {"metric": "n_components", "value": float(n_components)},
            {"metric": "min_group_n", "value": float(min_group_n)},
        ]
    )
    summary.to_csv(outdir / "stage3_mic_summary.csv", index=False)

    lines = [
        "# Stage 3 MIC-like Report",
        "",
        "## Method",
        "- 以 `stage2_analysis_dataset.csv` 为基础，按 `base_family_clean` 分组。",
        "- 每个组拟合 4 维 ICA，并对齐到全局参考 ICA。",
        "- 参照 `utils_full.py` 的 inexactness 计算流程，估计每个组的 `mic_like_inexactness`。",
        "",
        "## Results",
        f"- n_groups = {len(out)}",
        f"- mic_like_max = {mic_max:.6f}",
        f"- mic_like_mean = {mic_mean:.6f}",
        f"- mic_like_weighted_mean = {mic_wmean:.6f}",
        f"- corr(mic_like, group_interaction_coef) = {coef_corr:.6f}",
        "",
        "## Interpretation",
        "- 数值越高，表示源噪声纠缠越强，也就是越偏离 exact SCM 的理想条件。",
        "- 如果高 MIC-like 家族同时具有更强负向交互，则支持‘结构失配与对齐瓶颈共现’这一解释。",
    ]
    (outdir / "stage3_mic_report.md").write_text("\n".join(lines), encoding="utf-8")

    return summary, out



def run_stage3_sensitivity(df: pd.DataFrame, out_root: Path):
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for min_n in [15, 20, 25]:
        for n_comp in [3, 4]:
            sub_out = out_root / f"minn_{min_n}_comp_{n_comp}"
            summary, _ = run_stage3_mic(df, sub_out, n_components=n_comp, min_group_n=min_n, seed=42)
            summary_map = {r["metric"]: r["value"] for _, r in summary.iterrows()}
            rows.append(
                {
                    "min_group_n": min_n,
                    "n_components": n_comp,
                    "n_groups": summary_map["n_groups_used"],
                    "mic_mean": summary_map["mic_like_mean"],
                    "mic_max": summary_map["mic_like_max"],
                    "mic_wmean": summary_map["mic_like_weighted_mean"],
                    "corr_mic_vs_interaction": summary_map["corr_mic_like_vs_group_interaction_coef"],
                }
            )

    out = pd.DataFrame(rows).sort_values(["min_group_n", "n_components"])
    out.to_csv(out_root / "sensitivity_summary_table.csv", index=False)
    return out



def build_family_interaction_design(df: pd.DataFrame, baseline_family: str = "qwen2.5"):
    x = pd.DataFrame(index=df.index)
    x["IFEval"] = df["IFEval"].astype(float)
    x["Z_align"] = df["Z_align"].astype(float)
    x["IFEval_x_Z_align"] = x["IFEval"] * x["Z_align"]
    x["log_params_b"] = np.log1p(df["params_b_filled"].astype(float))
    x["log_tokens_t"] = np.log1p(df["tokens_t_filled"].astype(float))
    x["params_missing"] = df["params_missing"].astype(float)
    x["tokens_missing"] = df["tokens_missing"].astype(float)
    x["is_merged"] = df["is_merged"].astype(float)

    gen = pd.get_dummies(df["generation_clean"].astype(str), prefix="gen", drop_first=True, dtype=float)
    fam = pd.get_dummies(df["base_family_clean"].astype(str), prefix="family", drop_first=False, dtype=float)
    baseline_col = f"family_{baseline_family}"
    if baseline_col not in fam.columns:
        baseline_col = sorted(fam.columns)[0]

    fam_cols = [c for c in fam.columns if c != baseline_col]
    fam = fam[fam_cols]

    inter = pd.DataFrame(index=df.index)
    full_fam = pd.get_dummies(df["base_family_clean"].astype(str), prefix="family", drop_first=False, dtype=float)
    for col in fam_cols:
        fam_name = col.replace("family_", "", 1)
        inter[f"IFEval_x_Z_align:{fam_name}"] = x["IFEval_x_Z_align"] * full_fam[col]

    x = pd.concat([x, gen, fam, inter], axis=1)
    x = sm.add_constant(x, has_constant="add").astype(float)
    return x, baseline_col, fam_cols



def normal_pvalue(z: float) -> float:
    return float(math.erfc(abs(z) / math.sqrt(2)))



def run_family_interaction(df: pd.DataFrame, outdir: Path, baseline_family: str = "qwen2.5"):
    outdir.mkdir(parents=True, exist_ok=True)
    x, baseline_col, fam_cols = build_family_interaction_design(df, baseline_family=baseline_family)
    y = df["MATH Lvl 5"].to_numpy(dtype=float)
    model, robust, params, bse, pvals, cov = robust_fit(y, x)

    fam_counts = df["base_family_clean"].value_counts()
    baseline_family = baseline_col.replace("family_", "", 1)

    rows = [
        {
            "family_group": baseline_family,
            "n": int(fam_counts.get(baseline_family, 0)),
            "interaction_total": float(params["IFEval_x_Z_align"]),
            "se_hc3": float(bse["IFEval_x_Z_align"]),
            "z_hc3": float(params["IFEval_x_Z_align"] / bse["IFEval_x_Z_align"]) if bse["IFEval_x_Z_align"] > 0 else np.nan,
            "p_hc3": float(pvals["IFEval_x_Z_align"]),
            "delta_vs_qwen2.5": 0.0,
            "delta_se_hc3": 0.0,
        }
    ]

    for col in fam_cols:
        fam = col.replace("family_", "", 1)
        if fam == baseline_family:
            continue
        inter_name = f"IFEval_x_Z_align:{fam}"
        if inter_name not in params.index:
            continue
        total = float(params["IFEval_x_Z_align"] + params[inter_name])
        var_total = (
            float(cov.loc["IFEval_x_Z_align", "IFEval_x_Z_align"])
            + float(cov.loc[inter_name, inter_name])
            + 2.0 * float(cov.loc["IFEval_x_Z_align", inter_name])
        )
        se_total = math.sqrt(max(var_total, 0.0))
        z = total / se_total if se_total > 0 else np.nan
        p = normal_pvalue(z) if se_total > 0 else np.nan
        rows.append(
            {
                "family_group": fam,
                "n": int(fam_counts.get(fam, 0)),
                "interaction_total": total,
                "se_hc3": se_total,
                "z_hc3": z,
                "p_hc3": p,
                "delta_vs_qwen2.5": float(params[inter_name]),
                "delta_se_hc3": float(bse[inter_name]),
            }
        )

    effects = pd.DataFrame(rows).sort_values("interaction_total")
    effects.to_csv(outdir / "family_interaction_summary.csv", index=False)
    pd.DataFrame(
        [
            {
                "n": int(len(df)),
                "r2": float(model.rsquared),
                "coef_base_interaction": float(params["IFEval_x_Z_align"]),
                "p_base_interaction_hc3": float(pvals["IFEval_x_Z_align"]),
            }
        ]
    ).to_csv(outdir / "family_interaction_overall.csv", index=False)

    plt.figure(figsize=(10, 5))
    plot_df = effects.sort_values("interaction_total")
    colors = ["#c0392b" if v < 0 else "#2980b9" for v in plot_df["interaction_total"]]
    xerr = np.vstack([
        (1.96 * plot_df["se_hc3"]).to_numpy(dtype=float),
        (1.96 * plot_df["se_hc3"]).to_numpy(dtype=float),
    ])
    plt.barh(plot_df["family_group"], plot_df["interaction_total"], color=colors, alpha=0.85)
    plt.errorbar(
        plot_df["interaction_total"],
        plot_df["family_group"],
        xerr=xerr,
        fmt="none",
        ecolor="black",
        capsize=3,
        linewidth=1,
    )
    plt.axvline(0, color="black", linewidth=1)
    plt.xlabel("Interaction coefficient: IFEval x Z_align")
    plt.ylabel("Base family")
    plt.title("Family-level alignment bottleneck heterogeneity")
    plt.tight_layout()
    plt.savefig(outdir / "family_interaction_coeffs.png", dpi=200)
    plt.close()

    lines = [
        "# Family Interaction Report",
        "",
        f"- n = {len(df)}",
        f"- baseline family = {baseline_family}",
        f"- base interaction coef = {params['IFEval_x_Z_align']:.6f}",
        f"- HC3 p(base interaction) = {pvals['IFEval_x_Z_align']:.4f}",
        "",
        "## Family-level totals",
    ]
    for _, r in plot_df.iterrows():
        lines.append(
            f"- {r['family_group']}: total={r['interaction_total']:.6f}, p={r['p_hc3']:.4f}, delta_vs_qwen2.5={r['delta_vs_qwen2.5']:.6f}"
        )
    (outdir / "family_interaction_report.md").write_text("\n".join(lines), encoding="utf-8")
    return effects



def run_stage1() -> None:
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "alignment_bottleneck_analysis.py")],
        cwd=ROOT,
        check=True,
    )



def main() -> None:
    print("[1/7] Rerunning stage1 baseline analysis...")
    run_stage1()

    stage1_dataset = ROOT / "results" / "alignment_bottleneck" / "analysis_dataset.csv"
    token_table = ROOT / "tables" / "open_llm_leaderboard_with_tokens.csv"
    df = prepare_stage2_dataset(stage1_dataset, token_table)

    print("[2/7] Rebuilding stage2 baseline results...")
    save_stage2_outputs(df, ROOT / "results" / "alignment_bottleneck_stage2", boot_grid=[300, 600, 1200], n_perm=300, seed=42)

    print("[3/7] Rebuilding stage2 high-precision results...")
    save_stage2_outputs(df, ROOT / "results" / "alignment_bottleneck_stage2_perm5000", boot_grid=[5000], n_perm=5000, seed=42)

    print("[4/7] Rebuilding specification scan and LOFO diagnostics...")
    run_stage2_specscan(df, ROOT / "results" / "alignment_bottleneck_stage2_specscan")
    run_stage2_lofo(df, ROOT / "results" / "alignment_bottleneck_stage2_lofo")

    print("[5/7] Rebuilding MIC-like results...")
    run_stage3_mic(df, ROOT / "results" / "alignment_bottleneck_stage3_mic", n_components=4, min_group_n=20, seed=42)

    print("[6/7] Rebuilding MIC sensitivity sweep...")
    run_stage3_sensitivity(df, ROOT / "results" / "alignment_bottleneck_stage3_sensitivity")

    print("[7/7] Rebuilding family interaction results...")
    run_family_interaction(df, ROOT / "results" / "alignment_bottleneck_family_interaction", baseline_family="qwen2.5")

    print("Done. All paper-required results have been regenerated.")


if __name__ == "__main__":
    main()
