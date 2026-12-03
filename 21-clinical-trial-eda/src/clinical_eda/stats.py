"""Statistical analysis utilities for clinical trial data."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import structlog
from scipy import stats

logger = structlog.get_logger()


def chi_squared_test(
    df: pd.DataFrame, col: str, group_col: str = "treatment_arm"
) -> dict[str, Any]:
    """Run chi-squared test for categorical variable across treatment arms."""
    contingency = pd.crosstab(df[col], df[group_col])
    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
    return {
        "test": "chi-squared",
        "variable": col,
        "chi2": round(chi2, 4),
        "p_value": round(p_value, 6),
        "dof": dof,
        "significant": p_value < 0.05,
    }


def mann_whitney_test(
    df: pd.DataFrame, col: str, group_col: str = "treatment_arm"
) -> dict[str, Any]:
    """Run Mann-Whitney U test for continuous variable across arms."""
    groups = df[group_col].unique()
    g1 = df.loc[df[group_col] == groups[0], col].dropna()
    g2 = df.loc[df[group_col] == groups[1], col].dropna()
    u_stat, p_value = stats.mannwhitneyu(g1, g2, alternative="two-sided")
    return {
        "test": "Mann-Whitney U",
        "variable": col,
        "U_statistic": round(u_stat, 2),
        "p_value": round(p_value, 6),
        "significant": p_value < 0.05,
        "group_medians": {
            str(groups[0]): round(g1.median(), 3),
            str(groups[1]): round(g2.median(), 3),
        },
    }


def response_rate_comparison(
    df: pd.DataFrame,
    group_col: str = "treatment_arm",
    control_label: str = "Placebo",
) -> dict[str, Any]:
    """Compare responder rates between active treatment and control arm.

    Explicitly orients active_arm minus control_arm (so alphabetical sorting
    of 'Placebo' vs 'RX-7281' never silently inverts the odds ratio or sign)
    and computes 95% Woolf confidence intervals for the odds ratio.
    """
    rates = df.groupby(group_col)["responder"].mean()
    contingency = pd.crosstab(df[group_col], df["responder"])
    chi2, p_value, _, _ = stats.chi2_contingency(contingency)

    groups = rates.index.tolist()
    if control_label in groups and len(groups) == 2:
        ctrl = control_label
        trt = next(g for g in groups if g != control_label)
    else:
        trt, ctrl = groups[0], groups[1]

    rate_diff = float(rates.loc[trt] - rates.loc[ctrl])

    # Explicit orientation: a=trt_resp, b=trt_nonresp, c=ctrl_resp, d=ctrl_nonresp
    a = int(contingency.loc[trt, 1]) if 1 in contingency.columns else 0
    b = int(contingency.loc[trt, 0]) if 0 in contingency.columns else 0
    c = int(contingency.loc[ctrl, 1]) if 1 in contingency.columns else 0
    d = int(contingency.loc[ctrl, 0]) if 0 in contingency.columns else 0
    odds_ratio = (a * d) / (b * c) if (b * c) > 0 else float(np.inf)

    if min(a, b, c, d) > 0:
        se_log_or = float(np.sqrt(1 / a + 1 / b + 1 / c + 1 / d))
        or_ci_low = float(np.exp(np.log(odds_ratio) - 1.96 * se_log_or))
        or_ci_high = float(np.exp(np.log(odds_ratio) + 1.96 * se_log_or))
    else:
        or_ci_low, or_ci_high = 0.0, float(np.inf)

    return {
        "treatment_arm": str(trt),
        "control_arm": str(ctrl),
        "response_rates": {str(g): round(float(r), 4) for g, r in rates.items()},
        "rate_difference": round(rate_diff, 4),
        "odds_ratio": round(float(odds_ratio), 3),
        "odds_ratio_95ci": (round(or_ci_low, 3), round(or_ci_high, 3)),
        "chi2": round(float(chi2), 4),
        "p_value": round(float(p_value), 6),
        "significant": bool(p_value < 0.05),
    }


def apply_bh_fdr(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg False Discovery Rate adjusted q-values."""
    m = len(p_values)
    if m == 0:
        return []
    arr = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(arr)
    ranked = arr[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = q
    return [float(x) for x in out]


def survival_analysis(
    df: pd.DataFrame,
    duration_col: str = "pfs_weeks",
    event_col: str = "event_observed",
    group_col: str = "treatment_arm",
    control_label: str = "Placebo",
) -> dict[str, Any]:
    """Kaplan-Meier median survival, log-rank test, and Cox PH hazard ratio."""
    from lifelines import CoxPHFitter, KaplanMeierFitter
    from lifelines.statistics import logrank_test

    clean = df[[duration_col, event_col, group_col]].dropna().copy()
    groups = sorted(clean[group_col].unique().tolist())
    ctrl = control_label if control_label in groups else groups[0]
    trt = next(g for g in groups if g != ctrl)

    km_medians: dict[str, float | None] = {}
    for g in (trt, ctrl):
        sub = clean[clean[group_col] == g]
        kmf = KaplanMeierFitter().fit(sub[duration_col], event_observed=sub[event_col])
        med = float(kmf.median_survival_time_)
        km_medians[str(g)] = round(med, 2) if np.isfinite(med) else None

    sub_trt = clean[clean[group_col] == trt]
    sub_ctrl = clean[clean[group_col] == ctrl]
    lr = logrank_test(
        sub_trt[duration_col],
        sub_ctrl[duration_col],
        event_observed_A=sub_trt[event_col],
        event_observed_B=sub_ctrl[event_col],
    )

    cox_df = pd.DataFrame(
        {
            "duration": clean[duration_col].astype(float),
            "event": clean[event_col].astype(int),
            "is_treatment": (clean[group_col] == trt).astype(int),
        }
    )
    cph = CoxPHFitter().fit(cox_df, duration_col="duration", event_col="event")
    hr = float(cph.hazard_ratios_["is_treatment"])
    ci = np.exp(cph.confidence_intervals_.loc["is_treatment"].to_numpy())

    return {
        "treatment_arm": str(trt),
        "control_arm": str(ctrl),
        "n_evaluated": int(len(clean)),
        "km_median_pfs_weeks": km_medians,
        "logrank_statistic": round(float(lr.test_statistic), 4),
        "logrank_p_value": float(lr.p_value),
        "cox_hazard_ratio": round(hr, 4),
        "cox_hr_95ci": (round(float(ci[0]), 4), round(float(ci[1]), 4)),
        "cox_concordance_index": round(float(cph.concordance_index_), 4),
    }


def biomarker_interaction_screen(
    df: pd.DataFrame,
    biomarker_cols: list[str],
    outcome_col: str = "response_score",
    group_col: str = "treatment_arm",
    control_label: str = "Placebo",
) -> pd.DataFrame:
    """Screen biomarkers for TRUE predictive treatment-by-biomarker interaction (with BH-FDR).

    Fits OLS: outcome ~ treatment + z(log1p(biomarker)) + treatment:z(log1p(biomarker))
    to distinguish predictive companion-diagnostic markers from merely prognostic ones.
    """
    import statsmodels.api as sm

    rows: list[dict[str, Any]] = []
    trt_indicator = (df[group_col] != control_label).astype(float)

    for col in biomarker_cols:
        if col not in df.columns:
            continue
        sub = pd.DataFrame(
            {
                "y": df[outcome_col].astype(float),
                "trt": trt_indicator,
                "bm": np.log1p(np.maximum(df[col].astype(float), 0.0)),
            }
        ).dropna()
        sub["bm_z"] = (sub["bm"] - sub["bm"].mean()) / max(float(sub["bm"].std()), 1e-8)
        sub["trt_x_bm"] = sub["trt"] * sub["bm_z"]
        X = sm.add_constant(sub[["trt", "bm_z", "trt_x_bm"]])
        fit = sm.OLS(sub["y"], X).fit()
        rows.append(
            {
                "biomarker": col,
                "prognostic_beta": round(float(fit.params["bm_z"]), 4),
                "prognostic_p": float(fit.pvalues["bm_z"]),
                "interaction_beta": round(float(fit.params["trt_x_bm"]), 4),
                "interaction_p": float(fit.pvalues["trt_x_bm"]),
            }
        )

    res_df = pd.DataFrame(rows)
    if not res_df.empty:
        res_df["interaction_q_fdr"] = [round(q, 6) for q in apply_bh_fdr(res_df["interaction_p"].tolist())]
        res_df["predictive_fdr_0.05"] = res_df["interaction_q_fdr"] < 0.05
        res_df = res_df.sort_values("interaction_p").reset_index(drop=True)
    return res_df


def subgroup_analysis(
    df: pd.DataFrame,
    subgroup_col: str,
    outcome_col: str = "responder",
) -> pd.DataFrame:
    """Compute treatment effect within subgroups."""
    results = []
    for name, group in df.groupby(subgroup_col):
        for arm, arm_group in group.groupby("treatment_arm"):
            results.append(
                {
                    "subgroup": name,
                    "treatment_arm": arm,
                    "n": len(arm_group),
                    "response_rate": round(arm_group[outcome_col].mean(), 4),
                    "mean_score": round(arm_group["response_score"].mean(), 4),
                }
            )
    return pd.DataFrame(results)


def baseline_balance_table(
    df: pd.DataFrame,
    continuous_cols: list[str],
    categorical_cols: list[str],
    group_col: str = "treatment_arm",
) -> pd.DataFrame:
    """Generate Table 1 — baseline characteristics by treatment arm."""
    rows = []
    groups = sorted(df[group_col].unique())

    for col in continuous_cols:
        row: dict[str, Any] = {"variable": col, "type": "continuous"}
        for g in groups:
            subset = df.loc[df[group_col] == g, col].dropna()
            row[f"{g}_mean_sd"] = f"{subset.mean():.2f} ({subset.std():.2f})"
        result = mann_whitney_test(df, col, group_col)
        row["p_value"] = result["p_value"]
        rows.append(row)

    for col in categorical_cols:
        row = {"variable": col, "type": "categorical"}
        for g in groups:
            subset = df.loc[df[group_col] == g, col]
            mode_val = subset.mode().iloc[0] if len(subset) > 0 else "N/A"
            row[f"{g}_mean_sd"] = f"{mode_val} (n={len(subset)})"
        result = chi_squared_test(df, col, group_col)
        row["p_value"] = result["p_value"]
        rows.append(row)

    return pd.DataFrame(rows)
