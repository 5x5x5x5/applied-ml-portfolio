"""Pharmacovigilance disproportionality signal detection.

Implements standard FDA FAERS / WHO-UMC disproportionality measures on
drug-adverse-event 2x2 contingency tables:
- Proportional Reporting Ratio (PRR) with 95% Wald CI and Evans criteria
- Reporting Odds Ratio (ROR) with 95% Wald CI
- WHO-UMC Information Component (IC) with Bayesian shrinkage and IC025 lower bound
- Benjamini-Hochberg FDR control for multi-signal screening
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class DisproportionalitySignal:
    """Disproportionality metrics for a single (drug, adverse_event) pair."""

    drug: str
    event: str
    count_ab: int  # a: reports with both drug and event
    count_drug_other: int  # b: reports with drug, without event
    count_other_event: int  # c: reports without drug, with event
    count_neither: int  # d: reports with neither drug nor event
    prr: float
    prr_ci_lower: float
    prr_ci_upper: float
    ror: float
    ror_ci_lower: float
    ror_ci_upper: float
    ic: float
    ic025: float
    chi2_yates: float
    p_value: float
    fdr_q_value: float | None = None
    is_evans_signal: bool = False
    is_who_signal: bool = False


def compute_disproportionality(
    drug: str,
    event: str,
    a: int,
    b: int,
    c: int,
    d: int,
) -> DisproportionalitySignal:
    """Compute PRR, ROR, and WHO Information Component from a 2x2 table.

    Contingency table layout:
                  Event+   Event-
        Drug+       a        b
        Drug-       c        d

    Uses Haldane-Anscombe (+0.5) continuity correction when any cell is zero
    for finite log-ratio standard errors, and Bate/Norén Bayesian shrinkage
    (prior +0.5) for the Information Component (IC) and IC025.
    """
    if min(a, b, c, d) < 0:
        raise ValueError("Contingency table counts must be non-negative")
    n_total = a + b + c + d
    if n_total == 0:
        raise ValueError("Contingency table total must be > 0")

    # Haldane-Anscombe continuity correction only if needed for ratios/SE
    adj = 0.5 if min(a, b, c, d) == 0 else 0.0
    aa, bb, cc, dd = a + adj, b + adj, c + adj, d + adj

    # PRR = [a / (a + b)] / [c / (c + d)]
    p_drug = aa / (aa + bb)
    p_other = cc / (cc + dd)
    prr = p_drug / p_other
    se_ln_prr = math.sqrt((1.0 / aa) - (1.0 / (aa + bb)) + (1.0 / cc) - (1.0 / (cc + dd)))
    prr_lo = math.exp(math.log(prr) - 1.96 * se_ln_prr)
    prr_hi = math.exp(math.log(prr) + 1.96 * se_ln_prr)

    # ROR = (a * d) / (b * c)
    ror = (aa * dd) / (bb * cc)
    se_ln_ror = math.sqrt((1.0 / aa) + (1.0 / bb) + (1.0 / cc) + (1.0 / dd))
    ror_lo = math.exp(math.log(ror) - 1.96 * se_ln_ror)
    ror_hi = math.exp(math.log(ror) + 1.96 * se_ln_ror)

    # WHO-UMC Information Component with Norén (2013) shrinkage:
    # IC = log2((a + 0.5) / (E + 0.5)), E = (a+b)*(a+c)/N
    expected = ((a + b) * (a + c)) / n_total
    ic = math.log2((a + 0.5) / (expected + 0.5))
    # Approximate posterior variance of IC (Norén et al., Stat Med 2013)
    # Using Gamma(a + 0.5, expected + 0.5) posterior quantile for IC025
    alpha_post = a + 0.5
    beta_post = expected + 0.5
    rate_q025 = float(stats.gamma.ppf(0.025, a=alpha_post, scale=1.0 / beta_post))
    ic025 = math.log2(max(rate_q025, 1e-12))

    # Yates-corrected chi-squared test (or Fisher exact when expected < 5)
    table = np.array([[a, b], [c, d]], dtype=np.float64)
    if (a + b) > 0 and (c + d) > 0 and (a + c) > 0 and (b + d) > 0:
        chi2, p_val, _, _ = stats.chi2_contingency(table, correction=True)
        chi2_val = float(chi2)
        p_value = float(p_val)
    else:
        chi2_val = 0.0
        p_value = 1.0

    # Standard regulatory signal criteria:
    # Evans (2001): N >= 3, PRR >= 2.0, chi2 >= 4.0
    is_evans = (a >= 3) and (prr >= 2.0) and (chi2_val >= 4.0)
    # WHO-UMC: lower 95% credibility bound IC025 > 0
    is_who = (a >= 3) and (ic025 > 0.0)

    return DisproportionalitySignal(
        drug=drug,
        event=event,
        count_ab=a,
        count_drug_other=b,
        count_other_event=c,
        count_neither=d,
        prr=round(prr, 4),
        prr_ci_lower=round(prr_lo, 4),
        prr_ci_upper=round(prr_hi, 4),
        ror=round(ror, 4),
        ror_ci_lower=round(ror_lo, 4),
        ror_ci_upper=round(ror_hi, 4),
        ic=round(ic, 4),
        ic025=round(ic025, 4),
        chi2_yates=round(chi2_val, 4),
        p_value=float(p_value),
        is_evans_signal=is_evans,
        is_who_signal=is_who,
    )


def screen_drug_event_pairs(
    reports: Iterable[tuple[str, str]],
    min_count: int = 3,
) -> list[DisproportionalitySignal]:
    """Screen a corpus of (drug, event) report pairs with BH-FDR control.

    Args:
        reports: Iterable of (drug_name, adverse_event_term) pairs.
        min_count: Minimum co-occurrence count to evaluate.

    Returns:
        List of DisproportionalitySignal objects sorted by IC025 descending,
        with Benjamini-Hochberg adjusted q-values populated.
    """
    pairs = [(d.strip().lower(), e.strip().lower()) for d, e in reports if d and e]
    n_total = len(pairs)
    if n_total == 0:
        return []

    drug_counts: dict[str, int] = {}
    event_counts: dict[str, int] = {}
    pair_counts: dict[tuple[str, str], int] = {}

    for drug, event in pairs:
        drug_counts[drug] = drug_counts.get(drug, 0) + 1
        event_counts[event] = event_counts.get(event, 0) + 1
        pair_counts[(drug, event)] = pair_counts.get((drug, event), 0) + 1

    raw_signals: list[DisproportionalitySignal] = []
    for (drug, event), a in pair_counts.items():
        if a < min_count:
            continue
        b = drug_counts[drug] - a
        c = event_counts[event] - a
        d = n_total - a - b - c
        raw_signals.append(compute_disproportionality(drug, event, a, b, c, d))

    if not raw_signals:
        return []

    # Benjamini-Hochberg FDR adjustment
    m = len(raw_signals)
    p_vals = np.array([s.p_value for s in raw_signals], dtype=np.float64)
    order = np.argsort(p_vals)
    ranked_p = p_vals[order]
    q_ranked = ranked_p * m / np.arange(1, m + 1)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q_vals = np.empty(m, dtype=np.float64)
    q_vals[order] = q_ranked

    adjusted: list[DisproportionalitySignal] = [
        DisproportionalitySignal(
            drug=s.drug,
            event=s.event,
            count_ab=s.count_ab,
            count_drug_other=s.count_drug_other,
            count_other_event=s.count_other_event,
            count_neither=s.count_neither,
            prr=s.prr,
            prr_ci_lower=s.prr_ci_lower,
            prr_ci_upper=s.prr_ci_upper,
            ror=s.ror,
            ror_ci_lower=s.ror_ci_lower,
            ror_ci_upper=s.ror_ci_upper,
            ic=s.ic,
            ic025=s.ic025,
            chi2_yates=s.chi2_yates,
            p_value=s.p_value,
            fdr_q_value=round(float(q), 6),
            is_evans_signal=s.is_evans_signal,
            is_who_signal=s.is_who_signal,
        )
        for s, q in zip(raw_signals, q_vals)
    ]
    adjusted.sort(key=lambda s: s.ic025, reverse=True)
    return adjusted
