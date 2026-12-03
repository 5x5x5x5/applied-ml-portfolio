"""Tavtigian et al. (2018) Bayesian ACMG/AMP 2015 variant pathogenicity scoring.

Converts clinical genetics evidence criteria (BA1, BS1, PM2, PVS1, PP3, BP4, PM1)
into quantitative Odds of Pathogenicity (OddsPath) and posterior probability
using the Richards et al. (2015) / Tavtigian et al. (2018, Genet Med 20:1054)
Bayesian framework (prior = 0.10, OddsPath_very_strong = 350, exponential base = 350^(1/8)).
"""

from __future__ import annotations

from dataclasses import dataclass

from cloud_genomics.models.variant_classifier import VariantClass, VariantFeatures

# Tavtigian et al. (2018) canonical parameters
DEFAULT_PRIOR = 0.10
ODDS_PATH_VERY_STRONG = 350.0
# Strength multipliers: Supporting=1, Moderate=2, Strong=4, VeryStrong=8
STRENGTH_EXPONENTS: dict[str, float] = {
    "very_strong": 1.0,
    "strong": 0.5,
    "moderate": 0.25,
    "supporting": 0.125,
}


@dataclass(frozen=True)
class ACMGAssessment:
    """Quantitative ACMG/AMP rule-based clinical assessment."""

    triggered_criteria: list[str]
    combined_odds_path: float
    posterior_probability: float
    classification: VariantClass


def evaluate_acmg_criteria(
    features: VariantFeatures,
    prior: float = DEFAULT_PRIOR,
) -> ACMGAssessment:
    """Evaluate ACMG/AMP evidence criteria from annotated VariantFeatures.

    Applies Pejaver et al. (2022) calibrated computational thresholds for REVEL/CADD
    and ClinGen SVI population frequency / LOF rules, then combines odds via Bayes' rule.
    """
    criteria: list[str] = []
    log_odds_factor = 1.0  # multiplicative OddsPath

    def _apply_pathogenic(code: str, strength: str) -> None:
        nonlocal log_odds_factor
        criteria.append(code)
        log_odds_factor *= ODDS_PATH_VERY_STRONG ** STRENGTH_EXPONENTS[strength]

    def _apply_benign(code: str, strength: str) -> None:
        nonlocal log_odds_factor
        criteria.append(code)
        log_odds_factor /= ODDS_PATH_VERY_STRONG ** STRENGTH_EXPONENTS[strength]

    # Stand-alone / Strong benign allele frequency (BA1 / BS1)
    max_af = max(features.gnomad_af, features.gnomad_af_afr, features.gnomad_af_eas, features.gnomad_af_nfe)
    if max_af >= 0.05:
        _apply_benign("BA1", "very_strong")
        return ACMGAssessment(
            triggered_criteria=criteria,
            combined_odds_path=0.0,
            posterior_probability=0.0001,
            classification=VariantClass.BENIGN,
        )
    if max_af >= 0.01:
        _apply_benign("BS1", "strong")
    elif features.gnomad_af <= 1e-5:
        # ClinGen SVI downgraded PM2 to PM2_Supporting
        _apply_pathogenic("PM2_Supporting", "supporting")

    # PVS1: Null variant (nonsense / frameshift / canonical splice)
    if features.consequence in ("nonsense", "frameshift", "splice_site", "start_lost"):
        _apply_pathogenic("PVS1", "very_strong")

    # PM1: Mutational hot spot / well-established functional domain
    if features.in_protein_domain and features.domain_conservation >= 0.75:
        _apply_pathogenic("PM1", "moderate")

    # PP3 / BP4: Calibrated in-silico computational evidence (REVEL / CADD / SpliceAI)
    if features.revel_score >= 0.773 or features.cadd_phred >= 28.1 or features.splice_ai_score >= 0.5:
        _apply_pathogenic("PP3_Moderate", "moderate")
    elif features.revel_score >= 0.644 or features.cadd_phred >= 25.3 or features.splice_ai_score >= 0.2:
        _apply_pathogenic("PP3", "supporting")
    elif features.revel_score <= 0.183 and features.cadd_phred <= 15.0 and features.splice_ai_score < 0.05:
        _apply_benign("BP4_Moderate", "moderate")
    elif features.revel_score <= 0.290 and features.cadd_phred <= 20.0:
        _apply_benign("BP4", "supporting")

    # BP7: Synonymous variant with no predicted splice impact
    if features.consequence == "synonymous" and features.splice_ai_score < 0.05:
        _apply_benign("BP7", "supporting")

    prior_odds = prior / (1.0 - prior)
    post_odds = prior_odds * log_odds_factor
    posterior = post_odds / (1.0 + post_odds)

    # Tavtigian et al. (2018) posterior probability thresholds
    if posterior > 0.99:
        cls = VariantClass.PATHOGENIC
    elif posterior >= 0.90:
        cls = VariantClass.LIKELY_PATHOGENIC
    elif posterior > 0.10:
        cls = VariantClass.VUS
    elif posterior >= 0.001:
        cls = VariantClass.LIKELY_BENIGN
    else:
        cls = VariantClass.BENIGN

    return ACMGAssessment(
        triggered_criteria=criteria,
        combined_odds_path=round(log_odds_factor, 4),
        posterior_probability=round(posterior, 6),
        classification=cls,
    )
