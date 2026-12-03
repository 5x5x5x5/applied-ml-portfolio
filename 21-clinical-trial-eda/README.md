# Clinical Trial EDA & Biomarker Discovery

Notebook-driven exploratory data analysis of a synthetic Phase III trial for a novel anti-inflammatory compound (RX-7281) vs placebo. Demonstrates the biostatistics workflow behind trial readouts: baseline balance checks, hypothesis testing, subgroup analysis, predictive treatment×biomarker interaction screening (BH-FDR), and Kaplan–Meier / Cox PH survival analysis.

## Notebooks

| Notebook | Contents | Status |
|----------|----------|--------|
| `01_data_generation.ipynb` | Generate the synthetic trial dataset (demographics, biomarkers, outcomes, adverse events) | Complete |
| `02_exploratory_analysis.ipynb` | Demographics, biomarker distributions, correlations, missing data patterns, outcome/safety preview | Complete |
| `03_statistical_testing.ipynb` | Table 1 baseline balance (BH-FDR), Woolf 95% CI response-rate OR, Mann-Whitney U, subgroup forest plot | Complete |
| `04_biomarker_discovery.ipynb` | Predictive treatment×biomarker OLS interaction screen (BH-FDR), Kaplan–Meier & Cox PH survival, CDx enrichment | Complete |

All four notebooks are fully executed and rendered; reusable logic lives in `src/clinical_eda/` and is verified by automated tests.

## Supporting Package

Reusable logic lives in `src/clinical_eda/` so notebooks stay readable and the logic stays testable:

- `data_generator.py` - synthetic Phase III dataset (default 1,200 patients, seeded for reproducibility) with inflammatory biomarker panel: CRP, IL-6, TNF-alpha, ESR
- `stats.py` - chi-squared test, Mann-Whitney U test, response rate comparison with confidence intervals, subgroup analysis, baseline balance table
- `visualization.py` - demographics grid, biomarker distributions, correlation heatmap, response rates, missing data map, subgroup forest plot

## Setup

```bash
uv sync --extra dev
uv run jupyter lab notebooks/
```

## Testing

```bash
uv run pytest tests/
```

## Key Dependencies

- pandas + numpy + scipy (analysis and statistics)
- pandas + numpy + scipy + statsmodels (analysis, OLS interaction screening, BH-FDR)
- lifelines (Kaplan–Meier curves, log-rank test, Cox proportional hazards)
- matplotlib + seaborn (visualization)
- jupyter (notebooks)

## Biostatistics & Empirical Benchmark (`scripts/benchmark_clinical_eda.py`)

- **Primary Endpoint (n = 1,200, RX-7281 vs Placebo):** Responder rate `80.36%` vs `14.14%` (`+66.22%`, **Odds Ratio = `24.85`, 95% CI `[18.30, 33.73]`**, $p < 10^{-6}$).
- **Secondary Endpoint (Time-to-Event PFS):** Kaplan-Meier median PFS **`62.6 weeks`** (RX-7281) vs **`38.3 weeks`** (Placebo); Log-Rank $p = 3.89 \times 10^{-9}$; **Cox PH Hazard Ratio = `0.6649` (95% CI `[0.5775, 0.7655]`)**.
- **Predictive vs. Prognostic Biomarker Screen (`biomarker_interaction_screen` with BH-FDR):** Recovers true treatment-by-biomarker interactions for **IL-6** ($q = 1.1 \times 10^{-5}$) and **TNF-α** ($q = 0.0071$) with **zero false discoveries** across non-predictive markers (`albumin`, `hemoglobin`, `wbc`, `esr`, `neutrophil`).

