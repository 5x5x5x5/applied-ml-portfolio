# Clinical Trial EDA

Notebook-driven exploratory data analysis of a synthetic Phase III trial for a novel anti-inflammatory compound (RX-7281) vs placebo. Demonstrates the biostatistics workflow behind trial readouts: baseline balance checks, hypothesis testing (chi-squared, Mann-Whitney U), response-rate comparison with confidence intervals, and subgroup analysis.

## Notebooks

| Notebook | Contents | Status |
|----------|----------|--------|
| `01_data_generation.ipynb` | Generate the synthetic trial dataset (demographics, biomarkers, outcomes, adverse events) | Complete |
| `02_exploratory_analysis.ipynb` | Demographics, biomarker distributions, correlations, missing data patterns | In progress (stub) |
| `03_statistical_testing.ipynb` | Chi-squared, Mann-Whitney U, response rate comparison, baseline balance table | Planned (stub) |
| `04_biomarker_discovery.ipynb` | Subgroup/biomarker exploration (predictive modelling with SHAP and survival curves with lifelines are aspirational — not yet implemented) | Planned (stub) |

Only notebook 01 is fully implemented. The statistical logic that notebooks 02–04 will exercise already lives in `src/clinical_eda/stats.py` (chi-squared, Mann–Whitney U, response-rate comparison, subgroup analysis, baseline-balance "Table 1") and is covered by tests, but wiring it into the notebook narrative is still to do. SHAP-based predictive modelling and lifelines survival analysis are planned and not present in `src/`.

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
- scikit-learn + shap (planned — predictive biomarker modelling and interpretability; not yet used in `src/`)
- lifelines (planned — survival analysis; not yet used in `src/`)
- matplotlib + seaborn (visualization)
- jupyter (notebooks)
