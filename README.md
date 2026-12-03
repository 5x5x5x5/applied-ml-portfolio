# Applied ML & Pharmaceutical Sciences Portfolio

A 21-project portfolio bridging **biology, pharmaceutical sciences, biostatistics, and production AI/ML engineering** — spanning cloud-native AWS pipelines, MLOps & drift detection, low-latency serving, regulatory data engineering, generative chemistry, biomedical computer vision, protein language models, and clinical trial analytics.

Every project includes automated tests (**1,381 passing tests across 21/21 projects**) and reproducible empirical benchmarks (`benchmarks/results.json`), including real public datasets (openFDA FAERS, BloodMNIST, MoleculeNet ESOL, AI-Lab-Makerere/beans, UniProt/DisProt + ESM-2, CIFAR-10 animal species, and 30 FDA clinical drugs).

## Portfolio Index & Verified Benchmarks

| # | Project | Domain | Key Scientific Methods | Verified Benchmark |
|---|---|---|---|---|
| 01 | [`01-pharma-sentinel`](./01-pharma-sentinel) | Pharmacovigilance NLP | NegEx clinical negation scope, MedDRA normalization, PRR / ROR / WHO-UMC `IC025` + BH-FDR | openFDA FAERS (`n=400`): OOF QWK `0.769`, F1 `0.671`, `0.62 ms/report`; rediscovered Atorvastatin→T2D (`IC025=3.56`) |
| 02 | [`02-cloud-genomics`](./02-cloud-genomics) | Clinical Genomics | Leakage-free `StratifiedGroupKFold` gene-grouped CV, Tavtigian (2018) Bayesian ACMG/AMP + Pejaver (2022) | 1,000 variants / 50 genes: Acc `96.9%`, OOF QWK `0.992`, ACMG tier concordance `83.4%` |
| 03 | [`03-feature-forge`](./03-feature-forge) | Feature Store & Drift | Baseline-anchored PSI, 1-Wasserstein, energy distance, Benjamini–Hochberg FDR | 20-feature null FWER `70.0% → 4.0%` (BH-FDR); `100%` power at `+0.5σ` |
| 04 | [`04-drug-interaction-ml`](./04-drug-interaction-ml) | Cheminformatics DDI | Permutation-symmetric RDKit + Morgan `[A\|B, A&B, A^B]`, Cold-Drug S1 & Bemis–Murcko scaffold splits | 30 FDA drugs (435 pairs): Random AUC `0.827` vs Cold-Drug `0.677` vs Murcko `0.611` (`+0.216` leakage gap) |
| 05 | [`05-rx-predict`](./05-rx-predict) | Pharmacogenomics API | CPIC/PharmGKB star-allele cohort, held-out `FrozenEstimator` calibration, Wilson CIs | Measured latency `p50=1.02ms, p99=1.42ms`; ECE `0.066 → 0.046`; QWK `0.637` |
| 06 | [`06-biomarker-dash`](./06-biomarker-dash) | Real-time Clinical Monitoring | Prior-baseline scoring (zero self-masking), Median/MAD Z, Page's two-sided CUSUM, Mann–Kendall, Theil–Sen | Trajectory ROC-AUC `0.974`, PR-AUC `0.978`, F1 `0.910`; Theil–Sen `32.15×` lower artifact slope error vs OLS |
| 07 | [`07-pharma-data-vault`](./07-pharma-data-vault) | Data Vault 2.0 Warehouse | Normalized SHA-256 hash keys/hashdiffs, CDISC SDTM / FDA NDC / CTCAE v5 validator, fail-closed completeness | `557k rec/s` DV2.0 hashing; `250/250` (`100%`, `0 FP`) CDISC defect recall |
| 08 | [`08-reg-record`](./08-reg-record) | Regulatory Compliance | 21 CFR Part 11 SHA-256 hash-chained audit trail, salted pseudonymization, separation-of-duties | `1.96M entries/s` verification (`2.55ms/5k`); `100%` tamper detection (mutate/delete/swap) |
| 09 | [`09-cell-vision`](./09-cell-vision) | Microscopy Vision | Fixed Macenko OD normalization, Otsu plateau segmentation, held-out T-scaling, Adebayo Grad-CAM sanity check | BloodMNIST (`n=3,421`, T4 GPU): Acc `96.78%`, F1 `0.965`, ECE `0.0107→0.0064`, Grad-CAM ρ=`0.175` (PASS) |
| 10 | [`10-molecule-gen`](./10-molecule-gen) | Generative Chemistry | SMILES GRU-VAE with cyclical KL annealing ablation, GuacaMol/MOSES benchmark evaluator | MoleculeNet ESOL (`n=1,101`, T4 GPU): Validity `86.0%`, Unique `83.0%`, Novel `47.9%`, IntDiv1 `0.901`, Lipinski `86.7%` |
| 11 | [`11-plant-pathologist`](./11-plant-pathologist) | Applied Vision | Held-out LBFGS temperature scaling, MSP/Energy OOD detection, pathogen-accurate KB (oomycete/viral/bacterial) | Makerere Beans (`n=128`, T4 GPU): Acc `96.09%`, F1 `0.961`, ECE `0.0243→0.0078` (`3.1×`), OOD AUROC `0.974` |
| 12 | [`12-protein-explorer`](./12-protein-explorer) | Protein Bioinformatics | Uversky (2000) Charge–Hydropathy IDP physics, Gotoh/BLOSUM62 (`X`-safe), pretrained `ESM-2` (320-dim) | DisProt vs Globular `11.8×` enrichment; ESM-2 Silhouette `0.647` vs AA `0.483` (`+0.165`); UniProt MW `0.0004%` err |
| 13 | [`13-llm-pharma-assistant`](./13-llm-pharma-assistant) | Clinical RAG & Safety | Hybrid BM25 + dense Reciprocal Rank Fusion (RRF), IR eval harness, hardened safety guardrails | FDA label eval: `Recall@1=1.00`, `MRR=1.00`, `NDCG@3=1.00`; Safety Guardrail `F1=1.00` |
| 14 | [`14-streaming-pipeline`](./14-streaming-pipeline) | Pharmacovigilance Streaming | Kafka/Kinesis Faust streams, Haldane–Anscombe zero-cell PRR/ROR + WHO-UMC `IC025` | `32.6k rx/s`, `122.3k AE/s` (`0` DLQ); zero-cell Atorvastatin→Rhabdomyolysis caught (`PRR=933.7`, `IC025=3.24`) |
| 15 | [`15-ab-testing-platform`](./15-ab-testing-platform) | Experimentation Platform | Sample Ratio Mismatch (SRM), CUPED variance reduction (Deng 2013), always-valid mSPRT (Johari 2017) | 10-look null FPR `19.0% → 1.17%` (mSPRT); CUPED `49.2%` variance reduction (power `47.0% → 70.3%`) |
| 16 | [`16-pharma-etl-informatica`](./16-pharma-etl-informatica) | Enterprise ETL | Informatica PowerCenter semantics (11 transforms), SCD Type-2 temporal integrity auditor | `2.13M rows/s` SCD2 audit (`2.35ms/5k`); `30/30` (`100%`) overlap/gap/current anomalies caught |
| 17 | [`17-wildlife-classifier`](./17-wildlife-classifier) | Conservation Edge ML | Calibrated MobileNetV3-Large + ONNX Runtime edge deployment, Chao1 asymptotic richness estimator | Animal test (`n=6,000`, T4): Acc `85.1%`, ECE `0.086→0.023` (`3.7×`); ONNX CPU `2.96ms` vs PyTorch `13.48ms` (`4.55×`) |
| 18 | [`18-recipe-optimizer`](./18-recipe-optimizer) | Multi-Objective Optimization | SLSQP constrained optimization, explicit nutrition-vs-taste Pareto frontier, vegan/GF fallback | Verified non-dominated Pareto frontiers & `100%` AHA/DRI dietary constraint satisfaction |
| 19 | [`19-pharma-forecaster`](./19-pharma-forecaster) | Demand Forecasting | Causal expanding-window backtesting, seasonal-naive MASE, split-conformal prediction intervals | 12-fold SARIMA `MASE=0.852` (beats seasonal naive); 90% conformal empirical coverage `92.86%` |
| 20 | [`20-pharma-agents`](./20-pharma-agents) | Multi-Agent Research | Claude multi-agent orchestration backed by exact RDKit descriptors + official PAINS `FilterCatalog` | Exact RDKit MW across 11 FDA compounds; `100%` PAINS detection on rhodanine/catechol/quinone scaffolds |
| 21 | [`21-clinical-trial-eda`](./21-clinical-trial-eda) | Phase III Biostatistics | Table 1 (BH-FDR), Woolf 95% CI OR, OLS predictive interaction screen (BH-FDR), Kaplan–Meier + Cox PH | Phase III (`N=1,200`): OR `24.85`, KM PFS `62.6 vs 38.3w` (`HR=0.665`, `p=3.89e-9`), IL-6 & TNF-α recovered (`0 FP`); all 4 notebooks rendered |

## Portfolio Website

Static portfolio pages and rendered clinical trial notebooks live in [`portfolio-site/`](./portfolio-site):
- Landing page: [`portfolio-site/index.html`](./portfolio-site/index.html)
- Project brief generator: `node portfolio-site/build-project-pages.mjs` (outputs `portfolio-site/projects/01-*.html` through `21-*.html`)
- Rendered Phase III Clinical Trial notebooks (`01`–`04`): [`portfolio-site/projects/notebooks/`](./portfolio-site/projects/notebooks/)
