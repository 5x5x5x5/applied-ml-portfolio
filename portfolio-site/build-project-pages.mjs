/**
 * Generates an academic-style "project brief" page for every portfolio
 * project into projects/<slug>.html, sharing projects/project.css.
 *
 * Run:  node build-project-pages.mjs
 *
 * Content is hand-authored per project (abstract, highlights, architecture,
 * verified empirical benchmarks) and kept in sync with each project's README
 * and benchmarks/results.json. Edit the PROJECTS array and re-run to regenerate.
 */
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { DIAGRAMS } from "./diagrams.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO = "https://github.com/5x5x5x5/applied-ml-portfolio/tree/main";

const PROJECTS = [
  {
    n: 1,
    slug: "01-pharma-sentinel",
    name: "PharmaSentinel",
    accent: "cyan",
    badge: "DE 1",
    area: "Cloud AI/ML",
    subtitle: "Drug Adverse Event Detection Pipeline",
    icon: `<path d="M20 7h-3a2 2 0 0 1-2-2V2"/><path d="M9 18a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h7l4 4v10a2 2 0 0 1-2 2H9z"/><path d="M3 7.6v12.8A1.6 1.6 0 0 0 4.6 22h9.8"/><path d="M12 10v4M10 12h4"/>`,
    abstract: `An end-to-end NLP &amp; pharmacovigilance pipeline that ingests live <strong>FDA FAERS</strong> adverse event reports, classifies clinical severity with negation-aware features, and screens drug–reaction safety signals via PRR, ROR, and WHO-UMC Information Component (IC/IC025).`,
    highlights: [
      `<strong>Clinical NegEx-style NLP</strong> — negation scope handling with longest-phrase-first MedDRA normalization (distinguishing negated symptoms like "no rash" from true events) and dosage-preserving tokenization.`,
      `<strong>Calibrated ordinal severity</strong> — TF-IDF + Logistic Regression evaluated with out-of-fold Quadratic Weighted Kappa, Brier score, and Expected Calibration Error.`,
      `<strong>Pharmacovigilance signal detection</strong> — PRR, ROR, Yates chi-squared, WHO-UMC Norén IC/IC025 Bayesian shrinkage, and Benjamini–Hochberg FDR control.`,
      `<strong>Cloud-native footprint</strong> — S3 data lake, SQS routing, auto-scaling ECS Fargate FastAPI inference, and Datadog APM defined in CloudFormation.`,
    ],
    benchmarks: [
      { label: "openFDA FAERS (n=400)", value: "QWK 0.769 · F1 0.671" },
      { label: "Inference Latency", value: "0.62 ms / report" },
      { label: "Signal Rediscovery", value: "Atorvastatin→T2D IC025 3.56" },
    ],
    arch: `openFDA FAERS → NegEx NLP + MedDRA norm → severity classifier (OOF QWK/ECE)\n              ↘ 2×2 contingency → PRR · ROR · WHO-UMC IC025 (BH-FDR)`,
    tags: [
      "Python",
      "FastAPI",
      "AWS ECS",
      "CloudFormation",
      "Docker",
      "Clinical NLP",
      "PRR / IC025",
      "DataDog",
      "S3 / SQS",
    ],
  },
  {
    n: 2,
    slug: "02-cloud-genomics",
    name: "CloudGenomics",
    accent: "cyan",
    badge: "DE 1",
    area: "Cloud AI/ML",
    subtitle: "Genomic Variant Classification Service",
    icon: `<circle cx="12" cy="12" r="3"/><path d="M12 2a7 7 0 0 1 7 7c0 3-2 5.5-4 7.5S12 22 12 22s-1-3-3-5.5S5 12 5 9a7 7 0 0 1 7-7z"/>`,
    abstract: `A HIPAA-aware ML service that classifies genetic variants (SNPs, indels) along the <strong>ACMG/AMP</strong> five-tier spectrum using leakage-free gene-grouped cross-validation and a Tavtigian et al. (2018) Bayesian ACMG rule engine.`,
    highlights: [
      `<strong>Bayesian ACMG/AMP engine</strong> — implements Tavtigian (2018) posterior probability odds with Pejaver (2022) calibrated PP3/BP4 in-silico evidence thresholds (REVEL, CADD, SIFT, PolyPhen-2).`,
      `<strong>Leakage-free gene-grouped CV</strong> — <code>StratifiedGroupKFold</code> grouped by gene prevents paralog/locus leakage, with StandardScaler encapsulated inside the sklearn Pipeline.`,
      `<strong>Missing-sentinel aware features</strong> — separates missing 3D active-site distances via an explicit indicator so unmapped residues never impersonate active-site hits.`,
      `<strong>Compliance posture</strong> — VPC endpoints, KMS encryption, WAF, and Step Functions orchestration in CloudFormation.`,
    ],
    benchmarks: [
      { label: "Gene-Grouped CV (50 genes)", value: "Acc 96.9% · QWK 0.992" },
      { label: "Bayesian ACMG Concordance", value: "83.4% tier agreement" },
      { label: "Calibration / Tests", value: "ECE verified · 74 tests" },
    ],
    arch: `VCF → feature extractor (AF · PhyloP/GERP · REVEL/CADD)\n    → Pipeline (Scaler + RF, StratifiedGroupKFold) + Tavtigian Bayesian ACMG`,
    tags: [
      "Python",
      "RandomForest",
      "ACMG/AMP",
      "BioPython",
      "VCF",
      "Step Functions",
      "CloudFormation",
      "KMS",
    ],
  },
  {
    n: 3,
    slug: "03-feature-forge",
    name: "FeatureForge",
    accent: "green",
    badge: "DE 2",
    area: "MLOps",
    subtitle: "ML Feature Store & Drift Detection",
    icon: `<rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/><path d="M17.5 14v7M14 17.5h7"/>`,
    abstract: `An enterprise feature store on <strong>Snowflake</strong> with point-in-time-correct retrieval, feature versioning, and lineage — paired with a statistically rigorous multi-feature drift engine supporting anchored PSI, Wasserstein, energy distance, and BH-FDR control.`,
    highlights: [
      `<strong>Mathematically anchored PSI</strong> — anchors serving histograms to baseline quantile edges (and SnowSQL <code>WIDTH_BUCKET</code> bounds) so shifted distributions never silently re-bin themselves.`,
      `<strong>Distribution-distance suite</strong> — pairs PSI and KS with 1-Wasserstein (Earth Mover's) distance, Cramér/Székely energy distance, and Benjamini–Hochberg FDR across feature panels.`,
      `<strong>Point-in-time correctness</strong> — eliminates training–serving skew via as-of joins and versioned Snowflake feature definitions.`,
      `<strong>Automated MLOps</strong> — Airflow DAGs schedule materialization and drift scans feeding SageMaker Model Monitor retraining triggers.`,
    ],
    benchmarks: [
      { label: "20-Feature Null FWER", value: "70.0% → 4.0% (BH-FDR)" },
      { label: "Detection Power (+0.5σ)", value: "100.0% recall" },
      { label: "Test Coverage", value: "75 unit & stat tests" },
    ],
    arch: `sources → Snowflake versioned tables (as-of joins)\n        → anchored PSI · Wasserstein · Energy + BH-FDR → SageMaker Monitor`,
    tags: [
      "Snowflake",
      "SnowSQL",
      "Python",
      "Airflow DAG",
      "SageMaker",
      "Anchored PSI",
      "Wasserstein / FDR",
      "Feature Store",
    ],
  },
  {
    n: 4,
    slug: "04-drug-interaction-ml",
    name: "DrugInteractionML",
    accent: "green",
    badge: "DE 2",
    area: "MLOps",
    subtitle: "Drug-Drug Interaction Prediction",
    icon: `<circle cx="7" cy="12" r="3"/><circle cx="17" cy="12" r="3"/><path d="M10 12h4"/><path d="M7 9V4M17 9V4M7 15v5M17 15v5"/>`,
    abstract: `An XGBoost pipeline that predicts adverse drug–drug interactions from permutation-symmetric RDKit molecular descriptors and Morgan fingerprints, rigorously evaluated under Cold-Drug and Bemis–Murcko scaffold splits to expose random-split leakage.`,
    highlights: [
      `<strong>Permutation-symmetric pair features</strong> — guarantees <code>f(A, B) == f(B, A)</code> via min/max descriptor ratios and set-symmetric <code>[A|B, A&amp;B, A^B]</code> Morgan fingerprints.`,
      `<strong>Realistic chemical validation</strong> — benchmarks Random Pair vs. Cold-Drug (S1) vs. Bemis–Murcko scaffold splits across 30 real FDA clinical drugs (435 pairs), quantifying a +0.216 AUC optimism gap.`,
      `<strong>Modern RDKit &amp; XGBoost 3</strong> — uses <code>rdFingerprintGenerator.GetMorganGenerator</code>, persisted <code>LabelEncoder</code> metadata, and early stopping.`,
      `<strong>MLOps &amp; explainability</strong> — Snowflake PRR signal features, SHAP attribution, MLflow tracking, and Step Functions orchestration.`,
    ],
    benchmarks: [
      { label: "30 FDA Drugs (435 pairs)", value: "Random AUC 0.827" },
      { label: "Cold-Drug / Scaffold AUC", value: "0.677 / 0.611" },
      { label: "Random-Split Leakage Gap", value: "+0.216 AUC quantified" },
    ],
    arch: `drug pair (A, B) → symmetric RDKit + Morgan [A|B, A&B, A^B]\n                 → Murcko / Cold-Drug CV → XGBoost + SHAP`,
    tags: [
      "XGBoost",
      "RDKit",
      "Murcko Splits",
      "Snowflake",
      "Airflow",
      "MLflow",
      "SHAP",
      "SMILES",
    ],
  },
  {
    n: 5,
    slug: "05-rx-predict",
    name: "RxPredict",
    accent: "magenta",
    badge: "DE 3",
    area: "Full Stack / Low Latency",
    subtitle: "Real-time Drug Response Prediction",
    icon: `<path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/>`,
    abstract: `A sub-100&nbsp;ms pharmacogenomic prediction API backed by a <strong>CPIC/PharmGKB-aligned</strong> cohort, held-out probability calibration via <code>FrozenEstimator</code>, Wilson confidence intervals, and verified p99 latency under 2&nbsp;ms.`,
    highlights: [
      `<strong>CPIC/PharmGKB pharmacogenomics</strong> — star-allele catalog (CYP2D6, CYP2C19, TPMT, DPYD&nbsp;*2A, UGT1A1&nbsp;*28, SLCO1B1&nbsp;*5, HLA-B*57:01) with biologically grounded gene–drug response dynamics.`,
      `<strong>Held-out probability calibration</strong> — 64/16/20 train/cal/test split with <code>CalibratedClassifierCV(FrozenEstimator)</code> and unified Wilson CIs across single and batch inference.`,
      `<strong>Verified low latency</strong> — Redis caching, feature hashing, circuit breakers, and sliding <code>LatencyWindow</code> tracking.`,
      `<strong>Performance CI</strong> — GitHub Actions latency regression gates and Prometheus observability.`,
    ],
    benchmarks: [
      { label: "Measured Inference SLA", value: "p50 1.02 ms · p99 1.42 ms" },
      { label: "Calibration Improvement", value: "ECE 0.066 → 0.046" },
      { label: "Ordinal Agreement", value: "QWK 0.637 · 78 tests" },
    ],
    arch: `request → CPIC star-allele features → Redis cache → calibrated sklearn\n        → Wilson CI response (1.42ms p99) ↘ Prometheus metrics`,
    tags: [
      "FastAPI",
      "Redis",
      "scikit-learn",
      "CPIC / PharmGKB",
      "Prometheus",
      "Calibration",
      "<2ms p99",
      "Docker",
    ],
  },
  {
    n: 6,
    slug: "06-biomarker-dash",
    name: "BiomarkerDash",
    accent: "magenta",
    badge: "DE 3",
    area: "Full Stack / Low Latency",
    subtitle: "Real-time Biomarker Monitoring Dashboard",
    icon: `<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>`,
    abstract: `A full-stack clinical dashboard streaming ICU patient biomarkers over WebSockets with prior-baseline anomaly scoring (eliminating outlier self-masking), Page's two-sided CUSUM drift detection, and robust Theil–Sen / Mann–Kendall trend analysis.`,
    highlights: [
      `<strong>Zero outlier self-masking</strong> — incoming readings are scored against the prior rolling baseline before updating statistics, with strictly monotonic anomaly scoring.`,
      `<strong>Robust clinical statistics</strong> — combines ICU critical thresholds (K⁺ &gt; 6.5, SpO₂ &lt; 88, troponin &gt; 0.4) with Median/MAD Modified Z-score, Page's two-sided CUSUM, Mann–Kendall, and Theil–Sen slopes.`,
      `<strong>Artifact-resilient trending</strong> — Theil–Sen regression reduces single-point sensor-artifact slope error by 32× compared to OLS.`,
      `<strong>Real-time transport</strong> — WebSocket streaming, Redis-backed state, and live HTML5 Canvas charting.`,
    ],
    benchmarks: [
      { label: "Trajectory Anomaly Detection", value: "ROC-AUC 0.974 · PR 0.978" },
      { label: "Alert Classification F1", value: "0.910 across ICU vitals" },
      { label: "Theil–Sen vs OLS Artifact Err", value: "32.15× lower slope error" },
    ],
    arch: `device stream → WebSocket → prior-baseline Z/MAD + CUSUM + Theil–Sen\n             → tiered ICU alerts → live Canvas dashboard`,
    tags: [
      "FastAPI",
      "WebSocket",
      "Redis",
      "CUSUM",
      "Theil–Sen",
      "Mann–Kendall",
      "Canvas API",
    ],
  },
  {
    n: 7,
    slug: "07-pharma-data-vault",
    name: "PharmaDataVault",
    accent: "amber",
    badge: "DE 4",
    area: "Data / ETL",
    subtitle: "Pharmaceutical Data Warehouse",
    icon: `<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4.03 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4.03 3 9 3s9-1.34 9-3V5"/>`,
    abstract: `A <strong>Data Vault 2.0</strong> warehouse for clinical trial, manufacturing, and regulatory data featuring deterministic SHA-256 hash keys/hashdiffs, CDISC SDTM &amp; CTCAE v5 validation, fail-closed completeness guards, and star-schema marts.`,
    highlights: [
      `<strong>Data Vault 2.0 hashing</strong> — whitespace/case-normalized SHA-256 business hash keys and hashdiffs powering insert-only satellites and point-in-time tables.`,
      `<strong>CDISC SDTM &amp; FDA validation</strong> — enforces FDA NDC 5-4-2 formatting, ClinicalTrials.gov NCT IDs, DEA schedules, and CTCAE v5 severity bounds.`,
      `<strong>Fail-closed data quality</strong> — fixed vacuous empty-table completeness reporting (0% instead of 100%) alongside orphan and uniqueness audits.`,
      `<strong>Enterprise automation</strong> — Oracle PL/SQL ETL scheduled by Control-M XML definitions and UNIX driver scripts.`,
    ],
    benchmarks: [
      { label: "DV2.0 SHA-256 Throughput", value: "557,378 records / sec" },
      { label: "CDISC SDTM Defect Recall", value: "250 / 250 (100%, 0 FP)" },
      { label: "Test Coverage", value: "58 ETL & DQ tests" },
    ],
    arch: `sources → staging (DV2.0 SHA-256 keys + CDISC SDTM rules)\n        → hubs / links / satellites → PIT tables → star-schema marts`,
    tags: [
      "Data Vault 2.0",
      "CDISC SDTM",
      "PL/SQL",
      "Star Schema",
      "Control-M",
      "UNIX",
      "SQLAlchemy",
    ],
  },
  {
    n: 8,
    slug: "08-reg-record",
    name: "RegRecord",
    accent: "amber",
    badge: "DE 4",
    area: "Data / ETL",
    subtitle: "Regulatory Record Keeping System",
    icon: `<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M12 18v-6"/><path d="M9 15h6"/>`,
    abstract: `A 21 CFR Part 11-aligned regulatory record system featuring a cryptographic <strong>SHA-256 hash-chained audit trail</strong>, submission-workflow state machine, and salted pseudonymization with separation-of-duties re-identification.`,
    highlights: [
      `<strong>21 CFR Part 11 tamper-evident chain</strong> — links every audit entry via SHA-256 hash chaining, detecting actor spoofing, silent record deletion, and entry reordering at ~2M entries/sec.`,
      `<strong>Pseudonymization</strong> — 32-byte secret salts, SHA-256/512 and HMAC/BLAKE2B keyed hashing, with re-identification strictly gated by separation of duties.`,
      `<strong>Submission workflow</strong> — explicit state machine governing NDA/IND submission lifecycles and compliance risk scoring.`,
      `<strong>Operations</strong> — Oracle PL/SQL triggers/packages, Control-M compliance chains, and encrypted UNIX archival scripts.`,
    ],
    benchmarks: [
      { label: "Audit Chain Verification", value: "1.96M entries/s (2.55 ms/5k)" },
      { label: "Tamper Attack Detection", value: "100% (mutate / delete / swap)" },
      { label: "Test Coverage", value: "67 compliance & crypto tests" },
    ],
    arch: `record → salted pseudo-ID → SHA-256 chained audit log\n       → submission state machine → Control-M compliance monitor`,
    tags: [
      "21 CFR Part 11",
      "SHA-256 Chain",
      "PL/SQL",
      "Pseudo Records",
      "Control-M",
      "FastAPI",
      "Compliance",
    ],
  },
  {
    n: 9,
    slug: "09-cell-vision",
    name: "CellVision",
    accent: "teal",
    badge: "BIO",
    area: "Bio & Vision",
    subtitle: "Microscopy Cell Type Classifier",
    icon: `<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="4"/><circle cx="12" cy="12" r="1"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4"/>`,
    abstract: `A PyTorch microscopy classification pipeline evaluated on real peripheral blood smear imagery (<strong>BloodMNIST</strong>, 17,092 images) with fixed Macenko stain normalization, held-out temperature calibration, and Adebayo Grad-CAM sanity verification.`,
    highlights: [
      `<strong>Real microscopy GPU benchmark</strong> — fine-tuned ResNet-18 achieves 96.78% test accuracy (0.965 macro-F1) across 8 peripheral blood cell classes on BloodMNIST (Tesla T4).`,
      `<strong>Adebayo Grad-CAM sanity check</strong> — verifies trained vs. randomized-weight saliency Spearman correlation (ρ = 0.175, PASS), confirming Grad-CAM reflects learned morphology rather than edge detection.`,
      `<strong>Corrected optical-density math</strong> — fixed Macenko pseudoinverse transpose and Otsu bimodal plateau midpoint segmentation.`,
      `<strong>Calibrated serving</strong> — held-out temperature scaling reduces ECE by 40% (0.0107 → 0.0064) behind FastAPI and Streamlit.`,
    ],
    benchmarks: [
      { label: "BloodMNIST Test (n=3,421)", value: "Acc 96.78% · F1 0.965" },
      { label: "Calibration (T=1.14)", value: "ECE 0.0107 → 0.0064" },
      { label: "Adebayo Grad-CAM Check", value: "Spearman ρ = 0.175 (PASS)" },
    ],
    arch: `smear image → Macenko stain norm + Otsu → ResNet-18 (T-scaled)\n            → cell probabilities + verified Grad-CAM overlay`,
    tags: [
      "PyTorch",
      "BloodMNIST",
      "ResNet-18",
      "Grad-CAM",
      "Macenko Norm",
      "Calibration",
      "Streamlit",
    ],
  },
  {
    n: 10,
    slug: "10-molecule-gen",
    name: "MoleculeGen",
    accent: "teal",
    badge: "PHARMA",
    area: "Generative Chemistry",
    subtitle: "AI Drug Molecule Generator",
    icon: `<path d="M9 3h6v11a6 6 0 0 1-6 0V3z"/><path d="M12 14v-4"/><path d="M9 10h6"/><circle cx="12" cy="20" r="2"/>`,
    abstract: `A SMILES Variational Autoencoder benchmarked on real <strong>MoleculeNet ESOL</strong> drug-like compounds with cyclical KL annealing to prevent posterior collapse and a full GuacaMol/MOSES chemical evaluation suite.`,
    highlights: [
      `<strong>Cyclical KL annealing ablation</strong> — benchmarked on 1,101 real MoleculeNet ESOL compounds (Tesla T4), preventing posterior collapse (KL 0.050 vs 0.0002 nats) while boosting validity (86.0%) and novelty (47.9%).`,
      `<strong>GuacaMol / MOSES benchmark suite</strong> — computes Validity, Uniqueness, Novelty, Internal Diversity (IntDiv1 = 0.901), QED, and Lipinski compliance.`,
      `<strong>Edge-case hardening</strong> — fixed RDKit's empty-SMILES 0-atom false-valid bug and all-padding cross-entropy NaN loss.`,
      `<strong>Medicinal chemistry filters</strong> — Lipinski, Veber, Ghose, QED, PAINS alerts, and Morgan Tanimoto similarity.`,
    ],
    benchmarks: [
      { label: "ESOL Cyclical-KL VAE", value: "Validity 86.0% · Unique 83.0%" },
      { label: "Novelty & Diversity", value: "Novel 47.9% · IntDiv1 0.901" },
      { label: "Drug-Likeness", value: "Lipinski 86.7% · QED 0.519" },
    ],
    arch: `SMILES → tokenizer → GRU encoder → z ~ N(μ, σ) [cyclical β·KL]\n       → GRU decoder → RDKit + GuacaMol/MOSES evaluator`,
    tags: [
      "PyTorch",
      "SMILES VAE",
      "Cyclical KL",
      "RDKit",
      "GuacaMol/MOSES",
      "Drug Discovery",
    ],
  },
  {
    n: 11,
    slug: "11-plant-pathologist",
    name: "PlantPathologist",
    accent: "teal",
    badge: "BIO",
    area: "Applied Vision",
    subtitle: "Plant Disease Detection",
    icon: `<path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2z"/><path d="M8 14s1.5 2 4 2 4-2 4-2"/><path d="M9 9h.01M15 9h.01"/><path d="M7 3.34C4.07 5.22 2 8.36 2 12"/><path d="M17 3.34C19.93 5.22 22 8.36 22 12"/>`,
    abstract: `A calibrated plant pathology vision system benchmarked on real field leaf imagery (<strong>AI-Lab-Makerere/beans</strong>), pairing transfer learning with LBFGS temperature scaling, OOD rejection, and pathogen-accurate treatment guidance.`,
    highlights: [
      `<strong>Real field pathology GPU benchmark</strong> — fine-tuned ResNet-18 achieves 96.09% test accuracy (0.961 macro-F1) on Makerere field leaf photos (angular leaf spot, bean rust, healthy).`,
      `<strong>Calibration &amp; OOD safety</strong> — held-out LBFGS temperature scaling cuts ECE 3.1× (0.0243 → 0.0078) with calibrated MSP out-of-distribution rejection AUROC = 0.974.`,
      `<strong>Pathogen-accurate taxonomy</strong> — distinguishes oomycete (late blight), fungal, bacterial, and viral etiologies across 23 crop-disease classes so viral cases recommend vector control instead of fungicides.`,
      `<strong>Field-ready interface</strong> — FastAPI + Streamlit + mobile camera web client.`,
    ],
    benchmarks: [
      { label: "Makerere Beans Test", value: "Acc 96.09% · F1 0.961" },
      { label: "Calibration (T=1.26)", value: "ECE 0.0243 → 0.0078 (3.1×)" },
      { label: "OOD Rejection (MSP)", value: "AUROC 0.9738" },
    ],
    arch: `leaf photo → CNN backbone → LBFGS temperature scaling + MSP OOD gate\n           → pathogen KB (oomycete/viral/bacterial) → treatment protocol`,
    tags: [
      "PyTorch",
      "EfficientNet / ResNet",
      "Calibration",
      "OOD Detection",
      "FastAPI",
      "Streamlit",
    ],
  },
  {
    n: 12,
    slug: "12-protein-explorer",
    name: "ProteinExplorer",
    accent: "teal",
    badge: "BIO",
    area: "Bioinformatics",
    subtitle: "Protein Structure & Sequence Analysis",
    icon: `<path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10"/><path d="M16 4c1 2 2 4 2 8"/><path d="M12 2c2 2 4 5 4 10s-2 8-4 10"/><path d="M2 12h10"/><path d="M12 12h10"/>`,
    abstract: `A protein bioinformatics toolkit verified against real <strong>UniProt &amp; DisProt</strong> sequences, combining biophysical Uversky charge-hydropathy disorder prediction, Gotoh/BLOSUM62 alignment, and pretrained <strong>ESM-2</strong> protein language model embeddings.`,
    highlights: [
      `<strong>Uversky (2000) disorder physics</strong> — replaced uncentered propensities (which falsely scored crystal lysozyme 98% disordered) with the Uversky Charge–Hydropathy boundary + Wootton–Federhen complexity, yielding 11.8× IDP vs. globular enrichment.`,
      `<strong>Pretrained ESM-2 embeddings</strong> — benchmarked <code>facebook/esm2_t6_8M_UR50D</code> (320-dim, Tesla T4) across 16 curated UniProt/DisProt proteins: Cosine Silhouette 0.647 (+0.165 over AA composition) and 87.5% LOO 1-NN family accuracy.`,
      `<strong>Exact sequence biochemistry</strong> — UniProt MW accuracy within 0.0004%, Henderson–Hasselbalch pI, FASTA header preservation, and IUPAC 'X'-tolerant Gotoh/BLOSUM62 alignment.`,
      `<strong>Interactive dashboard</strong> — SVG hydropathy and secondary-structure profiles served via FastAPI.`,
    ],
    benchmarks: [
      { label: "ESM-2 vs AA Silhouette", value: "0.647 vs 0.483 (+0.165)" },
      { label: "DisProt IDP vs Globular", value: "32.8% vs 2.8% (11.8×)" },
      { label: "UniProt MW Precision", value: "0.0004% error · 87.5% 1-NN" },
    ],
    arch: `FASTA → biochemistry (MW/pI) + Uversky CH-plot disorder\n      → Gotoh/BLOSUM62 alignment + ESM-2 (320-dim) embeddings → SVG`,
    tags: [
      "ESM-2 pLM",
      "BioPython",
      "Uversky IDP",
      "BLOSUM62",
      "FastAPI",
      "SVG Charts",
    ],
  },
  {
    n: 13,
    slug: "13-llm-pharma-assistant",
    name: "PharmAssistAI",
    accent: "violet",
    badge: "GenAI",
    area: "Generative AI",
    subtitle: "LLM Pharmaceutical Knowledge Assistant",
    icon: `<path d="M12 2a4 4 0 0 1 4 4c0 1.1-.45 2.1-1.17 2.83L12 12l-2.83-3.17A4 4 0 0 1 12 2z"/><path d="M12 12l2.83 3.17A4 4 0 1 1 9.17 15.17L12 12z"/><path d="M2 12h4M18 12h4"/>`,
    abstract: `A retrieval-augmented pharmaceutical assistant grounding <strong>Claude</strong> responses in FDA drug labels via Hybrid BM25 + dense Reciprocal Rank Fusion (RRF), backed by security-hardened medical safety guardrails and a reproducible IR evaluation harness.`,
    highlights: [
      `<strong>Hardened medical safety guardrails</strong> — closed 9 safety gaps including self-harm/emergency priority ordering (so "overdose" self-harm queries are blocked before emergency routing) and illicit-synthesis / off-topic filtering (Guardrail F1 = 1.00).`,
      `<strong>Hybrid RRF retrieval &amp; IR harness</strong> — fuses BM25 lexical matching with TF-IDF/LSA semantic retrieval via Reciprocal Rank Fusion, achieving Recall@1 = 1.00, MRR = 1.00, and NDCG@3 = 1.00 on FDA label queries.`,
      `<strong>Grounded citations</strong> — attributes claims directly to source FDA label sections over ChromaDB with MMR re-ranking.`,
      `<strong>Streaming UX</strong> — WebSocket token streaming with rate limiting and 116 automated tests.`,
    ],
    benchmarks: [
      { label: "Hybrid RRF Retrieval", value: "Recall@1 1.00 · MRR 1.00" },
      { label: "Ranking Quality", value: "NDCG@3 = 1.000" },
      { label: "Safety Guardrail Audit", value: "F1 = 1.00 · 116 tests" },
    ],
    arch: `query → safety guardrail (harmful > emergency > off-topic)\n      → Hybrid BM25 + Dense RRF → Claude grounded prompt → WebSocket`,
    tags: [
      "Claude API",
      "Hybrid RRF RAG",
      "ChromaDB",
      "Safety Guardrails",
      "FastAPI",
      "WebSocket",
    ],
  },
  {
    n: 14,
    slug: "14-streaming-pipeline",
    name: "StreamRx",
    accent: "cyan",
    badge: "DE 1",
    area: "Cloud AI/ML",
    subtitle: "Real-time Pharma Event Streaming",
    icon: `<path d="M2 12h4l3-9 6 18 3-9h4"/>`,
    abstract: `A high-throughput pharmacovigilance streaming pipeline over Kafka and AWS Kinesis with sliding-window disproportionality analysis, Haldane–Anscombe zero-cell correction, and WHO-UMC Bayesian IC025 signal detection.`,
    highlights: [
      `<strong>Zero-cell pharmacovigilance</strong> — adds Haldane–Anscombe (+0.5) continuity correction and WHO-UMC <code>IC / IC025</code> so drug-specific adverse events with zero background comparator cases (<code>c = 0</code>) are caught immediately.`,
      `<strong>Resilient stream adapters</strong> — fixed Kinesis batch-commit record loss on partial failure and wired prescription DDI alert buffering.`,
      `<strong>High-throughput processing</strong> — Faust stream agents sustain 32.6k rx/s and 122.3k AE/s with zero DLQ drops.`,
      `<strong>Cloud infrastructure</strong> — AWS MSK, Kinesis Firehose, S3 Parquet sink, and CloudFormation IaC.`,
    ],
    benchmarks: [
      { label: "Prescription DDI Stream", value: "32,577 events / sec" },
      { label: "Adverse Event Signal Stream", value: "122,264 events / sec (0 DLQ)" },
      { label: "Zero-Cell Signal (c=0)", value: "PRR 933.7 · IC025 3.24" },
    ],
    arch: `events → Kafka / Kinesis → Faust sliding window\n       → Haldane–Anscombe PRR/ROR + IC025 → S3 Parquet + alerts`,
    tags: [
      "Kafka",
      "Kinesis",
      "Faust",
      "AWS MSK",
      "S3 Parquet",
      "WHO-UMC IC025",
      "CloudFormation",
    ],
  },
  {
    n: 15,
    slug: "15-ab-testing-platform",
    name: "ModelLab",
    accent: "magenta",
    badge: "DE 3",
    area: "Full Stack / Low Latency",
    subtitle: "A/B Testing Platform for ML Models",
    icon: `<path d="M12 20V10"/><path d="M18 20V4"/><path d="M6 20v-4"/><rect x="3" y="3" width="18" height="18" rx="2"/>`,
    abstract: `A production ML experimentation platform with frequentist, Bayesian, and always-valid sequential statistics — validated via Monte Carlo simulations confirming SRM integrity, 49% CUPED variance reduction, and safe continuous peeking via mSPRT.`,
    highlights: [
      `<strong>Always-valid sequential testing (mSPRT)</strong> — Johari et al. (2017) mixture SPRT slashes 10-look continuous peeking null FPR from 19.0% (naive t-test) down to 1.17%.`,
      `<strong>CUPED variance reduction</strong> — Deng et al. (2013) pre-experiment covariate adjustment achieves 49.2% empirical variance reduction (theoretical 49.0% at ρ = 0.70), lifting power from 47.0% to 70.3%.`,
      `<strong>Sample Ratio Mismatch (SRM)</strong> — automatic chi-squared traffic-split guard prevents corrupted rollouts alongside O'Brien–Fleming / Pocock alpha spending and BH-FDR.`,
      `<strong>Bayesian &amp; routing stack</strong> — Beta-Binomial / Normal-Normal posteriors, consistent-hash bucketing, and champion/challenger promotion.`,
    ],
    benchmarks: [
      { label: "10-Look Peeking Null FPR", value: "19.0% → 1.17% (mSPRT)" },
      { label: "CUPED Variance Reduction", value: "49.2% (Power 47% → 70.3%)" },
      { label: "Test Coverage", value: "78 statistical & API tests" },
    ],
    arch: `traffic → consistent-hash bucket + SRM check\n        → CUPED + Welch/Bayesian/mSPRT → champion/challenger`,
    tags: [
      "mSPRT",
      "CUPED",
      "Bayesian A/B",
      "SRM",
      "FastAPI",
      "Redis",
      "PostgreSQL",
    ],
  },
  {
    n: 16,
    slug: "16-pharma-etl-informatica",
    name: "PharmaFlow",
    accent: "amber",
    badge: "DE 4",
    area: "Data / ETL",
    subtitle: "Informatica-Style ETL Framework",
    icon: `<path d="M4 6h16M4 12h16M4 18h16"/><path d="M8 6v12"/><path d="M16 6v12"/>`,
    abstract: `A Python ETL framework mirroring <strong>Informatica PowerCenter</strong> semantics (Mappings, Sessions, Workflows, 11 transformations) with a verified high-throughput SCD Type-2 temporal integrity auditor.`,
    highlights: [
      `<strong>SCD Type-2 temporal auditor</strong> — validates <code>NO_OVERLAP</code>, <code>NO_GAP</code>, and <code>SINGLE_CURRENT</code> invariants across effective-dated dimension histories at 2.13M rows/sec.`,
      `<strong>PowerCenter architecture</strong> — Mappings, Sessions, Workflows, and 11 transformations (Expression, Lookup, Router, Aggregator, UpdateStrategy, Rank, Normalizer).`,
      `<strong>Pharmacovigilance pipelines</strong> — Drug Master SCD2, Clinical Trial XML, and FAERS MedDRA-standardized PRR/ROR workflows.`,
      `<strong>Operations</strong> — Oracle PL/SQL SCD2 merges, Control-M XML jobs, and UNIX wrapper scripts.`,
    ],
    benchmarks: [
      { label: "SCD Type-2 Validation Speed", value: "2.13M rows/s (2.35 ms/5k)" },
      { label: "Temporal Anomaly Recall", value: "30 / 30 (100%, 3 rules)" },
      { label: "Test Coverage", value: "74 framework & ETL tests" },
    ],
    arch: `source → Mapping (11 Informatica transforms) → Session/Workflow\n       → SCD2 target → temporal integrity auditor (no overlap/gap)`,
    tags: [
      "Informatica Patterns",
      "SCD Type 2",
      "PL/SQL",
      "ETL",
      "Control-M",
      "UNIX",
    ],
  },
  {
    n: 17,
    slug: "17-wildlife-classifier",
    name: "WildEye",
    accent: "teal",
    badge: "BIO",
    area: "Conservation ML",
    subtitle: "Wildlife Species Classifier",
    icon: `<path d="M20 21v-2a4 4 0 0 0-3-3.87"/><path d="M4 21v-2a4 4 0 0 1 3-3.87"/><circle cx="12" cy="7" r="4"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/><path d="M8 3.13a4 4 0 0 0 0 7.75"/>`,
    abstract: `A conservation camera-trap vision &amp; ecology platform pairing a calibrated <strong>MobileNetV3-Large</strong> edge model (4.55× faster in ONNX Runtime) with verified biodiversity estimators including Chao1 asymptotic richness.`,
    highlights: [
      `<strong>Edge ONNX speedup benchmark</strong> — MobileNetV3-Large fine-tuned on real animal imagery (Tesla T4) exports cleanly to ONNX Runtime, accelerating CPU inference 4.55× (13.48 ms → 2.96 ms).`,
      `<strong>Calibrated wildlife predictions</strong> — held-out temperature scaling (T = 2.06) reduces ECE 3.7× (0.0860 → 0.0231) and NLL from 0.611 to 0.445.`,
      `<strong>Quantitative ecology suite</strong> — Shannon H′, Gini–Simpson (1−D), Pielou evenness, naive occupancy, diel activity, co-occurrence, and bias-corrected <strong>Chao1 asymptotic species richness</strong>.`,
      `<strong>Serverless conservation pipeline</strong> — IR/night-vision normalization, AWS Lambda, DynamoDB, and Streamlit dashboard.`,
    ],
    benchmarks: [
      { label: "ONNX Runtime Edge Speedup", value: "2.96 ms vs 13.48 ms (4.55×)" },
      { label: "Calibration (T=2.06)", value: "ECE 0.086 → 0.023 (3.7×)" },
      { label: "Animal Test (n=6,000)", value: "Acc 85.1% · F1 0.853" },
    ],
    arch: `camera trap → IR norm → MobileNetV3 (ONNX, 2.96ms)\n            → biodiversity engine (Shannon · Simpson · Chao1 · occupancy)`,
    tags: [
      "PyTorch",
      "MobileNetV3",
      "ONNX Runtime",
      "Chao1 Richness",
      "Lambda / DynamoDB",
      "Conservation",
    ],
  },
  {
    n: 18,
    slug: "18-recipe-optimizer",
    name: "NutriOptimize",
    accent: "teal",
    badge: "FUN",
    area: "Optimization",
    subtitle: "AI Recipe & Nutrition Optimizer",
    icon: `<path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2z"/><path d="M15 9l-3 3-3-3"/><path d="M12 12v6"/>`,
    abstract: `A multi-objective constrained nutrition optimizer using <strong>SLSQP</strong> and explicit nutrition-vs-taste <strong>Pareto frontier</strong> tracing, incorporating nutrient bioavailability science and allergen-safe category fallback.`,
    highlights: [
      `<strong>Multi-objective Pareto frontier</strong> — traces non-dominated trade-offs between nutritional density and culinary taste preservation across SLSQP weight sweeps.`,
      `<strong>Dietary-safe substitution fallback</strong> — resolves vegan/gluten-free cross-category swaps (e.g., <code>PROTEIN_ANIMAL → PROTEIN_PLANT + LEGUME</code>) instead of returning empty candidate sets.`,
      `<strong>Bioavailability-aware</strong> — models heme vs. non-heme iron absorption, oxalate-bound calcium, and curcumin–piperine synergy against AHA/DRI targets.`,
      `<strong>Precision scaling</strong> — fixed 2-decimal portion-size rounding and verified feasibility across 60 optimization tests.`,
    ],
    benchmarks: [
      { label: "Pareto Frontier Generation", value: "Non-dominated nutrition/taste" },
      { label: "Constraint Feasibility", value: "100% DRI / dietary compliance" },
      { label: "Test Coverage", value: "60 optimizer & API tests" },
    ],
    arch: `recipe → bioavailability nutrition vectors → SLSQP + Pareto sweep\n       → dietary-safe substitutions → FastAPI meal planner`,
    tags: [
      "scipy.optimize",
      "Pareto Frontier",
      "Nutritional Science",
      "FastAPI",
      "Constraint Satisfaction",
    ],
  },
  {
    n: 19,
    slug: "19-pharma-forecaster",
    name: "PharmaForecast",
    accent: "green",
    badge: "DE 2",
    area: "MLOps / Forecasting",
    subtitle: "Time Series Forecasting for Pharma",
    icon: `<path d="M3 3v18h18"/><path d="M7 16l4-8 4 4 4-12"/>`,
    abstract: `An ensemble pharmaceutical demand forecasting system evaluated with leakage-free <strong>causal expanding-window backtesting</strong>, seasonal-naive MASE benchmarking, and distribution-free <strong>split-conformal prediction intervals</strong>.`,
    highlights: [
      `<strong>Causal expanding-window backtesting</strong> — 12-fold rolling evaluation against seasonal naive baselines confirms SARIMA beats naive persistence (MASE = 0.852).`,
      `<strong>Split-conformal prediction intervals</strong> — calibrates finite-sample uncertainty bounds achieving 92.86% empirical coverage for a 90% nominal target.`,
      `<strong>Drift &amp; library hardening</strong> — fixed drift reference-slice bug (comparing recent window strictly against prior history), pandas 3 fillna compatibility, and statsmodels 0.15 forecast API.`,
      `<strong>MLOps orchestration</strong> — ADF/KPSS stationarity diagnostics, Ljung–Box residual tests, and Airflow retraining triggers.`,
    ],
    benchmarks: [
      { label: "12-Fold Causal Backtest", value: "MASE 0.852 (< 1.0 naive)" },
      { label: "90% Conformal Coverage", value: "92.86% empirical coverage" },
      { label: "Test Coverage", value: "35 backtest & model tests" },
    ],
    arch: `demand series → ADF/KPSS → SARIMA / Prophet / ML ensemble\n              → causal expanding backtest (MASE) + split-conformal PIs`,
    tags: [
      "SARIMA",
      "Conformal Prediction",
      "MASE Backtest",
      "Prophet",
      "Airflow",
      "CloudFormation",
    ],
  },
  {
    n: 20,
    slug: "20-pharma-agents",
    name: "PharmaAgents",
    accent: "violet",
    badge: "GenAI",
    area: "Generative AI",
    subtitle: "Multi-Agent AI Research System",
    icon: `<circle cx="6" cy="6" r="3"/><circle cx="18" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="18" r="3"/><path d="M9 6h6M6 9v6M18 9v6M9 18h6"/>`,
    abstract: `A multi-agent pharmaceutical research platform on the <strong>Claude API</strong> where Literature, Drug Safety, Medicinal Chemistry, and Regulatory agents collaborate using verified <strong>RDKit</strong> cheminformatics and official PAINS structural alert catalogs.`,
    highlights: [
      `<strong>Real RDKit cheminformatics tools</strong> — replaced regex molecular estimates with exact RDKit descriptors (MW, LogP, TPSA, HBD/HBA, QED) verified to exact precision across 11 clinical compounds.`,
      `<strong>Official PAINS FilterCatalog</strong> — flags pan-assay interference substructures (rhodanines, catechols, quinones) using RDKit's curated PAINS A/B/C catalog.`,
      `<strong>Specialized agent orchestration</strong> — coordinator decomposes multi-hop drug queries across four domain agents with structured tool invocation and synthesis.`,
      `<strong>Real-time streaming</strong> — FastAPI WebSocket streaming of intermediate agent steps and 72 tests.`,
    ],
    benchmarks: [
      { label: "RDKit Descriptor Accuracy", value: "Exact MW on 11 FDA drugs" },
      { label: "PAINS Structural Alerts", value: "100% on rhodanine/quinone" },
      { label: "Test Coverage", value: "72 agent & tool tests" },
    ],
    arch: `query → coordinator → [Literature · Safety · RDKit/PAINS · Regulatory]\n      → structured synthesis → WebSocket streamed report`,
    tags: [
      "Claude API",
      "Multi-Agent",
      "RDKit",
      "PAINS FilterCatalog",
      "Tool Use",
      "FastAPI",
    ],
  },
  {
    n: 21,
    slug: "21-clinical-trial-eda",
    name: "ClinicalTrialEDA",
    accent: "teal",
    badge: "PHARMA",
    area: "Biostatistics",
    subtitle: "Trial Analytics & Biomarker Discovery",
    icon: `<path d="M3 3v18h18"/><rect x="6" y="11" width="3" height="7"/><rect x="11" y="7" width="3" height="11"/><rect x="16" y="13" width="3" height="5"/>`,
    abstract: `A complete four-notebook biostatistics readout of a synthetic <strong>Phase III</strong> anti-inflammatory trial (RX-7281 vs. Placebo, N = 1,200), covering Table 1 balance, Woolf 95% CI odds ratios, predictive treatment×biomarker interaction screening (BH-FDR), and Kaplan–Meier / Cox PH survival analysis.`,
    highlights: [
      `<strong>Confirmatory primary &amp; survival endpoints</strong> — explicitly oriented active-vs-placebo Odds Ratio (OR = 24.85, 95% Woolf CI [18.30, 33.73]), Kaplan–Meier median PFS (62.6 vs 38.3 wks, log-rank p = 3.89e-9), and Cox PH HR = 0.665.`,
      `<strong>Predictive vs. prognostic interaction screen</strong> — OLS treatment×biomarker interaction testing with Benjamini–Hochberg FDR cleanly recovers IL-6 (q = 1.1e-5) and TNF-α (q = 0.0071) with zero false discoveries across 5 null markers.`,
      `<strong>All 4 notebooks executed &amp; rendered</strong> — complete end-to-end narrative with Table 1, biomarker violins, subgroup forest plot, volcano plot, interaction slopes, and stratified KM curves.`,
      `<strong>Tested biostatistics package</strong> — reusable <code>src/clinical_eda/</code> modules keep notebooks concise and deterministic.`,
    ],
    benchmarks: [
      { label: "Primary Endpoint (N=1,200)", value: "OR 24.85 (80.4% vs 14.1%)" },
      { label: "PFS Survival (Cox / KM)", value: "HR 0.665 · 62.6 vs 38.3w" },
      { label: "Predictive Biomarkers (FDR)", value: "IL-6 & TNF-α (0 FP)" },
    ],
    arch: `Phase III trial (N=1,200) → Table 1 + Woolf OR + Forest Plot\n                          → OLS interaction (BH-FDR) + KM / Cox PH`,
    tags: [
      "Jupyter",
      "Biostatistics",
      "Kaplan–Meier",
      "Cox PH",
      "BH-FDR",
      "lifelines",
      "statsmodels",
    ],
    notebooks: [
      {
        file: "notebooks/01_data_generation.html",
        name: "01 · Data Generation",
        desc: "Synthetic RX-7281 Phase III dataset pipeline & sanity checks",
        live: true,
      },
      {
        file: "notebooks/02_exploratory_analysis.html",
        name: "02 · Exploratory Analysis",
        desc: "Demographics, biomarker violins, correlation matrix, missingness",
        live: true,
      },
      {
        file: "notebooks/03_statistical_testing.html",
        name: "03 · Statistical Testing",
        desc: "Table 1 balance (BH-FDR), Woolf 95% CI Odds Ratio, subgroup forest plot",
        live: true,
      },
      {
        file: "notebooks/04_biomarker_discovery.html",
        name: "04 · Biomarker Discovery",
        desc: "Treatment×biomarker interaction volcano (BH-FDR), KM & Cox PH survival",
        live: true,
      },
    ],
  },
];

const ARROW = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M5 12h14M12 5l7 7-7 7"/></svg>`;
const BACK = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M19 12H5M12 19l-7-7 7-7"/></svg>`;
const GH = `<svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 1.5a10.5 10.5 0 0 0-3.32 20.46c.52.1.71-.23.71-.5v-1.75c-2.92.64-3.54-1.25-3.54-1.25-.48-1.21-1.16-1.53-1.16-1.53-.95-.65.07-.64.07-.64 1.05.07 1.6 1.08 1.6 1.08.94 1.6 2.46 1.14 3.06.87.1-.68.37-1.14.66-1.4-2.33-.27-4.78-1.17-4.78-5.2 0-1.15.41-2.09 1.08-2.83-.11-.27-.47-1.34.1-2.79 0 0 .88-.28 2.88 1.08a9.96 9.96 0 0 1 5.24 0c2-1.36 2.88-1.08 2.88-1.08.57 1.45.21 2.52.1 2.79.67.74 1.08 1.68 1.08 2.83 0 4.04-2.46 4.93-4.8 5.19.38.33.71.97.71 1.96v2.9c0 .28.19.61.72.5A10.5 10.5 0 0 0 12 1.5z"/></svg>`;

const nbIcon = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><rect x="4" y="3" width="16" height="18" rx="2"/><path d="M8 3v18"/><path d="M11 8h6M11 12h6M11 16h3"/></svg>`;

function benchmarksSection(p, numStr) {
  if (!p.benchmarks || p.benchmarks.length === 0) return "";
  const cells = p.benchmarks
    .map(
      (b) =>
        `          <div class="meta-cell"><div class="meta-label">${b.label}</div><div class="meta-value">${b.value}</div></div>`
    )
    .join("\n");
  return `
      <section class="brief">
        <div class="section-eyebrow"><span class="num">${numStr}</span> Verification</div>
        <h2>Empirical benchmarks</h2>
        <div class="meta-grid" style="margin-top:0.6rem">
${cells}
        </div>
      </section>`;
}

function notebooksSection(p, numStr) {
  if (!p.notebooks) return "";
  const items = p.notebooks
    .map((nb) => {
      if (nb.live) {
        return `        <a class="nb-item live" href="${nb.file}" target="_blank" rel="noopener">
          <span class="nb-meta"><span class="nb-icon">${nbIcon}</span><span><span class="nb-name">${nb.name}</span><span class="nb-desc">${nb.desc}</span></span></span>
          <span class="nb-status">View notebook ${ARROW}</span>
        </a>`;
      }
      return `        <div class="nb-item stub">
          <span class="nb-meta"><span class="nb-icon">${nbIcon}</span><span><span class="nb-name">${nb.name}</span><span class="nb-desc">${nb.desc}</span></span></span>
          <span class="nb-status muted">In progress</span>
        </div>`;
    })
    .join("\n");
  return `
      <section class="brief">
        <div class="section-eyebrow"><span class="num">${numStr}</span> Notebooks</div>
        <h2>Rendered Jupyter notebooks</h2>
        <p class="abstract" style="margin-bottom:1.4rem">The analysis narrative is captured in Jupyter notebooks, executed and rendered to HTML for direct viewing.</p>
        <div class="nb-list">
${items}
        </div>
      </section>`;
}

const ARTIFACT_CAPTIONS = {
  "01-pharma-sentinel": "Live openFDA FAERS disproportionality signal readout (WHO-UMC lower credibility bound IC025 across 400 real reports).",
  "02-cloud-genomics": "Gene-grouped 5-tier confusion matrix (50 held-out genes) alongside Tavtigian Bayesian ACMG evidence weights.",
  "03-feature-forge": "Baseline-anchored quantile PSI overlay and 20-feature null false-alarm rate before vs. after Benjamini–Hochberg FDR.",
  "04-drug-interaction-ml": "Real RDKit 2D molecular depictions of clinical drugs used in the symmetric DDI & Bemis–Murcko scaffold benchmark.",
  "05-rx-predict": "Held-out probability calibration reliability curve (ECE 0.066 → 0.046) and measured sub-2 ms inference latency distribution.",
  "06-biomarker-dash": "Simulated ICU heart-rate stream showing sensor-spike immunity (Theil–Sen vs. OLS) and CUSUM deterioration onset.",
  "07-pharma-data-vault": "CDISC SDTM & Data Vault 2.0 defect audit across 250 injected anomalies (100% recall, 0 false positives).",
  "08-reg-record": "Linear O(N) SHA-256 chain verification timing (2.55 ms / 5,000 entries) and 100% tamper-attack detection matrix.",
  "09-cell-vision": "Normalized peripheral blood smear plate, trained Grad-CAM lobe focus, and Adebayo weight-randomization check (ρ = 0.175).",
  "10-molecule-gen": "Real RDKit 2D depictions & QED drug-likeness scores of novel chemical structures from the MoleculeNet ESOL space.",
  "11-plant-pathologist": "Leaf chlorosis/necrosis lesion segmentation mask paired with calibrated out-of-distribution rejection scores (AUROC 0.974).",
  "12-protein-explorer": "Real UniProt globular proteins and DisProt intrinsically disordered proteins plotted against the Uversky (2000) boundary.",
  "13-llm-pharma-assistant": "FDA drug-label retrieval evaluation comparing BM25, dense semantic search, and Hybrid Reciprocal Rank Fusion.",
  "14-streaming-pipeline": "Real-time sliding-window WHO-UMC IC025 trajectory catching a zero-cell drug-specific safety signal at 3 cases.",
  "15-ab-testing-platform": "Monte Carlo peeking control (naive 19.0% FPR vs. mSPRT 1.17%) and CUPED pre-period variance reduction power gain.",
  "16-pharma-etl-informatica": "SCD Type-2 temporal integrity audit illustrating valid contiguous history vs. overlap, date-gap, and dual-current anomalies.",
  "17-wildlife-classifier": "24-hour polar diel activity rose (crepuscular deer vs. nocturnal owl) and MobileNetV3 ONNX Runtime 4.55× CPU speedup.",
  "18-recipe-optimizer": "Multi-objective SLSQP Pareto frontier tracing optimal nutrition-vs-taste trade-offs against dominated reformulations.",
  "19-pharma-forecaster": "Causal pharma demand forecast with distribution-free 90% split-conformal prediction band (92.9% empirical coverage).",
  "20-pharma-agents": "Real RDKit 2D structures highlighting official PAINS structural alerts (rhodanine, catechol, quinone) vs. clean FDA drugs.",
  "21-clinical-trial-eda": "Phase III Kaplan–Meier progression-free survival curves (HR 0.665) and BH-FDR predictive biomarker screen from clinical_eda.",
};

const WIDGET_META = {
  "01-pharma-sentinel": ["Interactive Negation Tester", "Edit the clinical note or click an example"],
  "02-cloud-genomics": ["Interactive ACMG Classifier", "Adjust frequency, REVEL score & LoF evidence"],
  "03-feature-forge": ["Interactive Drift Simulator", "Drag mean shift to test anchored PSI"],
  "04-drug-interaction-ml": ["Interactive Drug-Pair Explorer", "Pick two drugs & swap order to verify symmetry"],
  "05-rx-predict": ["Interactive Metabolizer Simulator", "Choose drug & star-allele phenotype"],
  "06-biomarker-dash": ["Interactive Sensor-Spike Playground", "Toggle spike to compare OLS vs. Theil–Sen"],
  "07-pharma-data-vault": ["Interactive DV2.0 Key & CDISC Check", "Edit NDC / NCT formatting live"],
  "08-reg-record": ["Interactive 21 CFR Part 11 Chain", "Tamper Entry #102 to break the SHA-256 chain"],
  "09-cell-vision": ["Interactive Temperature Calibration", "Slide T to inspect softmax confidence"],
  "10-molecule-gen": ["Interactive Latent-Space Interpolator", "Slide between Aspirin and Ibuprofen"],
  "11-plant-pathologist": ["Interactive OOD Gate & Pathogen Router", "Test field inputs & adjust confidence gate"],
  "12-protein-explorer": ["Interactive Protein Sequence Analyzer", "Switch real proteins or paste any sequence"],
  "13-llm-pharma-assistant": ["Interactive Safety Gate & RAG Router", "Click clinical, harmful, emergency & off-topic queries"],
  "14-streaming-pipeline": ["Interactive Zero-Cell Signal Calculator", "Set comparator c = 0 to test naive vs. IC025"],
  "15-ab-testing-platform": ["Interactive Peeking & CUPED Simulator", "Adjust peek count and pre-period correlation"],
  "16-pharma-etl-informatica": ["Interactive SCD Type-2 Auditor", "Inject overlap, gap, or dual-current faults"],
  "17-wildlife-classifier": ["Interactive Chao1 Richness Estimator", "Adjust observed species & rare singletons"],
  "18-recipe-optimizer": ["Interactive Nutrition–Taste Explorer", "Slide preference & toggle vegan fallback"],
  "19-pharma-forecaster": ["Interactive Conformal Band Explorer", "Switch target coverage (80% / 90% / 95%)"],
  "20-pharma-agents": ["Interactive Multi-Agent Dispatcher", "Dispatch a compound across 4 specialist agents"],
  "21-clinical-trial-eda": ["Interactive Biomarker Cutoff Explorer", "Raise inflammation cutoff to enrich benefit"],
};

function artPlateHtml(p) {
  const webp = join(__dirname, "projects", "art", `${p.slug}.webp`);
  if (!existsSync(webp)) return "";
  return `
      <figure class="art-plate">
        <img src="art/${p.slug}.webp" alt="Editorial cyanotype scientific illustration for ${p.name}" loading="eager" decoding="async" />
      </figure>`;
}

function widgetSection(p, numStr) {
  const meta = WIDGET_META[p.slug];
  if (!meta) return "";
  return `
    <section class="brief">
      <div class="section-eyebrow"><span class="num">${numStr}</span> Interactive Playground</div>
      <h2>${meta[0]}</h2>
      <div class="widget-card">
        <div class="widget-head">
          <span class="widget-badge">Live in Browser</span>
          <span class="widget-hint">${meta[1]}</span>
        </div>
        <div class="widget-body widget-mount" data-widget="${p.slug}"></div>
      </div>
    </section>`;
}

function artifactSection(p, numStr) {
  const svgPath = join(__dirname, "projects", "artifacts", `${p.slug}.svg`);
  const pngPath = join(__dirname, "projects", "artifacts", `${p.slug}.png`);
  const cap = ARTIFACT_CAPTIONS[p.slug] || `Real output artifact generated from ${p.name}.`;
  let media = "";
  if (existsSync(svgPath)) {
    media = `<img src="artifacts/${p.slug}.svg" alt="RDKit molecular structures for ${p.name}" loading="lazy" />`;
  } else if (existsSync(pngPath)) {
    media = `<img src="artifacts/${p.slug}.png" alt="Real domain output artifact for ${p.name}" loading="lazy" />`;
  } else {
    return "";
  }
  return `
    <section class="brief">
      <div class="section-eyebrow"><span class="num">${numStr}</span> Real Domain Artifact</div>
      <h2>Actual output from code &amp; data</h2>
      <figure class="artifact-frame">
        <div class="artifact-media">${media}</div>
        <figcaption class="figure-caption">${cap}</figcaption>
      </figure>
    </section>`;
}

function diagramSection(p, numStr) {
  const diag = DIAGRAMS[p.slug];
  if (!diag) return "";
  return `
    <section class="brief">
      <div class="section-eyebrow"><span class="num">${numStr}</span> System Schematic</div>
      <h2>${diag.heading}</h2>
      <figure class="figure-card">
        <div class="figure-stage">
${diag.svg}
        </div>
        <figcaption class="figure-caption">${diag.caption}</figcaption>
      </figure>
    </section>`;
}

function page(p) {
  let secNum = 2;
  const widgetHtml = widgetSection(p, String(secNum++).padStart(2, "0"));
  const artifactHtml = artifactSection(p, String(secNum++).padStart(2, "0"));
  const diagramHtml = diagramSection(p, String(secNum++).padStart(2, "0"));
  const techNum = String(secNum++).padStart(2, "0");
  const benchHtml = p.benchmarks
    ? benchmarksSection(p, String(secNum++).padStart(2, "0"))
    : "";
  const nbHtml = p.notebooks
    ? notebooksSection(p, String(secNum++).padStart(2, "0"))
    : "";
  const stackNum = String(secNum).padStart(2, "0");

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>${p.name} — ${p.subtitle} | Daniel Siegle</title>
  <meta name="description" content="${p.subtitle}. ${p.name}, project ${String(p.n).padStart(2, "0")} of the applied AI/ML portfolio.">
  <meta name="theme-color" content="#11325f">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;600;700&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&family=Syne:wght@400;500;600;700;800&family=IBM+Plex+Sans:ital,wght@0,300;0,400;0,500;0,600&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="project.css?v=2">
  <link rel="stylesheet" href="../themes.css?v=3">
  <link rel="stylesheet" href="../widgets.css?v=1">
  <style>:root { --accent: var(--${p.accent}); }</style>
  <script src="../theme.js?v=2"></script>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <a class="back-link" href="../index.html#projects">${BACK} Portfolio</a>
      <span class="topbar-id">PROJECT ${String(p.n).padStart(2, "0")} / 21</span>
    </div>
  </header>

  <main class="wrap">
    <header class="brief-header">
      <div class="eyebrow">Project ${String(p.n).padStart(2, "0")} · ${p.area}</div>
      <div class="brief-headline">
        <div class="brief-icon"><svg viewBox="0 0 24 24" fill="none" stroke="var(--accent)" stroke-width="1.5">${p.icon}</svg></div>
        <div>
          <span class="badge">${p.badge}</span>
          <h1 class="brief-title">${p.name}</h1>
          <p class="brief-subtitle">${p.subtitle}</p>
        </div>
      </div>
      <div class="meta-grid">
        <div class="meta-cell"><div class="meta-label">Domain</div><div class="meta-value">${p.area}</div></div>
        <div class="meta-cell"><div class="meta-label">Track</div><div class="meta-value">${p.badge}</div></div>
        <div class="meta-cell"><div class="meta-label">Source</div><div class="meta-value"><a href="${REPO}/${p.slug}">View on GitHub ↗</a></div></div>
      </div>${artPlateHtml(p)}
    </header>

    <section class="brief">
      <div class="section-eyebrow"><span class="num">01</span> Overview</div>
      <h2>${p.subtitle}</h2>
      <p class="abstract">${p.abstract}</p>
    </section>
${widgetHtml}${artifactHtml}${diagramHtml}
    <section class="brief">
      <div class="section-eyebrow"><span class="num">${techNum}</span> Key Techniques</div>
      <h2>Methods &amp; engineering</h2>
      <ul class="highlights">
${p.highlights.map((h) => `        <li>${h}</li>`).join("\n")}
      </ul>
    </section>
${benchHtml}${nbHtml}
    <section class="brief">
      <div class="section-eyebrow"><span class="num">${stackNum}</span> Stack</div>
      <h2>Technologies</h2>
      <div class="tags">
${p.tags.map((t) => `        <span class="tag">${t}</span>`).join("\n")}
      </div>
    </section>

    <footer class="brief-footer">
      <div class="cta-row">
        <a class="cta cta-primary" href="${REPO}/${p.slug}">${GH} Source code</a>
        <a class="cta cta-ghost" href="../index.html#projects">${BACK} All projects</a>
      </div>
      <div class="colophon">Applied AI/ML Portfolio · Project ${String(p.n).padStart(2, "0")} of 21 · ${p.name}</div>
    </footer>
  </main>
  <script src="../widgets.js?v=1" defer></script>
</body>
</html>
`;
}

let count = 0;
for (const p of PROJECTS) {
  const out = join(__dirname, "projects", `${p.slug}.html`);
  writeFileSync(out, page(p));
  count++;
}
console.log(`Generated ${count} project pages into projects/`);

// Inject centralized theme switcher + back navigation bar into all rendered notebooks
const nbDir = join(__dirname, "projects", "notebooks");
const nbHeadTag = `<!-- PORTFOLIO_THEME_START -->
<meta name="theme-color" content="#11325f" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;600;700&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&family=Syne:wght@400;500;600;700;800&family=IBM+Plex+Sans:ital,wght@0,300;0,400;0,500;0,600&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet" />
<link rel="stylesheet" href="../../themes.css?v=2" />
<script src="../../theme.js?v=2"></script>
<!-- PORTFOLIO_THEME_END -->`;

const nbBarTag = (label) => `<!-- PORTFOLIO_TOPBAR_START -->
<header class="nb-topbar">
  <a href="../21-clinical-trial-eda.html">&larr; ClinicalTrialEDA</a>
  <span class="nb-topbar-right">${label} &middot; <a href="../../index.html#projects">All Projects</a></span>
</header>
<!-- PORTFOLIO_TOPBAR_END -->`;

let nbCount = 0;
for (const fname of readdirSync(nbDir).filter((f) => f.endsWith(".html")).sort()) {
  const full = join(nbDir, fname);
  let html = readFileSync(full, "utf8");
  // Strip any previous injected blocks for clean idempotency
  html = html.replace(/<!-- PORTFOLIO_THEME_START -->[\s\S]*?<!-- PORTFOLIO_THEME_END -->\n?/g, "");
  html = html.replace(/<!-- PORTFOLIO_TOPBAR_START -->[\s\S]*?<!-- PORTFOLIO_TOPBAR_END -->\n?/g, "");

  html = html.replace("</head>", `${nbHeadTag}\n</head>`);
  const label = fname.replace(/\.html$/, "").replace(/_/g, " ");
  html = html.replace(/(<body[^>]*>)/, `$1\n${nbBarTag(label)}`);
  writeFileSync(full, html);
  nbCount++;
}
console.log(`Wired theme switcher into ${nbCount} notebook pages in projects/notebooks/`);
