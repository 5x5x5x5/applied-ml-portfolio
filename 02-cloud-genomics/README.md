# CloudGenomics - Genomic Variant Classification Service

ML-powered classification of genetic variants (SNPs, indels) into ACMG/AMP categories (**benign**, **likely benign**, **VUS**, **likely pathogenic**, **pathogenic**) deployed on AWS with a HIPAA-aligned security design and DataDog monitoring.

> **Scope note:** This is a portfolio/demo project. It ships an encryption and audit-logging module (`security/encryption.py`) that demonstrates a HIPAA-aligned design (KMS envelope encryption, field-level encryption, audit trail), but that module is **not yet wired into the demo FastAPI app** -- the API layer currently exposes classification/monitoring/pipeline endpoints only. The security controls below describe the intended production design; treat "HIPAA-compliant" as "HIPAA-aligned design, not an audited/certified deployment."

## Architecture Overview

```
                         +------------------+
                         |   API Gateway    |
                         |   + WAF v2       |
                         +--------+---------+
                                  |
                         +--------v---------+
                         |  Internal ALB    |
                         |  (Multi-AZ)      |
                         +--------+---------+
                                  |
                   +--------------+--------------+
                   |                             |
            +------v------+              +-------v-----+
            | ECS Fargate |              | ECS Fargate |
            | (AZ-1)      |              | (AZ-2)      |
            +------+------+              +-------+-----+
                   |                             |
         +---------+---------+-----------+-------+
         |                   |                   |
   +-----v-----+    +-------v-------+    +------v------+
   | RDS PG    |    | S3 (VCF +     |    | KMS CMK     |
   | Multi-AZ  |    | Results)      |    | Encryption  |
   +-----------+    +-------+-------+    +-------------+
                            |
                    +-------v-------+
                    | Step Functions|
                    | Pipeline      |
                    +---------------+
```

**Key design decisions:**
- **Private subnets only** -- no public internet access; all AWS service access via VPC endpoints
- **Envelope encryption** -- KMS-managed keys with AES-256-GCM for genomic data at rest. A local (non-KMS) dev fallback wraps each data key under a KEK derived (PBKDF2-HMAC-SHA256) from an out-of-band `LOCAL_MASTER_KEY`; the ciphertext envelope alone cannot be decrypted, and the fallback refuses to run if no master key is configured
- **Field-level encryption** -- PHI fields encrypted individually within classification records
- **HIPAA-aligned audit trail** -- every encrypt/decrypt/access operation is logged

> These controls live in `security/encryption.py` and are exercised by the module's own tests; they are **not currently invoked by the demo API** (`api/main.py`).

## Components

| Component | Purpose |
|-----------|---------|
| `src/cloud_genomics/models/variant_classifier.py` | Random Forest classifier with feature engineering, training, prediction, and explanation |
| `src/cloud_genomics/pipeline/vcf_processor.py` | VCF parser, quality filter, variant annotator, feature extractor |
| `src/cloud_genomics/pipeline/step_functions.py` | AWS Step Functions state machine (Python-generated ASL/JSON) |
| `src/cloud_genomics/api/main.py` | FastAPI REST API with rate limiting and DataDog tracing |
| `src/cloud_genomics/security/encryption.py` | KMS envelope encryption, field-level encryption, audit logging |
| `src/cloud_genomics/monitoring/metrics.py` | DataDog custom metrics and dashboard definition |
| `infrastructure/cloudformation.yaml` | Full HA AWS infrastructure (VPC, ECS, RDS, S3, WAF, Step Functions) |
| `Dockerfile` | Multi-stage, security-hardened container (non-root, read-only FS) |

## Quick Start

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager
- Docker and Docker Compose
- AWS CLI (for deployment)

### Local Development

```bash
# Install dependencies
uv sync --all-extras

# Run tests
uv run pytest tests/ -v

# Start local stack (app + PostgreSQL + LocalStack)
docker compose up -d

# API is available at http://localhost:8000
# Health check: http://localhost:8000/health
```

### API Usage

**Classify a single variant:**

```bash
curl -X POST http://localhost:8000/classify-variant \
  -H "Content-Type: application/json" \
  -d '{
    "chrom": "chr17",
    "pos": 7675088,
    "ref": "G",
    "alt": "A",
    "sift_score": 0.01,
    "polyphen2_score": 0.99,
    "cadd_phred": 35.0,
    "revel_score": 0.9,
    "gnomad_af": 0.0,
    "consequence": "missense"
  }'
```

**Upload a VCF file:**

```bash
curl -X POST http://localhost:8000/upload-vcf \
  -F "file=@sample.vcf"
```

**Retrieve a classified variant:**

```bash
curl http://localhost:8000/variant/{variant_id}
```

### AWS Deployment

```bash
# Deploy infrastructure
aws cloudformation deploy \
  --template-file infrastructure/cloudformation.yaml \
  --stack-name cloudgenomics-production \
  --parameter-overrides \
    Environment=production \
    ECRRepositoryUri=123456789012.dkr.ecr.us-east-1.amazonaws.com/cloudgenomics \
    DBMasterPassword=<secure-password> \
    AlertEmailAddress=ops@example.com \
  --capabilities CAPABILITY_NAMED_IAM
```

## ML Model

The variant classifier uses a **Random Forest** ensemble with 500 trees trained on 25 engineered features spanning:

- **Conservation**: PhyloP, PhastCons, GERP++ scores
- **Population frequency**: gnomAD global and population-specific allele frequencies
- **In-silico predictions**: SIFT, PolyPhen-2, CADD, REVEL, MutationTaster
- **Protein structure**: domain membership, active site proximity, Pfam domains
- **Variant characteristics**: consequence type, amino acid change scores, splice impact

Feature engineering includes log-transformed allele frequencies, composite pathogenicity scores, conservation-pathogenicity interaction terms, and domain impact scores. Probability calibration via isotonic regression ensures well-calibrated confidence estimates.

Each prediction includes a human-readable **clinical explanation** citing relevant ACMG/AMP evidence criteria (PVS1, PM1, PM2, PP3, BS1, BA1, BP4).

## Security

- **Encryption at rest**: S3 SSE-KMS, RDS storage encryption, ECS tmpfs
- **Encryption in transit**: TLS everywhere, VPC endpoints for AWS services
- **Field-level encryption**: PHI fields (patient ID, MRN, DOB) encrypted individually
- **KMS CMK**: Customer-managed key with automatic annual rotation
- **IAM**: Least-privilege roles for every service component
- **WAF**: SQL injection, known bad inputs, and IP rate limiting rules
- **Network**: Private subnets only, no internet egress, no public IPs
- **Container hardening**: Non-root user, read-only filesystem, dropped capabilities
- **Audit logging**: Every data access event logged with principal, resource, classification

## Monitoring

DataDog integration provides:

- Classification latency (p50/p95/p99)
- Variant class distribution over time
- Model confidence histograms
- VCF processing throughput (variants/second)
- API request latency by endpoint
- Error rates by type
- Infrastructure resource utilization (CPU, memory)

## Testing

```bash
# All tests
uv run pytest tests/ -v

# With coverage
uv run pytest tests/ --cov=src/cloud_genomics --cov-report=term-missing

# Specific test module
uv run pytest tests/test_variant_classifier.py -v

# Lint
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
```

## Scientific Methods & Benchmark Results

- **Leakage-Free Cross-Validation & Gene Grouping:** Encapsulates `StandardScaler` + `RandomForestClassifier` inside an `sklearn.pipeline.Pipeline` during CV (preventing fold leakage) and supports `StratifiedGroupKFold` by gene/locus to prevent gene-level memorization.
- **Explicit Active-Site Missingness Handling:** Separates unknown `distance_to_active_site == -1.0` via `has_active_site_distance` indicator so unknown structural distance never outscores known proximal variants.
- **Tavtigian et al. (2018) Bayesian ACMG/AMP Rule Engine (`models/acmg_rules.py`):** Quantitative OddsPath combination for BA1, BS1, PM2_Supporting, PVS1, PM1, PP3/BP4 (Pejaver et al. 2022 calibrated REVEL/CADD/SpliceAI thresholds), and BP7.
- **Reproducible Benchmark (`scripts/benchmark_genomics.py`, `benchmarks/results.json`, n=1,000 variants across 50 genes):**
  - **Gene-Grouped 5-Fold CV Accuracy:** `0.9692 ± 0.0132` | **OOF Macro F1:** `0.9669` | **OOF Quadratic Weighted Kappa:** `0.9918`
  - **Calibration:** OOF Brier `0.0637`, OOF ECE `0.0787`
  - **ACMG Bayesian Rule Concordance (pathogenic vs. benign extremes):** `83.4%`
  - **Measured Latency:** `20.43 ms / variant`

## License

MIT
