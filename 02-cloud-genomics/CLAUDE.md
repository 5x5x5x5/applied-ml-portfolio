## CloudGenomics
- Python project using `uv` for package management
- Linting: ruff. Formatting: ruff format
- Tests: pytest in tests/ directory (async with pytest-asyncio)
- Run tests: `uv run pytest tests/`
- Run app: `uv run uvicorn cloud_genomics.api.main:app --reload`

## Key Architecture
- FastAPI service in `src/cloud_genomics/api/`, variant classifier in `models/`
- Pipeline layer handles VCF processing and Step Functions orchestration
- HIPAA-aligned design: encryption module in `security/` (KMS envelope + local
  KEK-wrapped fallback; not wired into the demo API), CloudFormation infra

## Conventions
- Type hints on all public functions
- Use logging module, never print()
- Default branch: main
