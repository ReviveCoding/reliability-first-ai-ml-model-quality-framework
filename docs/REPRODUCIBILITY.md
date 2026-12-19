# Reproducibility

## Environment

- Python virtual environment: `.venv`
- GPU path: CUDA-enabled PyTorch
- Transformer: `distilbert-base-uncased`
- Fixed seeds: `7, 17, 27`
- Frozen input SHA-256: `59648e6c775a54bf6f3d8c5f2b63cb8948f2bd270018d2619ff410c46414de66`
- Frozen input rows: `19996`

## Primary commands

Full end-to-end run:

```powershell
.\run_end_to_end_model_quality.ps1 -Mode Full -SkipTests
```

Three-seed baseline stability audit:

```powershell
.\05_run_transformer_3seed_stability_audit.ps1
```

For the class-weighted challenger, run the following command after the three-seed audit. The launcher searches for a compatible audit directory. Pass `-BaselineAuditRoot` to select a particular run.

```powershell
.\06_run_class_weighted_transformer_3seed_challenger.ps1
```

## Check the published decision

The [model decision](FINAL_MODEL_DECISION.md) records the selected classifier and fallback. Inspect the [experimental evidence](EXPERIMENTAL_EVIDENCE.md) and run the release verifier from the repository root.

```powershell
python scripts/verify_release_contract.py --repo .
```

## Split roles

| Split | Role |
|---|---|
| Train | Parameter fitting and train-only class-weight calculation |
| Calibration | Best-checkpoint selection |
| Selection | Model/challenger selection |
| Test | Post-selection confirmation only |

The test split is not used for checkpoint selection, framework model
selection, or reselection.
