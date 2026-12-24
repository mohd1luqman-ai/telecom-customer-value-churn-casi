# Telecom Customer Value & Commercial Anchor Strength Index (CASI)

A reproducible regression and segmentation reference for understanding customer commercial value and relationship strength. CASI is a constructed score, not a churn probability.

## Architecture

```mermaid
flowchart LR
  CSV[Authorized CSV or synthetic cohort] --> S[Train and test split]
  S --> A[Fit min-max bounds on train]
  A --> Y[CASI target]
  S --> X[Service and payment predictors]
  X --> M[Ridge regression]
  Y --> M
  M --> E[Holdout R2 and RMSE]
  Y --> G[Descriptive high-revenue low-anchor segment]
```

CASI = 100 × sqrt(R × A), where R is the average of min-max normalized monthly and total charges, and A averages normalized log(1+tenure) and contract score (0 / 0.5 / 1). The four defining columns and Churn are excluded from predictors. Normalization bounds are fitted on training records only; test values are clipped. Ridge R² uses the conventional test-set variance; RMSE comparison uses a training-mean baseline.

## Run

```bash
python telecom_casi_pipeline.py
python -m unittest test_telecom_casi -v
python telecom_casi_pipeline.py --csv /path/to/authorized.csv
```

The CASI notebook calls the same implementation. Use Python 3.11+; Jupyter is optional. `pipeline.py` is a separate earlier synthetic churn-classification demonstration, not the CASI regression benchmark.

## Split stability

Run `python stability.py` for a fully synthetic example with 20 seeded 80/20 splits per cohort. Compare the ordered split, range and standard deviation in the local output. Repeated splits overlap and measure sensitivity to partitioning. Use `python stability.py /path/to/authorized.csv` for private evaluation. Private outputs go outside the repository by default. Never commit customer records or private results.

## Evidence

| Metric | Supplied historical empirical result (not independently reproduced) | Revised synthetic benchmark (seed 42, rerun) |
|---|---:|---:|
| Cohort | 7,043 source records | 7,043 generated records |
| Ridge R² | 0.780 | 0.8969 |
| Baseline RMSE | not supplied | 26.4154 |
| Ridge RMSE | not supplied | 8.4827 |
| RMSE reduction | ~55% reported | 67.89% |
| High-revenue/low-anchor share | 12.7% reported | 12.64% |
| Observed segment churn | 53.9% reported | 57.42% |

The original supplied synthetic implementation (full-cohort scaling and baseline-relative R²) produced 0.8966; the revised result uses the evaluation corrections above. The data generator deliberately couples service and contract profiles; synthetic scores cannot establish predictive utility on real customers. The CSV path uses the supplied data schema and has not been run on the original empirical CSV. No customer records are committed. Associations are not causal; assess fairness, temporal validation and stability before operational use.
