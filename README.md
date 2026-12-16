# Telecom Customer Value & Churn | CASI

A reproducible portfolio reference implementation for telecom customer segmentation and churn analysis. It separates descriptive customer-account stability from predictive churn modelling.

## Run

```bash
python -m venv .venv
pip install -r requirements.txt
python pipeline.py --demo --output results
python -m unittest discover -s tests -v
```

To analyze your own authorized CSV, use `python pipeline.py --csv path/to/data.csv --output results`. Expected columns: MonthlyCharges, TotalCharges, tenure, Contract, InternetService, Churn. Optional: customerID (excluded from modelling). No original customer records are committed.

## Method

The reference CASI (0–100) uses R = clipped realized-to-expected charges, TotalCharges/(MonthlyCharges × tenure), and A = average of tenure/72 (clipped) and a contract commitment score (month-to-month 0, one year 0.5, two year 1). CASI = 100 × sqrt(R × A). This explicit reference definition is newly documented; the exact original coursework R/A specification has not been recovered, so results must not be represented as a replication of those coursework metrics.

- Filter to DSL and fiber internet customers; validate numeric and categorical inputs.
- CASI is descriptive, not a churn probability; it is never the prediction target.
- Compare logistic regression and a dummy baseline on an untouched stratified test set.
- Fit preprocessing on training data only. No customer IDs, feedback, post-churn variables or directly constructed CASI target are used.
- Output test ROC-AUC, average precision, accuracy, confusion matrices, and descriptive CASI-band churn rates.
- The synthetic demo is solely for checking the pipeline; scores are not evidence of real-world effectiveness.

Original coursework reported a Ridge R² of 0.780 and MAE of 8.216 on its own target. Those numbers have not been reproduced by this repository and are not comparable to churn classification metrics.

## Limitations

Random splits are not prospective validation; use time-based splits when reliable timestamps exist. CASI thresholds are heuristic. Associations do not establish causation. Never commit customer PII or restricted datasets.
