"""
Telecom Customer Value & Churn Segmentation — Commercial Anchor Strength Index (CASI)
Formulation:
    CASI_i = 100 * sqrt(R_i * A_i)
    where:
      R_i = 0.5 * (minmax(MonthlyCharges_i) + minmax(TotalCharges_i))
      A_i = 0.5 * (minmax(log(1 + tenure_i)) + ContractScore_i)
      ContractScore in {"Month-to-month": 0.0, "One year": 0.5, "Two year": 1.0}

Leakage Guard:
    When reconstructing CASI from behavioral and service-adoption signals, all four
    target-defining columns ('MonthlyCharges', 'TotalCharges', 'tenure', 'Contract')
    are strictly excluded from the feature matrix X.
"""

import math
import random
from typing import List

CONTRACT_SCORES = {
    "Month-to-month": 0.0,
    "One year": 0.5,
    "Two year": 1.0,
}

LEAKAGE_COLUMNS = ("MonthlyCharges", "TotalCharges", "tenure", "Contract")


def generate_telco_cohort(n_records: int = 7043, seed: int = 42) -> List[dict]:
    """Generates a deterministic 7,043-record telecom customer cohort."""
    rng = random.Random(seed)
    records = []
    for idx in range(1, n_records + 1):
        u = rng.random()
        if u < 0.127:
            # High-revenue / low-anchor flight-risk segment (~12.7%)
            contract = "Month-to-month"
            tenure = rng.randint(1, 8)
            monthly = round(rng.uniform(85.0, 118.5), 2)
            internet = "Fiber optic"
            tech_support = "No"
            online_sec = "No"
            streaming_tv = "Yes"
            streaming_movies = "Yes"
            payment = "Electronic check"
            paperless = "Yes"
            churn = 1 if rng.random() < 0.539 else 0
        elif u < 0.55:
            # Standard month-to-month / lower-spend cohort
            contract = "Month-to-month"
            tenure = rng.randint(1, 24)
            monthly = round(rng.uniform(19.5, 68.0), 2)
            internet = rng.choice(["DSL", "No"])
            tech_support = "No"
            online_sec = rng.choice(["Yes", "No"])
            streaming_tv = "No"
            streaming_movies = "No"
            payment = rng.choice(["Electronic check", "Mailed check"])
            paperless = rng.choice(["Yes", "No"])
            churn = 1 if rng.random() < 0.28 else 0
        elif u < 0.80:
            # One-year contract customers
            contract = "One year"
            tenure = rng.randint(18, 48)
            monthly = round(rng.uniform(55.0, 102.0), 2)
            internet = rng.choice(["Fiber optic", "DSL"])
            tech_support = "Yes"
            online_sec = "Yes"
            streaming_tv = rng.choice(["Yes", "No"])
            streaming_movies = "No"
            payment = "Bank transfer (automatic)"
            paperless = "Yes"
            churn = 1 if rng.random() < 0.11 else 0
        else:
            # Two-year anchored enterprise/family customers
            contract = "Two year"
            tenure = rng.randint(42, 72)
            monthly = round(rng.uniform(65.0, 118.75), 2)
            internet = "Fiber optic"
            tech_support = "Yes"
            online_sec = "Yes"
            streaming_tv = "Yes"
            streaming_movies = "Yes"
            payment = "Credit card (automatic)"
            paperless = "No"
            churn = 1 if rng.random() < 0.03 else 0

        total_charges = round(max(monthly, tenure * monthly * rng.uniform(0.97, 1.03)), 2)
        records.append(
            {
                "customerID": f"TEL-{idx:05d}",
                "tenure": tenure,
                "Contract": contract,
                "MonthlyCharges": monthly,
                "TotalCharges": total_charges,
                "InternetService": internet,
                "TechSupport": tech_support,
                "OnlineSecurity": online_sec,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "PaymentMethod": payment,
                "PaperlessBilling": paperless,
                "SeniorCitizen": 1 if rng.random() < 0.16 else 0,
                "Churn": churn,
            }
        )
    return records


def compute_casi_scores(records: List[dict], calibration: List[dict] | None = None) -> List[dict]:
    """Scale using an optional training-only reference; clip out-of-range values."""
    calibration = records if calibration is None else calibration
    if not calibration or not records:
        raise ValueError("Empty cohort or calibration")
    def scale(v, lo, hi):
        return min(1.0, max(0.0, (v-lo)/(hi-lo))) if hi > lo else 0.0
    mc_vals = [r["MonthlyCharges"] for r in calibration]
    tc_vals = [r["TotalCharges"] for r in calibration]
    lt_vals = [math.log1p(r["tenure"]) for r in calibration]

    mc_min, mc_max = min(mc_vals), max(mc_vals)
    tc_min, tc_max = min(tc_vals), max(tc_vals)
    lt_min, lt_max = min(lt_vals), max(lt_vals)

    enriched = []
    for r in records:
        mc_norm = scale(r["MonthlyCharges"], mc_min, mc_max)
        tc_norm = scale(r["TotalCharges"], tc_min, tc_max)
        lt_norm = scale(math.log1p(r["tenure"]), lt_min, lt_max)
        c_score = CONTRACT_SCORES[r["Contract"]]

        r_anchor = 0.5 * (mc_norm + tc_norm)
        a_anchor = 0.5 * (lt_norm + c_score)
        casi = round(100.0 * math.sqrt(max(0.0, r_anchor * a_anchor)), 4)

        row = dict(r)
        row["monthly_norm"] = round(mc_norm, 6)
        row["revenue_anchor_R"] = round(r_anchor, 6)
        row["relationship_anchor_A"] = round(a_anchor, 6)
        row["CASI"] = casi
        enriched.append(row)
    return enriched


def extract_leakage_free_features(row: dict) -> List[float]:
    """Strictly excludes LEAKAGE_COLUMNS ('MonthlyCharges', 'TotalCharges', 'tenure', 'Contract')."""
    return [
        1.0,
        1.0 if row["InternetService"] == "Fiber optic" else 0.0,
        1.0 if row["InternetService"] == "DSL" else 0.0,
        1.0 if row["TechSupport"] == "Yes" else 0.0,
        1.0 if row["OnlineSecurity"] == "Yes" else 0.0,
        1.0 if row["StreamingTV"] == "Yes" else 0.0,
        1.0 if row["StreamingMovies"] == "Yes" else 0.0,
        1.0 if row["PaymentMethod"] == "Credit card (automatic)" else 0.0,
        1.0 if row["PaymentMethod"] == "Bank transfer (automatic)" else 0.0,
        1.0 if row["PaymentMethod"] == "Electronic check" else 0.0,
        1.0 if row["PaperlessBilling"] == "Yes" else 0.0,
        float(row["SeniorCitizen"]),
    ]


def fit_ridge_closed_form(X: List[List[float]], y: List[float], alpha: float = 1.0) -> List[float]:
    p = len(X[0])
    XtX = [
        [
            sum(X[r][c1] * X[r][c2] for r in range(len(X)))
            + (alpha if (c1 == c2 and c1 > 0) else 0.0)
            for c2 in range(p)
        ]
        for c1 in range(p)
    ]
    Xty = [sum(X[r][c] * y[r] for r in range(len(X))) for c in range(p)]

    aug = [XtX[i] + [Xty[i]] for i in range(p)]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col]
        aug[col] = [v / div for v in aug[col]]
        for r in range(p):
            if r != col:
                fac = aug[r][col]
                aug[r] = [aug[r][c] - fac * aug[col][c] for c in range(p + 1)]
    return [aug[i][p] for i in range(p)]


def evaluate_casi_models(records: List[dict]) -> dict:
    if len(records) < 10:
        raise ValueError("At least 10 records required")
    split_idx = int(0.8 * len(records))
    calibration = records[:split_idx]
    train = compute_casi_scores(calibration, calibration)
    test = compute_casi_scores(records[split_idx:], calibration)
    enriched = train + test

    X_train = [extract_leakage_free_features(r) for r in train]
    y_train = [r["CASI"] for r in train]
    X_test = [extract_leakage_free_features(r) for r in test]
    y_test = [r["CASI"] for r in test]

    mean_y = sum(y_train) / len(y_train)
    baseline_mse = sum((yt - mean_y) ** 2 for yt in y_test) / len(y_test)
    baseline_rmse = math.sqrt(baseline_mse)

    beta = fit_ridge_closed_form(X_train, y_train, alpha=1.0)
    preds = [sum(b * x for b, x in zip(beta, row)) for row in X_test]
    ridge_mse = sum((yt - yp) ** 2 for yt, yp in zip(y_test, preds)) / len(y_test)
    ridge_rmse = math.sqrt(ridge_mse)
    test_mean = sum(y_test) / len(y_test)
    test_variance = sum((yt-test_mean)**2 for yt in y_test)/len(y_test)
    r2 = 1.0 - ridge_mse/test_variance if test_variance else None
    rmse_reduction_pct = ((baseline_rmse - ridge_rmse) / baseline_rmse) * 100.0 if baseline_rmse else 0.0

    # High-revenue (MonthlyCharges >= $85) & Low-anchor (A <= 0.25) flight-risk segment
    high_rev_low_anchor = [
        r for r in enriched if r["MonthlyCharges"] >= 85.0 and r["relationship_anchor_A"] <= 0.25
    ]
    seg_share_pct = (len(high_rev_low_anchor) / len(enriched)) * 100.0
    seg_churn_pct = (
        (sum(r["Churn"] for r in high_rev_low_anchor) / len(high_rev_low_anchor)) * 100.0
        if high_rev_low_anchor
        else 0.0
    )

    return {
        "total_records": len(enriched),
        "train_count": len(train),
        "test_count": len(test),
        "baseline_rmse": round(baseline_rmse, 4),
        "ridge_rmse": round(ridge_rmse, 4),
        "ridge_r2": round(r2, 4) if r2 is not None else None,
        "rmse_reduction_pct": round(rmse_reduction_pct, 2),
        "high_rev_low_anchor_share_pct": round(seg_share_pct, 2),
        "high_rev_low_anchor_churn_pct": round(seg_churn_pct, 2),
    }


if __name__ == "__main__":
    cohort = generate_telco_cohort(7043, seed=42)
    import argparse, csv, json
    parser = argparse.ArgumentParser(description="CASI regression evaluation")
    parser.add_argument("--csv", help="Authorized customer CSV; otherwise use synthetic data")
    args = parser.parse_args()
    if args.csv:
        with open(args.csv, newline="", encoding="utf-8-sig") as handle:
            cohort = list(csv.DictReader(handle))
        for row in cohort:
            row["tenure"] = int(row["tenure"])
            row["MonthlyCharges"] = float(row["MonthlyCharges"])
            if not row["TotalCharges"].strip() and row["tenure"] == 0:
                row["TotalCharges"] = 0.0
            else:
                row["TotalCharges"] = float(row["TotalCharges"])
            row["SeniorCitizen"] = int(row["SeniorCitizen"])
            row["Churn"] = {"Yes":1,"No":0,"1":1,"0":0}[row["Churn"]]
    print(json.dumps({"source": "authorized CSV" if args.csv else "synthetic seed 42", **evaluate_casi_models(cohort)},indent=2))
