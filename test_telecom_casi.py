import unittest
from telecom_casi_pipeline import (
    LEAKAGE_COLUMNS,
    compute_casi_scores,
    evaluate_casi_models,
    extract_leakage_free_features,
    generate_telco_cohort,
)


class TestTelecomCASI(unittest.TestCase):
    def test_casi_formula_and_leakage_guard(self):
        cohort = generate_telco_cohort(7043, seed=42)
        self.assertEqual(len(cohort), 7043)
        enriched = compute_casi_scores(cohort)
        for row in enriched[:50]:
            self.assertGreaterEqual(row["CASI"], 0.0)
            self.assertLessEqual(row["CASI"], 100.0)
        feats = extract_leakage_free_features(enriched[0])
        self.assertEqual(len(feats), 12)
        for col in LEAKAGE_COLUMNS:
            self.assertIn(col, enriched[0])

    def test_training_only_calibration(self):
        data = generate_telco_cohort(100)
        cal = data[:80]
        test = dict(data[80], MonthlyCharges=999999, TotalCharges=999999, tenure=999)
        self.assertEqual(compute_casi_scores([test],cal)[0]["revenue_anchor_R"],1.0)
        self.assertEqual(compute_casi_scores([data[80]],cal),compute_casi_scores([data[80],test],cal)[:1])
        self.assertEqual(extract_leakage_free_features(data[80]),extract_leakage_free_features(test))

    def test_model_and_segment_metrics(self):
        cohort = generate_telco_cohort(7043, seed=42)
        res = evaluate_casi_models(cohort)
        self.assertLess(res["ridge_rmse"], res["baseline_rmse"])
        self.assertGreater(res["ridge_r2"], 0.5)
        self.assertGreater(res["high_rev_low_anchor_churn_pct"], 45.0)


if __name__ == "__main__":
    unittest.main()
