import unittest
import pandas as pd
from pipeline import prepare, casi, synthetic, evaluate
class PipelineTests(unittest.TestCase):
    def test_casi_bounds_and_zero(self):
        df=prepare(synthetic())
        self.assertTrue(casi(df).between(0,100).all())
        df.loc[0,["tenure","TotalCharges"]]=0
        self.assertEqual(casi(df).iloc[0],0)
    def test_missing_columns(self):
        with self.assertRaises(ValueError): prepare(pd.DataFrame())
    def test_holdout(self):
        a=evaluate(prepare(synthetic()))
        self.assertEqual(a["test_rows"],100)
        self.assertEqual(a["train_rows"],300)
        self.assertIn("dummy",a["metrics"])
        self.assertIn("logistic",a["metrics"])
if __name__ == "__main__": unittest.main()
