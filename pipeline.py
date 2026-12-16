"""Reproducible CASI reference and holdout churn evaluation."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["MonthlyCharges", "TotalCharges", "tenure"]
CAT = ["Contract", "InternetService"]
REQUIRED = NUM + CAT + ["Churn"]
CONTRACT = {"Month-to-month": 0, "One year": .5, "Two year": 1}

def prepare(raw):
    missing = set(REQUIRED) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = raw[REQUIRED].copy()
    df = df[df.InternetService.isin(["DSL", "Fiber optic"])].copy()
    for col in NUM:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Only zero-tenure customers legitimately have blank lifetime charges.
    df.loc[df.tenure.eq(0) & df.TotalCharges.isna(), "TotalCharges"] = 0
    if df[NUM].isna().any().any() or (df[NUM] < 0).any().any():
        raise ValueError("Invalid numerical fields; inspect source data.")
    if not df.Contract.isin(CONTRACT).all() or not df.Churn.isin(["Yes","No"]).all():
        raise ValueError("Unexpected contract or churn label.")
    return df

def casi(df):
    expected = df.MonthlyCharges * df.tenure
    realized = df.TotalCharges.div(expected.where(expected.gt(0))).fillna(0).clip(0, 1)
    commitment = (df.tenure.div(72).clip(0,1) + df.Contract.map(CONTRACT)) / 2
    return (100 * np.sqrt(realized * commitment)).round(2)

def synthetic(seed=42, n=400):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, n)
    monthly = rng.uniform(25, 120, n).round(2)
    contract = rng.choice(list(CONTRACT), n, p=[.55,.25,.2])
    p = np.clip(.55 - tenure/180 - np.array([CONTRACT[c] for c in contract])*.2, .05, .8)
    return pd.DataFrame({"MonthlyCharges":monthly,"TotalCharges":(monthly*tenure*rng.uniform(.8,1.05,n)).round(2),"tenure":tenure,"Contract":contract,"InternetService":rng.choice(["DSL","Fiber optic"],n),"Churn":np.where(rng.random(n)<p,"Yes","No")})

def evaluate(df):
    X, y = df[NUM+CAT], df.Churn.eq("Yes").astype(int)
    if y.value_counts().size != 2 or y.value_counts().min() < 5:
        raise ValueError("At least five examples per churn class required.")
    Xtr, Xte, ytr, yte = train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    scores = {}
    for name, estimator in {"dummy":DummyClassifier(strategy="prior"),"logistic":LogisticRegression(max_iter=1000)}.items():
        pre = ColumnTransformer([("num",StandardScaler(),NUM),("cat",OneHotEncoder(handle_unknown="ignore"),CAT)])
        model = make_pipeline(pre,estimator).fit(Xtr,ytr)
        prob = model.predict_proba(Xte)[:,1]
        pred = model.predict(Xte)
        scores[name] = {"roc_auc":float(roc_auc_score(yte,prob)),"average_precision":float(average_precision_score(yte,prob)),"accuracy":float(accuracy_score(yte,pred)),"confusion_matrix":confusion_matrix(yte,pred,labels=[0,1]).tolist()}
    return {"train_rows":len(Xtr),"test_rows":len(Xte),"metrics":scores}

def main():
    p = argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv",type=Path)
    source.add_argument("--demo",action="store_true")
    p.add_argument("--output",type=Path,default=Path("results"))
    args = p.parse_args()
    df = prepare(synthetic() if args.demo else pd.read_csv(args.csv))
    result = evaluate(df)
    result["source"] = "synthetic demo" if args.demo else "user supplied CSV"
    result["rows"] = len(df)
    df["CASI"] = casi(df)
    df["band"] = pd.cut(df.CASI,[-1,33,67,100],labels=["low","medium","high"])
    bands = df.assign(churned=df.Churn.eq("Yes")).groupby("band",observed=False).agg(rows=("churned","size"),churn_rate=("churned","mean"))
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    bands.to_csv(args.output/"casi_bands.csv")
    print(json.dumps(result,indent=2))

if __name__ == "__main__":
    main()
