"""Run on synthetic data by default. Use a private authorised CSV only for local evaluation."""
import csv,sys,json,random,statistics
from pathlib import Path
from telecom_casi_pipeline import evaluate_casi_models,generate_telco_cohort

def read(path):
    with open(path,encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        r['tenure']=int(r['tenure'])
        r['TotalCharges']=float(r['TotalCharges'].strip() or '0')
        r['MonthlyCharges']=float(r['MonthlyCharges'])
        r['SeniorCitizen']=int(r['SeniorCitizen'])
        r['Churn']={'Yes':1,'No':0}[r['Churn']]
    return rows
if __name__=='__main__':
    private=len(sys.argv)>1
    rows=read(sys.argv[1]) if private else generate_telco_cohort(7043,seed=42)
    output={}
    for label,data in [('full',rows),('internet',[r for r in rows if r['InternetService'] in ('DSL','Fiber optic')])]:
        ordered=evaluate_casi_models(data)
        runs=[]
        for seed in range(20):
            sample=data.copy()
            random.Random(seed).shuffle(sample)
            runs.append(dict(seed=seed,**evaluate_casi_models(sample)))
        stats={}
        for metric in ('ridge_r2','rmse_reduction_pct'):
            v=[r[metric] for r in runs]
            stats[metric]=dict(mean=round(statistics.mean(v),4),sd=round(statistics.stdev(v),4),low=min(v),high=max(v))
        if not private: print(label,stats)
        output[label]=dict(ordered=ordered,summary=stats,runs=runs)
    path=Path.home()/'casi_private_results.json' if private else Path('synthetic_stability.json')
    if private and path.exists():
        raise FileExistsError('Move previous private results before repeating the evaluation')
    path.write_text(json.dumps(output,indent=2))
