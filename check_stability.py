"""Smoke test for the synthetic runner. No customer data is required."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([sys.executable,str(Path('stability.py').resolve())],cwd=tmp,check=True)
    results=json.loads((Path(tmp)/'synthetic_stability.json').read_text())
    assert set(results)=={'full','internet'}
    for name,report in results.items():
        runs=report['runs']
        assert [r['seed'] for r in runs]==list(range(20))
        assert all(r['train_count']+r['test_count']==r['total_records'] for r in runs)
        assert all(0 < r['ridge_rmse'] < r['baseline_rmse'] for r in runs)
        for k,stats in report['summary'].items():
            assert abs(sum(r[k] for r in runs)/20-stats['mean'])<.0001
    print('Both synthetic cohorts passed all 40 split checks.')
