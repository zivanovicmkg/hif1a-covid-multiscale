"""Does CRP carry any signal for death in the Kragujevac cohort, on its own?"""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(20261217)
d = pd.read_excel('/home/marko-b2/genetika_COVID19_v2.xlsx').dropna(how='all')
d = d[d['smrtni_ishod'].notna()]
y = d['smrtni_ishod'].astype(int).to_numpy()
crp = pd.to_numeric(d['CRP'], errors='coerce').to_numpy()
m = ~np.isnan(crp); y, crp = y[m], crp[m]
print(f'patients with CRP and outcome: {len(y)} | deaths {y.sum()} | event rate {y.mean():.3f}')
print(f'CRP survivors: median {np.median(crp[y==0]):.1f}  IQR '
      f'{np.percentile(crp[y==0],25):.1f}-{np.percentile(crp[y==0],75):.1f}')
print(f'CRP deaths   : median {np.median(crp[y==1]):.1f}  IQR '
      f'{np.percentile(crp[y==1],25):.1f}-{np.percentile(crp[y==1],75):.1f}')

auc = roc_auc_score(y, crp)
boots = []
for _ in range(10000):
    i = rng.integers(0, len(y), len(y))
    if len(np.unique(y[i])) < 2: continue
    boots.append(roc_auc_score(y[i], crp[i]))
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f'\nunivariate AUC of CRP for death: {auc:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  (B={len(boots)})')

a, b = crp[y == 1], crp[y == 0]
delta = np.sign(a[:, None] - b[None, :]).sum() / (len(a) * len(b))
print(f"Cliff's delta (deaths vs survivors): {delta:+.3f}")

# for context: the same two statistics for the features that did rank high
for col in ['RTG_score', 'glikemija', 'SAT_O2', 'godine', 'IL6']:
    v = pd.to_numeric(d[col], errors='coerce').to_numpy()
    k = ~np.isnan(v)
    if k.sum() < 50 or len(np.unique(d['smrtni_ishod'].astype(int).to_numpy()[k])) < 2: 
        print(f'  {col:10s} n={k.sum()} too few'); continue
    yy = d['smrtni_ishod'].astype(int).to_numpy()[k]
    print(f'  {col:10s} n={k.sum():3d}  univariate AUC {roc_auc_score(yy, v[k]):.3f}')
pd.DataFrame([dict(feature='CRP', n=len(y), auc=auc, ci_lo=lo, ci_hi=hi, cliff_delta=delta)]) \
  .to_csv('revision/scale_d/results/crp_univariate.csv', index=False)
