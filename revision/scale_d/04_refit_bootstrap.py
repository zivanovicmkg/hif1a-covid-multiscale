"""Refit bootstrap (B=10000): Harrell optimism correction + out-of-bag (OOB) uncertainty.
Both models refitted in every replicate with in-fold preprocessing; paired comparison."""
import numpy as np, pandas as pd, warnings
from pathlib import Path
from joblib import Parallel, delayed
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
warnings.filterwarnings('ignore')

F = Path('/home/marko-b2/genetika_COVID19_v2.xlsx')
OUT = Path('revision/scale_d/results'); OUT.mkdir(parents=True, exist_ok=True)
B, SEED = 10000, 20261215
df = pd.read_excel(F).dropna(subset=['godine']).reset_index(drop=True)
y = ((df['HFV']==1)|(df['MV']==1)|(df['smrtni_ishod']==1)).astype(int).values
MODELS = {'11pred': ['godine','pol','SAT_O2','pO2','DM','HTA','HOBP','neuroloska_dg','maligna_Dg','HRI','vakcinacija'],
          'age_SpO2': ['godine','SAT_O2']}
XS = {k: df[v].values for k, v in MODELS.items()}
n = len(y)

def pipe():
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                         LogisticRegression(max_iter=5000, class_weight='balanced', C=1.0, random_state=42))

def cal(yy, p):
    lp = np.log(np.clip(p, 1e-9, 1-1e-9) / np.clip(1-p, 1e-9, 1)).reshape(-1, 1)
    try:
        m = LogisticRegression(l1_ratio=0, C=1e12, max_iter=5000).fit(lp, yy)
        slope = m.coef_[0, 0]
        b = 0.0
        for _ in range(100):                      # calibration-in-the-large: intercept with offset lp
            mu = 1/(1+np.exp(-(lp[:, 0]+b))); g = (yy-mu).sum(); h = (mu*(1-mu)).sum()
            step = g/h; b += step
            if abs(step) < 1e-10: break
        return b, slope
    except Exception:
        return np.nan, np.nan

def met(yy, p):
    ci, cs = cal(yy, p)
    return np.array([roc_auc_score(yy, p), brier_score_loss(yy, p), cs, ci])

NAMES = ['AUC', 'Brier', 'cal_slope', 'cal_intercept']

def one(ss):
    rng = np.random.default_rng(ss)
    while True:
        i = rng.integers(0, n, n); oob = np.setdiff1d(np.arange(n), i)
        if len(np.unique(y[i])) == 2 and len(np.unique(y[oob])) == 2: break
    res = {}
    for k, X in XS.items():
        m = pipe().fit(X[i], y[i])
        res[k] = (met(y[i], m.predict_proba(X[i])[:, 1]),
                  met(y,    m.predict_proba(X)[:, 1]),
                  met(y[oob], m.predict_proba(X[oob])[:, 1]))
    return res

seeds = np.random.SeedSequence(SEED).spawn(B)
R = Parallel(n_jobs=-1, verbose=0)(delayed(one)(s) for s in seeds)
print(f'Replicates: {len(R)}')

rows = []
for k, X in XS.items():
    app = met(y, pipe().fit(X, y).predict_proba(X)[:, 1])
    boot_app = np.array([r[k][0] for r in R]); boot_orig = np.array([r[k][1] for r in R])
    oob = np.array([r[k][2] for r in R])
    opt = np.nanmean(boot_app - boot_orig, axis=0)
    for j, nm in enumerate(NAMES):
        rows.append({'model': k, 'metric': nm, 'apparent': app[j], 'optimism': opt[j],
                     'corrected': app[j] - opt[j], 'OOB_mean': np.nanmean(oob[:, j]),
                     'OOB_2.5': np.nanpercentile(oob[:, j], 2.5), 'OOB_97.5': np.nanpercentile(oob[:, j], 97.5),
                     'OOB_nan': int(np.isnan(oob[:, j]).sum())})
res = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print(res.to_string(index=False, float_format=lambda v: f'{v:.3f}'))

d_oob = np.array([r['11pred'][2][0] - r['age_SpO2'][2][0] for r in R])
c11 = res.query("model=='11pred' and metric=='AUC'").corrected.item()
c2 = res.query("model=='age_SpO2' and metric=='AUC'").corrected.item()
print(f'\ndAUC 11pred - age_SpO2 | optimism-corrected: {c11-c2:+.3f} | OOB paired mean {d_oob.mean():+.3f} '
      f'[{np.percentile(d_oob,2.5):+.3f}, {np.percentile(d_oob,97.5):+.3f}] | share of replicates with d>0: {(d_oob>0).mean():.3f}')
res.to_csv(OUT / 'scale_d_refit_bootstrap.csv', index=False)
print('Saved:', OUT / 'scale_d_refit_bootstrap.csv')
