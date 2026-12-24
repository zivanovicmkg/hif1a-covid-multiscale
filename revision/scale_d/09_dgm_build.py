"""Build a data-generating mechanism from AGGREGATE statistics only (no patient-level data),
then validate locally that it reproduces the real cohort before shipping to the cluster."""
import numpy as np, pandas as pd, json
from pathlib import Path
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import roc_auc_score

OUT = Path('revision/scale_d/results'); OUT.mkdir(parents=True, exist_ok=True)
FEATS = ['godine','pol','SAT_O2','pO2','DM','HTA','HOBP','neuroloska_dg','maligna_Dg','HRI','vakcinacija']
CONT = ['godine','SAT_O2','pO2']
df = pd.read_excel('/home/marko-b2/genetika_COVID19_v2.xlsx').dropna(subset=['godine']).reset_index(drop=True)
y = ((df['HFV']==1)|(df['MV']==1)|(df['smrtni_ishod']==1)).astype(int).values
X = df[FEATS].copy()
for c in X.columns: X[c] = X[c].fillna(X[c].median())
mu, sd = X.mean().values, X.std(ddof=0).values
Z = (X.values - mu) / sd
R = np.corrcoef(Z.T)
# DGM truth: ridge logistic WITHOUT class weights, so the event rate is realistic
truth = LogisticRegression(max_iter=5000, C=1.0, random_state=0).fit(Z, y)
par = {'feats': FEATS, 'is_cont': [c in CONT for c in FEATS], 'mu': mu.tolist(), 'sd': sd.tolist(),
       'prev': [float(X[c].mean()) for c in FEATS], 'R': R.tolist(),
       'coef': truth.coef_[0].tolist(), 'intercept': float(truth.intercept_[0]),
       'n': int(len(y)), 'real_event_rate': float(y.mean())}
(OUT / 'dgm_params.json').write_text(json.dumps(par, indent=1))
print('min eigenvalue of R:', float(np.linalg.eigvalsh(R).min()))

L = np.linalg.cholesky(R + 1e-10*np.eye(len(FEATS)))
pv = np.array(par['prev']); pb = np.where(np.array(par['is_cont']), 0.5, pv)
thr = norm.ppf(1 - pb); sdb = np.sqrt(pb * (1 - pb))
isc = np.array(par['is_cont'])
def sim(n, rng):
    G = (rng.standard_normal((n, len(FEATS))) @ L.T)
    Zs = np.where(isc, G, ((G > thr).astype(float) - pv) / sdb)
    assert np.isfinite(Zs).all(), 'non-finite value in simulated design matrix'
    eta = par['intercept'] + Zs @ np.array(par['coef'])
    return Zs, (rng.random(n) < 1/(1+np.exp(-eta))).astype(int)

def pipe(): return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                                LogisticRegression(max_iter=5000, class_weight='balanced', C=1.0, random_state=42))
real_app = roc_auc_score(y, pipe().fit(Z, y).predict_proba(Z)[:,1])
real_loo = roc_auc_score(y, cross_val_predict(pipe(), Z, y, cv=LeaveOneOut(), method='predict_proba', n_jobs=-1)[:,1])
print(f'REAL cohort: event rate {y.mean():.3f} | apparent AUC {real_app:.3f} | LOOCV AUC {real_loo:.3f}')

rng = np.random.default_rng(1); er, ap, lo = [], [], []
print('DGM validation, 200 replicates:')
for _ in range(200):
    Zs, ys = sim(par['n'], rng)
    if len(np.unique(ys)) < 2: continue
    er.append(ys.mean()); ap.append(roc_auc_score(ys, pipe().fit(Zs, ys).predict_proba(Zs)[:,1]))
    lo.append(roc_auc_score(ys, cross_val_predict(pipe(), Zs, ys, cv=LeaveOneOut(), method='predict_proba', n_jobs=-1)[:,1]))
print(f'SIM  (200 reps): event rate {np.mean(er):.3f} | apparent AUC {np.mean(ap):.3f} | LOOCV AUC {np.mean(lo):.3f}')
print(f'PASS event rate: {abs(np.mean(er)-y.mean())<=0.03} | PASS LOOCV AUC: {abs(np.mean(lo)-real_loo)<=0.05}')
print('Saved:', OUT / 'dgm_params.json')
