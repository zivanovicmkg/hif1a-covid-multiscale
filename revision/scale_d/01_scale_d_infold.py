"""Scale D revision: leaky vs in-fold preprocessing, 11-predictor and age+SpO2 models,
identical LOOCV splits, paired bootstrap (B=10000)."""
import numpy as np, pandas as pd
from pathlib import Path
import statsmodels.api as sm
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss, average_precision_score, confusion_matrix

F = Path('/home/marko-b2/genetika_COVID19_v2.xlsx')
OUT = Path('revision/scale_d/results'); OUT.mkdir(parents=True, exist_ok=True)
PRIV = Path('/home/marko-b2/COVID_AI_Project/revision_mbr/scale_d'); PRIV.mkdir(parents=True, exist_ok=True)
B, SEED = 10000, 20261215

raw = pd.read_excel(F)
ex = raw[raw['godine'].isna()]
print(f'Excluded (missing age): {len(ex)} of {len(raw)} | columns: {raw.shape[1]} | '
      f'non-missing cells per excluded row: {ex.notna().sum(axis=1).tolist()}')
df = raw.dropna(subset=['godine']).reset_index(drop=True)
y = ((df['HFV']==1)|(df['MV']==1)|(df['smrtni_ishod']==1)).astype(int).values
F11 = ['godine','pol','SAT_O2','pO2','DM','HTA','HOBP','neuroloska_dg','maligna_Dg','HRI','vakcinacija']
F2 = ['godine','SAT_O2']
print(f'N = {len(y)} | events = {y.sum()}')

def lr(): return LogisticRegression(max_iter=5000, class_weight='balanced', C=1.0, random_state=42)
def leaky(cols):
    X = df[cols].copy(); X = X.fillna(X.median())
    return cross_val_predict(lr(), StandardScaler().fit_transform(X.values), y,
                             cv=LeaveOneOut(), method='predict_proba', n_jobs=-1)[:, 1]
def infold(cols):
    pipe = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), lr())
    return cross_val_predict(pipe, df[cols].values, y, cv=LeaveOneOut(), method='predict_proba', n_jobs=-1)[:, 1]

P = {'11pred_leaky': leaky(F11), '11pred_infold': infold(F11),
     'age_SpO2_leaky': leaky(F2), 'age_SpO2_infold': infold(F2)}

rng = np.random.default_rng(SEED)
idxs = [i for i in (rng.integers(0, len(y), len(y)) for _ in range(int(B*1.01))) if len(np.unique(y[i])) == 2][:B]
boot = {k: np.array([roc_auc_score(y[i], p[i]) for i in idxs]) for k, p in P.items()}
print(f'Bootstrap replicates used: {len(idxs)}')

def calib(p):
    lp = np.log(np.clip(p, 1e-9, 1-1e-9) / np.clip(1-p, 1e-9, 1))
    ci = sm.GLM(y, np.ones(len(y)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    cs = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    return ci, cs

rows = []
for k, p in P.items():
    fpr, tpr, thr = roc_curve(y, p); j = np.argmax(tpr - fpr); yp = (p >= thr[j]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp).ravel()
    ci_int, ci_slope = calib(p)
    rows.append({'model': k, 'AUC': roc_auc_score(y, p),
                 'CI_low': np.percentile(boot[k], 2.5), 'CI_high': np.percentile(boot[k], 97.5),
                 'AP': average_precision_score(y, p), 'Brier': brier_score_loss(y, p),
                 'cal_intercept': ci_int, 'cal_slope': ci_slope, 'youden_thr': thr[j],
                 'sens': tp/(tp+fn), 'spec': tn/(tn+fp), 'ppv': tp/(tp+fp), 'npv': tn/(tn+fn)})
res = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print(res.to_string(index=False, float_format=lambda v: f'{v:.3f}'))

def delta(a, b):
    d = boot[a] - boot[b]; pt = roc_auc_score(y, P[a]) - roc_auc_score(y, P[b])
    return pt, np.percentile(d, 2.5), np.percentile(d, 97.5)
for a, b in [('11pred_infold','11pred_leaky'), ('age_SpO2_infold','age_SpO2_leaky'), ('11pred_infold','age_SpO2_infold')]:
    pt, lo, hi = delta(a, b)
    print(f'dAUC {a} - {b}: {pt:+.4f} [{lo:+.4f}, {hi:+.4f}]')

res.to_csv(OUT / 'scale_d_infold_metrics.csv', index=False)
pd.DataFrame(P).assign(y=y).to_csv(PRIV / 'scale_d_loocv_predictions.csv', index=False)
print('Saved:', OUT / 'scale_d_infold_metrics.csv', '|', PRIV / 'scale_d_loocv_predictions.csv')
