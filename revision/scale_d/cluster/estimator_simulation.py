"""Which internal-validation estimator is least biased at n=93 with ~2.7 events per predictor?
Compares apparent, LOOCV, Harrell optimism-corrected and out-of-bag estimates against the
true performance of each fitted model, measured on a large independent sample.
Input is the aggregate DGM parameter file only; no patient-level data is used.
Local sklearn 1.8.0, cluster sklearn 1.9.1: --validate reproduces the local control numbers."""
import argparse, json, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import norm
from joblib import Parallel, delayed
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import roc_auc_score, brier_score_loss

ap = argparse.ArgumentParser()
ap.add_argument('--params', default='dgm_params.json')
ap.add_argument('--reps', type=int, default=5000)
ap.add_argument('--inner', type=int, default=1000)
ap.add_argument('--ntest', type=int, default=20000)
ap.add_argument('--seed', type=int, default=20261215)
ap.add_argument('--out', default='estsim')
ap.add_argument('--validate', action='store_true')
A = ap.parse_args()

par = json.loads(Path(A.params).read_text())
FEATS = par['feats']; isc = np.array(par['is_cont']); pv = np.array(par['prev'])
pb = np.where(isc, 0.5, pv); thr = norm.ppf(1 - pb); sdb = np.sqrt(pb * (1 - pb))
L = np.linalg.cholesky(np.array(par['R']) + 1e-10 * np.eye(len(FEATS)))
coef = np.array(par['coef']); b0 = par['intercept']; n = par['n']
MODELS = {'11pred': list(range(len(FEATS))),
          'age_SpO2': [FEATS.index('godine'), FEATS.index('SAT_O2')]}
NAMES = ['AUC', 'Brier', 'cal_slope', 'cal_intercept']

def draw(m, rng):
    G = rng.standard_normal((m, len(FEATS))) @ L.T
    Z = np.where(isc, G, ((G > thr).astype(float) - pv) / sdb)
    assert np.isfinite(Z).all(), 'non-finite value in simulated design matrix'
    return Z, (rng.random(m) < 1 / (1 + np.exp(-(b0 + Z @ coef)))).astype(int)

def draw2(m, rng):
    while True:
        Z, y = draw(m, rng)
        if 0 < y.sum() < m: return Z, y

def pipe():
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                         LogisticRegression(max_iter=5000, class_weight='balanced', C=1.0, random_state=42))

def metr(y, p):
    lp = np.log(np.clip(p, 1e-9, 1-1e-9) / np.clip(1-p, 1e-9, 1)).reshape(-1, 1)
    slope = LogisticRegression(l1_ratio=0, C=1e12, max_iter=5000).fit(lp, y).coef_[0, 0]
    b = 0.0
    for _ in range(100):
        mu = 1 / (1 + np.exp(-(lp[:, 0] + b))); s = (y - mu).sum() / (mu * (1 - mu)).sum(); b += s
        if abs(s) < 1e-10: break
    return np.array([roc_auc_score(y, p), brier_score_loss(y, p), slope, b])

def one(seed):
    rng = np.random.default_rng(seed)
    Z, y = draw2(n, rng); Zt, yt = draw2(A.ntest, rng)
    out = {'event_rate': float(y.mean())}
    for mod, idx in MODELS.items():
        X, Xt = Z[:, idx], Zt[:, idx]
        m = pipe().fit(X, y)
        true = metr(yt, m.predict_proba(Xt)[:, 1])
        app = metr(y, m.predict_proba(X)[:, 1])
        loo = metr(y, cross_val_predict(pipe(), X, y, cv=LeaveOneOut(), method='predict_proba')[:, 1])
        ba, bo, bb = [], [], []
        for _ in range(A.inner):
            while True:
                i = rng.integers(0, n, n); o = np.setdiff1d(np.arange(n), i)
                if 0 < y[i].sum() < n and len(o) > 2 and 0 < y[o].sum() < len(o): break
            mb = pipe().fit(X[i], y[i])
            ba.append(metr(y[i], mb.predict_proba(X[i])[:, 1]))
            bo.append(metr(y, mb.predict_proba(X)[:, 1]))
            bb.append(metr(y[o], mb.predict_proba(X[o])[:, 1]))
        har = app - np.mean(np.array(ba) - np.array(bo), axis=0)
        oob = np.mean(np.array(bb), axis=0)
        for j, nm in enumerate(NAMES):
            for est, v in [('true', true[j]), ('apparent', app[j]), ('loocv', loo[j]),
                           ('harrell', har[j]), ('oob', oob[j])]:
                out[f'{mod}|{nm}|{est}'] = float(v)
    return out

def quick(seed):
    rng = np.random.default_rng(seed)
    Z, y = draw2(n, rng); X = Z[:, MODELS['11pred']]
    return {'event_rate': float(y.mean()),
            'apparent': roc_auc_score(y, pipe().fit(X, y).predict_proba(X)[:, 1]),
            'loocv': roc_auc_score(y, cross_val_predict(pipe(), X, y, cv=LeaveOneOut(), method='predict_proba')[:, 1])}

seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(A.seed).spawn(200 if A.validate else A.reps)]
if A.validate:
    v = pd.DataFrame(Parallel(n_jobs=-1)(delayed(quick)(s) for s in seeds))
    se = lambda s: s.std(ddof=1) / len(s) ** 0.5
    print(f'VALIDATE (200 reps, mean +- MCSE): event rate {v.event_rate.mean():.3f}+-{se(v.event_rate):.3f} | '
          f'apparent AUC {v.apparent.mean():.3f}+-{se(v.apparent):.3f} | LOOCV AUC {v.loocv.mean():.3f}+-{se(v.loocv):.3f}')
    print('local reference     : event rate 0.332 | apparent AUC 0.910 | LOOCV AUC 0.828')
    raise SystemExit(0)

R = pd.DataFrame(Parallel(n_jobs=-1, verbose=1)(delayed(one)(s) for s in seeds))
R.to_csv(f'{A.out}_per_replicate.csv', index=False)
rows = []
for mod in MODELS:
    for nm in NAMES:
        t = R[f'{mod}|{nm}|true']
        for est in ['apparent', 'loocv', 'harrell', 'oob']:
            d = R[f'{mod}|{nm}|{est}'] - t
            rows.append({'model': mod, 'metric': nm, 'estimator': est, 'true_mean': t.mean(),
                         'est_mean': R[f'{mod}|{nm}|{est}'].mean(), 'bias': d.mean(),
                         'bias_mcse': d.std(ddof=1) / np.sqrt(len(d)), 'sd': d.std(ddof=1),
                         'rmse': np.sqrt((d ** 2).mean())})
S = pd.DataFrame(rows); S.to_csv(f'{A.out}_summary.csv', index=False)
pd.set_option('display.width', 250)
print(f'replicates {len(R)} | inner bootstrap {A.inner} | test n {A.ntest} | mean event rate {R.event_rate.mean():.3f}')
print(S.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
for mod in MODELS:
    s = S[(S.model == mod) & (S.metric == 'AUC')]
    print(f'{mod}: least |bias| = {s.loc[s.bias.abs().idxmin(), "estimator"]} | least RMSE = {s.loc[s.rmse.idxmin(), "estimator"]}')
