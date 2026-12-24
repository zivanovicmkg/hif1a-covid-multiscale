"""Decision curve for Scale D, from the in-fold LOOCV predictions. Same net-benefit
formula as scale_c_sirio_brazil/scripts/15_scale_c_polish.py."""
import numpy as np, pandas as pd
from pathlib import Path
P = Path('/home/marko-b2/COVID_AI_Project/revision_mbr/scale_d/scale_d_loocv_predictions.csv')
OUT = Path('revision/scale_d/results')
d = pd.read_csv(P)
print('columns:', list(d.columns), '| rows:', len(d))
print(d.head(3).to_string())

ycol = [c for c in d.columns if c.lower() in ('y', 'y_true', 'outcome', 'smrtni_ishod', 'event')][0]
y = d[ycol].to_numpy(int)
pred_cols = [c for c in d.columns if c != ycol and d[c].between(0, 1).all()]
print(f'\noutcome column: {ycol} | event rate {y.mean():.3f} | prediction columns: {pred_cols}')

def net_benefit(y, p, t):
    pos = p >= t
    tp = int((pos & (y == 1)).sum()); fp = int((pos & (y == 0)).sum())
    return tp/len(y) - (fp/len(y)) * (t/(1-t))

prev = y.mean()
ths = np.round(np.arange(0.05, 0.71, 0.05), 2)
extra = sorted(set(list(ths) + [0.287]))
rows = []
for t in extra:
    r = {'threshold': t,
         'treat_all': prev - (1-prev)*(t/(1-t)),
         'treat_none': 0.0}
    for c in pred_cols:
        r[c] = net_benefit(y, d[c].to_numpy(float), t)
    rows.append(r)
t = pd.DataFrame(rows).round(4)
t.to_csv(OUT / 'decision_curve.csv', index=False)
pd.set_option('display.width', 220)
print('\nnet benefit by threshold (0.287 is the published Youden cut-off):')
print(t.to_string(index=False))

print('\nthreshold range where each model beats BOTH defaults:')
fine = np.round(np.arange(0.01, 0.95, 0.01), 2)
for c in pred_cols:
    nb = np.array([net_benefit(y, d[c].to_numpy(float), x) for x in fine])
    ta = prev - (1-prev)*(fine/(1-fine))
    better = (nb > ta) & (nb > 0)
    if better.any():
        idx = np.where(better)[0]
        runs, start = [], idx[0]
        for a, b in zip(idx, idx[1:]):
            if b != a+1: runs.append((start, a)); start = b
        runs.append((start, idx[-1]))
        span = ', '.join(f'{fine[a]:.2f} to {fine[b]:.2f}' for a, b in runs)
        print(f'  {c:28s} {span}   (max net benefit {nb.max():+.4f} at {fine[nb.argmax()]:.2f})')
    else:
        print(f'  {c:28s} never better than both defaults')
