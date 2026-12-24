"""Figure 7: ROC, calibration and decision curve from the saved in-fold LOOCV predictions."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'pdf.fonttype': 42})
d = pd.read_csv('/home/marko-b2/COVID_AI_Project/revision_mbr/scale_d/scale_d_loocv_predictions.csv'); y = d.y.values; assert len(y) == 93 and y.sum() == 30
M = {'11 predictors': (d['11pred_infold'].values, '#0072B2', 'o', '-'), 'Age and SpO$_2$': (d['age_SpO2_infold'].values, '#D55E00', 's', '--')}
a, b = [m[0] for m in M.values()]; assert abs(roc_auc_score(y, a) - .83968) < 1e-4 and abs(roc_auc_score(y, b) - .79735) < 1e-4, 'AUC differs from the locked values'
rng = np.random.default_rng(20261215); ix = [i for i in (rng.integers(0, 93, 93) for _ in range(10100)) if len(np.unique(y[i])) == 2][:10000]
B = np.array([[roc_auc_score(y[i], a[i]), roc_auc_score(y[i], b[i])] for i in ix]); q = lambda v: np.percentile(v, [2.5, 97.5])
print('AUC CI 11 predictors', q(B[:, 0]).round(3), '| age+SpO2', q(B[:, 1]).round(3)); D = B[:, 0] - B[:, 1]
print(f'paired difference {roc_auc_score(y, a) - roc_auc_score(y, b):.3f}, 95% CI', q(D).round(3))
def nb(p, t): s = p >= t; return ((s & (y == 1)).sum() - (s & (y == 0)).sum()*t/(1-t))/len(y)
print('net benefit at 0.287:', round(nb(a, .287), 3), round(nb(b, .287), 3), '| treat all', round(nb(np.ones(93), .287), 3)); assert abs(nb(a, .287) - .206) < .001 and abs(nb(b, .287) - .1409) < .001
def wilson(k, n, z=1.96): p = k/n; c = (p + z*z/(2*n))/(1+z*z/n); h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n); return max(0, c-h), min(1, c+h)
f, ax = plt.subplots(1, 3, figsize=(7.1, 2.75)); T = np.arange(.05, .6501, .005)
for j, (n, (p, c, m, ls)) in enumerate(M.items()):
    x, t, _ = roc_curve(y, p); lo, hi = q(B[:, j]); ax[0].plot(x, t, color=c, ls=ls, lw=1.5, label=f'{n}\nAUC {roc_auc_score(y, p):.2f} ({lo:.2f}–{hi:.2f})')
    g = np.array_split(np.argsort(p, kind='stable'), 5); px = [p[i].mean() for i in g]; o = [y[i].mean() for i in g]; w = [wilson(y[i].sum(), len(i)) for i in g]; s = (j-.5)*.015
    print(n, 'calibration groups:', [(len(i), round(u, 2), round(v, 2)) for i, u, v in zip(g, px, o)])
    for u, (l, h) in zip(px, w): ax[1].plot([u+s]*2, [l, h], color=c, lw=.8)
    ax[1].plot(np.array(px)+s, o, color=c, ls=ls, marker=m, ms=4, lw=1.2, label=n); ax[2].plot(T, [nb(p, t) for t in T], color=c, ls=ls, lw=1.5, label=n)
ax[0].plot([0, 1], [0, 1], color='#8A8A8A', lw=.8, ls=':'); ax[1].plot([0, 1], [0, 1], color='#8A8A8A', lw=.8, ls=':')
ax[2].plot(T, [nb(np.ones(93), t) for t in T], color='#6B6B6B', lw=1, ls='-.', label='Treat all'); ax[2].axhline(0, color='black', lw=.8, label='Treat none'); ax[2].set_ylim(-.06, .33)
for k, (xl, yl) in enumerate([('1 − specificity', 'Sensitivity'), ('Predicted probability', 'Observed frequency'), ('Decision threshold', 'Net benefit')]):
    ax[k].set_xlabel(xl); ax[k].set_ylabel(yl); ax[k].text(-.2, 1.04, 'abc'[k], transform=ax[k].transAxes, fontsize=10, fontweight='bold')
for k in (0, 1): ax[k].set_xlim(-.02, 1.02); ax[k].set_ylim(-.02, 1.02); ax[k].set_aspect('equal')
ax[0].legend(loc='lower right', handlelength=1.6, borderaxespad=0); ax[1].legend(loc='upper left', handlelength=1.6, borderaxespad=0); ax[2].legend(loc='upper right', handlelength=1.8, borderaxespad=0)
f.tight_layout(w_pad=1.2); f.savefig('revision/figures/Fig7.png', dpi=400); f.savefig('revision/figures/Fig7.pdf'); print('Fig7 saved')
