"""Eligibility check and random-effects pooling of the comparable severity contrasts."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
OUT = Path('revision/scale_b/results')
e = pd.read_csv(OUT / 'effects_scale_b.csv')
e = e[e.pass_ == 'primary']

ELIGIBLE = ['C1_GSE157103_ICU', 'C2_GSE212861_SDRA', 'C3_GSE300696_severity']
print('ELIGIBILITY (plan 7.5): severity contrast within COVID-positive patients, blood,')
print('one sample per patient, no patient overlap between contrasts.')
for s in ELIGIBLE: print(f'  {s}: severity within COVID, blood, one sample/patient -> eligible')
print('  N1_GSE152075: infection status, swab -> excluded (agreed)')
print('  N2_GSE171110: severe COVID vs healthy -> not a severity gradient within COVID -> excluded')
print('  N3_GSE300696: acute vs convalescent, shares patients with C3 -> excluded')
print(f'  eligible contrasts: {len(ELIGIBLE)}  (rule requires at least 3)\n')

rows = []
for gene in ['HIF1A','VEGFA','SLC2A1','LDHA','PDK1','TNF','CXCL8','STAT3','MMP9']:
    d = e[(e.gene == gene) & (e.contrast.isin(ELIGIBLE))]
    if len(d) < len(ELIGIBLE): print(f'  {gene}: present in only {len(d)} contrasts, skipped'); continue
    y = d.hedges_g.to_numpy(float); v = (d.se.to_numpy(float))**2
    k = len(y)
    wf = 1/v; mf = (wf*y).sum()/wf.sum()
    Q = (wf*(y-mf)**2).sum()
    dfQ = k-1
    C = wf.sum() - (wf**2).sum()/wf.sum()
    tau2 = max(0.0, (Q-dfQ)/C)
    I2 = max(0.0, (Q-dfQ)/Q*100) if Q > 0 else 0.0
    w = 1/(v+tau2); m = (w*y).sum()/w.sum()
    se_dl = np.sqrt(1/w.sum())
    # Hartung-Knapp, recommended with few studies
    se_hk = np.sqrt((w*(y-m)**2).sum()/(dfQ*w.sum()))
    t = stats.t.ppf(0.975, dfQ)
    rows.append(dict(gene=gene, k=k, pooled_g=round(m,3),
                     ci_lo_dl=round(m-1.96*se_dl,3), ci_hi_dl=round(m+1.96*se_dl,3),
                     ci_lo_hk=round(m-t*se_hk,3), ci_hi_hk=round(m+t*se_hk,3),
                     tau2=round(tau2,4), I2=round(I2,1), Q=round(Q,3),
                     p_Q=round(1-stats.chi2.cdf(Q, dfQ),4),
                     per_contrast='; '.join(f'{c.split("_")[0]} {g:+.2f}'
                                            for c, g in zip(d.contrast, d.hedges_g))))
r = pd.DataFrame(rows)
r.to_csv(OUT / 'pooled_scale_b.csv', index=False)
pd.set_option('display.width', 240)
print(f'{"gene":8s} {"k":>2s} {"pooled g":>9s} {"95% CI (DL)":>18s} {"95% CI (HK)":>18s} {"I2 %":>6s} {"Q":>7s} {"p(Q)":>7s}')
for _, x in r.iterrows():
    print(f'{x.gene:8s} {x.k:2d} {x.pooled_g:+9.3f} [{x.ci_lo_dl:+6.3f},{x.ci_hi_dl:+6.3f}] '
          f'[{x.ci_lo_hk:+6.3f},{x.ci_hi_hk:+6.3f}] {x.I2:6.1f} {x.Q:7.3f} {x.p_Q:7.4f}')
print('\nper-contrast values:')
for _, x in r.iterrows(): print(f'  {x.gene:8s} {x.per_contrast}')
print('\nwritten revision/scale_b/results/pooled_scale_b.csv')
