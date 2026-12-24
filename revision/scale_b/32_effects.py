"""Hedges g with 95% CI and Cliff's delta on log2-CPM, primary and sensitivity passes."""
import numpy as np, pandas as pd
from pathlib import Path
N = Path('revision/scale_b/norm'); OUT = Path('revision/scale_b/results')
GENES = ['HIF1A','VEGFA','SLC2A1','LDHA','PDK1','IL6','TNF','CXCL8','STAT3','MMP9']
POS = {'C1_GSE157103_ICU':'yes', 'C2_GSE212861_SDRA':'Covid19_SDRA',
       'C3_GSE300696_severity':'Severe-Critical', 'N3_GSE300696_hosp_conv':'Hospitalized',
       'N1_GSE152075_infection':'pos', 'N2_GSE171110_severe':'Severe Covid-19'}

def hedges(a, b):
    n1, n2 = len(a), len(b)
    sp = np.sqrt(((n1-1)*np.var(a, ddof=1) + (n2-1)*np.var(b, ddof=1)) / (n1+n2-2))
    d = (a.mean() - b.mean()) / sp
    J = 1 - 3 / (4*(n1+n2) - 9)
    g = J * d
    var_d = (n1+n2)/(n1*n2) + d**2 / (2*(n1+n2))
    se = J * np.sqrt(var_d)
    return g, g - 1.96*se, g + 1.96*se, se

def cliff(a, b):
    diff = np.sign(a[:, None] - b[None, :])
    return diff.sum() / (len(a) * len(b))

rows = []
for s, pos in POS.items():
    for tag in ['primary', 'sens']:
        f = N / f'lcpm_{s}_{tag}.tsv'
        if not f.exists(): continue
        d = pd.read_csv(f, sep='\t')
        A = d[d.group == pos]; B = d[d.group != pos]
        for g_ in GENES:
            if g_ not in d.columns: continue
            a = A[g_].to_numpy(float); b = B[g_].to_numpy(float)
            g, lo, hi, se = hedges(a, b)
            rows.append(dict(contrast=s, pass_=tag, gene=g_, n_pos=len(a), n_neg=len(b),
                             hedges_g=round(g, 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3),
                             se=round(se, 4), cliff_delta=round(cliff(a, b), 3)))
r = pd.DataFrame(rows)
r.to_csv(OUT / 'effects_scale_b.csv', index=False)
pd.set_option('display.width', 200)
for s in POS:
    p = r[(r.contrast == s) & (r.pass_ == 'primary')]
    v = r[(r.contrast == s) & (r.pass_ == 'sens')].set_index('gene')
    if p.empty: continue
    print(f'\n=== {s}   {POS[s]} n={p.n_pos.iloc[0]} vs n={p.n_neg.iloc[0]}')
    print(f'  {"gene":8s} {"g":>7s} {"95% CI":>18s} {"delta":>7s} | {"g (sens)":>9s}')
    for _, x in p.iterrows():
        gs = v.loc[x.gene, 'hedges_g'] if x.gene in v.index else float('nan')
        print(f'  {x.gene:8s} {x.hedges_g:+7.3f} [{x.ci_lo:+6.3f}, {x.ci_hi:+6.3f}] '
              f'{x.cliff_delta:+7.3f} | {gs:+9.3f}')
print('\nwritten revision/scale_b/results/effects_scale_b.csv')
