"""1) Does TPM sum to 1e6? Decides whether duplicated ids inflate or split the counts.
   2) Pooling under the published Hartung-Knapp modification (variance factor floored at 1)."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
ROOT = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO')
OUT = Path('revision/scale_b/results')

tpm = pd.read_csv(ROOT / 'GSE300696/raw_data/GSE300696_expression_matrix_genes.results_TPM.tsv',
                  sep='\t', index_col=0)
tpm.columns = [str(c).strip().strip('"') for c in tpm.columns]
tpm = tpm[[c for c in tpm.columns if c != 'ID']].apply(pd.to_numeric, errors='coerce').dropna(how='any')
tot = tpm.sum(axis=0)
print(f'TPM column sums: min {tot.min():.4e}  median {tot.median():.4e}  max {tot.max():.4e}')
print(f'  ratio to 1e6: min {tot.min()/1e6:.4f}  median {tot.median()/1e6:.4f}  max {tot.max()/1e6:.4f}')
sym = tpm.index.str.split('_').str[-1]
dup_mass = tpm[sym.duplicated(keep=False)].sum(axis=0) / tot * 100
print(f'  share of TPM carried by rows whose symbol repeats: median {dup_mass.median():.2f} %')
t8 = tpm[sym == 'TNF']
print(f'  TNF ids TPM (first sample): {dict(zip([i.split("_")[0] for i in t8.index], t8.iloc[:, 0].round(3)))}')

print('\n=== pooling under published HK modification, all genes')
e = pd.read_csv(OUT / 'effects_scale_b.csv'); e = e[e.pass_ == 'primary']
EL = ['C1_GSE157103_ICU', 'C2_GSE212861_SDRA', 'C3_GSE300696_severity']
rows = []
for gene in ['HIF1A','VEGFA','SLC2A1','LDHA','PDK1','TNF','CXCL8','STAT3','MMP9']:
    d = e[(e.gene == gene) & (e.contrast.isin(EL))]
    if len(d) < 3: continue
    y = d.hedges_g.to_numpy(float); v = d.se.to_numpy(float)**2; k = len(y)
    wf = 1/v; mf = (wf*y).sum()/wf.sum(); Q = (wf*(y-mf)**2).sum(); dfQ = k-1
    C = wf.sum() - (wf**2).sum()/wf.sum(); tau2 = max(0.0, (Q-dfQ)/C)
    I2 = max(0.0, (Q-dfQ)/Q*100) if Q > 0 else 0.0
    w = 1/(v+tau2); m = (w*y).sum()/w.sum()
    q = (w*(y-m)**2).sum()/(dfQ*w.sum())
    se = np.sqrt(max(q, 1/w.sum()))
    t = stats.t.ppf(0.975, dfQ)
    lo, hi = m-t*se, m+t*se
    rows.append(dict(gene=gene, pooled_g=round(m,3), ci_lo=round(lo,3), ci_hi=round(hi,3),
                     I2=round(I2,1), tau2=round(tau2,4),
                     excludes_zero=bool(lo*hi > 0)))
r = pd.DataFrame(rows); r.to_csv(OUT / 'pooled_hkmod.csv', index=False)
print(f'{"gene":8s} {"pooled g":>9s} {"95% CI (HK-mod)":>20s} {"I2 %":>6s}  separable from zero')
for _, x in r.iterrows():
    print(f'{x.gene:8s} {x.pooled_g:+9.3f} [{x.ci_lo:+7.3f},{x.ci_hi:+7.3f}] {x.I2:6.1f}  '
          f'{"YES" if x.excludes_zero else "no"}')
