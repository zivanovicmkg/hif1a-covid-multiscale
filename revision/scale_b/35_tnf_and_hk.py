"""1) Is the negative TNF robust to the multi-id choice in GSE300696?
   2) Does the published HK modification (variance factor floored at 1) match the wider-of-two rule?"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
ROOT = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO')
OUT = Path('revision/scale_b/results')

raw = pd.read_csv(ROOT / 'GSE300696/raw_data/GSE300696_expression_matrix_genes.results_expected_count.tsv',
                  sep='\t', index_col=0)
raw.columns = [str(c).strip().strip('"') for c in raw.columns]
raw = raw[[c for c in raw.columns if c != 'ID']].apply(pd.to_numeric, errors='coerce').dropna(how='any')
sym = raw.index.str.split('_').str[-1]
lib = raw.sum(axis=0)
tnf = raw[sym == 'TNF']
print('TNF ids and per-sample identity check:')
print('  pairwise identical across ALL samples?',
      {i: bool((tnf.iloc[0] == tnf.loc[i]).all()) for i in tnf.index})
variants = {'sum_all_ids': tnf.sum(axis=0),
            'canonical_only': tnf[tnf.index.str.startswith('ENSG00000232810')].iloc[0],
            'largest_id_only': tnf.loc[tnf.sum(axis=1).idxmax()]}

def hedges(a, b):
    n1, n2 = len(a), len(b)
    sp = np.sqrt(((n1-1)*np.var(a, ddof=1) + (n2-1)*np.var(b, ddof=1)) / (n1+n2-2))
    d = (a.mean() - b.mean()) / sp
    J = 1 - 3/(4*(n1+n2) - 9)
    return J*d, J*np.sqrt((n1+n2)/(n1*n2) + d**2/(2*(n1+n2)))

for setname in ['C3_GSE300696_severity', 'N3_GSE300696_hosp_conv']:
    s = pd.read_csv(OUT / f'set_{setname}.tsv', sep='\t')
    gcol = [c for c in s.columns if c not in ('GSM', 'expr_col', 'pid')][0]
    pos = 'Severe-Critical' if 'severity' in setname else 'Hospitalized'
    print(f'\n=== {setname}  TNF under each id choice (log2 CPM+1, no TMM, for comparability)')
    for name, v in variants.items():
        val = np.log2(v[s.expr_col].to_numpy(float) / lib[s.expr_col].to_numpy(float) * 1e6 + 1)
        a = val[(s[gcol] == pos).to_numpy()]; b = val[(s[gcol] != pos).to_numpy()]
        g, se = hedges(a, b)
        print(f'  {name:16s} median {np.median(val):5.2f}  g {g:+.3f} [{g-1.96*se:+.3f}, {g+1.96*se:+.3f}]')

print('\n=== pooled TNF: wider-of-two rule vs the published HK modification')
e = pd.read_csv(OUT / 'effects_scale_b.csv'); e = e[e.pass_ == 'primary']
for gene in ['TNF', 'HIF1A', 'STAT3', 'LDHA']:
    d = e[(e.gene == gene) & (e.contrast.isin(['C1_GSE157103_ICU', 'C2_GSE212861_SDRA',
                                               'C3_GSE300696_severity']))]
    y = d.hedges_g.to_numpy(float); v = d.se.to_numpy(float)**2; k = len(y)
    wf = 1/v; mf = (wf*y).sum()/wf.sum(); Q = (wf*(y-mf)**2).sum(); dfQ = k-1
    C = wf.sum() - (wf**2).sum()/wf.sum(); tau2 = max(0.0, (Q-dfQ)/C)
    w = 1/(v+tau2); m = (w*y).sum()/w.sum()
    se_dl = np.sqrt(1/w.sum())
    qhk = (w*(y-m)**2).sum()/(dfQ*w.sum())          # HK variance factor x 1/sum(w)
    se_hk = np.sqrt(qhk)
    se_hk_mod = np.sqrt(max(qhk, 1/w.sum()))        # published modification: factor floored at 1
    t = stats.t.ppf(0.975, dfQ)
    lo_dl, hi_dl = m-1.96*se_dl, m+1.96*se_dl
    lo_hk, hi_hk = m-t*se_hk, m+t*se_hk
    lo_md, hi_md = m-t*se_hk_mod, m+t*se_hk_mod
    wider = 'HK' if (hi_hk-lo_hk) > (hi_dl-lo_dl) else 'DL'
    print(f'  {gene:7s} g {m:+.3f} | DL [{lo_dl:+.3f},{hi_dl:+.3f}] | HK [{lo_hk:+.3f},{hi_hk:+.3f}] '
          f'| HK-mod [{lo_md:+.3f},{hi_md:+.3f}] | wider-of-two = {wider}'
          f' | same as HK-mod: {np.isclose(max(hi_hk-lo_hk, hi_dl-lo_dl), hi_md-lo_md, atol=1e-6)}')
