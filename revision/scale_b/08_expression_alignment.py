"""Are the expression values in the master matrix aligned to the right sample?
Compares against the per-cohort panel files the merge was built from."""
import numpy as np, pandas as pd
from pathlib import Path
SRC = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Multi_cohort_analysis/processed')
m = pd.read_csv(SRC / 'master_feature_matrix.tsv', sep='\t')
GENES = ['HIF1A', 'VEGFA', 'SLC2A1', 'LDHA', 'PDK1', 'IL6', 'TNF', 'CXCL8', 'STAT3', 'MMP9']
pd.set_option('display.width', 220)

for g in ['GSE152075', 'GSE157103', 'GSE171110', 'GSE212861', 'GSE300696']:
    f = SRC / f'hypoxia_inflammation_panel_collapsed_{g}.tsv'
    print(f'\n=== {g}')
    if not f.exists():
        print('  source panel file not found:', f.name); continue
    s = pd.read_csv(f, sep='\t')
    print('  source columns:', list(s.columns)[:10], '...' if len(s.columns) > 10 else '')
    key = next((c for c in s.columns if s[c].astype(str).str.match(r'^GSM\d+$').any()), None)
    if key is None:
        print('  no GSM-like key column; comparison not possible on accession'); continue
    print(f'  key column: {key} | source rows: {len(s)}')
    a = m[m.dataset == g].dropna(subset=['GSM']).set_index('GSM')
    b = s.set_index(key)
    common_g = [x for x in GENES if x in a.columns and x in b.columns]
    common_s = a.index.intersection(b.index)
    print(f'  genes compared: {len(common_g)} | samples compared: {len(common_s)}')
    if not common_g or len(common_s) == 0: continue
    d = (a.loc[common_s, common_g].astype(float) - b.loc[common_s, common_g].astype(float)).abs()
    worst = float(np.nanmax(d.values))
    n_bad = int((d > 1e-6).any(axis=1).sum())
    print(f'  max |difference|: {worst:.3e} | samples differing beyond 1e-6: {n_bad}')
    if n_bad:
        print(d[(d > 1e-6).any(axis=1)].head(5).to_string())
