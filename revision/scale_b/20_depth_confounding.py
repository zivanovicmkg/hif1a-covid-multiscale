"""How much of the published Scale B signal is sequencing depth?"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
ROOT = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO')
SRC = ROOT / 'Multi_cohort_analysis/processed'
GENES = ['HIF1A','VEGFA','SLC2A1','LDHA','PDK1','IL6','TNF','CXCL8','STAT3','MMP9']

SETUP = {
 'GSE152075': ('GSE152075/raw_data/GSE152075_raw_counts_GEO.txt', 'severity', 'COVID', 'Control'),
 'GSE171110': ('GSE171110/processed/GSE171110_expression_clean.tsv', 'severity', 'Severe', 'Healthy'),
 'GSE212861': ('GSE212861/processed/GSE212861_counts_clean.tsv', 'disease', 'Covid19_SDRA', 'Covid19'),
}

def load(path):
    sep = '\t'
    for cand in ['\t', r'\s+', ',']:
        try:
            probe = pd.read_csv(ROOT / path, sep=cand, index_col=0, engine='python', nrows=3)
            if probe.shape[1] >= 5: sep = cand; break
        except Exception: continue
    d = pd.read_csv(ROOT / path, sep=sep, index_col=0, engine='python')
    d.index = d.index.astype(str).str.strip('"').str.strip()
    d.columns = [str(c).strip().strip('"') for c in d.columns]
    num = d.apply(pd.to_numeric, errors='coerce')
    return num[[c for c in num.columns if num[c].notna().any()]]

def d_cohen(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na-1)*np.var(a, ddof=1) + (nb-1)*np.var(b, ddof=1)) / (na+nb-2))
    return (np.mean(a) - np.mean(b)) / sp if sp > 0 else np.nan

for gse, (path, col, pos, neg) in SETUP.items():
    raw = load(path)
    s = pd.read_csv(SRC / f'hypoxia_inflammation_panel_collapsed_{gse}.tsv', sep='\t')
    s = s[s[col].isin([pos, neg])].copy()
    s['col'] = s.expr_sample.astype(str).str.strip()
    s = s[s.col.isin(raw.columns)]
    lib = raw.sum(axis=0)
    s['lib'] = s.col.map(lib)
    A, B = s[s[col] == pos], s[s[col] == neg]
    u = stats.mannwhitneyu(A.lib, B.lib, alternative='two-sided')
    print(f'\n=== {gse}   {pos} n={len(A)}  vs  {neg} n={len(B)}')
    print(f'  library size median: {A.lib.median():.3e} vs {B.lib.median():.3e}'
          f'   ratio {A.lib.median()/B.lib.median():.3f}   Mann-Whitney p = {u.pvalue:.3g}')
    print(f'  Cohen d of log10(library size): {d_cohen(np.log10(A.lib), np.log10(B.lib)):+.3f}')
    cpm = raw.loc[[g for g in GENES if g in raw.index]].div(lib, axis=1) * 1e6
    print(f'  {"gene":8s} {"d raw":>8s} {"d CPM":>8s} {"rho(gene,lib)":>14s}')
    for g in GENES:
        if g not in raw.index: continue
        a_raw = raw.loc[g, A.col].astype(float); b_raw = raw.loc[g, B.col].astype(float)
        a_cpm = cpm.loc[g, A.col].astype(float);  b_cpm = cpm.loc[g, B.col].astype(float)
        rho = stats.spearmanr(raw.loc[g, s.col].astype(float), s.lib.values).statistic
        print(f'  {g:8s} {d_cohen(a_raw, b_raw):+8.3f} {d_cohen(a_cpm, b_cpm):+8.3f} {rho:+14.3f}')
