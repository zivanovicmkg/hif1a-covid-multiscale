"""Which transform produced the published panel values? Measured on correctly bound samples."""
import re
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO')
SRC = ROOT / 'Multi_cohort_analysis/processed'
GENES = ['HIF1A','VEGFA','SLC2A1','LDHA','PDK1','IL6','TNF','CXCL8','STAT3','MMP9']

raw = pd.read_csv(ROOT / 'GSE157103/raw_data/GSE157103_genes.ec.tsv', sep='\t', index_col=0)
raw.index = raw.index.astype(str).str.strip('"').str.strip()
raw.columns = [c.strip() for c in raw.columns]
print('raw matrix:', raw.shape, '| panel genes present:', sum(g in raw.index for g in GENES))

km = pd.read_csv('revision/scale_b/results/gse157103_keymap.tsv', sep='\t')
col_of = dict(zip(km.GSM, km.expr_col))
s = pd.read_csv(SRC / 'hypoxia_inflammation_panel_collapsed_GSE157103.tsv', sep='\t')

# samples whose published row already used its own column
ok = [r for r in s[['GSM','expr_sample']].values.tolist()
      if r[0] in col_of and str(r[1]).strip() == col_of[r[0]]]
print('correctly bound samples available for calibration:', len(ok))

sub = raw.loc[[g for g in GENES if g in raw.index]]
lib = raw.sum(axis=0)
cpm = sub.div(lib, axis=1) * 1e6
cands = {
    'expected_count'   : sub,
    'log2(ec+1)'       : np.log2(sub + 1),
    'CPM'              : cpm,
    'log2(CPM+1)'      : np.log2(cpm + 1),
    'log10(CPM+1)'     : np.log10(cpm + 1),
    'ln(CPM+1)'        : np.log(cpm + 1),
    'log2(ec+1) z-gene': np.log2(sub + 1).sub(np.log2(sub + 1).mean(axis=1), axis=0)
                              .div(np.log2(sub + 1).std(axis=1, ddof=0), axis=0),
}
pub = s.set_index('GSM')
for name, M in cands.items():
    diffs = []
    for gsm, _ in ok:
        c = col_of[gsm]
        for g in GENES:
            if g not in M.index or g not in pub.columns: continue
            diffs.append(abs(float(M.loc[g, c]) - float(pub.loc[gsm, g])))
    if diffs:
        print(f'  {name:20s} max |diff| = {max(diffs):.3e}   median = {np.median(diffs):.3e}')
