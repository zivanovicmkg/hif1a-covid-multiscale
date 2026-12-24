"""Which candidate neutrophil markers exist among the genes of merged_raw.h5ad, and in what
   fraction of cells are they detected? No cluster information is used here."""
import numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp
from pathlib import Path
BASE = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Scale_B_scRNA')
OUT = Path('revision/scale_b_scrna/results')
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 200)
CAND = {
 'immature_granule':   ['ELANE','MPO','AZU1','PRTN3','CTSG','DEFA3','DEFA4','LTF','LCN2','CAMP','MMP8','CEACAM8','CD24','OLFM4','ARG1','CRISP3','BPI'],
 'mature':             ['FCGR3B','CXCR2','CXCR1','CSF3R','MME','SELL','FPR1','MNDA','S100A8','S100A9','S100A12','NAMPT','MMP9'],
 'activation_inflamm': ['CXCR4','CD83','ICAM1','IL1B','CXCL8','CCL3','CCL4','TNFAIP3','NFKBIA','PTGS2','OSM','CCRL2','TNF','IL1RN','SOD2','G0S2'],
 'interferon':         ['IFIT1','IFIT2','IFIT3','ISG15','MX1','RSAD2','IFI6','IFI44L','IFITM3','GBP1','GBP5','OAS1','STAT1'],
 'suppressive_ldn':    ['OLR1','CD274','ARG1','IL10','VSIR','LGALS9'],
 'antigen_present':    ['HLA-DRA','HLA-DRB1','CD74','HLA-DPA1'],
 'proliferation':      ['MKI67','TOP2A','PCNA','TYMS'],
 'hypoxia_panel':      ['HIF1A','LDHA','STAT3','PDK1','VEGFA','SLC2A1','SLC2A3','PGK1','BNIP3L','EGLN3'],
 'contaminants':       ['CD3E','CD79A','MS4A1','CD14','LYZ','PPBP','PF4','HBB','HBA1','GNLY','NKG7','CLC','CPA3'],
}
a = sc.read_h5ad(BASE / 'merged_raw.h5ad')
X = a.X.tocsr() if sp.issparse(a.X) else sp.csr_matrix(a.X)
print(f'matrix: {a.n_obs} cells x {a.n_vars} genes | var_names unique {a.var_names.is_unique} | integer counts {bool(np.allclose(X.data[:100000], np.round(X.data[:100000])))}')
det = pd.Series(np.asarray((X > 0).mean(axis=0)).ravel(), index=a.var_names)
mean = pd.Series(np.asarray(X.mean(axis=0)).ravel(), index=a.var_names)
rows = []
for cat, genes in CAND.items():
    for g in genes:
        rows.append(dict(category=cat, gene=g, present=g in det.index,
                         pct_cells=100 * det[g] if g in det.index else np.nan,
                         mean_umi=mean[g] if g in mean.index else np.nan))
T = pd.DataFrame(rows)
print('\nper gene:'); print(T.round(3).to_string(index=False))
s = T.groupby('category', sort=False).agg(candidates=('gene', 'size'), present=('present', 'sum'),
        detected_1pct=('pct_cells', lambda x: int((x >= 1).sum())), detected_5pct=('pct_cells', lambda x: int((x >= 5).sum())))
s['usable'] = s.detected_1pct >= 3
print('\nper category (usable = at least 3 genes detected in >= 1% of cells):'); print(s.to_string())
T.to_csv(OUT / 'marker_presence.csv', index=False); s.to_csv(OUT / 'marker_presence_by_category.csv')
