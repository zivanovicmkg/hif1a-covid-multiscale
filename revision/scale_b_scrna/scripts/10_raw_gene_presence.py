"""Are the candidate markers missing from the 8,050-gene matrix present in the six raw .h5 files?
   And what explains the 8,050-gene intersection?"""
import glob, numpy as np, pandas as pd, scanpy as sc, h5py, anndata as ad
from pathlib import Path
RAWDIR = '/home/marko-b2/COVID_Transcriptomics_AI/01_Raw_Data/GEO_scRNA/GSE234904/unpacked'
BASE = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Scale_B_scRNA')
OUT = Path('revision/scale_b_scrna/results')
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
MISSING = ['CXCL8','IL8','VEGFA','SLC2A1','EGLN3','CD83','OSM','CCRL2','TNF','IL10','OLR1','MKI67','TYMS',
           'ELANE','MPO','AZU1','PRTN3','CTSG','DEFA3','DEFA4','LTF','LCN2','MMP8','CEACAM8','CD24','OLFM4','CRISP3','BPI','HBA1','CLC','CPA3']
with h5py.File(BASE / 'merged_raw.h5ad', 'r') as f:
    merged = set(ad.io.read_elem(f['var']).index.astype(str))
files = sorted(glob.glob(RAWDIR + '/*.h5'))
print(f'raw files: {len(files)}')
pres, cnt, pct, varsets, expr = {}, {}, {}, {}, {}
for fp in files:
    a = sc.read_10x_h5(fp); dup = int(a.var_names.duplicated().sum()); a.var_names_make_unique()
    name = Path(fp).name[:28]
    tot = np.asarray(a.X.sum(axis=0)).ravel(); nz = np.asarray((a.X > 0).sum(axis=0)).ravel()
    tot, nz = pd.Series(tot, index=a.var_names), pd.Series(nz, index=a.var_names)
    varsets[name] = set(a.var_names); expr[name] = set(tot.index[tot > 0])
    print(f'  {name:30s} barcodes {a.n_obs:7d} | genes {a.n_vars:6d} | duplicated symbols {dup:3d} | genes with any count {int((tot > 0).sum()):6d} | genes in >= 3 barcodes {int((nz >= 3).sum()):6d}')
    cnt[name] = {g: (int(tot[g]) if g in tot.index else -1) for g in MISSING}
    pct[name] = {g: (round(100 * nz[g] / a.n_obs, 2) if g in nz.index else np.nan) for g in MISSING}
C = pd.DataFrame(cnt); C.insert(0, 'in_8050', [g in merged for g in MISSING])
C['files_with_count'] = (pd.DataFrame(cnt) > 0).sum(axis=1)
print('\ntotal UMI per gene per raw file (-1 = symbol absent from file):'); print(C.to_string())
print('\npercent of barcodes with the gene detected:'); print(pd.DataFrame(pct).to_string())
allv = set.intersection(*varsets.values()); alle = set.intersection(*expr.values())
print(f'\nsymbols present in all six files: {len(allv)} | with any count in all six: {len(alle)} | merged matrix: {len(merged)}')
print(f'merged genes inside the "any count in all six" set: {len(merged & alle)} of {len(merged)}')
C.to_csv(OUT / 'raw_gene_presence.csv')
