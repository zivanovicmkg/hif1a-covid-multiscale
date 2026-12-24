"""Within the 25,773 called cells (matched to raw files by sample + barcode key):
   1) how much signal do the genes missing from the 8,050-gene matrix carry?
   2) which per-sample gene filter reproduces exactly 8,050 genes?"""
import glob, re, numpy as np, pandas as pd, scanpy as sc, h5py, anndata as ad
from pathlib import Path
RAWDIR = '/home/marko-b2/COVID_Transcriptomics_AI/01_Raw_Data/GEO_scRNA/GSE234904/unpacked'
BASE = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Scale_B_scRNA')
OUT = Path('revision/scale_b_scrna/results')
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
GENES = ['CXCL8','VEGFA','SLC2A1','EGLN3','CD83','OSM','CCRL2','TNF','IL10','MKI67','TYMS','ELANE','MPO','AZU1','PRTN3','CTSG',
         'DEFA3','DEFA4','LTF','LCN2','MMP8','CEACAM8','CD24','OLFM4','CRISP3','BPI','HBA1','CLC']
with h5py.File(BASE / 'merged_raw.h5ad', 'r') as f:
    obs = ad.io.read_elem(f['obs']); merged = set(ad.io.read_elem(f['var']).index.astype(str))
print('obs columns:', list(obs.columns)); print('obs_names examples:', list(obs.index[:3]), '...', list(obs.index[-2:]))
assert 'sample_id' in obs.columns, 'no sample_id column'
core = obs.index.to_series().str.extract(r'([ACGT]{16})')[0]
assert core.notna().all(), 'obs_names without a 16-mer barcode'
obs = obs.assign(core=core.values)
assert not obs.duplicated(['sample_id', 'core']).any(), 'sample + barcode key not unique'
print('cells per sample_id:', dict(obs.sample_id.value_counts().sort_index()))

raw = {}
for fp in sorted(glob.glob(RAWDIR + '/*.h5')):
    a = sc.read_10x_h5(fp); a.var_names_make_unique()
    a.obs['core'] = a.obs_names.str.extract(r'([ACGT]{16})')[0].values
    assert a.obs.core.is_unique, f'barcodes not unique in {fp}'
    raw[Path(fp).name.split('_raw')[0]] = a
ov = pd.DataFrame({k: {s: int(np.isin(g.core.values, a.obs.core.values).sum()) for s, g in obs.groupby('sample_id', observed=True)} for k, a in raw.items()})
print('\ncalled cells of each sample_id (rows) found among barcodes of each raw file (columns):'); print(ov.to_string())
pair = ov.idxmax(axis=1)
assert pair.is_unique, 'two samples map to the same raw file'
sub, rows = {}, []
for s, g in obs.groupby('sample_id', observed=True):
    a = raw[pair[s]]; n = int(ov.loc[s, pair[s]])
    assert n == len(g), f'{s}: only {n} of {len(g)} called cells found in {pair[s]}'
    x = a[a.obs.set_index('core').index.get_indexer(g.core.values)].copy(); sub[s] = x
    nz = pd.Series(np.asarray((x.X > 0).sum(axis=0)).ravel(), index=x.var_names)
    tot = pd.Series(np.asarray(x.X.sum(axis=0)).ravel(), index=x.var_names)
    for gname in GENES:
        rows.append(dict(gene=gname, sample=s, cells=len(g), cells_pos=int(nz[gname]), pct=round(100 * nz[gname] / len(g), 2), umi=int(tot[gname])))
print('\nsample_id -> raw file:', dict(pair), '| all called cells matched by key')
T = pd.DataFrame(rows)
print('\ncells with >= 1 UMI, per sample (called cells only):'); print(T.pivot(index='gene', columns='sample', values='cells_pos').loc[GENES].to_string())
print('\npercent of called cells:'); print(T.pivot(index='gene', columns='sample', values='pct').loc[GENES].to_string())
allc = T.groupby('gene').agg(cells_pos=('cells_pos', 'sum'), umi=('umi', 'sum')).loc[GENES]
allc['pct_all'] = (100 * allc.cells_pos / len(obs)).round(2); allc['passes_1pct'] = allc.pct_all >= 1
print('\nall 25,773 called cells:'); print(allc.to_string())

print('\nwhich filter gives 8,050?')
nzs = {s: pd.Series(np.asarray((x.X > 0).sum(axis=0)).ravel(), index=x.var_names) for s, x in sub.items()}
pooled = sum(nzs.values())
for k in [1, 2, 3, 5, 10, 20]:
    inter = set.intersection(*[set(v.index[v >= k]) for v in nzs.values()])
    print(f'  genes in >= {k:2d} cells in every sample: {len(inter):6d} | identical to merged set: {inter == merged} | merged inside: {len(merged & inter)}')
for k in [3, 10]:
    p = set(pooled.index[pooled >= k]); print(f'  genes in >= {k:2d} cells pooled: {len(p):6d} | merged inside: {len(merged & p)}')
T.to_csv(OUT / 'called_cells_gene_recovery.csv', index=False)
