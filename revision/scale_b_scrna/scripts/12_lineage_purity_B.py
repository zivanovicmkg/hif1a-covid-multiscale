"""Are all clusters of reference solution B neutrophils? Per-cell lineage call = at least 2 distinct
   marker genes of that lineage detected. Labels joined to cells by obs_names key."""
import numpy as np, pandas as pd, scanpy as sc, scipy.sparse as sp
from pathlib import Path
RAW = Path('/home/marko-b2/COVID_AI_Project/revision_mbr/scrna_recluster')
BASE = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Scale_B_scRNA')
OUT = Path('revision/scale_b_scrna/results')
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
LIN = {
 'neutrophil': ['FCGR3B','CSF3R','CXCR2','FPR1','MNDA','CXCR1','MME','SELL'],
 'T':          ['CD3E','CD3D','CD3G','CD2','IL7R','TRAC','CD5','LCK'],
 'NK_cytotox': ['NKG7','GNLY','KLRD1','KLRF1','PRF1','GZMB','GZMA'],
 'B':          ['CD79A','CD79B','MS4A1','CD19','BANK1','IGHM'],
 'monocyte':   ['CD14','LYZ','FCN1','VCAN','CSF1R','CD68','MS4A7'],
 'APC_MHCII':  ['HLA-DRA','HLA-DRB1','HLA-DPA1','HLA-DPB1','CD74'],
 'platelet':   ['PPBP','PF4','GP9','ITGA2B','TUBB1'],
 'erythroid':  ['HBB','HBA1','HBA2','ALAS2','SLC4A1'],
}
a = sc.read_h5ad(BASE / 'merged_raw.h5ad')
lab = pd.read_csv(RAW / 'labels_unmatched_seed0000.csv.gz', index_col=0).cl.astype(str)
assert a.obs_names.is_unique and lab.index.is_unique and set(lab.index) == set(a.obs_names), 'cell keys differ'
a.obs['B'] = lab.reindex(a.obs_names).values; assert a.obs.B.notna().all()
X = a.X.tocsr() if sp.issparse(a.X) else sp.csr_matrix(a.X)
tot = np.asarray(X.sum(axis=1)).ravel()
print('lineage genes available in the 8,050-gene matrix:')
calls, frac = {}, {}
for k, genes in LIN.items():
    have = [g for g in genes if g in a.var_names]
    print(f'  {k:11s} {len(have)}/{len(genes)}: {have}')
    sub = X[:, a.var_names.get_indexer(have)]
    calls[k] = np.asarray((sub > 0).sum(axis=1)).ravel() >= 2
    frac[k] = np.asarray(sub.sum(axis=1)).ravel() / np.maximum(tot, 1)
C = pd.DataFrame(calls, index=a.obs_names); F = pd.DataFrame(frac, index=a.obs_names)
grp = a.obs.B
size = grp.value_counts().sort_index(key=lambda s: s.astype(int))
info = pd.DataFrame({'cells': size, 'median_umi': pd.Series(tot, index=a.obs_names).groupby(grp).median().reindex(size.index)})
comp = pd.crosstab(grp, a.obs.sample_id).reindex(size.index)
wg = a.obs.groupby('sample_id', observed=True)[['condition', 'weaning_group']].first()
print('\nsample annotation:'); print(wg.to_string())
print('\ncells per B cluster and sample:'); print(pd.concat([info, comp], axis=1).to_string())
P = (100 * C.groupby(grp).mean()).reindex(size.index).round(1)
print('\npercent of cells with >= 2 distinct marker genes of the lineage, per B cluster:'); print(P.to_string())
print('\nmean share of the cell\'s UMI from the lineage gene set (%), per B cluster:'); print((100 * F.groupby(grp).mean()).reindex(size.index).round(2).to_string())
other = P.drop(columns='neutrophil'); top = other.idxmax(axis=1)
verdict = pd.DataFrame({'neutrophil_pct': P.neutrophil, 'top_other': top, 'top_other_pct': other.max(axis=1)})
verdict['non_neutrophil'] = verdict.top_other_pct > verdict.neutrophil_pct
print('\nverdict per cluster:'); print(verdict.to_string())
nn = verdict.index[verdict.non_neutrophil]
print(f'\nnon-neutrophil clusters: {list(nn)} | cells in them: {int(size[nn].sum())} of {len(a)} ({100 * size[nn].sum() / len(a):.1f}%)')
if len(nn): print('those cells by sample:', dict(comp.loc[nn].sum().astype(int)))
pd.concat([info, comp, P.add_prefix('call_'), verdict], axis=1).to_csv(OUT / 'lineage_purity_B.csv')
