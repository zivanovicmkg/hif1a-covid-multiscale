"""Cell-level lineage call on the authors' raw counts (35,759 cells), validated against our
   independent clustering on the shared cells. Then neutrophil counts per patient by UMI floor."""
import h5py, numpy as np, pandas as pd, anndata as ad, scipy.io, scipy.sparse as sp
from pathlib import Path
D = Path('/home/marko-b2/COVID_AI_Project/revision_mbr/ito_seurat')
RAW = Path('/home/marko-b2/COVID_AI_Project/revision_mbr/scrna_recluster')
BASE = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Scale_B_scRNA')
OUT = Path('revision/scale_b_scrna/results')
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
NEUT = ['FCGR3B','CSF3R','CXCR2','FPR1','MNDA','CXCR1','MME','SELL']
OTHER = {'T': ['CD3E','CD3D','CD3G','CD2','IL7R','TRAC','CD5','LCK'], 'NK': ['NKG7','GNLY','KLRD1','KLRF1','PRF1','GZMB','GZMA'],
         'B': ['CD79A','CD79B','MS4A1','CD19','BANK1','IGHM'], 'monocyte': ['CD14','LYZ','FCN1','VCAN','CSF1R','CD68','MS4A7'],
         'platelet': ['PPBP','PF4','GP9','ITGA2B','TUBB1'], 'erythroid': ['HBB','HBA1','HBA2','ALAS2','SLC4A1']}
PAIR = {'sample1': 'S2646', 'sample2': 'S2706', 'sample3': 'S2708', 'sample4': 'S2753', 'sample5': 'S2765', 'sample7': 'S3116'}
LIN = {'0': 'neutrophil', '1': 'T', '2': 'B', '3': 'NK', '4': 'monocyte', '5': 'platelet', '6': 'B'}
X = scipy.io.mmread(D / 'ito_counts.mtx').tocsr(); genes = pd.Index([l.strip() for l in open(D / 'ito_genes.txt')])
m = pd.read_csv(D / 'ito_meta_35759.csv', index_col=0, low_memory=False)
assert X.shape == (len(genes), len(m)) and genes.is_unique, (X.shape, len(genes), len(m))
assert np.allclose(np.asarray(X.sum(axis=0)).ravel(), m.total_umi.values), 'column order of counts and metadata differs'
def ndet(gl): return np.asarray((X[genes.get_indexer(gl)] > 0).sum(axis=0)).ravel()
m['n_neut'] = ndet(NEUT); oth = pd.DataFrame({k: ndet(v) for k, v in OTHER.items()}, index=m.index)
m['n_other'] = oth.max(axis=1).values; m['top_other'] = oth.idxmax(axis=1).values
m['cls'] = np.select([(m.n_neut >= 2) & (m.n_other < 2), (m.n_other >= 2) & (m.n_neut < 2), (m.n_neut >= 2) & (m.n_other >= 2)], ['neutrophil', 'other', 'mixed'], 'unassigned')
m['c2'] = np.where(m.seurat_clusters == 2, 'cluster2', 'rest')
print('cell-level class, all 35,759 cells:', dict(m.cls.value_counts()))

print('\n--- validation on cells shared with our clustering (lineage known independently) ---')
with h5py.File(BASE / 'merged_raw.h5ad', 'r') as f:
    o = ad.io.read_elem(f['obs'])
o['core'] = o.index.to_series().str.extract(r'([ACGT]{16})')[0].values
o['ours'] = pd.read_csv(RAW / 'labels_unmatched_seed0000.csv.gz', index_col=0).cl.astype(str).reindex(o.index).map(LIN).values
m['core'] = m.index.to_series().str.extract(r'([ACGT]{16})')[0].values; m['our_sample'] = m['sample'].map(PAIR)
j = m[m.our_sample.notna()].merge(o[['sample_id', 'core', 'ours']], left_on=['our_sample', 'core'], right_on=['sample_id', 'core'], how='inner', validate='one_to_one')
print(f'shared cells, keyed by library + barcode: {len(j)}')
v = pd.crosstab(j.ours, j.cls, margins=True); print(v.to_string())
neu, non = j[j.ours == 'neutrophil'], j[j.ours.isin(['T', 'B', 'NK', 'monocyte'])]
print(f'our neutrophils called neutrophil: {100 * (neu.cls == "neutrophil").mean():.1f}% | called other or mixed: {100 * neu.cls.isin(["other", "mixed"]).mean():.1f}%')
print(f'our T/B/NK/monocytes called other or mixed: {100 * non.cls.isin(["other", "mixed"]).mean():.1f}% | called neutrophil: {100 * (non.cls == "neutrophil").mean():.1f}%')

print('\n--- per patient ---')
print(pd.crosstab(m.sample_named, m.cls, margins=True).to_string())
print('\nper patient, cluster 2 vs rest:'); print(pd.crosstab([m.sample_named, m.c2], m.cls).to_string())
print('\ncluster 2: top other lineage among cells called other or mixed:'); print(pd.crosstab(m[(m.c2 == 'cluster2') & m.cls.isin(['other', 'mixed'])].sample_named, m[(m.c2 == 'cluster2') & m.cls.isin(['other', 'mixed'])].top_other).to_string())
n = m[m.cls == 'neutrophil']
T = pd.DataFrame({f'umi>={t}': n[n.total_umi >= t].groupby('sample_named').size() for t in [0, 100, 150, 200, 250, 300, 350]}).fillna(0).astype(int)
T.insert(0, 'median_umi', n.groupby('sample_named').total_umi.median())
print('\ncells called neutrophil, by UMI floor:'); print(T.to_string())
print('\nimmature cluster 8 (secondary granule genes), cells called neutrophil per patient:'); print(n[n.seurat_clusters == 8].groupby('sample_named').size().to_string())
m.drop(columns=['core']).to_csv(D / 'ito_meta_35759_classified.csv'); T.to_csv(OUT / 'ito_neutrophils_by_umi_floor.csv'); v.to_csv(OUT / 'ito_classifier_validation.csv')
