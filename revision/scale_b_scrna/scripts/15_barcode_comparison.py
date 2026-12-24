"""Authors' final cells (Ito et al. Seurat object) vs our called cells, by (library, 16-mer) key.
   Where did our pipeline lose cells, and which of ours did the authors drop?"""
import h5py, numpy as np, pandas as pd, anndata as ad
from pathlib import Path
ITO = Path('/home/marko-b2/COVID_AI_Project/revision_mbr/ito_seurat/ito_meta.csv')
RAW = Path('/home/marko-b2/COVID_AI_Project/revision_mbr/scrna_recluster')
BASE = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Scale_B_scRNA')
OUT = Path('revision/scale_b_scrna/results')
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
LIN = {'0': 'neutrophil', '1': 'T', '2': 'B', '3': 'NK', '4': 'monocyte', '5': 'platelet', '6': 'B'}
m = pd.read_csv(ITO, index_col=0, low_memory=False)
m = m[m['sample'].notna()].copy(); assert len(m) == 35759, len(m)
m['core'] = m.index.to_series().str.extract(r'([ACGT]{16})')[0].values
assert m.core.notna().all() and not m.duplicated(['sample', 'core']).any(), 'authors: library + barcode key not unique'
print('authors, library vs source file:'); print(pd.crosstab(m['sample'], m['orig.ident'].str.extract(r'(\d{4}-\d|SeuratProject)')[0]).to_string())
with h5py.File(BASE / 'merged_raw.h5ad', 'r') as f:
    o = ad.io.read_elem(f['obs'])
o['core'] = o.index.to_series().str.extract(r'([ACGT]{16})')[0].values
lab = pd.read_csv(RAW / 'labels_unmatched_seed0000.csv.gz', index_col=0).cl.astype(str)
o['lineage'] = lab.reindex(o.index).map(LIN).values; assert o.lineage.notna().all()
assert not o.duplicated(['sample_id', 'core']).any()
print('\nour called cells, QC floor per sample:'); print(o.groupby('sample_id', observed=True).agg(cells=('core', 'size'), min_umi=('total_counts', 'min'), min_genes=('n_genes_by_counts', 'min'), max_pct_mt=('pct_counts_mt', 'max')).round(2).to_string())
ov = pd.DataFrame({lib: {s: int(g.core.isin(set(a.core)).sum()) for s, g in o.groupby('sample_id', observed=True)} for lib, a in m.groupby('sample')})
print('\nour called cells (rows) found among authors\' cells of each library (columns):'); print(ov.to_string())
pair = pd.Series({'sample1': 'S2646', 'sample2': 'S2706', 'sample3': 'S2708', 'sample4': 'S2753', 'sample5': 'S2765', 'sample7': 'S3116'})  # sample6 has no GEO counterpart
assert (ov.idxmax(axis=0)[pair.index] == pair).all(); print('library -> our sample:', dict(pair))
rows, keep = [], []
for lib, a in m.groupby('sample'):
    if lib not in pair.index: continue
    s = pair[lib]; g = o[o.sample_id == s]
    A, G = set(a.core), set(g.core); both = A & G
    floor = int(g.n_genes_by_counts.min()); only = a[~a.core.isin(G)]; sh = a[a.core.isin(G)]
    ours_only = g[~g.core.isin(A)]; shared_g = g[g.core.isin(A)]
    rows.append(dict(library=lib, our_sample=s, authors=len(A), ours=len(G), shared=len(both), authors_only=len(only), ours_only=len(ours_only),
        our_gene_floor=floor, authors_only_below_floor_pct=round(100 * (only.nFeature_RNA < floor).mean(), 1) if len(only) else np.nan,
        med_genes_shared=sh.nFeature_RNA.median(), med_genes_authors_only=only.nFeature_RNA.median(),
        shared_neut_pct=round(100 * (shared_g.lineage == 'neutrophil').mean(), 1) if len(shared_g) else np.nan,
        ours_only_nonneut_pct=round(100 * (ours_only.lineage != 'neutrophil').mean(), 1) if len(ours_only) else np.nan,
        ours_only_neut=int((ours_only.lineage == 'neutrophil').sum())))
    x = g.assign(in_authors=g.core.isin(A)); keep.append(x)
    j = a.merge(g[['core', 'lineage']], on='core', how='left', validate='one_to_one'); j['library'] = lib; keep.append(None); 
    if lib == m['sample'].unique()[0]: J = j
    else: J = pd.concat([J, j])
T = pd.DataFrame(rows)
print('\nper library:'); print(T.to_string(index=False))
K = pd.concat([k for k in keep if k is not None]); assert len(K) == len(o)
print('\nour called cells by lineage and whether the authors kept them:'); print(pd.crosstab(K.lineage, K.in_authors, margins=True).to_string())
print('\nauthors\' cells: their maturity label vs our lineage (NaN = not among our called cells):'); print(pd.crosstab(J.condition4, J.lineage.fillna('not_called_by_us'), margins=True).to_string())
print('\nauthors\' cells: their customclassif vs our lineage:'); print(pd.crosstab(J.customclassif.fillna('NA'), J.lineage.fillna('not_called_by_us'), margins=True).to_string())
print('\nauthors\' maturity label per patient:'); print(pd.crosstab(m.sample_named, m.condition4, margins=True).to_string())
T.to_csv(OUT / 'barcode_comparison_per_library.csv', index=False)
