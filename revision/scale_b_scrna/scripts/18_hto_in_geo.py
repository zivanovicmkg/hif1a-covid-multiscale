"""Are hashtag (HTO) counts inside the GEO raw h5 of the healthy library, and do they reproduce
   the authors' donor assignment? Which feature types does each raw file hold?"""
import glob, gzip, h5py, numpy as np, pandas as pd, scipy.sparse as sp
from pathlib import Path
RAWDIR = Path('/home/marko-b2/COVID_Transcriptomics_AI/01_Raw_Data/GEO_scRNA/GSE234904/unpacked')
ITO = Path('/home/marko-b2/COVID_AI_Project/revision_mbr/ito_seurat/ito_meta_35759.csv')
OUT = Path('revision/scale_b_scrna/results')
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200); pd.set_option('display.max_columns', 50)
print('--- feature_reference.csv ---'); print(gzip.open(RAWDIR / 'GSM7476347_feature_reference.csv.gz', 'rt').read())
print('--- Hashtag-condition.xlsx ---')
try:
    for name, df in pd.read_excel(RAWDIR / 'GSM7476347_Hashtag-condition.xlsx', sheet_name=None, header=None).items():
        print(f'sheet {name}:'); print(df.to_string(index=False, header=False))
except Exception as e: print('could not read xlsx:', repr(e))
def dec(a): return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a])
print('\n--- feature types per raw file ---')
for fp in sorted(glob.glob(str(RAWDIR / '*.h5'))):
    with h5py.File(fp, 'r') as f:
        g = f['matrix']; ft = dec(g['features/feature_type'][:])
        print(f'{Path(fp).name[:28]:30s} shape {tuple(g["shape"][:])} | feature types {dict(pd.Series(ft).value_counts())} | h5 groups {list(g["features"].keys())}')
fp = RAWDIR / 'GSM7476346_2646-3-1-1-1_raw_feature.h5'
with h5py.File(fp, 'r') as f:
    g = f['matrix']; ft = dec(g['features/feature_type'][:]); nm = dec(g['features/name'][:]); bc = dec(g['barcodes'][:])
    M = sp.csc_matrix((g['data'][:], g['indices'][:], g['indptr'][:]), shape=tuple(g['shape'][:])).tocsr()
hto = np.where(ft != 'Gene Expression')[0]
print(f'\n--- healthy library: {len(hto)} non-gene features ---')
if len(hto) == 0:
    print('no HTO features in this file'); raise SystemExit
H = pd.DataFrame(M[hto].T.toarray(), index=pd.Index(bc).str.extract(r'([ACGT]{16})')[0].values, columns=nm[hto])
gex = np.asarray(M[np.where(ft == 'Gene Expression')[0]].sum(axis=0)).ravel()
print('total HTO UMI per feature, all barcodes:'); print(H.sum().to_string())
m = pd.read_csv(ITO, index_col=0, low_memory=False)
for lib in ['sample1', 'sample6']:
    a = m[m['sample'] == lib].copy(); a['core'] = a.index.to_series().str.extract(r'([ACGT]{16})')[0].values
    hit = a[a.core.isin(H.index)]
    print(f'\nauthors {lib}: {len(a)} cells, {len(hit)} barcodes found in this GEO file')
    if lib != 'sample1': continue
    h = H.loc[hit.core.values]; top = h.idxmax(axis=1).values; tot = h.sum(axis=1).values
    srt = np.sort(h.values, axis=1); margin = srt[:, -1] / np.maximum(srt[:, -2], 1)
    print(f'HTO UMI per authors\' cell: median {np.median(tot):.0f}, cells with zero HTO {int((tot == 0).sum())}, median top/second ratio {np.median(margin):.1f}')
    ct = pd.crosstab(pd.Series(hit.tophashtag.values, name='authors_tophashtag'), pd.Series(top, name='GEO_top_HTO')); print(ct.to_string())
    agree = sum(ct.loc[r].max() for r in ct.index) / ct.values.sum()
    print(f'cells whose GEO top hashtag is the modal one for their authors\' label: {100 * agree:.1f}%')
    print('authors donor label vs hashtag:'); print(pd.crosstab(hit.sample_named, hit.tophashtag).to_string())
called = H[gex >= 100]
print(f'\nbarcodes with >= 100 gene UMI: {len(called)} | by top hashtag:'); print(called.idxmax(axis=1).value_counts().to_string())
