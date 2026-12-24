"""Top-N barcodes by UMI vs the authors' cells; and does the marker classifier tell cells from ambient RNA?"""
import glob, numpy as np, pandas as pd, scanpy as sc
from joblib import Parallel, delayed
from pathlib import Path
RAW = '/home/marko-b2/COVID_Transcriptomics_AI/01_Raw_Data/GEO_scRNA/GSE234904/unpacked'
ITO = '/home/marko-b2/COVID_AI_Project/revision_mbr/ito_seurat/ito_meta_35759_classified.csv'
OUT = Path('revision/scale_b_scrna/results'); pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
PAIR = {'S2646': 'sample1', 'S2706': 'sample2', 'S2708': 'sample3', 'S2753': 'sample4', 'S2765': 'sample5', 'S3116': 'sample7'}
L = {'neut': ['FCGR3B','CSF3R','CXCR2','FPR1','MNDA','CXCR1','MME','SELL'], 'T': ['CD3E','CD3D','CD3G','CD2','IL7R','TRAC','CD5','LCK'],
     'NK': ['NKG7','GNLY','KLRD1','KLRF1','PRF1','GZMB','GZMA'], 'B': ['CD79A','CD79B','MS4A1','CD19','BANK1','IGHM'],
     'mono': ['CD14','LYZ','FCN1','VCAN','CSF1R','CD68','MS4A7'], 'plt': ['PPBP','PF4','GP9','ITGA2B','TUBB1'], 'ery': ['HBB','HBA1','HBA2','ALAS2','SLC4A1']}
PANEL = {'HIF1A','LDHA','STAT3','MMP9','PDK1','VEGFA','SLC2A1','IL6','TNF','CXCL8'}
G = [g for v in L.values() for g in v]; assert len(G) == len(set(G)) and not PANEL & set(G), 'panel gene inside the classifier'
SL = {}; k0 = 0
for k, v in L.items(): SL[k] = slice(k0, k0 + len(v)); k0 += len(v)
def classify(D):
    n = {k: (D[:, s] > 0).sum(axis=1) for k, s in SL.items()}; o = np.max([n[k] for k in n if k != 'neut'], axis=0)
    return (n['neut'] >= 2) & (o < 2), (o >= 2) & (n['neut'] < 2)
m = pd.read_csv(ITO, index_col=0, low_memory=False); m['core'] = m.index.to_series().str.extract(r'([ACGT]{16})')[0].values
EDGE = [50, 100, 150, 200, 300, 500, np.inf]
def one(fp):
    lib = 'S' + Path(fp).name.split('_')[1][:4]; a = sc.read_10x_h5(fp); a.var_names_make_unique(); X = a.X.tocsr()
    gi = a.var_names.get_indexer(G); assert (gi >= 0).all(), 'classifier gene missing from the raw file'
    tot = np.asarray(X.sum(axis=1)).ravel().astype(int); core = pd.Index(a.obs_names.str[:16]); order = np.argsort(-tot, kind='stable')
    neut, oth = classify(X[:, gi].toarray())
    au = m[m['sample'] == PAIR[lib]]; ia = core.get_indexer(au.core); assert (ia >= 0).all()
    inn = core.get_indexer(au.core[au.cls == 'neutrophil']); r1 = []
    for N in [5000, 7500, 10000, 15000]:
        s = np.zeros(len(tot), bool); s[order[:N]] = True
        r1.append(dict(lib=lib, N=N, umi_at_N=tot[order[N-1]], authors_pct=round(100*s[ia].mean(), 1), authors_neut_pct=round(100*s[inn].mean(), 1),
            neut=int((s & neut).sum()), other=int((s & oth).sum()), neut_150umi=int((s & neut & (tot >= 150)).sum()), neut_200umi=int((s & neut & (tot >= 200)).sum())))
    amb = (tot > 0) & (tot <= 20); prof = np.asarray(X[amb].sum(axis=0)).ravel().astype(float); pg = prof[gi] / prof.sum(); pv = np.append(pg, 1 - pg.sum())
    top = order[:10000]; st = np.repeat(tot[top], 20); sn, so = classify(np.random.default_rng(1).multinomial(st, pv)[:, :-1]); r2 = []
    for lo, hi in zip(EDGE[:-1], EDGE[1:]):
        o = (tot[top] >= lo) & (tot[top] < hi); q = (st >= lo) & (st < hi)
        if o.sum(): r2.append(dict(lib=lib, umi=f'{lo}-{hi}', n=int(o.sum()), neut_obs=round(100*neut[top][o].mean(), 1), neut_ambient=round(100*sn[q].mean(), 1),
            other_obs=round(100*oth[top][o].mean(), 1), other_ambient=round(100*so[q].mean(), 1)))
    return r1, r2, dict(lib=lib, authors_min_umi=int(tot[ia].min()), umi_at_10000=int(tot[order[9999]]), barcodes_ge350=int((tot >= 350).sum()), ambient_umi=int(prof.sum()))
res = Parallel(n_jobs=6)(delayed(one)(f) for f in sorted(glob.glob(RAW + '/*.h5')))
A = pd.DataFrame([x for r in res for x in r[0]]); B = pd.DataFrame([x for r in res for x in r[1]]); C = pd.DataFrame([r[2] for r in res])
print('top-N barcodes by UMI:'); print(A.to_string(index=False)); print('\nclassifier pass rate, observed vs simulated ambient at the same UMI (top 10,000):'); print(B.to_string(index=False))
print('\ndepth floor of the authors\' cells:'); print(C.to_string(index=False))
A.to_csv(OUT / 'topn_recovery.csv', index=False); B.to_csv(OUT / 'classifier_vs_ambient.csv', index=False); C.to_csv(OUT / 'authors_depth_floor.csv', index=False)
