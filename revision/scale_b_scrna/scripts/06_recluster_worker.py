"""One run: optional depth matching, then the published clustering parameters unchanged,
then score, composition decomposition, leave-one-patient-out, and saved cluster labels.
usage: worker.py SEED MODE IN OUT     MODE = matched | unmatched"""
import sys, json
import numpy as np, pandas as pd, scanpy as sc
import warnings; warnings.filterwarnings('ignore')
try:
    import torch; torch.set_num_threads(1)
except Exception:
    pass
sc.settings.verbosity = 0
SEED, MODE, IN, OUT = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
PANEL5 = ['HIF1A', 'LDHA', 'STAT3', 'MMP9', 'PDK1']
TARGET, MIN_PER_PATIENT = 350, 50

a = sc.read_h5ad(IN)
if MODE == 'matched':
    a.obs['total'] = np.asarray(a.X.sum(axis=1)).ravel()
    a = a[a.obs.total >= TARGET].copy()
    sc.pp.downsample_counts(a, counts_per_cell=TARGET, random_state=SEED)
sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
sc.pp.highly_variable_genes(a, flavor='seurat', n_top_genes=2000, batch_key='sample_id')
b = a[:, a.var.highly_variable].copy()
sc.pp.scale(b, max_value=10)
sc.tl.pca(b, n_comps=50, random_state=42)
import harmonypy
ho = harmonypy.run_harmony(b.obsm['X_pca'], b.obs, ['sample_id'])
Z = np.asarray(ho.Z_corr)
if Z.shape[0] != b.n_obs: Z = Z.T
assert Z.shape == (b.n_obs, b.obsm['X_pca'].shape[1]), f'harmony shape {Z.shape}'
b.obsm['X_pca_harmony'] = Z
sc.pp.neighbors(b, n_neighbors=15, n_pcs=30, use_rep='X_pca_harmony',
                key_added='harmony', random_state=42)
sc.tl.leiden(b, resolution=0.5, random_state=42, neighbors_key='harmony',
             key_added='cl', flavor='leidenalg')
a.obs['cl'] = b.obs['cl'].astype(str).values
sc.tl.score_genes(a, gene_list=PANEL5, score_name='sc', random_state=42, n_bins=25, ctrl_size=50)

tag = f'{MODE}_seed{SEED:04d}'
a.obs[['sample_id', 'cl']].to_csv(f'{OUT}/labels_{tag}.csv.gz', index_label='cell')
o = a.obs[a.obs.condition == 'COVID'][['sample_id', 'weaning_group', 'cl', 'sc']].copy()
KEYS = ['equal', 'pooled', 'weaned', 'nonweaned']

def diffs(df):
    nw = df[df.weaning_group == 'NonWeaned']; w = df[df.weaning_group == 'Weaned']
    out = {'raw': float(nw.sc.mean() - w.sc.mean()), 'n_clusters': int(df.cl.nunique())}
    m = df.groupby(['cl', 'weaning_group'], observed=True).sc.mean().unstack()
    if not {'NonWeaned', 'Weaned'} <= set(m.columns):
        return {**out, **{f'std_{k}': float('nan') for k in KEYS}}
    d = (m['NonWeaned'] - m['Weaned']).dropna()
    wts = {'equal': pd.Series(1.0, index=d.index),
           'pooled': df.groupby('cl', observed=True).size().reindex(d.index).fillna(0),
           'weaned': w.groupby('cl', observed=True).size().reindex(d.index).fillna(0),
           'nonweaned': nw.groupby('cl', observed=True).size().reindex(d.index).fillna(0)}
    for k, v in wts.items():
        out[f'std_{k}'] = float((d * v).sum() / v.sum()) if v.sum() > 0 else float('nan')
    out['clusters_with_both'] = int(len(d)); out['clusters_nw_higher'] = int((d > 0).sum())
    return out

res = {'seed': SEED, 'mode': MODE, 'n_cells': int(a.n_obs), **diffs(o)}
ct = pd.crosstab(o.sample_id, o.cl)
solid = [c for c in ct.columns if (ct[c] >= MIN_PER_PATIENT).all()]
res['solid_clusters'] = solid; res['n_solid_clusters'] = len(solid)
if solid:
    pm = o[o.cl.isin(solid)].groupby(['cl', 'sample_id', 'weaning_group'], observed=True).sc.mean().reset_index()
    g = pm.groupby(['cl', 'weaning_group'], observed=True).sc.mean().unstack()
    res['solid_within_state_gap'] = {c: float(g.loc[c, 'NonWeaned'] - g.loc[c, 'Weaned']) for c in solid}
for p in sorted(o.sample_id.unique()):
    sub = o[o.sample_id != p]
    if sub.weaning_group.nunique() < 2: continue
    r = diffs(sub); res[f'lopo_{p}_raw'] = r['raw']; res[f'lopo_{p}_std_pooled'] = r['std_pooled']
ct.to_csv(f'{OUT}/composition_{tag}.csv')
json.dump(res, open(f'{OUT}/res_{tag}.json', 'w'))
print(json.dumps(res))
