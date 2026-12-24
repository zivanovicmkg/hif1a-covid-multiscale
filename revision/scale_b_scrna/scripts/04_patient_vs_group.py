"""Does the weaning label carry anything beyond patient identity, at 2 vs 3 patients?"""
import h5py, numpy as np, pandas as pd, scanpy as sc, anndata as ad
from pathlib import Path
import warnings; warnings.filterwarnings('ignore')
BASE = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Scale_B_scRNA')
OUT = Path('revision/scale_b_scrna/results')
PANEL5 = ['HIF1A','LDHA','STAT3','MMP9','PDK1']; TARGET, R = 350, 20

with h5py.File(BASE / 'merged_harmony_scored.h5ad', 'r') as f:
    lab = ad.io.read_elem(f['obs'])['leiden_harmony'].astype(str)
a0 = sc.read_h5ad(BASE / 'merged_raw.h5ad')
a0.obs['cluster'] = lab.values
a0.obs['total'] = np.asarray(a0.X.sum(axis=1)).ravel()

recs = []
for seed in range(R):
    a = a0[a0.obs.total >= TARGET].copy()
    sc.pp.downsample_counts(a, counts_per_cell=TARGET, random_state=seed)
    sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
    sc.tl.score_genes(a, gene_list=PANEL5, score_name='sc', random_state=42,
                      n_bins=25, ctrl_size=50)
    o = a.obs[a.obs.condition == 'COVID']
    for (p, cl), d in o.groupby(['sample_id', 'cluster'], observed=True):
        recs.append(dict(seed=seed, patient=p, group=d.weaning_group.iloc[0],
                         cluster=cl, mean=d.sc.mean(), n=len(d)))
r = pd.DataFrame(recs); r.to_csv(OUT / 'patient_cluster_scores.csv', index=False)
pd.set_option('display.width', 220)

m = r.groupby(['group', 'patient', 'cluster'])['mean'].mean().unstack()
n = r[r.seed == 0].pivot_table(index='patient', columns='cluster', values='n')
print('mean score per patient x cluster (averaged over seeds):'); print(m.round(3).to_string())
print('\ncells per patient x cluster (seed 0):'); print(n.fillna(0).astype(int).to_string())

print('\nclusters with at least 50 cells in every patient of both groups:')
solid = [c for c in m.columns if (n[c].fillna(0) >= 50).all()]
print(' ', solid if solid else 'none')
for c in solid:
    nw = m.loc['NonWeaned', c].dropna(); w = m.loc['Weaned', c].dropna()
    print(f'  cluster {c}: NonWeaned {list(nw.round(3))}  Weaned {list(w.round(3))}')

print('\nvariance decomposition of patient mean scores (COVID only):')
pm = r.groupby(['seed', 'group', 'patient'])['mean'].mean().reset_index()
within = pm.groupby(['seed', 'group'])['mean'].std().groupby('group').mean()
between = pm.groupby('seed').apply(lambda d: d.groupby('group')['mean'].mean().diff().abs().iloc[-1]).mean()
print(f'  mean within-group SD of patient means : {dict(within.round(4))}')
print(f'  mean between-group gap of means       : {between:.4f}')
print(f'  gap divided by the larger within-group SD: {between/within.max():.2f}')
