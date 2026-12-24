"""Is the weaning difference within comparable neutrophil states, or from state abundance?"""
import h5py, numpy as np, pandas as pd, scanpy as sc, anndata as ad
from pathlib import Path
import warnings; warnings.filterwarnings('ignore')
BASE = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Scale_B_scRNA')
OUT = Path('revision/scale_b_scrna/results')
PANEL5 = ['HIF1A', 'LDHA', 'STAT3', 'MMP9', 'PDK1']
TARGET, R = 350, 20

with h5py.File(BASE / 'merged_harmony_scored.h5ad', 'r') as f:
    obs = ad.io.read_elem(f['obs'])
print('obs from scored file:', obs.shape, '| columns:', [c for c in obs.columns][:12])
lab = obs['leiden_harmony'].astype(str)
print('clusters:', sorted(lab.unique()))

a0 = sc.read_h5ad(BASE / 'merged_raw.h5ad')
assert a0.obs_names.equals(obs.index), 'cell order differs between the two files'
a0.obs['cluster'] = lab.values
a0.obs['total'] = np.asarray(a0.X.sum(axis=1)).ravel()
cov = a0.obs[a0.obs.condition == 'COVID']
print('\ncluster composition per patient (% of that patient\'s COVID cells):')
comp = pd.crosstab(cov.sample_id, cov.cluster, normalize='index').mul(100).round(1)
comp['group'] = cov.groupby('sample_id', observed=True).weaning_group.first()
print(comp.to_string())

recs = []
for seed in range(R):
    a = a0[a0.obs.total >= TARGET].copy()
    sc.pp.downsample_counts(a, counts_per_cell=TARGET, random_state=seed)
    sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
    sc.tl.score_genes(a, gene_list=PANEL5, score_name='sc',
                      random_state=42, n_bins=25, ctrl_size=50)
    o = a.obs[a.obs.condition == 'COVID'].copy()
    for (cl, g), d in o.groupby(['cluster', 'weaning_group'], observed=True):
        recs.append(dict(seed=seed, cluster=cl, group=g, mean=d.sc.mean(), n=len(d)))
r = pd.DataFrame(recs); r.to_csv(OUT / 'cluster_group_scores.csv', index=False)

piv = r.pivot_table(index='cluster', columns='group', values='mean', aggfunc='mean')
cnt = r[r.seed == 0].pivot_table(index='cluster', columns='group', values='n', aggfunc='sum')
piv['diff_NW_minus_W'] = piv['NonWeaned'] - piv['Weaned']
piv['n_NonWeaned'] = cnt['NonWeaned']; piv['n_Weaned'] = cnt['Weaned']
print('\nwithin-cluster score by weaning group, averaged over seeds:')
print(piv.round(4).to_string())
ok = piv.dropna(subset=['diff_NW_minus_W'])
print(f'\nclusters with both groups present: {len(ok)} of {len(piv)}')
print(f'clusters where NonWeaned is higher: {int((ok.diff_NW_minus_W > 0).sum())} of {len(ok)}')

# decomposition: raw difference vs composition-standardised difference
tot = r[r.seed == 0].groupby('cluster').n.sum()
wts = tot / tot.sum()
std_diff = float((ok.diff_NW_minus_W * wts.reindex(ok.index)).sum() / wts.reindex(ok.index).sum())
raw_nw = float((r[r.group == 'NonWeaned'].groupby('seed').apply(
    lambda d: (d['mean'] * d.n).sum() / d.n.sum())).mean())
raw_w = float((r[r.group == 'Weaned'].groupby('seed').apply(
    lambda d: (d['mean'] * d.n).sum() / d.n.sum())).mean())
print(f'\nraw group difference (cells as observed)      : {raw_nw - raw_w:+.4f}')
print(f'difference with cluster composition equalised : {std_diff:+.4f}')
print(f'share of the raw difference that remains      : {std_diff/(raw_nw-raw_w)*100:.1f} %')
