"""Depth-matched PANEL5 score (350 UMI, 50 seeds) per patient: all cells vs neutrophils (B cluster 0)
   vs non-neutrophils, and per B cluster. All CPU cores via joblib."""
import os, numpy as np, pandas as pd, scanpy as sc
from joblib import Parallel, delayed
from pathlib import Path
RAW = Path('/home/marko-b2/COVID_AI_Project/revision_mbr/scrna_recluster')
BASE = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Scale_B_scRNA')
OUT = Path('revision/scale_b_scrna/results')
pd.set_option('display.width', 250)
PANEL5, TARGET, R = ['HIF1A', 'LDHA', 'STAT3', 'MMP9', 'PDK1'], 350, 50
LINEAGE = {'0': 'neutrophil', '1': 'T', '2': 'B', '3': 'NK', '4': 'monocyte', '5': 'platelet', '6': 'B'}
a0 = sc.read_h5ad(BASE / 'merged_raw.h5ad')
lab = pd.read_csv(RAW / 'labels_unmatched_seed0000.csv.gz', index_col=0).cl.astype(str)
assert set(lab.index) == set(a0.obs_names) and lab.index.is_unique
a0.obs['B'] = lab.reindex(a0.obs_names).values
a0.obs['lineage'] = a0.obs.B.map(LINEAGE).values
a0.obs['is_neut'] = np.where(a0.obs.B == '0', 'neutrophil', 'other')
a0 = a0[np.asarray(a0.X.sum(axis=1)).ravel() >= TARGET].copy()
print(f'cores used: {os.cpu_count()} | cells with >= {TARGET} UMI: {a0.n_obs}')
print('cells after the depth filter, by sample and subset:'); print(pd.crosstab(a0.obs.sample_id, a0.obs.is_neut).to_string())
def one(seed):
    a = a0.copy()
    sc.pp.downsample_counts(a, counts_per_cell=TARGET, random_state=seed)
    sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
    sc.tl.score_genes(a, PANEL5, score_name='s', random_state=seed)
    o = a.obs
    return (o.groupby('sample_id', observed=True).s.mean().rename(seed),
            o.groupby(['sample_id', 'is_neut'], observed=True).s.mean().rename(seed),
            o.groupby('lineage', observed=True).s.mean().rename(seed))
res = Parallel(n_jobs=-1)(delayed(one)(s) for s in range(R))
allc = pd.concat([r[0] for r in res], axis=1); sub = pd.concat([r[1] for r in res], axis=1); lin = pd.concat([r[2] for r in res], axis=1)
grp = a0.obs.groupby('sample_id', observed=True).weaning_group.first().astype(str)
def summ(df): return pd.DataFrame({'mean': df.mean(axis=1), 'min': df.min(axis=1), 'max': df.max(axis=1)}).round(4)
A = summ(allc); A.insert(0, 'group', grp.reindex(A.index).values)
print('\nall cells, per patient (control: must reproduce depth_matched_per_patient.csv):'); print(A.to_string())
S = summ(sub).reset_index(); S.insert(1, 'group', S.sample_id.map(grp).values)
S['cells'] = [int(((a0.obs.sample_id == r.sample_id) & (a0.obs.is_neut == r.is_neut)).sum()) for r in S.itertuples()]
print('\nper patient and subset:'); print(S.to_string(index=False))
print('\nper lineage, pooled cells:'); print(summ(lin).sort_values('mean', ascending=False).to_string())
def gap(df):
    d = df.loc[grp.index[grp == 'NonWeaned'].intersection(df.index)].mean() - df.loc[grp.index[grp == 'Weaned'].intersection(df.index)].mean()
    return f'{d.mean():+.4f} [{d.min():+.4f}, {d.max():+.4f}]'
print(f'\nNonWeaned - Weaned, mean of patient means over {R} seeds [range]:')
print('  all cells      :', gap(allc))
print('  neutrophils    :', gap(sub.xs('neutrophil', level='is_neut')))
print('  non-neutrophils:', gap(sub.xs('other', level='is_neut')))
A.to_csv(OUT / 'score_all_cells_per_patient.csv'); S.to_csv(OUT / 'score_by_subset_per_patient.csv', index=False); summ(lin).to_csv(OUT / 'score_by_lineage.csv')
