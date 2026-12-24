"""1) Cell-id integrity of A (published), B (unmatched) and every C (matched seed).
   2) Join ARI to per-seed results by seed key; compare with positional join, both ARI columns.
   3) Best Jaccard overlap of any re-clustered cluster with published cluster 2, on shared cells.
   Reads its inputs, never overwrites them; safe to re-run."""
import h5py, numpy as np, pandas as pd, anndata as ad
from pathlib import Path
RAW = Path('/home/marko-b2/COVID_AI_Project/revision_mbr/scrna_recluster')
BASE = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Scale_B_scRNA')
OUT = Path('revision/scale_b_scrna/results')
pd.set_option('display.width', 220)
ADDED = ['ARI_B_vs_C', 'ARI_A_vs_C', 'jaccard_pub2', 'best_cluster_size', 'pub2_cells_shared', 'cells_in_run']

def obs_index(path):
    with h5py.File(path, 'r') as f:
        return ad.io.read_elem(f['obs'])
orig = pd.Index(obs_index(BASE / 'merged_raw.h5ad').index.astype(str))
A = obs_index(BASE / 'merged_harmony_scored.h5ad')['leiden_harmony'].astype(str)
A.index = A.index.astype(str)
def load(tag):
    c = pd.read_csv(RAW / f'labels_{tag}.csv.gz', index_col=0).cl.astype(str)
    c.index = c.index.astype(str); return c
B = load('unmatched_seed0000')

print('--- 1) cell identifiers ---')
print(f'original input: {len(orig)} cells, unique {orig.is_unique}')
print(f'A published   : {len(A)} cells, unique {A.index.is_unique}, in original {int(A.index.isin(orig).sum())}')
print(f'B unmatched   : {len(B)} cells, unique {B.index.is_unique}, in original {int(B.index.isin(orig).sum())}, shared with A {int(B.index.isin(A.index).sum())}')
assert orig.is_unique and A.index.is_unique and B.index.is_unique, 'duplicate cell ids'
assert B.index.isin(orig).all(), 'B has cells outside the original input'

def best_jaccard(labels):
    sh = labels.index.intersection(A.index)
    c, t = labels.loc[sh], (A.loc[sh] == '2')
    size, inter = c.value_counts(), c[t.values].value_counts().reindex(c.unique(), fill_value=0)
    j = inter / (size.reindex(inter.index) + int(t.sum()) - inter)
    k = j.idxmax()
    return float(j[k]), int(size[k]), int(t.sum()), len(sh)

rows, bad_unique, bad_member = [], 0, 0
for s in range(200):
    c = load(f'matched_seed{s:04d}')
    bad_unique += int(not c.index.is_unique); bad_member += int(not c.index.isin(orig).all())
    j, n, t, sh = best_jaccard(c)
    rows.append(dict(seed=s, jaccard_pub2=j, best_cluster_size=n, pub2_cells_shared=t, cells_in_run=len(c), cells_shared_with_A=sh))
J = pd.DataFrame(rows)
print(f'C matched     : 200 runs | runs with duplicate ids {bad_unique} | runs with cells outside original {bad_member}'
      f' | cells per run {J.cells_in_run.min()}-{J.cells_in_run.max()} | shared with A {J.cells_shared_with_A.min()}-{J.cells_shared_with_A.max()}')
assert bad_unique == 0 and bad_member == 0, 'cell-id integrity failed in matched runs'

print('\n--- 2) keyed vs positional join ---')
R = pd.read_csv(OUT / 'recluster_matched_per_seed.csv')
drop = [c for c in R.columns if c in ADDED or c.endswith(('_x', '_y'))]
if drop: print('input carried columns from an earlier run of this script, dropped:', drop)
R = R.drop(columns=drop)
a = pd.read_csv(OUT / 'recluster_ari_per_seed.csv')
assert 'seed' in a.columns, 'ARI file has no seed column: script 07 not patched'
assert R.seed.is_unique and a.seed.is_unique and set(R.seed) == set(a.seed) == set(range(200)), 'seed sets differ'
M = R.merge(a, on='seed', validate='one_to_one'); assert len(M) == 200
print(f'seeds joined by key: {len(M)} | input row order equals seed order: R {bool((R.seed.values == np.arange(200)).all())}, ARI {bool((a.seed.values == np.arange(200)).all())}')
for col in ['ARI_B_vs_C', 'ARI_A_vs_C']:
    pos = R[['seed']].assign(p=a[col].values).merge(a[['seed', col]], on='seed', validate='one_to_one')
    print(f'  {col}: positional join differs from keyed join in {int((pos.p != pos[col]).sum())} of 200 rows')

print('\n--- 3) published cluster 2 ---')
jb, sb, tb, shb = best_jaccard(B)
print(f'published cluster 2: {int((A == "2").sum())} cells')
print(f'B, unmatched: best Jaccard = {jb:.3f} (cluster of {sb} cells; computed on {shb} shared cells, {tb} of them in published cluster 2)')
M = M.merge(J, on='seed', validate='one_to_one'); assert len(M) == 200
g = M.groupby('n_clusters').agg(seeds=('seed', 'size'), ARI_B_vs_C=('ARI_B_vs_C', 'median'),
        ARI_A_vs_C=('ARI_A_vs_C', 'median'), jaccard_pub2=('jaccard_pub2', 'median'),
        recovered=('jaccard_pub2', lambda x: int((x >= 0.5).sum())),
        std_pooled=('std_pooled', 'median'), std_weaned=('std_weaned', 'median'))
print('\nby cluster count, joined by seed:'); print(g.round(3).to_string())
low = M[M.ARI_B_vs_C < 0.80]
print(f'\nJaccard over 200 seeds: min {M.jaccard_pub2.min():.3f}, median {M.jaccard_pub2.median():.3f}, max {M.jaccard_pub2.max():.3f}')
print(f'seeds with ARI_B_vs_C below 0.80: {len(low)} | cluster counts {dict(low.n_clusters.value_counts().sort_index())}')
print(f'seeds recovering published cluster 2 (Jaccard >= 0.5): {int((M.jaccard_pub2 >= 0.5).sum())} of 200'
      f' | of the low-ARI seeds: {int((low.jaccard_pub2 >= 0.5).sum())} of {len(low)}')
M.to_csv(OUT / 'recluster_matched_per_seed_verified.csv', index=False)
g.to_csv(OUT / 'recluster_by_cluster_count_verified.csv')
print('\nwritten: recluster_matched_per_seed_verified.csv, recluster_by_cluster_count_verified.csv (inputs untouched)')
