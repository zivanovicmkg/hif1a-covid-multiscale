"""Comparisons A (published clustering), B (re-clustered, unmatched depth), C (re-clustered,
depth-matched, 200 seeds): ARI on shared cells, cluster counts, weighting sensitivity, LOPO."""
import json, glob, h5py
import numpy as np, pandas as pd, anndata as ad
from pathlib import Path
from sklearn.metrics import adjusted_rand_score as ari
RAW = Path('/home/marko-b2/COVID_AI_Project/revision_mbr/scrna_recluster')
BASE = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Scale_B_scRNA')
OUT = Path('revision/scale_b_scrna/results')
pd.set_option('display.width', 220)

with h5py.File(BASE / 'merged_harmony_scored.h5ad', 'r') as f:
    A = ad.io.read_elem(f['obs'])['leiden_harmony'].astype(str)
B = pd.read_csv(RAW / 'labels_unmatched_seed0000.csv.gz', index_col=0).cl.astype(str)
assert A.index.equals(B.index), 'A and B cell order differs'
print(f'A published: {A.nunique()} clusters on {len(A)} cells | B re-clustered, unmatched: {B.nunique()} clusters')
print(f'ARI A vs B (environment and implementation only): {ari(A, B):.4f}')
print(pd.crosstab(A, B, rownames=['A published'], colnames=['B re-clustered']).to_string())

files = sorted(glob.glob(str(RAW / 'labels_matched_seed*.csv.gz')))
C = [pd.read_csv(f, index_col=0).cl.astype(str) for f in files]
common = C[0].index
assert all(c.index.equals(common) for c in C), 'matched seeds differ in cell set'
bc = np.array([ari(B.loc[common], c) for c in C])
ac = np.array([ari(A.loc[common], c) for c in C])
rng = np.random.default_rng(1)
pairs = [tuple(rng.choice(len(C), 2, replace=False)) for _ in range(500)]
cc = np.array([ari(C[i], C[j]) for i, j in pairs])
q = lambda x: f'median {np.median(x):.3f}  [2.5%, 97.5%] = [{np.percentile(x,2.5):.3f}, {np.percentile(x,97.5):.3f}]  min {x.min():.3f}'
print(f'\ncells shared by B and C: {len(common)}; matched seeds: {len(C)}')
print(f'ARI B vs C (effect of depth matching)        : {q(bc)}')
print(f'ARI A vs C (published vs depth-matched)      : {q(ac)}')
print(f'ARI C vs C (seed to seed, 500 random pairs)  : {q(cc)}')

R = pd.DataFrame([json.load(open(f)) for f in sorted(glob.glob(str(RAW / 'res_matched_seed*.json')))])
U = json.load(open(RAW / 'res_unmatched_seed0000.json'))
print(f'\nclusters per matched seed: {dict(R.n_clusters.value_counts().sort_index())} | unmatched: {U["n_clusters"]}')
print(f'seeds with at least one cluster holding >=50 cells from every patient: {(R.n_solid_clusters > 0).sum()} of {len(R)}'
      f' | unmatched: {U["n_solid_clusters"]} such clusters {U["solid_clusters"]}')
print('\nNonWeaned minus Weaned score, over 200 seeds:')
rows = []
for k, name in [('raw','cell-weighted, raw'), ('std_equal','equal cluster weights'), ('std_pooled','pooled abundance'),
                ('std_weaned','Weaned abundance'), ('std_nonweaned','NonWeaned abundance')]:
    x = R[k].to_numpy()
    rows.append(dict(weighting=name, median=np.median(x), lo=np.percentile(x,2.5), hi=np.percentile(x,97.5),
                     share_positive=(x > 0).mean()*100, unmatched=U[k]))
T = pd.DataFrame(rows); print(T.round(4).to_string(index=False))
print('\nleave one patient out, pooled-abundance weighting:')
L = []
for c in [c for c in R.columns if c.startswith('lopo_') and c.endswith('_std_pooled')]:
    x = R[c].dropna().to_numpy()
    L.append(dict(left_out=c.split('_')[1], median=np.median(x), lo=np.percentile(x,2.5),
                  hi=np.percentile(x,97.5), share_positive=(x > 0).mean()*100))
Lt = pd.DataFrame(L); print(Lt.round(4).to_string(index=False))
R.to_csv(OUT / 'recluster_matched_per_seed.csv', index=False)
T.to_csv(OUT / 'recluster_weighting_summary.csv', index=False); Lt.to_csv(OUT / 'recluster_lopo_summary.csv', index=False)
pd.DataFrame({'seed': [int(Path(f).name.split('seed')[1][:4]) for f in files], 'ARI_B_vs_C': bc, 'ARI_A_vs_C': ac}).to_csv(OUT / 'recluster_ari_per_seed.csv', index=False)
json.dump({'ARI_A_vs_B': float(ari(A, B)), 'unmatched': U}, open(OUT / 'recluster_unmatched.json', 'w'), indent=1)
