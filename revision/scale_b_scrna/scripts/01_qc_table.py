"""Per-sample QC table at every filtering stage, and the depth-vs-outcome relationship."""
import numpy as np, pandas as pd, scanpy as sc
from pathlib import Path
import warnings; warnings.filterwarnings('ignore')
DATA = Path('/home/marko-b2/COVID_Transcriptomics_AI/01_Raw_Data/GEO_scRNA/GSE234904/unpacked')
OUT = Path('revision/scale_b_scrna/results'); OUT.mkdir(parents=True, exist_ok=True)
SAMPLES = {
 'GSM7476346_2646-3-1-1-1_raw_feature.h5': ('S2646', 'Healthy',   'NA'),
 'GSM7476348_2706-1-1-1-1_raw_feature.h5': ('S2706', 'COVID', 'Weaned'),
 'GSM7476349_2708-1-1-1_raw_feature.h5':   ('S2708', 'COVID', 'Weaned'),
 'GSM7476350_2753-1-1-1-1_raw_feature.h5': ('S2753', 'COVID', 'NonWeaned'),
 'GSM7476351_2765-1-1-1_raw_feature.h5':   ('S2765', 'COVID', 'NonWeaned'),
 'GSM7476352_3116-1-2-2_raw_feature.h5':   ('S3116', 'COVID', 'NonWeaned'),
}
rows = []
for f, (sid, cond, grp) in SAMPLES.items():
    a = sc.read_10x_h5(str(DATA / f), gex_only=False); a.var_names_make_unique()
    nht = int((a.var['feature_types'] != 'Gene Expression').sum())
    a = a[:, a.var['feature_types'] == 'Gene Expression'].copy()
    tot_all = np.asarray(a.X.sum(axis=1)).ravel()
    ng_all = np.asarray((a.X > 0).sum(axis=1)).ravel()
    r = dict(sample=sid, condition=cond, group=grp, hashtag_features=nht,
             barcodes_raw=a.n_obs, umi_median_all_barcodes=float(np.median(tot_all)))
    keep = ng_all >= 200
    b = a[keep].copy()
    r['cells_min200genes'] = int(keep.sum())
    r['umi_median_min200'] = float(np.median(np.asarray(b.X.sum(axis=1)).ravel()))
    sc.pp.filter_genes(b, min_cells=3)
    b.var['mt'] = b.var_names.str.startswith('MT-')
    sc.pp.calculate_qc_metrics(b, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)
    c = b[b.obs['pct_counts_mt'] < 20].copy()
    r['cells_final'] = c.n_obs
    r['genes_final'] = c.n_vars
    r['umi_median_final'] = float(np.median(c.obs['total_counts']))
    r['umi_q1_final'] = float(np.percentile(c.obs['total_counts'], 25))
    r['umi_q3_final'] = float(np.percentile(c.obs['total_counts'], 75))
    r['genes_median_final'] = float(np.median(c.obs['n_genes_by_counts']))
    r['mt_median_final'] = round(float(np.median(c.obs['pct_counts_mt'])), 2)
    rows.append(r)
    print(f"  {sid} {grp:10s} barcodes {r['barcodes_raw']:7d} -> min200 {r['cells_min200genes']:6d} "
          f"-> final {r['cells_final']:6d} | UMI median {r['umi_median_final']:7.0f}")
t = pd.DataFrame(rows); t.to_csv(OUT / 'qc_per_sample.csv', index=False)
pd.set_option('display.width', 250)
print('\n', t[['sample','group','barcodes_raw','cells_min200genes','cells_final','genes_final',
               'umi_median_all_barcodes','umi_median_min200','umi_median_final',
               'umi_q1_final','umi_q3_final','genes_median_final','mt_median_final']].to_string(index=False))
cov = t[t.condition == 'COVID']
print(f"\nUMI median range, all six samples : {t.umi_median_final.min():.0f} to {t.umi_median_final.max():.0f}")
print(f"UMI median range, COVID only      : {cov.umi_median_final.min():.0f} to {cov.umi_median_final.max():.0f}")
for g in ['Weaned', 'NonWeaned']:
    d = cov[cov.group == g]
    print(f"  {g:10s} medians {sorted(d.umi_median_final.astype(int))}  cells {sorted(d.cells_final)}")
print(f"\nmanuscript states 366 to 608; that equals the NonWeaned subset only: "
      f"{sorted(cov[cov.group=='NonWeaned'].umi_median_final.astype(int))}")
