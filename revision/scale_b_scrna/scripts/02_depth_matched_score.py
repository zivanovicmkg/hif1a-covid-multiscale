"""Repeated depth-matched downsampling: does the weaning-group score difference survive?"""
import numpy as np, pandas as pd, scanpy as sc
from pathlib import Path
import warnings; warnings.filterwarnings('ignore')
SRC = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO/Scale_B_scRNA/merged_raw.h5ad')
OUT = Path('revision/scale_b_scrna/results')
PANEL5 = ['HIF1A', 'LDHA', 'STAT3', 'MMP9', 'PDK1']     # the five the published score actually used
TARGET, R = 350, 50                                      # fixed before looking at any result

base = sc.read_h5ad(SRC)
print(f'loaded {base.shape}; panel genes present: {[g for g in PANEL5 if g in base.var_names]}')
base.obs['total'] = np.asarray(base.X.sum(axis=1)).ravel()
print('\ncells at or above the target depth, per sample:')
for s, d in base.obs.groupby('sample_id', observed=True):
    print(f'  {s} {d.weaning_group.iloc[0]:10s} {int((d.total >= TARGET).sum()):6d} of {len(d):6d}'
          f'  ({(d.total >= TARGET).mean()*100:5.1f} %)')

def score_once(seed):
    a = base[base.obs.total >= TARGET].copy()
    sc.pp.downsample_counts(a, counts_per_cell=TARGET, random_state=seed)
    sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
    sc.tl.score_genes(a, gene_list=[g for g in PANEL5 if g in a.var_names],
                      score_name='sc', random_state=42, n_bins=25, ctrl_size=50)
    o = a.obs
    per_pt = o.groupby('sample_id', observed=True).agg(
        g=('weaning_group', 'first'), m=('sc', 'mean'), n=('sc', 'size'))
    cov = o[o.condition == 'COVID']
    nw = cov[cov.weaning_group == 'NonWeaned']['sc'].values
    w = cov[cov.weaning_group == 'Weaned']['sc'].values
    sp = np.sqrt(((len(nw)-1)*nw.std(ddof=1)**2 + (len(w)-1)*w.std(ddof=1)**2) / (len(nw)+len(w)-2))
    return per_pt, (nw.mean()-w.mean())/sp, nw.mean(), w.mean()

rows, ds = [], []
for seed in range(R):
    per_pt, d, mnw, mw = ds_row = score_once(seed)[:4]
    ds.append(dict(seed=seed, cell_level_d=d, mean_NonWeaned=mnw, mean_Weaned=mw,
                   nw_patient_mean=per_pt[per_pt.g == 'NonWeaned'].m.mean(),
                   w_patient_mean=per_pt[per_pt.g == 'Weaned'].m.mean()))
    for s, r in per_pt.iterrows():
        rows.append(dict(seed=seed, sample=s, group=r.g, mean_score=r.m, n_cells=int(r.n)))
    if seed == 0:
        print('\nper-patient means, seed 0:'); print(per_pt.round(4).to_string())
pt = pd.DataFrame(rows); pt.to_csv(OUT / 'depth_matched_per_patient.csv', index=False)
dd = pd.DataFrame(ds); dd.to_csv(OUT / 'depth_matched_summary.csv', index=False)

print(f'\n=== over {R} seeds at {TARGET} UMI per cell')
print(f'  cell-level Cohen d : mean {dd.cell_level_d.mean():+.3f}  sd {dd.cell_level_d.std():.3f}'
      f'  range [{dd.cell_level_d.min():+.3f}, {dd.cell_level_d.max():+.3f}]')
print(f'  published cell-level d was +0.312 on unmatched depth')
print(f'  patient-level: NonWeaned mean of means {dd.nw_patient_mean.mean():+.4f}, '
      f'Weaned {dd.w_patient_mean.mean():+.4f}')
agree = (dd.nw_patient_mean > dd.w_patient_mean).mean()*100
print(f'  seeds where NonWeaned patient mean exceeds Weaned: {agree:.0f} %')
print('\nper-patient mean score across seeds:')
print(pt.groupby(['group', 'sample']).mean_score.agg(['mean', 'std', 'min', 'max']).round(4).to_string())
print('\ncells retained per patient (seed-invariant):')
print(pt.groupby('sample').n_cells.first().to_string())
