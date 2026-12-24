"""Sample-level QC diagnostics. No exclusions applied."""
import numpy as np, pandas as pd
from pathlib import Path
N = Path('revision/scale_b/norm'); C = Path('revision/scale_b/counts')
sets = ['C1_GSE157103_ICU','C2_GSE212861_SDRA','C3_GSE300696_severity',
        'N3_GSE300696_hosp_conv','N1_GSE152075_infection','N2_GSE171110_severe']
for s in sets:
    sm = pd.read_csv(N / f'samples_{s}.tsv', sep='\t')
    ph = pd.read_csv(C / f'pheno_{s}.tsv', sep='\t')
    lib = sm['lib.size'].astype(float).values
    nf = sm['norm.factors'].astype(float).values
    l2 = np.log2(lib)
    mad = np.median(np.abs(l2 - np.median(l2))) * 1.4826
    low_mad = l2 < np.median(l2) - 3 * mad
    print(f'\n=== {s}   n={len(lib)}')
    print(f'  library size  min {lib.min():.3e}  q1 {np.percentile(lib,25):.3e}  '
          f'median {np.median(lib):.3e}  max {lib.max():.3e}')
    print(f'  norm factors  min {nf.min():.3f}  median {np.median(nf):.3f}  max {nf.max():.3f}')
    print(f'  would be dropped: lib < 1e6 -> {int((lib < 1e6).sum())}   '
          f'lib < 3 MAD below median -> {int(low_mad.sum())}   '
          f'nf outside [0.2, 5] -> {int(((nf < 0.2) | (nf > 5)).sum())}')
    flag = (lib < 1e6) | low_mad | (nf < 0.2) | (nf > 5)
    if flag.any():
        g = ph.group.values
        print('  flagged samples by group:', dict(pd.Series(g[flag]).value_counts()))
        print('  group sizes now         :', dict(pd.Series(g).value_counts()))
