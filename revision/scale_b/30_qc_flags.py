"""Agreed QC flags: 3 MAD below median log2 library size, or TMM factor outside 0.25-4x median.
Also reconciles the 125 vs 130 discrepancy in the earlier diagnostic."""
import numpy as np, pandas as pd
from pathlib import Path
N = Path('revision/scale_b/norm'); C = Path('revision/scale_b/counts')
sets = ['C1_GSE157103_ICU','C2_GSE212861_SDRA','C3_GSE300696_severity',
        'N3_GSE300696_hosp_conv','N1_GSE152075_infection','N2_GSE171110_severe']
for s in sets:
    sm = pd.read_csv(N / f'samples_{s}.tsv', sep='\t')
    ph = pd.read_csv(C / f'pheno_{s}.tsv', sep='\t')
    lib = sm['lib.size'].astype(float).values; nf = sm['norm.factors'].astype(float).values
    l2 = np.log2(lib); med = np.median(l2)
    mad = np.median(np.abs(l2 - med)) * 1.4826
    f_mad = l2 < med - 3 * mad
    nfm = np.median(nf)
    f_nf = (nf < 0.25 * nfm) | (nf > 4 * nfm)
    flag = f_mad | f_nf
    print(f'\n=== {s}  n={len(lib)}  nf median {nfm:.3f}  accepted nf range {0.25*nfm:.3f} to {4*nfm:.3f}')
    print(f'  flagged by MAD rule : {int(f_mad.sum())}')
    print(f'  flagged by nf rule  : {int(f_nf.sum())}')
    print(f'  flagged in total    : {int(flag.sum())}  (overlap {int((f_mad & f_nf).sum())})')
    if s == 'N1_GSE152075_infection':
        abs1 = lib < 1e6
        print(f'  RECONCILIATION: lib<1e6 alone {int(abs1.sum())};'
              f' union with old nf rule [0.2,5] and MAD {int((abs1 | f_mad | (nf < 0.2) | (nf > 5)).sum())};'
              f' overlap of lib<1e6 with old nf rule {int((abs1 & ((nf < 0.2) | (nf > 5))).sum())}')
    if flag.any():
        g = ph.group.values
        print('  flagged by group:', dict(pd.Series(g[flag]).value_counts()),
              '| group sizes:', dict(pd.Series(g).value_counts()))
    pd.DataFrame({'GSM': ph.GSM, 'group': ph.group, 'lib_size': lib,
                  'norm_factor': nf, 'qc_flag': flag}).to_csv(
        N / f'qc_{s}.tsv', sep='\t', index=False)
