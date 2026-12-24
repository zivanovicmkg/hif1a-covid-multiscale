"""Sum per symbol or canonical id? Decide by comparison with the other blood cohorts."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path('/home/marko-b2/COVID_AI_Project/03_Transcriptomics_GEO')
CNT = Path('revision/scale_b/counts')

def med_lcpm(counts, genes):
    lib = counts.sum(axis=0)
    cpm = counts.div(lib, axis=1) * 1e6
    return {g: float(np.median(np.log2(cpm.loc[g] + 1))) for g in genes if g in counts.index}

print('reference cohorts (one id per symbol), median log2(CPM+1):')
ref = {}
for name in ['C1_GSE157103_ICU', 'C2_GSE212861_SDRA', 'N2_GSE171110_severe']:
    c = pd.read_csv(CNT / f'counts_{name}.tsv', sep='\t', index_col=0)
    ref[name] = med_lcpm(c, ['TNF', 'LDHA', 'HIF1A'])
    print(f'  {name:24s} TNF {ref[name].get("TNF", float("nan")):6.2f}   '
          f'LDHA {ref[name].get("LDHA", float("nan")):6.2f}   HIF1A {ref[name].get("HIF1A", float("nan")):6.2f}')

raw = pd.read_csv(ROOT / 'GSE300696/raw_data/GSE300696_expression_matrix_genes.results_expected_count.tsv',
                  sep='\t', index_col=0)
raw.columns = [str(c).strip().strip('"') for c in raw.columns]
raw = raw[[c for c in raw.columns if c != 'ID']].apply(pd.to_numeric, errors='coerce').dropna(how='any')
sym = raw.index.str.split('_').str[-1]
lib = raw.sum(axis=0)
print(f'\nGSE300696 library sizes: min {lib.min():.3e}  median {lib.median():.3e}  max {lib.max():.3e}')
for g, canon in [('TNF', 'ENSG00000232810'), ('LDHA', 'ENSG00000134333')]:
    rows = raw[sym == g]
    summed = rows.sum(axis=0)
    can = rows[rows.index.str.startswith(canon)]
    can = can.iloc[0] if len(can) else None
    ms = float(np.median(np.log2(summed / lib * 1e6 + 1)))
    mc = float(np.median(np.log2(can / lib * 1e6 + 1))) if can is not None else float('nan')
    lo = min(v[g] for v in ref.values() if g in v); hi = max(v[g] for v in ref.values() if g in v)
    print(f'  {g:5s} summed {ms:6.2f} | canonical {mc:6.2f} | reference range {lo:.2f} to {hi:.2f}'
          f' -> closer: {"summed" if abs(ms-(lo+hi)/2) < abs(mc-(lo+hi)/2) else "canonical"}')
